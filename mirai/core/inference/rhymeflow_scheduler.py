"""Full-context asynchronous Euler references for video and joint media.

The sequential selection, rhythmic schedule and solver-time projection follow
RhymeFlow, https://arxiv.org/abs/2606.06309, sections 3.1--3.2.4. The evaluator
must compute selected query frames while retaining every frame as context.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Protocol, runtime_checkable

import torch


class FullContextFrameEvaluator(Protocol):
    def __call__(self, context: torch.Tensor, sigma: float,
                 query_frames: tuple[int, ...]) -> torch.Tensor:
        """Return [B,C,Q,H,W] velocities for ordered queries from full context."""
        ...


class FullContextJointEvaluator(Protocol):
    def __call__(self, video: torch.Tensor, audio: torch.Tensor, sigma: float,
                 query_frames: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return selected video and full-timeline audio velocities."""
        ...


@runtime_checkable
class RhymeFlowJointSampler(Protocol):
    def sample_native_rhymeflow(self, *, request: object, prepared: object,
                                noise: torch.Tensor, context: torch.Tensor,
                                context_null: torch.Tensor, denoise_steps: int,
                                guidance_scale: float, generator: torch.Generator,
                                solver_name: str, rhymeflow_keyframe_density: float,
                                cfg_mode: str = "sequential",
                                rhymeflow_similarity_threshold: float | None = None) -> object:
        """Sample joint media using a provider-owned partial evaluator."""
        ...


@dataclass(frozen=True)
class RhymeFlowSchedule:
    keyframes: tuple[int, ...]
    warmup_steps: int = 2
    early_stride: int = 2
    late_stride: int = 3
    similarity_threshold: float | None = None

    def validate(self, frame_count: int, step_count: int) -> None:
        if frame_count < 3 or step_count < 1:
            raise ValueError("RhymeFlow needs at least three latent frames and one solver step.")
        if (len(self.keyframes) < 2 or tuple(sorted(set(self.keyframes))) != self.keyframes
                or self.keyframes[0] != 0 or self.keyframes[-1] != frame_count - 1
                or len(self.keyframes) >= frame_count):
            raise ValueError("RhymeFlow keyframes must be sorted, unique, partial, and include both boundaries.")
        if (type(self.warmup_steps) is not int or not 0 <= self.warmup_steps <= step_count
                or type(self.early_stride) is not int or self.early_stride < 1
                or type(self.late_stride) is not int or self.late_stride < self.early_stride):
            raise ValueError("Invalid RhymeFlow warmup or progressive strides.")
        validate_similarity_threshold(self.similarity_threshold)


def validate_similarity_threshold(threshold: float | None, *, density: float | None = None) -> None:
    if threshold is None:
        return
    if (type(threshold) not in {int, float} or not math.isfinite(float(threshold))
            or not -1 <= float(threshold) <= 1):
        raise ValueError("RhymeFlow similarity threshold must be finite and in [-1, 1].")
    if density == 1:
        raise ValueError("RhymeFlow similarity threshold requires density below 1.")


def uniform_keyframes(frame_count: int, density: float) -> tuple[int, ...]:
    if not math.isfinite(float(density)) or not 0 < density < 1 or frame_count < 3:
        raise ValueError("Partial RhymeFlow needs density in (0, 1) and at least three latent frames.")
    count = max(2, math.ceil(frame_count * density))
    if count >= frame_count:
        raise ValueError("RhymeFlow density selects every frame; use density=1 for the native solver.")
    return tuple((i * (frame_count - 1)) // (count - 1) for i in range(count))


def sequential_keyframes(*, sample: torch.Tensor, velocity: torch.Tensor, sigma: float,
                         max_keyframes: int, threshold: float) -> tuple[int, ...]:
    """Select chronologically from the first dense post-warmup Euler prediction.

    Each frame estimate is ``x_sigma - sigma * velocity``. At most one frame
    estimate and its selected predecessor are retained as scoring scratch.
    """
    validate_similarity_threshold(threshold)
    if threshold is None:
        raise ValueError("RhymeFlow selection requires a similarity threshold.")
    if (not isinstance(sample, torch.Tensor) or sample.ndim != 5 or sample.shape[0] != 1
            or not sample.is_floating_point() or any(int(size) <= 0 for size in sample.shape)
            or not isinstance(velocity, torch.Tensor) or velocity.shape != sample.shape
            or velocity.dtype != sample.dtype or velocity.device != sample.device
            or not math.isfinite(float(sigma))):
        raise ValueError("RhymeFlow selection requires compatible B=1 video and dense velocity.")
    frames = int(sample.shape[2])
    if type(max_keyframes) is not int or not 2 <= max_keyframes < frames:
        raise ValueError("RhymeFlow selection requires a partial keyframe budget including both boundaries.")
    if max_keyframes == 2:
        return (0, frames - 1)

    score_dtype = torch.float64 if sample.dtype == torch.float64 else torch.float32
    tiny = torch.finfo(score_dtype).tiny
    with torch.autocast(device_type=sample.device.type, enabled=False):
        def unit_frame(index: int) -> tuple[torch.Tensor, torch.Tensor]:
            clean = (sample[0, :, index].to(score_dtype)
                     - float(sigma) * velocity[0, :, index].to(score_dtype)).reshape(-1)
            scale = clean.abs().amax()
            scaled = clean / scale.clamp_min(tiny)
            norm = torch.linalg.vector_norm(scaled)
            return scaled / norm.clamp_min(tiny), scale == 0

        previous, previous_zero = unit_frame(0)
        keys = [0]
        for index in range(1, frames - 1):
            candidate, candidate_zero = unit_frame(index)
            same = (previous_zero & candidate_zero) | torch.all(previous == candidate)
            similarity = torch.where(same, 1.0, torch.dot(previous, candidate))
            score = float(similarity.item())
            if not math.isfinite(score):
                raise ValueError("RhymeFlow clean-latent similarity must be finite.")
            if max(-1.0, min(1.0, score)) < threshold:
                keys.append(index)
                previous, previous_zero = candidate, candidate_zero
                if len(keys) == max_keyframes - 1:
                    break
    return (*keys, frames - 1)


def _frame_indices(keys: tuple[int, ...], frames: int, device: torch.device
                   ) -> tuple[tuple[int, ...], torch.Tensor, torch.Tensor]:
    key_set = set(keys)
    others = tuple(i for i in range(frames) if i not in key_set)
    return (others, torch.tensor(keys, device=device, dtype=torch.long),
            torch.tensor(others, device=device, dtype=torch.long))


def project_trajectory(start: torch.Tensor, end: torch.Tensor, *,
                       start_sigma: float, end_sigma: float, sigma: float) -> torch.Tensor:
    if start.shape != end.shape or start.device != end.device or start.dtype != end.dtype:
        raise ValueError("Trajectory endpoints must have identical shape, device, and dtype.")
    if (not all(math.isfinite(float(x)) for x in (start_sigma, end_sigma, sigma))
            or not start_sigma > end_sigma or not end_sigma <= sigma <= start_sigma):
        raise ValueError("Projection requires start_sigma >= sigma >= end_sigma and distinct endpoints.")
    if sigma == start_sigma:
        return start
    if sigma == end_sigma:
        return end
    alpha = (start_sigma - sigma) / (start_sigma - end_sigma)
    return (1.0 - alpha) * start + alpha * end


def run_rhymeflow_euler(*, sample: torch.Tensor, sigmas: tuple[float, ...],
                        evaluator: FullContextFrameEvaluator,
                        schedule: RhymeFlowSchedule) -> torch.Tensor:
    """Run the partial-density video reference on a descending Euler sigma grid.

    ``sample`` is [B,C,T,H,W]. Each rhythmic point evaluates all frames, then
    non-keyframes advance to the next rhythmic point with that velocity. Between
    those points only keyframe velocities are requested, with all other frames
    projected to the current solver time. The frame count and order never change.
    Stateful and stochastic solvers and audio streams require a different owner.
    """
    if not isinstance(sample, torch.Tensor) or sample.ndim != 5 or not sample.is_floating_point():
        raise ValueError("RhymeFlow requires floating video latents [B,C,T,H,W].")
    if any(int(size) <= 0 for size in sample.shape):
        raise ValueError("RhymeFlow latent axes must be nonempty.")
    if (len(sigmas) < 2 or any(not math.isfinite(float(x)) for x in sigmas)
            or sigmas[-1] != 0.0 or any(a <= b for a, b in zip(sigmas, sigmas[1:]))):
        raise ValueError("RhymeFlow requires a strictly descending sigma grid ending in zero.")
    frames, steps = int(sample.shape[2]), len(sigmas) - 1
    schedule.validate(frames, steps)
    if schedule.similarity_threshold is not None and int(sample.shape[0]) != 1:
        raise ValueError("RhymeFlow content-aware selection requires B=1 video latents.")
    all_frames = tuple(range(frames))
    keys = schedule.keyframes
    others, key_index, other_index = _frame_indices(keys, frames, sample.device)

    def evaluate(context: torch.Tensor, sigma: float, query: tuple[int, ...]) -> torch.Tensor:
        value = evaluator(context, sigma, query)
        shape = (sample.shape[0], sample.shape[1], len(query), sample.shape[3], sample.shape[4])
        if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                or value.device != sample.device or value.dtype != sample.dtype):
            raise ValueError("RhymeFlow evaluator returned incompatible selected-frame velocities.")
        return value

    current = sample
    i = 0
    while i < steps:
        start = float(sigmas[i])
        velocity = evaluate(current, start, all_frames)
        if i < schedule.warmup_steps:
            current = current - velocity * (start - float(sigmas[i + 1]))
            i += 1
            continue
        if schedule.similarity_threshold is not None and i == schedule.warmup_steps:
            keys = sequential_keyframes(sample=current, velocity=velocity, sigma=start,
                                        max_keyframes=len(keys), threshold=schedule.similarity_threshold)
            others, key_index, other_index = _frame_indices(keys, frames, sample.device)
        midpoint = (steps + schedule.warmup_steps) // 2
        stride = schedule.early_stride if i < midpoint else schedule.late_stride
        end_index = min(steps, i + stride)
        end_sigma = float(sigmas[end_index])
        other_start = current.index_select(2, other_index)
        other_end = other_start - velocity.index_select(2, other_index) * (start - end_sigma)
        while i < end_index:
            if float(sigmas[i]) != start:
                context = current.clone()
                context.index_copy_(2, other_index, project_trajectory(
                    other_start, other_end, start_sigma=start, end_sigma=end_sigma,
                    sigma=float(sigmas[i])))
                key_velocity = evaluate(context, float(sigmas[i]), keys)
            else:
                key_velocity = velocity.index_select(2, key_index)
            next_sigma = float(sigmas[i + 1])
            current = current.clone()
            current.index_copy_(2, key_index, current.index_select(2, key_index)
                                - key_velocity * (float(sigmas[i]) - next_sigma))
            current.index_copy_(2, other_index, project_trajectory(
                other_start, other_end, start_sigma=start, end_sigma=end_sigma,
                sigma=next_sigma))
            i += 1
    return current


def run_rhymeflow_joint_euler(*, video: torch.Tensor, audio: torch.Tensor,
                              sigmas: tuple[float, ...],
                              evaluator: FullContextJointEvaluator,
                              schedule: RhymeFlowSchedule, freeze_audio: bool = False,
                              pin_video: Callable[[torch.Tensor], None] | None = None
                              ) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance video rhythmically and the complete audio timeline at every step.

    ``pin_video``, when supplied, modifies the passed video state in place.
    """
    if (not isinstance(video, torch.Tensor) or video.ndim != 5 or not video.is_floating_point()
            or any(int(size) <= 0 for size in video.shape)):
        raise ValueError("RhymeFlow requires floating video latents [B,C,T,H,W].")
    if (not isinstance(audio, torch.Tensor) or audio.ndim != 3 or not audio.is_floating_point()
            or any(int(size) <= 0 for size in audio.shape) or audio.shape[0] != video.shape[0]
            or audio.device != video.device):
        raise ValueError("RhymeFlow requires full audio latents [B,L,D] on the video device.")
    if (len(sigmas) < 2 or any(not math.isfinite(float(x)) for x in sigmas)
            or sigmas[-1] != 0.0 or any(a <= b for a, b in zip(sigmas, sigmas[1:]))):
        raise ValueError("RhymeFlow requires a strictly descending sigma grid ending in zero.")
    frames, steps = int(video.shape[2]), len(sigmas) - 1
    schedule.validate(frames, steps)
    if schedule.similarity_threshold is not None and int(video.shape[0]) != 1:
        raise ValueError("RhymeFlow content-aware selection requires B=1 video latents.")
    all_frames = tuple(range(frames))
    keys = schedule.keyframes
    others, key_index, other_index = _frame_indices(keys, frames, video.device)

    def evaluate(context: torch.Tensor, sigma: float, query: tuple[int, ...]):
        if pin_video is not None:
            pin_video(context)
        predicted_video, predicted_audio = evaluator(context, audio, sigma, query)
        shape = (video.shape[0], video.shape[1], len(query), video.shape[3], video.shape[4])
        if (not isinstance(predicted_video, torch.Tensor) or tuple(predicted_video.shape) != shape
                or predicted_video.device != video.device or predicted_video.dtype != video.dtype
                or not isinstance(predicted_audio, torch.Tensor) or predicted_audio.shape != audio.shape
                or predicted_audio.device != audio.device or predicted_audio.dtype != audio.dtype):
            raise ValueError("RhymeFlow evaluator returned incompatible joint velocities.")
        return predicted_video, predicted_audio

    current = video
    i = 0
    while i < steps:
        start = float(sigmas[i])
        velocity, audio_velocity = evaluate(current, start, all_frames)
        if i < schedule.warmup_steps:
            delta = start - float(sigmas[i + 1])
            current = current - velocity * delta
            if not freeze_audio:
                audio = audio - audio_velocity * delta
            i += 1
            continue
        if schedule.similarity_threshold is not None and i == schedule.warmup_steps:
            keys = sequential_keyframes(sample=current, velocity=velocity, sigma=start,
                                        max_keyframes=len(keys), threshold=schedule.similarity_threshold)
            others, key_index, other_index = _frame_indices(keys, frames, video.device)
        midpoint = (steps + schedule.warmup_steps) // 2
        stride = schedule.early_stride if i < midpoint else schedule.late_stride
        end_index = min(steps, i + stride)
        end_sigma = float(sigmas[end_index])
        other_start = current.index_select(2, other_index)
        other_end = other_start - velocity.index_select(2, other_index) * (start - end_sigma)
        while i < end_index:
            if float(sigmas[i]) != start:
                context = current.clone()
                context.index_copy_(2, other_index, project_trajectory(
                    other_start, other_end, start_sigma=start, end_sigma=end_sigma,
                    sigma=float(sigmas[i])))
                key_velocity, audio_velocity = evaluate(context, float(sigmas[i]), keys)
                # The next Euler update starts from the same pinned state seen by the model.
                if pin_video is not None:
                    pin_video(current)
            else:
                key_velocity = velocity.index_select(2, key_index)
            next_sigma = float(sigmas[i + 1])
            delta = float(sigmas[i]) - next_sigma
            current = current.clone()
            current.index_copy_(2, key_index, current.index_select(2, key_index) - key_velocity * delta)
            current.index_copy_(2, other_index, project_trajectory(
                other_start, other_end, start_sigma=start, end_sigma=end_sigma, sigma=next_sigma))
            if not freeze_audio:
                audio = audio - audio_velocity * delta
            i += 1
    if pin_video is not None:
        pin_video(current)
    return current, audio
