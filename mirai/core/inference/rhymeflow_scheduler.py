"""Full-context asynchronous Euler references for video and joint media.

The rhythmic schedule and solver-time projection follow RhymeFlow,
https://arxiv.org/abs/2606.06309, sections 3.2.2--3.2.4. The evaluator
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
                                cfg_mode: str = "sequential") -> object:
        """Sample joint media using a provider-owned partial evaluator."""
        ...


@dataclass(frozen=True)
class RhymeFlowSchedule:
    keyframes: tuple[int, ...]
    warmup_steps: int = 2
    early_stride: int = 2
    late_stride: int = 3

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


def uniform_keyframes(frame_count: int, density: float) -> tuple[int, ...]:
    if not math.isfinite(float(density)) or not 0 < density < 1 or frame_count < 3:
        raise ValueError("Partial RhymeFlow needs density in (0, 1) and at least three latent frames.")
    count = max(2, math.ceil(frame_count * density))
    if count >= frame_count:
        raise ValueError("RhymeFlow density selects every frame; use density=1 for the native solver.")
    return tuple((i * (frame_count - 1)) // (count - 1) for i in range(count))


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
    all_frames = tuple(range(frames))
    keys = schedule.keyframes
    others = tuple(i for i in all_frames if i not in set(keys))
    key_index = torch.tensor(keys, device=sample.device, dtype=torch.long)
    other_index = torch.tensor(others, device=sample.device, dtype=torch.long)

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
    all_frames = tuple(range(frames))
    keys = schedule.keyframes
    others = tuple(i for i in all_frames if i not in set(keys))
    key_index = torch.tensor(keys, device=video.device, dtype=torch.long)
    other_index = torch.tensor(others, device=video.device, dtype=torch.long)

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
