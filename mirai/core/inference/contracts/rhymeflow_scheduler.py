"""CPU contracts for full-context asynchronous denoising."""

import pytest
import torch

from mirai.config.schema import TrainingConfig
from mirai.core.inference.conditioning import PreparedInferenceConditioning
from mirai.core.inference.rhymeflow_scheduler import (
    RhymeFlowSchedule, project_trajectory, run_rhymeflow_euler, run_rhymeflow_joint_euler,
    uniform_keyframes,
)
from mirai.core.inference.solvers.flow import SolverOutput
from mirai.core.training.preview.preview import run_native_denoise_loop


def test_projection_uses_solver_time_and_preserves_endpoints():
    a, b = torch.tensor([2.]), torch.tensor([10.])
    assert project_trajectory(a, b, start_sigma=.9, end_sigma=.1, sigma=.9) is a
    assert project_trajectory(a, b, start_sigma=.9, end_sigma=.1, sigma=.1) is b
    torch.testing.assert_close(project_trajectory(a, b, start_sigma=.9, end_sigma=.1,
                                                   sigma=.3), torch.tensor([8.]))
    with pytest.raises(ValueError):
        project_trajectory(a, b, start_sigma=.9, end_sigma=.1, sigma=.0)


def test_partial_euler_passes_all_frames_as_context_and_updates_every_frame():
    initial = torch.arange(5., dtype=torch.float32).reshape(1, 1, 5, 1, 1)
    calls = []
    def evaluator(context, sigma, queries):
        calls.append((context.clone(), sigma, queries))
        return torch.ones_like(context[:, :, list(queries)]) * 2
    observed = run_rhymeflow_euler(sample=initial, sigmas=(1., .8, .5, .2, 0.),
        evaluator=evaluator, schedule=RhymeFlowSchedule((0, 4), warmup_steps=0,
                                                        early_stride=2, late_stride=2))
    torch.testing.assert_close(observed, initial - 2)
    assert [query for _, _, query in calls] == [(0, 1, 2, 3, 4), (0, 4), (0, 1, 2, 3, 4), (0, 4)]
    assert all(context.shape == initial.shape for context, _, _ in calls)
    torch.testing.assert_close(calls[1][0], initial - .4)
    assert uniform_keyframes(5, .4) == (0, 4)


def test_joint_euler_matches_video_reference_and_updates_audio_every_step():
    initial = torch.arange(5., dtype=torch.float32).reshape(1, 1, 5, 1, 1)
    audio = torch.zeros(1, 7, 2)
    sigmas = (1., .8, .5, .2, 0.)
    schedule = RhymeFlowSchedule((0, 4), warmup_steps=0, early_stride=2, late_stride=2)
    calls = []
    def video_velocity(context, sigma, queries):
        return torch.ones_like(context[:, :, list(queries)]) * (sigma + 1)
    def joint_velocity(context, sound, sigma, queries):
        calls.append((context.clone(), sound.clone(), sigma, queries))
        return video_velocity(context, sigma, queries), torch.ones_like(sound) * 2
    expected = run_rhymeflow_euler(sample=initial.clone(), sigmas=sigmas,
                                   evaluator=video_velocity, schedule=schedule)
    actual, sound = run_rhymeflow_joint_euler(video=initial.clone(), audio=audio.clone(),
        sigmas=sigmas, evaluator=joint_velocity, schedule=schedule)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(sound, audio - 2)
    assert [query for _, _, _, query in calls] == [(0, 1, 2, 3, 4), (0, 4), (0, 1, 2, 3, 4), (0, 4)]
    assert all(value.shape == audio.shape for _, value, _, _ in calls)
    torch.testing.assert_close(calls[1][1], audio - .4)
    frozen_video, frozen = run_rhymeflow_joint_euler(video=initial.clone(), audio=audio.clone(),
        sigmas=sigmas, evaluator=joint_velocity, schedule=schedule, freeze_audio=True)
    assert torch.equal(frozen, audio)
    assert torch.equal(frozen_video, expected)


def test_joint_euler_pins_before_model_and_after_the_final_update():
    video = torch.zeros(1, 1, 5, 1, 1)
    audio = torch.zeros(1, 2, 1)
    contexts = []
    def pin(value):
        value[:, :, 0] = 7
    def evaluator(context, sound, sigma, query):
        contexts.append(context.clone())
        return torch.ones_like(context[:, :, list(query)]), torch.ones_like(sound)
    result, _ = run_rhymeflow_joint_euler(video=video, audio=audio, sigmas=(1., .7, .4, 0.),
        evaluator=evaluator, schedule=RhymeFlowSchedule((0, 4), warmup_steps=0), pin_video=pin)
    assert all(torch.equal(context[:, :, 0], torch.full_like(context[:, :, 0], 7)) for context in contexts)
    assert torch.equal(result[:, :, 0], torch.full_like(result[:, :, 0], 7))


def test_invalid_boundaries_layout_schedule_and_query_output_fail():
    sample = torch.zeros(1, 1, 4, 1, 1)
    with pytest.raises(ValueError, match="boundaries"):
        run_rhymeflow_euler(sample=sample, sigmas=(1., 0.), evaluator=lambda *a: sample,
                            schedule=RhymeFlowSchedule((1, 3), warmup_steps=0))
    with pytest.raises(ValueError, match="descending"):
        run_rhymeflow_euler(sample=sample, sigmas=(1., .5, .5, 0.), evaluator=lambda *a: sample,
                            schedule=RhymeFlowSchedule((0, 3), warmup_steps=0))
    with pytest.raises(ValueError, match="velocities"):
        run_rhymeflow_euler(sample=sample, sigmas=(1., .5, 0.),
                            evaluator=lambda x, t, q: torch.zeros(1),
                            schedule=RhymeFlowSchedule((0, 3), warmup_steps=0))
    with pytest.raises(ValueError, match="density"):
        TrainingConfig.from_dict({"inference": {"rhymeflow_keyframe_density": float("nan")}})


class _Pipeline:
    def __init__(self):
        self.model = torch.nn.Linear(1, 1)
        self.calls = []

    def get_training_model(self):
        return self.model

    def preview_latent_geometry(self, **kwargs):
        return (1, 5, 1, 1)

    def prepare_inference_conditioning(self, request, **kwargs):
        return PreparedInferenceConditioning.unconditioned(request)

    def resolve_flow_shift_for_latent_shape(self, shape):
        return 1.

    def forward(self, sample, timestep, text):
        self.calls.append((sample.clone(), timestep.clone()))
        return sample * .25


def _run(pipeline, **kwargs):
    return run_native_denoise_loop(pipeline=pipeline, prompt="p", negative_prompt="",
        cfg_scale=1., seed=123, step=0, denoise_steps=5, scheduler="euler",
        frame_count=17, height=16, width=16, solver_name="euler",
        encoded_context=(torch.zeros(1, 1, 1), torch.zeros(1, 1, 1)), **kwargs)


def test_full_density_preserves_solver_state_rng_and_exact_output(monkeypatch):
    import mirai.core.training.preview.preview_solvers as registry
    created = []
    class StochasticSolver:
        def __init__(self):
            self.timesteps = torch.tensor([1., .5, .25])
            self.index = 0
            self.rng = None
        def step(self, prediction, timestep, sample, *, generator):
            self.index += 1
            out = sample - prediction * .1 + torch.randn(sample.shape, generator=generator) * .01
            self.rng = generator.get_state().clone()
            return SolverOutput(out)
    def build(*args, **kwargs):
        solver = StochasticSolver()
        created.append(solver)
        return solver
    monkeypatch.setattr(registry, "resolve_preview_solver", build)
    reference_pipeline, actual_pipeline = _Pipeline(), _Pipeline()
    before = torch.random.get_rng_state()
    reference, reference_stats = _run(reference_pipeline)
    actual, stats = _run(actual_pipeline, rhymeflow_keyframe_density=1.)
    assert torch.equal(actual, reference) and stats == reference_stats
    assert created[0].index == created[1].index == 3
    assert torch.equal(created[0].rng, created[1].rng)
    assert torch.equal(before, torch.random.get_rng_state())


def test_stock_provider_rejects_partial_mode_before_denoising():
    pipeline = _Pipeline()
    with pytest.raises(ValueError, match="full-context selected-frame"):
        _run(pipeline, rhymeflow_keyframe_density=.4)
    assert not pipeline.calls


def test_supported_provider_is_called_with_full_context_and_cfg_inputs():
    class Provider(_Pipeline):
        supports_rhymeflow_subset = True
        rhymeflow_media_type = "video"
        def build_rhymeflow_evaluator(self, *, context, unconditional_context, guidance_scale):
            assert context.shape == unconditional_context.shape
            assert guidance_scale == 1.
            def evaluate(full, sigma, frames):
                self.calls.append((tuple(full.shape), frames))
                return torch.zeros_like(full[:, :, list(frames)])
            return evaluate
    pipeline = Provider()
    result, _ = _run(pipeline, rhymeflow_keyframe_density=.4)
    assert result.shape == (1, 5, 1, 1)
    assert all(shape == (1, 1, 5, 1, 1) for shape, _ in pipeline.calls)
    assert any(frames == (0, 4) for _, frames in pipeline.calls)


def test_audio_or_undeclared_provider_fails_before_sampling():
    class JointProvider(_Pipeline):
        supports_rhymeflow_subset = True
        rhymeflow_media_type = "audio_video"
    pipeline = JointProvider()
    with pytest.raises(ValueError, match="video-only provider"):
        _run(pipeline, rhymeflow_keyframe_density=.4)
    assert not pipeline.calls


def test_non_euler_solver_is_rejected_before_sampling():
    pipeline = _Pipeline()
    pipeline.supports_rhymeflow_subset = True
    pipeline.rhymeflow_media_type = "video"
    with pytest.raises(ValueError, match="Euler"):
        run_native_denoise_loop(pipeline=pipeline, prompt="p", negative_prompt="",
            cfg_scale=1., seed=123, step=0, denoise_steps=5, scheduler="unipc",
            frame_count=17, height=16, width=16, solver_name="unipc",
            encoded_context=(torch.zeros(1, 1, 1), torch.zeros(1, 1, 1)),
            rhymeflow_keyframe_density=.4)
    assert not pipeline.calls
