"""Contracts for expert rotation persistence and fused IQ1_M grouped GEMM."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from mirai.config.loader import load_config
from mirai.config.schema import ConfigError, MemoryConfig
from mirai.core.models.compressed_weights.quantization.gguf_quant import (
    dequantize_gguf,
    quantize_gguf,
)
from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import (
    _launch_packed_projection,
    grouped_gguf_projection,
)
from mirai.core.models.compressed_weights.quantization.iq1_m import _grid
from mirai.core.models.compressed_weights.quantization.learned_rotation import (
    expert_weight_fingerprint,
    validate_learned_rotation_selection,
)
from mirai.core.models.magi2_preview import grouped_moe
from mirai.core.models.magi2_preview.mixed_experts import (
    Magi2MixedExpertStore,
    fit_learned_rotations_for_magi2_experts,
    validate_orthogonal_rotation_matrix,
)
from mirai.core.models.magi2_preview.packed_experts import (
    load_magi2_nf4_packed_state,
    save_magi2_nf4_packed_state,
)
from mirai.core.models.magi2_preview.packed_mlp_graph import PackedComputeIslandGraph
from mirai.core.models.magi2_preview.quantized_experts import (
    MAGI2_FUSED_GGUF_FORMATS,
    MAGI2_NF4_STORE_ATTR,
    MAGI2_ROUTED_EXPERT_TENSOR_NAMES,
    Magi2PackedExpertStore,
    stream_quantize_magi2_experts,
)
from mirai.vendors.magi2_preview.model.magi2_preview import CoreMultiHeadMoE, CoreMultiHeadMoEConfig


def _iq1_dense_and_packed(rows: int = 2, hidden: int = 256, seed: int = 7):
    source = torch.randn(rows, hidden, generator=torch.Generator().manual_seed(seed))
    packed = quantize_gguf("gguf_iq1", source)
    dense = dequantize_gguf(
        "gguf_iq1", packed, shape=source.shape, dtype=torch.float32, device=torch.device("cpu"),
    )
    return source, packed, dense


class FusedIQ1Test(unittest.TestCase):
    def test_cpu_reference_decode_is_bit_exact(self) -> None:
        _source, packed, dense = _iq1_dense_and_packed(rows=256)
        x = torch.randn(5, 256, generator=torch.Generator().manual_seed(8))
        ends = torch.tensor([x.shape[0]], dtype=torch.int32)
        out = grouped_gguf_projection(
            x, packed.unsqueeze(0), ends, columns=256, max_group_rows=x.shape[0],
            transposed=False, format="gguf_iq1", allow_cpu_reference=True,
        )
        torch.testing.assert_close(out, x @ dense, rtol=0, atol=0)

    def test_store_gate_is_default_off_and_explicitly_enabled(self) -> None:
        self.assertIn("gguf_iq1", MAGI2_FUSED_GGUF_FORMATS)
        source = torch.randn(2, 8, 256, requires_grad=False)
        disabled = Magi2PackedExpertStore(num_groups=2, quant_format="gguf_iq1")
        enabled = Magi2PackedExpertStore(num_groups=2, quant_format="gguf_iq1", fused_iq1=True)
        for store in (disabled, enabled):
            store.quantize_dense("W_gate", source)
        self.assertFalse(disabled.can_use_fused_gguf())
        self.assertFalse(disabled.supports_fused_packed_projection())
        self.assertTrue(enabled.can_use_fused_gguf())
        self.assertTrue(enabled.supports_fused_packed_projection())


class LearnedRotationTest(unittest.TestCase):
    def test_fit_validate_and_fingerprint(self) -> None:
        torch.manual_seed(11)
        weights = {"W_gate": torch.randn(2, 8, 16), "W_up": torch.randn(2, 8, 16), "W_down": torch.randn(2, 16, 8)}
        matrices, metadata = fit_learned_rotations_for_magi2_experts(
            weights, group_size=4, optimization_steps=2, learning_rate=0.01,
        )
        self.assertIn("W_gate", matrices)
        self.assertIn("W_down", matrices)
        validate_orthogonal_rotation_matrix(matrices["W_gate"], group_size=4)
        self.assertTrue(metadata["source_weight_fingerprint"].startswith("sha256:"))
        self.assertEqual(metadata["source_weight_fingerprint"], expert_weight_fingerprint(weights))
        with self.assertRaises(ValueError):
            validate_orthogonal_rotation_matrix(torch.randn(4, 4), group_size=4)
        with self.assertRaises(ValueError):
            validate_orthogonal_rotation_matrix(torch.eye(4)[:3], group_size=4)

    def test_store_rotation_inverse_materialization_and_roundtrip(self) -> None:
        torch.manual_seed(12)
        weights = {
            "W_gate": torch.randn(2, 8, 16, requires_grad=False),
            "W_up": torch.randn(2, 8, 16, requires_grad=False),
            "W_down": torch.randn(2, 16, 8, requires_grad=False),
        }
        matrices, metadata = fit_learned_rotations_for_magi2_experts(
            weights, group_size=4, optimization_steps=1,
        )
        store = Magi2PackedExpertStore(
            num_groups=2, quant_format="fp8", rotation_mode="learned",
            learned_rotations=matrices, learned_rotation_fingerprint=metadata["source_weight_fingerprint"],
        )
        for key, value in weights.items():
            store.quantize_dense(key, value)
        for key, value in weights.items():
            restored = store.materialize_segment(key, 0, 2, dtype=torch.float32, device=torch.device("cpu"))
            error = (restored - value).square().mean() / value.square().mean()
            self.assertLess(float(error), 0.2)
        descriptor = store.packed_state_descriptor()
        buffers = {name: value for name, value in store.named_buffers()}
        clone = Magi2PackedExpertStore(num_groups=2, quant_format="fp8")
        clone.restore_packed_state(descriptor=descriptor, buffers=buffers)
        self.assertEqual(clone.rotation_mode, "learned")
        self.assertEqual(clone.learned_rotation_fingerprint, metadata["source_weight_fingerprint"])
        torch.testing.assert_close(clone.learned_rotation_W_gate, store.learned_rotation_W_gate, rtol=0, atol=0)

        manifest = {"modules": {"layer": descriptor}}
        with self.assertRaises(ValueError):
            validate_learned_rotation_selection(manifest, "off")
        with self.assertRaises(ValueError):
            validate_learned_rotation_selection(manifest, "hadamard")
        validate_learned_rotation_selection(manifest, "learned")

    def test_rotation_disables_fused_projection(self) -> None:
        matrix = torch.eye(4)
        store = Magi2PackedExpertStore(
            num_groups=1, quant_format="fp8", rotation_mode="learned",
            learned_rotations={"in": matrix, "down": matrix}, learned_rotation_fingerprint="sha256:" + "0" * 64,
        )
        self.assertFalse(store.supports_fused_packed_projection())


class ConfigTest(unittest.TestCase):
    def test_memory_fused_iq1_defaults_off(self) -> None:
        self.assertFalse(MemoryConfig().expert_fused_iq1)


def test_memory_fused_iq1_rejects_quoted_false(tmp_path):
    config = tmp_path / "iq1.toml"
    config.write_text('[memory]\nexpert_fused_iq1 = "false"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match=r"memory\.expert_fused_iq1 must be a boolean"):
        load_config(config)


def _check_iq1_triton(device):
    k, n = 48, 80
    generator = torch.Generator().manual_seed(7)
    codes = torch.randint(0, 256, (2, k * n // 256, 56), dtype=torch.uint8, generator=generator)
    codes[..., 32:48] = (codes[..., 32:48] & 0x77) | 0x80
    # Each scale word carries four local scales and one nibble of the FP16 master.
    for group, master in enumerate((0x3521, 0x389A)):
        words = [(((master >> (4 * i)) & 15) << 12) | local
                 for i, local in enumerate((0xACE, 0x19B, 0xF40, 0x627))]
        codes[group, :, 48:] = torch.tensor(
            [byte for word in words for byte in (word & 255, word >> 8)], dtype=torch.uint8,
        )
    dense = [
        dequantize_gguf("gguf_iq1", payload, shape=(k, n), dtype=torch.float16, device=torch.device("cpu"))
        for payload in codes
    ]
    codes = codes.to(device)
    ends = torch.tensor([2, 5], dtype=torch.int32, device=device)
    for transposed in (False, True):
        contraction, columns = (n, k) if transposed else (k, n)
        rows = torch.randn(5, contraction, generator=generator).half()
        expected = torch.cat([
            chunk @ (weight.T if transposed else weight)
            for chunk, weight in zip(rows.split((2, 3)), dense, strict=True)
        ])
        rows = rows.to(device)
        if device.type == "cpu":
            # Call the same launch seam as CUDA, bypassing only the CUDA input check.
            actual = rows.new_empty((5, columns))
            grid = _grid(device)
            _launch_packed_projection(
                rows, codes, grid, grid, ends, actual, columns=columns, blocks=codes.shape[1],
                width=256, transposed=transposed, gguf_bytes=56, max_group_rows=3, persistent=False,
            )
        else:
            actual = grouped_gguf_projection(
                rows, codes, ends, columns=columns, max_group_rows=3, transposed=transposed, format="gguf_iq1",
            )
        torch.testing.assert_close(actual.cpu(), expected, rtol=1e-3, atol=1e-3)


def test_iq1_triton_interpreter_forward_and_dx():
    pytest.importorskip("triton")
    result = subprocess.run(
        [sys.executable, "-c",
         "import runpy, sys, torch; "
         "runpy.run_path(sys.argv[1])['_check_iq1_triton'](torch.device('cpu'))",
         str(Path(__file__).resolve())],
        env={**os.environ, "TRITON_INTERPRET": "1"}, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_iq1_cuda_triton_forward_and_dx(monkeypatch):
    triton = pytest.importorskip("triton")
    if os.name == "nt":
        tcc = Path(triton.__file__).resolve().parent / "runtime" / "tcc" / "tcc.exe"
        if tcc.is_file():
            monkeypatch.setenv("CC", str(tcc))
    _check_iq1_triton(torch.device("cuda"))


def _moe():
    return CoreMultiHeadMoE(CoreMultiHeadMoEConfig(
        hidden_size=16, num_heads=1, num_experts=2, top_k=1,
        expert_intermediate_size=16, num_layers=1, params_dtype=torch.float32,
    ))


def _weights(width=16):
    generator = torch.Generator().manual_seed(18)
    return {
        key: torch.randn(2, width, width, generator=generator) / width**0.5
        for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES
    }


def _learned_options(weights):
    matrix = torch.eye(4).roll(1, dims=0)
    return {
        "learned_rotations": dict.fromkeys(("w1", "w3", "w2"), matrix),
        "learned_rotation_fingerprint": expert_weight_fingerprint(weights),
    }


@pytest.mark.parametrize(("mixed", "mode"), [(False, "learned"), (False, "hadamard"),
                                             (True, "learned"), (True, "hadamard"), (True, "off")])
def test_rotation_artifact_disk_roundtrip(tmp_path, mixed, mode):
    weights = _weights()
    options = _learned_options(weights) if mode == "learned" else {}
    fmt = "gguf_iq1" if mode == "off" else "fp8"
    rotation = dict(rotation_mode=mode, rotation_group_size=4 if mode != "off" else 0, **options)
    if mixed:
        store = Magi2MixedExpertStore(
            num_groups=2, blocksize=64, base_format=fmt, fused_iq1=True,
            formats={key: (fmt, "bf16") for key in weights},
            lineage=dict.fromkeys(
                ("plan_sha256", "source_weight_fingerprint", "model_snapshot_id",
                 "dataset_snapshot_id", "config_snapshot_id"), "test",
            ),
            **rotation,
        )
    else:
        store = Magi2PackedExpertStore(num_groups=2, quant_format=fmt, **rotation)
    for key, weight in weights.items():
        store.quantize_dense(key, weight)
    model = _moe()
    setattr(model, MAGI2_NF4_STORE_ATTR, store)
    artifact = save_magi2_nf4_packed_state(tmp_path / "packed", model)
    manifest_path = artifact / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    spec = manifest["layers"][""]
    if mixed and mode == "hadamard":
        del spec["rotation_mode"], spec["rotation_group_size"]
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    load_options = dict(blocksize=64, quant_format=fmt, rotation_selection=mode, fused_iq1=True)
    if mode == "learned":
        load_options["expected_learned_rotation_fingerprints"] = {"": options["learned_rotation_fingerprint"]}
    restored = load_magi2_nf4_packed_state(artifact, _moe(), **load_options)[""]
    assert restored.rotation_mode == mode
    assert restored.rotation_group_size == store.rotation_group_size
    for key in weights:
        args = dict(dtype=torch.float32, device=torch.device("cpu"))
        torch.testing.assert_close(
            restored.materialize_segment(key, 0, 2, **args), store.materialize_segment(key, 0, 2, **args),
            atol=0, rtol=0,
        )
    if mode == "off":
        assert restored.supports_fused_packed_projection()
        assert restored.buckets["W_gate_gguf_iq1"].supports_fused_packed_projection()
    if not mixed and mode == "hadamard":
        x = torch.randn(3, 16, requires_grad=True)
        ends = torch.tensor([1, 3], dtype=torch.int32)
        apply = grouped_moe._SegmentedQuantizedExpertMlp.apply
        actual = apply(x, ends, restored, "bmm", "bmm", "torch")
        expected = apply(x, ends, store, "bmm", "bmm", "torch")
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), x)[0], torch.autograd.grad(expected.sum(), x)[0], atol=0, rtol=0,
        )
    if mode == "learned":
        with pytest.raises(ValueError, match="source lineage"):
            load_magi2_nf4_packed_state(
                artifact, _moe(), **{**load_options, "expected_learned_rotation_fingerprints": {"": "sha256:" + "0" * 64}},
            )
        spec["learned_rotation_fingerprint"] = "sha256:"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(ValueError, match="fingerprint is missing or invalid"):
            load_magi2_nf4_packed_state(artifact, _moe(), **load_options)


def test_learned_rotation_requires_all_projections_and_divisible_widths():
    weights = _weights(6)
    options = _learned_options(weights)
    with pytest.raises(ValueError, match="Missing learned expert rotation"):
        Magi2PackedExpertStore(
            num_groups=2, quant_format="fp8", rotation_mode="learned",
            **{**options, "learned_rotations": {"W_gate": torch.eye(4)}},
        )
    store = Magi2PackedExpertStore(num_groups=2, quant_format="fp8")
    for key, weight in weights.items():
        store.quantize_dense(key, weight)
    descriptor = store.packed_state_descriptor()
    rotation = Magi2PackedExpertStore(num_groups=2, quant_format="fp8", rotation_mode="learned", **options)
    with pytest.raises(ValueError, match="input widths"):
        store.restore_packed_state(
            descriptor={**descriptor, **rotation._rotation_descriptor()},
            buffers=dict(store.named_buffers()) | dict(rotation.named_buffers()),
        )


@torch.no_grad()
def test_rotated_fp8_cpu_lane_materializes_weights():
    class RawFp8:
        def matmul(self, *_):
            pytest.fail("raw CPU FP8 matmul bypasses inverse rotation")

    store = Magi2PackedExpertStore(
        num_groups=2, quant_format="fp8", rotation_mode="hadamard", rotation_group_size=4,
    )
    for key, weight in _weights().items():
        store.quantize_dense(key, weight)
    rows = torch.randn(3, 16)
    ends = torch.tensor([1, 3], dtype=torch.int32)
    actual = grouped_moe._hybrid_expert_features(
        rows, ends, store, cpu_max_tokens=2, forward_backend="bmm", dx_backend="bmm",
        activation_backend="torch", cpu_fp8=RawFp8(),
    )
    expected = grouped_moe._SegmentedQuantizedExpertMlp.apply(rows, ends, store, "bmm", "bmm", "torch")
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("rotated", [False, True])
def test_fused_grouped_and_compute_island_reject_ineligible_store(rotated):
    store = Magi2PackedExpertStore(
        num_groups=1, quant_format="gguf_iq1", fused_iq1=rotated, rotation_group_size=4 if rotated else 0,
    )
    rows, ends = torch.zeros(1, 16), torch.tensor([1], dtype=torch.int32)
    with pytest.raises(ValueError, match="supported uniform packed"):
        PackedComputeIslandGraph().run(store, rows, ends)
    with pytest.raises(grouped_moe.Magi2GroupedMoEPolicyError, match="supported uniform packed"):
        grouped_moe._fused_packed_grouped_projection(rows, ends, store, "W_gate", 16, ())


def test_stream_quantization_preserves_iq1_gate(tmp_path):
    save_file(_weights(), tmp_path / "model.safetensors")
    stores = stream_quantize_magi2_experts(_moe(), checkpoint_dir=tmp_path, quant_format="gguf_iq1", fused_iq1=True)
    assert stores[""].supports_fused_packed_projection()


def test_disk_streaming_retains_learned_rotation_buffers(tmp_path):
    torch.manual_seed(31)
    weights = _weights()
    rotation = torch.eye(4).roll(1, dims=0)
    rotations = {"W_gate": rotation, "W_up": rotation, "W_down": rotation}
    store = Magi2PackedExpertStore(
        num_groups=2,
        quant_format="fp8",
        rotation_mode="learned",
        learned_rotations=rotations,
        learned_rotation_fingerprint="sha256:" + "a" * 64,
    )
    for key, value in weights.items():
        store.quantize_dense(key, value)
    expected = store.materialize_segment("W_gate", 0, 2, dtype=torch.float32, device=torch.device("cpu"))

    class _FakeRangeReader:
        def __init__(self, buffers):
            self._buffers = buffers

        def __iter__(self):
            return iter(self._buffers)

        def tensor_nbytes(self, key):
            tensor = self._buffers[key]
            return int(tensor.numel()) * int(tensor.element_size())

        def get_slices_to_device(self, name, ids, *, device, dtype=None):
            tensor = self._buffers[name]
            idx = torch.tensor(list(ids), dtype=torch.long)
            out = tensor.index_select(0, idx)
            return out.to(device=device, dtype=dtype) if dtype is not None else out.to(device=device)

        def borrow_packed_fields(self, names, ids, *, device):
            from contextlib import nullcontext

            return nullcontext([self.get_slices_to_device(name, ids, device=device) for name in names])

    saved_buffers = {name: tensor.clone() for name, tensor in store.named_buffers()}
    store.bind_packed_range_reader(_FakeRangeReader(saved_buffers))
    assert hasattr(store, "learned_rotation_W_gate")
    actual = store.materialize_segment("W_gate", 0, 2, dtype=torch.float32, device=torch.device("cpu"))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_fixed_quantization_target_is_a_descent_direction():
    from mirai.core.models.compressed_weights.quantization.learned_rotation import (
        _cayley_delta, _hard_fake_quantize, _rotation_loss, learn_groupwise_expert_rotation,
    )

    source = torch.tensor([[1., 0.1]])
    generator = torch.zeros(2, 2, requires_grad=True)
    loss = _rotation_loss(source, _cayley_delta(generator), None)
    gradient, = torch.autograd.grad(loss, generator)
    updated = source @ _cayley_delta(-0.01 * gradient)
    assert (updated - _hard_fake_quantize(updated)).norm() < (
        source - _hard_fake_quantize(source)
    ).norm()
    for weights in (source, torch.randn(24, 4, generator=torch.Generator().manual_seed(7))):
        result = learn_groupwise_expert_rotation(
            [weights], group_size=weights.shape[-1], optimization_steps=1
        )
        assert result.optimized_relative_error < result.initial_relative_error


def test_activation_weighted_rotation_matches_original_coordinate_error():
    from mirai.core.models.compressed_weights.quantization.learned_rotation import (
        _hard_fake_quantize, learn_groupwise_expert_rotation,
    )

    weights = torch.randn(12, 4, generator=torch.Generator().manual_seed(42))
    diag = torch.tensor([1., 0.2, 3., 10.])
    block = torch.diag(diag)
    block[0, 1] = block[1, 0] = 0.3
    for sketch in (diag, block):
        covariance = torch.diag(sketch) if sketch.ndim == 1 else sketch
        result = learn_groupwise_expert_rotation(
            [weights], group_size=4, optimization_steps=1, activation_covariance=sketch,
        )
        r = result.rotation
        error = weights - _hard_fake_quantize(weights @ r) @ r.T
        expected = ((error @ covariance @ error.T).trace()
                    / (weights @ covariance @ weights.T).trace()).sqrt()
        assert result.optimized_relative_error == pytest.approx(expected.item(), abs=3e-7)
        assert result.optimized_relative_error < result.initial_relative_error
    with pytest.raises(ValueError, match="positive semidefinite"):
        learn_groupwise_expert_rotation([weights], group_size=4, activation_covariance=-diag)
