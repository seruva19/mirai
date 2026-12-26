"""Tests: two-bank paired autotune promotion, SMEM gates, cross-row seeding & pread."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from mirai.core.models.compressed_weights.packed.packed_residency import (
    LazyPackedTensorMapping,
    PackedStateResidencyPolicy,
)
from mirai.core.models.compressed_weights.packed.safetensors_pread import (
    PreadPackedTensorMapping,
    PreadSafetensorsReader,
    load_safetensors_pread,
)
from mirai.core.moe.runtime.routed_gemm_autotune import (
    RoutedGemmKernelConfig,
    RoutedGemmShapeKey,
    estimate_routed_gemm_smem_bytes,
    evaluate_two_bank_promotion,
    routed_gemm_smem_predicate,
    run_interleaved_paired_benchmark,
    seed_candidates_from_prior,
)
from mirai.core.persistence.routed_gemm_autotune import (
    RoutedGemmBankSummary,
    RoutedGemmEnvironmentFingerprint,
    RoutedGemmTwoBankPromotionArtifact,
    RoutedGemmTwoBankPromotionEntry,
    load_routed_gemm_promotion_artifact,
    save_routed_gemm_promotion_artifact,
)


def _env() -> RoutedGemmEnvironmentFingerprint:
    return RoutedGemmEnvironmentFingerprint(
        backend="cuda",
        compute_capability=(12, 0),
        sm_count=128,
        shared_memory_bytes=101376,
        cuda_runtime_class="12.8",
        cuda_driver_class="12.8",
        torch_version="2.8.0",
        triton_version="3.4.0",
        kernel_abi_fingerprint="sha256:autotune_abi_v1",
        compiler_target="sm120",
    )


def _shape_key(
    *,
    role: str = "forward",
    routed_rows: int = 1024,
    cv_milli: int = 400,
    shared_memory_bytes: int = 101376,
) -> RoutedGemmShapeKey:
    return RoutedGemmShapeKey(
        backend="cuda",
        compute_capability=(12, 0),
        sm_count=128,
        shared_memory_bytes=shared_memory_bytes,
        implementation="indexed_sm80",
        role=role,
        fusion="gather",
        input_dtype="bfloat16",
        output_dtype="bfloat16",
        accumulation_dtype="float32",
        k_size=1536,
        n_size=1536,
        group_count=64,
        routed_rows=routed_rows,
        top_k=6,
        nonempty_groups=64,
        max_group_rows=max(1, routed_rows // 32),
        mean_group_rows_milli=max(1000, (routed_rows * 1000) // 64),
        coefficient_of_variation_milli=cv_milli,
        routing_histogram=(0, 8, 24, 24, 8),
        stride_class="contiguous",
        alignment_bytes=16,
        segmented=False,
    )


def test_wr07_separate_smem_predicates_for_fwd_dx_vs_dw() -> None:
    cfg = RoutedGemmKernelConfig(block_n=128, block_k=64, num_warps=8, num_stages=3, persistent=False)
    fwd_key = _shape_key(role="forward", shared_memory_bytes=98304)
    dw_key = _shape_key(role="dw", shared_memory_bytes=98304)
    fwd_smem = estimate_routed_gemm_smem_bytes(fwd_key, cfg)
    dw_smem = estimate_routed_gemm_smem_bytes(dw_key, cfg)
    assert dw_smem > fwd_smem

    # Choose a tight SMEM ceiling between fwd_smem and dw_smem so fwd passes and dW is rejected.
    midpoint_budget = int((fwd_smem + dw_smem) // 2)
    pred = routed_gemm_smem_predicate(max_smem_fraction=1.0)
    assert pred(_shape_key(role="forward", shared_memory_bytes=midpoint_budget), cfg) is True
    assert pred(_shape_key(role="dx", shared_memory_bytes=midpoint_budget), cfg) is True
    assert pred(_shape_key(role="dw", shared_memory_bytes=midpoint_budget), cfg) is False


def test_wr07_cross_row_seeding_prioritizes_nearest_prior() -> None:
    base = (
        RoutedGemmKernelConfig(64, 32, 4, 2, False),
        RoutedGemmKernelConfig(64, 64, 4, 3, False),
        RoutedGemmKernelConfig(128, 32, 4, 3, False),
        RoutedGemmKernelConfig(128, 64, 8, 3, False),
    )
    near_cfg = RoutedGemmKernelConfig(128, 64, 8, 3, False)
    far_cfg = RoutedGemmKernelConfig(128, 32, 4, 3, False)
    incompatible_cfg = RoutedGemmKernelConfig(64, 64, 4, 3, False)

    target = _shape_key(role="forward", routed_rows=1024, cv_milli=400)
    priors = [
        (_shape_key(role="forward", routed_rows=8192, cv_milli=1200), far_cfg),
        (_shape_key(role="forward", routed_rows=1200, cv_milli=420), near_cfg),
        (_shape_key(role="dw", routed_rows=1024, cv_milli=400), incompatible_cfg),
    ]
    seeded = seed_candidates_from_prior(target, priors, base)
    assert seeded[0] == near_cfg
    assert seeded[1] == far_cfg
    assert set(seeded) == set(base)
    assert len(seeded) == len(base)


def test_wr07_interleaved_two_bank_promotion_and_single_bank_rejection() -> None:
    baseline = RoutedGemmKernelConfig(64, 32, 4, 2, False)
    candidate = RoutedGemmKernelConfig(128, 64, 8, 3, False)
    order_log: list[RoutedGemmKernelConfig] = []

    # True speedup on both banks with monotonic thermal drift (+1.5 us per step).
    step = 0

    def measure_both_faster(cfg: RoutedGemmKernelConfig, _round_idx: int) -> float:
        nonlocal step
        step += 1
        order_log.append(cfg)
        drift = 1.5 * step
        return (100.0 if cfg == baseline else 82.0) + drift

    bank_a = run_interleaved_paired_benchmark(
        baseline, candidate, measure_both_faster, bank_id="bank_a_uniform", rounds=8
    )
    bank_b = run_interleaved_paired_benchmark(
        baseline, candidate, measure_both_faster, bank_id="bank_b_skewed", rounds=8
    )
    # Verify AB / BA alternation on first two rounds.
    assert order_log[:4] == [baseline, candidate, candidate, baseline]
    assert bank_a.ci_low > 1.05
    assert bank_b.ci_low > 1.05

    promoted = evaluate_two_bank_promotion(bank_a, bank_b, min_ci_low=1.0, min_samples_per_bank=4)
    assert promoted.promoted is True
    assert promoted.winner == candidate
    assert promoted.reason == "promoted_two_bank"

    # Single-bank overfit: fast on Bank A, flat/slower on Bank B -> MUST reject!
    def measure_overfit_b(cfg: RoutedGemmKernelConfig, round_idx: int) -> float:
        jitter = 0.2 * ((round_idx % 3) - 1)
        return 100.0 + jitter if cfg == baseline else 101.0 + jitter

    bank_b_bad = run_interleaved_paired_benchmark(
        baseline, candidate, measure_overfit_b, bank_id="bank_b_skewed", rounds=8
    )
    rejected = evaluate_two_bank_promotion(bank_a, bank_b_bad, min_ci_low=1.0, min_samples_per_bank=4)
    assert rejected.promoted is False
    assert rejected.winner == baseline
    assert rejected.reason == "single_bank_overfit:bank_b_skewed"

    # Duplicate bank IDs -> MUST reject!
    dup = evaluate_two_bank_promotion(bank_a, bank_a, min_ci_low=1.0, min_samples_per_bank=4)
    assert dup.promoted is False
    assert dup.reason == "duplicate_bank_id"


def test_wr07_two_bank_promotion_artifact_roundtrip(tmp_path: Path) -> None:
    baseline = RoutedGemmKernelConfig(64, 32, 4, 2, False)
    candidate = RoutedGemmKernelConfig(128, 64, 8, 3, False)
    entry = RoutedGemmTwoBankPromotionEntry(
        shape_key=_shape_key(),
        baseline=baseline,
        candidate=candidate,
        winner=candidate,
        promoted=True,
        reason="promoted_two_bank",
        min_ci_low=1.0,
        bank_a=RoutedGemmBankSummary("bank_a", 1.18, 1.17, 1.12, 8),
        bank_b=RoutedGemmBankSummary("bank_b", 1.14, 1.13, 1.09, 8),
        created_at="2026-12-21T19:45:00+00:00",
    )
    artifact = RoutedGemmTwoBankPromotionArtifact(
        environment_fingerprint=_env(),
        entries=(entry,),
    )
    out_path = tmp_path / "promotion.json"
    save_routed_gemm_promotion_artifact(out_path, artifact)
    loaded = load_routed_gemm_promotion_artifact(out_path, _env())
    assert loaded == artifact

    with pytest.raises(ValueError, match="environment fingerprint mismatch"):
        load_routed_gemm_promotion_artifact(
            out_path,
            RoutedGemmEnvironmentFingerprint(
                **{**_env().to_dict(), "compute_capability": (9, 0)}  # type: ignore[arg-type]
            ),
        )


def test_wr07_safetensors_pread_parity_with_mmap_single_and_sharded(tmp_path: Path) -> None:
    torch.manual_seed(701)
    tensors_a = {
        "w_bf16": torch.randn(8, 16, dtype=torch.bfloat16),
        "w_fp16": torch.randn(4, 12, dtype=torch.float16),
        "w_fp32": torch.randn(6, 5, dtype=torch.float32),
        "packed_u8": torch.randint(0, 256, (8, 32), dtype=torch.uint8),
        "idx_i64": torch.arange(10, dtype=torch.int64),
        "empty_f32": torch.empty((0, 4), dtype=torch.float32),
    }
    tensors_b = {
        "layer1.w_bf16": torch.randn(5, 7, dtype=torch.bfloat16),
        "layer1.scale_f32": torch.randn(5, dtype=torch.float32),
    }
    shard_a = tmp_path / "model-00001-of-00002.safetensors"
    shard_b = tmp_path / "model-00002-of-00002.safetensors"
    save_file(tensors_a, str(shard_a))
    save_file(tensors_b, str(shard_b))

    # Direct pread single-shard parity.
    loaded = load_safetensors_pread(shard_a, drop_page_cache=True)
    assert set(loaded) == set(tensors_a)
    for key, ref in tensors_a.items():
        assert loaded[key].dtype == ref.dtype
        assert loaded[key].shape == ref.shape
        assert torch.equal(loaded[key], ref)

    with PreadSafetensorsReader(shard_a) as reader:
        assert torch.equal(reader.get_slice("w_bf16", 3), tensors_a["w_bf16"][3])
        assert torch.equal(reader.get_slice("w_bf16", -1), tensors_a["w_bf16"][-1])
        assert torch.equal(reader.get_range("packed_u8", 2, 6), tensors_a["packed_u8"][2:6])
        assert reader.bytes_read > 0

    # Sharded index parity between LazyPackedTensorMapping(mmap) and (pread) + PreadPackedTensorMapping.
    index_path = tmp_path / "model.safetensors.index.json"
    weight_map = {k: shard_a.name for k in tensors_a} | {k: shard_b.name for k in tensors_b}
    index_path.write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")

    mmap_map = LazyPackedTensorMapping(index_path, backend="mmap")
    pread_map = LazyPackedTensorMapping(index_path, backend="pread")
    direct_pread = PreadPackedTensorMapping(index_path)

    assert set(mmap_map) == set(pread_map) == set(direct_pread)
    for key in weight_map:
        t_mmap = mmap_map[key]
        t_pread = pread_map[key]
        t_dir = direct_pread[key]
        assert torch.equal(t_mmap, t_pread)
        assert torch.equal(t_mmap, t_dir)
        assert mmap_map.tensor_shape_dtype(key) == pread_map.tensor_shape_dtype(key)
        assert mmap_map.tensor_nbytes(key) == pread_map.tensor_nbytes(key)

    assert torch.equal(mmap_map.get_slice("w_bf16", 2), pread_map.get_slice("w_bf16", 2))
    assert torch.equal(mmap_map.get_range("packed_u8", 1, 5), pread_map.get_range("packed_u8", 1, 5))

    # PackedStateResidencyPolicy with safetensors_load_backend="pread".
    policy = PackedStateResidencyPolicy(mode="ram", safetensors_load_backend="pread")
    mat, info = policy.open(index_path)
    assert info["effective"] == "ram"
    assert torch.equal(mat["layer1.w_bf16"], tensors_b["layer1.w_bf16"])

    # Overlapping data_offsets must be rejected per safetensors format contract.
    import struct

    bad_header = json.dumps(
        {
            "a": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]},
            "b": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]},
        }
    ).encode("utf-8")
    bad_path = tmp_path / "overlapping.safetensors"
    bad_path.write_bytes(struct.pack("<Q", len(bad_header)) + bad_header + b"\x42")
    with pytest.raises(ValueError, match="Overlapping safetensors data_offsets"):
        load_safetensors_pread(bad_path)

    # Gap before first tensor ([1, 2] on 2-byte data) and trailing undescribed byte ([0, 1] on 2-byte data) must fail.
    gap_header = json.dumps({"a": {"dtype": "U8", "shape": [1], "data_offsets": [1, 2]}}).encode("utf-8")
    gap_path = tmp_path / "gap.safetensors"
    gap_path.write_bytes(struct.pack("<Q", len(gap_header)) + gap_header + b"\x00\x42")
    with pytest.raises(ValueError, match="Non-contiguous safetensors data_offsets"):
        load_safetensors_pread(gap_path)

    tail_header = json.dumps({"a": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}).encode("utf-8")
    tail_path = tmp_path / "tail.safetensors"
    tail_path.write_bytes(struct.pack("<Q", len(tail_header)) + tail_header + b"\x42\x00")
    with pytest.raises(ValueError, match="Safetensors data section ends"):
        load_safetensors_pread(tail_path)


def test_wr07_student_t_df31_and_promotion_artifact_invariants() -> None:
    import math

    from mirai.core.moe.runtime.routed_gemm_autotune import _t_critical_95_one_sided

    assert _t_critical_95_one_sided(31) == pytest.approx(1.69551878, abs=1e-7)

    baseline = RoutedGemmKernelConfig(64, 32, 4, 2, False)
    candidate = RoutedGemmKernelConfig(128, 64, 8, 3, False)
    ratios = [math.exp(0.01 * (1.695 + ((-1) ** i) * math.sqrt(31.0))) for i in range(32)]

    def measure_borderline(cfg: RoutedGemmKernelConfig, round_idx: int) -> float:
        return 100.0 if cfg == baseline else 100.0 / ratios[round_idx]

    bank_a = run_interleaved_paired_benchmark(
        baseline, candidate, measure_borderline, bank_id="bank_a", rounds=32
    )
    bank_b = run_interleaved_paired_benchmark(
        baseline, candidate, measure_borderline, bank_id="bank_b", rounds=32
    )
    decision = evaluate_two_bank_promotion(bank_a, bank_b, min_ci_low=1.0, min_samples_per_bank=4)
    assert decision.promoted is False

    # Deserialization must reject promoted=True with duplicate bank_id or ci_low <= min_ci_low.
    with pytest.raises(ValueError, match="distinct bank_id"):
        RoutedGemmTwoBankPromotionEntry(
            shape_key=_shape_key(),
            baseline=baseline,
            candidate=candidate,
            winner=candidate,
            promoted=True,
            reason="promoted_two_bank",
            min_ci_low=1.0,
            bank_a=RoutedGemmBankSummary("same", 1.1, 1.1, 1.05, 8),
            bank_b=RoutedGemmBankSummary("same", 1.1, 1.1, 1.05, 8),
            created_at="2026-12-21T19:45:00+00:00",
        )
    with pytest.raises(ValueError, match="ci_low > min_ci_low"):
        RoutedGemmTwoBankPromotionEntry(
            shape_key=_shape_key(),
            baseline=baseline,
            candidate=candidate,
            winner=candidate,
            promoted=True,
            reason="promoted_two_bank",
            min_ci_low=1.0,
            bank_a=RoutedGemmBankSummary("bank_a", 1.0, 1.0, 0.9, 8),
            bank_b=RoutedGemmBankSummary("bank_b", 1.0, 1.0, 0.9, 8),
            created_at="2026-12-21T19:45:00+00:00",
        )
