"""SharQ sparse-backbone and dense-residual NVFP4 reference.

The decomposition follows https://arxiv.org/abs/2606.26587 and the authors'
pair selector in https://github.com/actypedef/SharQ. Sparse scales cover 32
logical channels (16 retained values); dense scales cover 16 channels.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import torch
import torch.nn.functional as F

from .microscaling_quant import (
    _decode_e2m1,
    _decode_e4m3,
    _encode_e2m1,
    _encode_e4m3,
    _pack_nibbles,
    dequantize_microscaling,
)
from .sm120_grouped_fp4 import GroupedFP4Payload, _ends


@dataclass(frozen=True)
class SharQDecomposition:
    """Dense logical mask and decoded branches, not hardware sparse metadata."""

    mask: torch.Tensor
    sparse: torch.Tensor
    residual: torch.Tensor


@dataclass(frozen=True)
class SharQPair48SparsePayload:
    """Logical compact pair48 values before any hardware-specific swizzle.

    ``packed_codes`` contains 16 retained E2M1 lanes per q32 block (8 bytes,
    low nibble first). ``pair_ids`` contains the corresponding eight pair IDs
    in ascending order; each ID is in ``[0, 16)`` relative to its 32-channel
    scale block, and each pair's two lanes stay adjacent in ``packed_codes``.
    """

    packed_codes: torch.Tensor  # uint8 [rows, q32 blocks, 8]
    pair_ids: torch.Tensor  # uint8 [rows, q32 blocks, 8]


@dataclass(frozen=True)
class SharQActivationPreparation:
    """Canonical logical E2M1/E4M3 activation codes shared by SharQ paths.

    All codes are ordinary row-major logical data, not physical hardware
    swizzles. Sparse q32 codes retain the full 32-channel logical block for the
    current dense path; ``pair48_sparse`` is its optional compact pair48 view.
    """

    sparse_codes_q32: torch.Tensor  # uint8 [rows, ceil(K/32), 16]
    sparse_scale_codes_q32: torch.Tensor  # uint8 E4M3 [rows, ceil(K/32)]
    residual_codes_q16: torch.Tensor  # uint8 [rows, ceil(K/16), 8]
    residual_scale_codes_q16: torch.Tensor  # uint8 E4M3 [rows, ceil(K/16)]
    global_scale: torch.Tensor  # scalar FP32, shared by both branches for one expert
    pair48_sparse: SharQPair48SparsePayload | None


@dataclass(frozen=True)
class SharQWeightScaleViews:
    """Logical scale-code views over a single canonical NVFP4 weight payload."""

    dense: torch.Tensor  # [experts, N, K/16]
    sparse: torch.Tensor  # [experts, N, K/32]
    global_scales: torch.Tensor  # per-expert FP32 decode multipliers


class SharQBackend(str, Enum):
    REFERENCE = "reference"
    SM120_PROVIDER = "sm120_provider"
    SM120_DENSE = "sm120_dense"
    SM120_SPARSE_TRITON = "sm120_sparse_triton"
    SM120_CUSPARSELT = "sm120_cusparselt"


def sharq_weight_scale_views(payload: GroupedFP4Payload) -> SharQWeightScaleViews:
    """Expose exact scale views; mismatched 16-channel scales cannot share a 32-scale."""
    payload.validate()
    n, k = payload.meta.shape
    if payload.meta.format != "nvfp4" or k % 32:
        raise ValueError("SharQ scale views require row-aligned NVFP4 K divisible by 32")
    if not payload.scales.is_contiguous():
        raise ValueError("SharQ scale views require contiguous canonical scale storage")
    dense = payload.scales.reshape(-1, n, k // 16)
    if not torch.equal(dense[..., 0::2], dense[..., 1::2]):
        raise ValueError("SharQ sparse 32-channel weight scales require equal adjacent dense scales")
    return SharQWeightScaleViews(dense, dense[..., 0::2], payload.global_scales)


def _mask(inputs: torch.Tensor, selector: str) -> torch.Tensor:
    k = int(inputs.shape[1])
    group = 4 if selector == "element24" else 8
    padded = F.pad(inputs.float(), (0, (-k) % group))
    if selector == "element24":
        scores = padded.abs().reshape(inputs.shape[0], -1, 4)
    elif selector == "pair48":
        scores = padded.abs().reshape(inputs.shape[0], -1, 4, 2).amax(dim=-1)
    else:
        raise ValueError("SharQ selector must be element24 or pair48")
    # Each candidate is selected if it outranks at least two of the other three.
    # Earlier candidates win equal scores, including zero-padded positions.
    a, b, c, d = scores.unbind(dim=-1)
    ab, ac, ad = a >= b, a >= c, a >= d
    bc, bd, cd = b >= c, b >= d, c >= d

    def two_of_three(x, y, z):
        return (x & y) | (z & (x | y))

    mask = torch.stack((
        two_of_three(ab, ac, ad),
        two_of_three(~ab, bc, bd),
        two_of_three(~ac, ~bc, cd),
        two_of_three(~ad, ~bd, ~cd),
    ), dim=-1)
    if selector == "pair48":
        mask = mask.unsqueeze(-1).expand(*mask.shape, 2)
    return mask.reshape(inputs.shape[0], -1)[:, :k]


def _encode_groups(values: torch.Tensor, *, group: int, global_scale: torch.Tensor):
    """Return E2M1 codes, E4M3 scales and decoded row-aligned blocks."""
    k = int(values.shape[1])
    padded = F.pad(values.float(), (0, (-k) % group))
    blocks = padded.reshape(values.shape[0], -1, group)
    maxima = blocks.abs().amax(dim=-1)
    scale_codes = _encode_e4m3((maxima / 6.0) / global_scale)
    scale = _decode_e4m3(scale_codes) * global_scale
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    codes = _encode_e2m1(blocks / safe.unsqueeze(-1))
    decoded = _decode_e2m1(codes) * scale.unsqueeze(-1)
    return codes, scale_codes, decoded.reshape(values.shape[0], -1)[:, :k]


def _decode_groups(values: torch.Tensor, *, group: int, global_scale: torch.Tensor) -> torch.Tensor:
    """NVFP4 decode, with blocks aligned to each input row."""
    return _encode_groups(values, group=group, global_scale=global_scale)[2]


def prepare_sharq_activation(
    inputs: torch.Tensor,
    *,
    selector: str = "element24",
    include_pair48_sparse: bool | None = None,
    validate_finite: bool = True,
) -> SharQActivationPreparation:
    """Build canonical logical activation codes for one expert's row group.

    Selection and E2M1/E4M3 quantization use the same reference helpers as
    :func:`sharq_decompose`. Pair48 compact codes are emitted by default only
    for the pair48 selector; callers such as the current dense native path can
    disable that derived view while reusing the exact same quantization. Set
    ``validate_finite=False`` only after validating the complete routed input.
    The returned data is unswizzled and contains no provider-specific metadata.
    """
    if inputs.ndim != 2 or not inputs.is_floating_point() or inputs.shape[1] <= 0:
        raise ValueError("SharQ activations must be a floating [rows, positive K] matrix")
    if selector not in {"element24", "pair48"}:
        raise ValueError("SharQ selector must be element24 or pair48")
    if include_pair48_sparse is not None and not isinstance(include_pair48_sparse, bool):
        raise ValueError("include_pair48_sparse must be a boolean or None")
    make_pair48 = selector == "pair48" if include_pair48_sparse is None else include_pair48_sparse
    if make_pair48 and selector != "pair48":
        raise ValueError("A compact SharQ sparse payload requires the pair48 selector")
    if validate_finite and inputs.shape[0] and not bool(torch.isfinite(inputs).all().item()):
        raise ValueError("SharQ activations must be finite")

    source = inputs.detach().float()
    rows, k = (int(size) for size in source.shape)
    blocks32 = (k + 31) // 32
    blocks16 = (k + 15) // 16
    if rows == 0:
        # No activation rows define an expert scale; retain the canonical clamp
        # floor while returning correctly shaped, empty logical payloads.
        empty = lambda shape: torch.empty(shape, dtype=torch.uint8, device=source.device)
        pair48 = (
            SharQPair48SparsePayload(
                empty((rows, blocks32, 8)), empty((rows, blocks32, 8))
            )
            if make_pair48 else None
        )
        return SharQActivationPreparation(
            sparse_codes_q32=empty((rows, blocks32, 16)),
            sparse_scale_codes_q32=empty((rows, blocks32)),
            residual_codes_q16=empty((rows, blocks16, 8)),
            residual_scale_codes_q16=empty((rows, blocks16)),
            global_scale=source.new_tensor(1e-30),
            pair48_sparse=pair48,
        )

    global_scale = (source.abs().amax() / (448.0 * 6.0)).clamp(min=1e-30)
    mask = _mask(source, selector)
    sparse_codes, sparse_scale_codes, sparse = _encode_groups(
        torch.where(mask, source, 0.0), group=32, global_scale=global_scale
    )
    residual_codes, residual_scale_codes, _ = _encode_groups(
        source - sparse, group=16, global_scale=global_scale
    )
    sparse_codes_q32 = _pack_nibbles(sparse_codes).reshape(rows, blocks32, 16)
    residual_codes_q16 = _pack_nibbles(residual_codes).reshape(rows, blocks16, 8)

    pair48 = None
    if make_pair48:
        padded_k = blocks32 * 32
        padded_source = F.pad(source, (0, padded_k - k))
        pair_mask = mask if padded_k == k else _mask(padded_source, "pair48")
        selected_pairs = pair_mask.reshape(rows, blocks32, 4, 4, 2).all(dim=-1)
        local_ids = torch.arange(4, device=source.device, dtype=torch.int64).reshape(1, 1, 1, 4)
        ordered_local_ids = torch.where(
            selected_pairs, local_ids, torch.full_like(local_ids, 4)
        ).sort(dim=-1).values[..., :2]
        pair_offsets = (
            torch.arange(4, device=source.device, dtype=torch.int64).reshape(1, 1, 4, 1)
            * 4
        )
        pair_ids = (ordered_local_ids + pair_offsets).reshape(rows, blocks32, 8).to(torch.uint8)
        code_pairs = sparse_codes.reshape(rows, blocks32, 16, 2)
        retained_codes = code_pairs.gather(
            dim=2,
            index=pair_ids.long().unsqueeze(-1).expand(rows, blocks32, 8, 2),
        )
        pair48 = SharQPair48SparsePayload(
            packed_codes=_pack_nibbles(retained_codes.reshape(rows, blocks32, 16)),
            pair_ids=pair_ids,
        )

    return SharQActivationPreparation(
        sparse_codes_q32=sparse_codes_q32,
        sparse_scale_codes_q32=sparse_scale_codes,
        residual_codes_q16=residual_codes_q16,
        residual_scale_codes_q16=residual_scale_codes,
        global_scale=global_scale,
        pair48_sparse=pair48,
    )


@dataclass(frozen=True)
class _DenseActivationPayload:
    sparse_codes: torch.Tensor
    sparse_scales: torch.Tensor
    residual_codes: torch.Tensor
    residual_scales: torch.Tensor
    global_scale: torch.Tensor


def _dense_activation_payload_from_preparation(
    prepared: SharQActivationPreparation,
) -> _DenseActivationPayload:
    """View canonical logical codes as block-16 operands for the dense path."""
    # Splitting each q32 code block into two q16 blocks is a view; only the
    # duplicated scale codes are materialized. Hardware swizzling happens later.
    return _DenseActivationPayload(
        prepared.sparse_codes_q32.reshape(-1, 8),
        prepared.sparse_scale_codes_q32.repeat_interleave(2, dim=-1).reshape(-1),
        prepared.residual_codes_q16.reshape(-1, 8),
        prepared.residual_scale_codes_q16.reshape(-1),
        prepared.global_scale,
    )


def _dense_activation_payload(inputs: torch.Tensor, *, selector: str) -> _DenseActivationPayload:
    """Compatibility view over shared logical preparation for dense operands."""
    prepared = prepare_sharq_activation(
        inputs, selector=selector, include_pair48_sparse=False, validate_finite=False
    )
    return _dense_activation_payload_from_preparation(prepared)


def sharq_decompose(inputs: torch.Tensor, *, selector: str = "element24") -> SharQDecomposition:
    """Decode the sparse branch, then quantize its dense residual.

    Short final tuples are padded with zeros before selection; padded positions
    are removed from the logical mask. An empty row set yields empty branches.
    Masking and quantization are non-differentiable; routed execution supplies
    a single identity STE for their combined activation reconstruction.
    """
    if inputs.ndim != 2 or not inputs.is_floating_point() or inputs.shape[1] <= 0:
        raise ValueError("SharQ activations must be a floating [rows, positive K] matrix")
    if selector not in {"element24", "pair48"}:
        raise ValueError("SharQ selector must be element24 or pair48")
    if not bool(torch.isfinite(inputs).all().item()):
        raise ValueError("SharQ activations must be finite")
    if inputs.shape[0] == 0:
        empty = inputs.detach().float()
        return SharQDecomposition(torch.zeros_like(inputs, dtype=torch.bool), empty, empty)
    source = inputs.detach().float()
    mask = _mask(source, selector)
    global_scale = (source.abs().amax() / (448.0 * 6.0)).clamp(min=1e-30)
    sparse = _decode_groups(torch.where(mask, source, 0.0), group=32, global_scale=global_scale)
    residual = _decode_groups(source - sparse, group=16, global_scale=global_scale)
    return SharQDecomposition(mask, sparse, residual)


def _load_native_provider():
    try:
        import mirai_sharq_provider
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "SharQ SM120 requires mirai_sharq_provider.prepared_nvfp4_v1 "
            "or the legacy grouped_nvfp4_v1 entrypoint; "
            "official sharq_ops fused preparation uses different activation quantization; "
            "its sparse GEMM rounds to BF16 before the residual"
        ) from exc

    prepared = getattr(mirai_sharq_provider, "prepared_nvfp4_v1", None)
    if callable(prepared):
        return "prepared_nvfp4_v1", prepared
    grouped = getattr(mirai_sharq_provider, "grouped_nvfp4_v1", None)
    if callable(grouped):
        return "grouped_nvfp4_v1", grouped
    raise RuntimeError(
        "SharQ SM120 provider must expose callable prepared_nvfp4_v1 or "
        "legacy grouped_nvfp4_v1"
    )


def _require_sm120_device(device: torch.device, *, backend: str = "native provider") -> None:
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (12, 0):
        raise RuntimeError(f"SharQ {backend} requires CUDA SM120")


def _native_nvfp4_weight_payload(weight_codes, weight_scale_codes, *, n: int, k: int):
    from .native_fp4 import _native_payload

    padded_n = n + (-n) % 32
    padded_k = k + (-k) % 128
    return _native_payload(
        weight_codes,
        weight_scale_codes.reshape(-1),
        n,
        k,
        block_size=16,
        scale_dtype=torch.float8_e4m3fn,
        padded_rows=padded_n,
        padded_columns=padded_k,
    )


def _native_nvfp4_product(
    activation_codes: torch.Tensor,
    activation_scale_codes: torch.Tensor,
    weight_codes: torch.Tensor,
    weight_scale_codes: torch.Tensor,
    *,
    rows: int,
    n: int,
    k: int,
    activation_global_scale: torch.Tensor,
    weight_global_scale: torch.Tensor,
    device: torch.device,
    weight_payload=None,
) -> torch.Tensor:
    """Run one native dense NVFP4 product and apply its FP64 outer scale."""
    from .native_fp4 import _native_payload

    padded_rows = rows + (-rows) % 32
    padded_k = k + (-k) % 128
    if weight_payload is None:
        weight_payload = _native_nvfp4_weight_payload(
            weight_codes, weight_scale_codes, n=n, k=k
        )
    b, sb = weight_payload
    a, sa = _native_payload(
        activation_codes,
        activation_scale_codes,
        rows,
        k,
        block_size=16,
        scale_dtype=torch.float8_e4m3fn,
        padded_rows=padded_rows,
        padded_columns=padded_k,
    )
    try:
        with torch.autocast(device_type=device.type, enabled=False):
            out = torch._scaled_mm(
                a, b.t(), sa, sb, out_dtype=torch.float32, use_fast_accum=False
            )
    except (RuntimeError, TypeError, NotImplementedError) as exc:
        raise RuntimeError(
            "SharQ dense SM120 requires PyTorch _scaled_mm with block-scaled "
            "NVFP4 operands and FP32 output"
        ) from exc
    scale = activation_global_scale.double() * weight_global_scale.double()
    return (out[:rows, :n].double() * scale).float()


def _prepared_native_forward(inputs, payload, ends, views, provider):
    """Run a prepared sparse product plus a native dense residual per expert."""
    from mirai.core.moe.runtime.gemm import probe_backend

    status = probe_backend("sharq_nvfp4_dense_sm120", device=inputs.device)
    if not status.available:
        raise RuntimeError(status.reason)

    n, k = payload.meta.shape
    pieces = []
    start = 0
    for expert, stop in enumerate(ends):
        if stop > start:
            rows = inputs[start:stop]
            prepared = prepare_sharq_activation(
                rows, selector="pair48", include_pair48_sparse=True, validate_finite=False
            )
            pair48 = prepared.pair48_sparse
            if pair48 is None:
                raise RuntimeError("SharQ prepared SM120 requires compact pair48 activations")
            weight_codes = payload.codes[expert]
            weight_scale_codes_q32 = views.sparse[expert]
            sparse = provider(
                pair48.packed_codes,
                pair48.pair_ids,
                prepared.sparse_scale_codes_q32,
                weight_codes,
                weight_scale_codes_q32,
            )
            if (not isinstance(sparse, torch.Tensor)
                    or sparse.shape != (stop - start, n)
                    or sparse.device != inputs.device
                    or sparse.dtype != torch.float32):
                raise RuntimeError(
                    "SharQ prepared SM120 provider returned an incompatible output"
                )

            encoded = _dense_activation_payload_from_preparation(prepared)
            residual = _native_nvfp4_product(
                encoded.residual_codes,
                encoded.residual_scales,
                weight_codes,
                views.dense[expert],
                rows=stop - start,
                n=n,
                k=k,
                activation_global_scale=prepared.global_scale,
                weight_global_scale=views.global_scales[expert],
                device=inputs.device,
            )
            outer_scale = prepared.global_scale.double() * views.global_scales[expert].double()
            sparse = (sparse.double() * outer_scale).float()
            # Keep both products in FP32 until the expert contribution is complete.
            pieces.append(sparse + residual)
        start = stop
    result = torch.cat(pieces) if pieces else inputs.new_empty((0, n), dtype=torch.float32)
    return result.to(inputs.dtype)


def sharq_triton_sparse_product(
    activation_codes: torch.Tensor,
    pair_ids: torch.Tensor,
    activation_scales: torch.Tensor,
    weight_codes: torch.Tensor,
    weight_scales: torch.Tensor,
) -> torch.Tensor:
    """Load and run Mirai's local Triton pair48 sparse product lazily."""
    from .sharq_sparse_triton import sharq_triton_sparse_product as run_sparse_product

    return run_sparse_product(
        activation_codes,
        pair_ids,
        activation_scales,
        weight_codes,
        weight_scales,
    )


def sharq_cusparselt_sparse_product(
    activation_codes: torch.Tensor,
    pair_ids: torch.Tensor,
    activation_scales: torch.Tensor,
    weight_codes: torch.Tensor,
    weight_scales: torch.Tensor,
) -> torch.Tensor:
    """Prepare cuSPARSELt operands and run the native pair48 sparse product lazily."""
    try:
        from .sharq_cusparselt import prepare_sharq_cusparselt_operands
        from .sharq_cusparselt_runtime import execute_sharq_cusparselt
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "SharQ cuSPARSELt execution requires its operand packer and runtime"
        ) from exc

    operands = prepare_sharq_cusparselt_operands(
        activation_codes,
        pair_ids,
        activation_scales,
        weight_codes,
        weight_scales,
    )
    return execute_sharq_cusparselt(operands)


def _native_forward_geometry(inputs, payload, selector, *, backend: str = "native provider"):
    """Validate the common shape, dtype, device and scale constraints for SM120 SharQ."""
    _require_sm120_device(inputs.device, backend=backend)
    n, k = payload.meta.shape
    if (payload.meta.format != "nvfp4" or selector != "pair48" or inputs.dtype != torch.bfloat16
            or k % 128 or k // 32 > 1024 or not inputs.is_contiguous()
            or not payload.codes.is_contiguous() or not payload.global_scales.is_contiguous()):
        raise RuntimeError(f"SharQ {backend} requires contiguous BF16 rows and canonical NVFP4 payloads, pair48 and K divisible by 128 (K/32 <= 1024)")
    if not bool(torch.isfinite(inputs).all().item()):
        raise ValueError("SharQ activations must be finite")
    views = sharq_weight_scale_views(payload)
    return n, k, views


def _native_forward(inputs, payload, ends, selector):
    """Call a prepared SharQ provider, falling back to grouped_nvfp4_v1.

    The prepared entrypoint receives compact pair48 activation codes and IDs,
    activation q32 scale codes, and one expert's canonical weight codes and q32
    scale codes. It returns an unscaled FP32 sparse product; Mirai applies the
    global scales and adds a dense residual before converting to the input dtype.
    The legacy grouped entrypoint retains its original grouped boundary.
    """
    n, _, views = _native_forward_geometry(inputs, payload, selector)
    if not inputs.shape[0]:
        return inputs.new_empty((0, n))
    provider_name, provider = _load_native_provider()
    if provider_name == "prepared_nvfp4_v1":
        return _prepared_native_forward(inputs, payload, ends, views, provider)
    result = provider(inputs, payload.codes, views.sparse, views.dense, views.global_scales, ends)
    if (not isinstance(result, torch.Tensor) or result.shape != (inputs.shape[0], n)
            or result.device != inputs.device or result.dtype != inputs.dtype):
        raise RuntimeError("SharQ SM120 provider returned an incompatible output")
    return result


def _sparse_triton_forward(inputs, payload, ends, selector):
    """Run the bundled pair48 Triton sparse product and native dense residual."""
    n, _, views = _native_forward_geometry(
        inputs,
        payload,
        selector,
        backend="sparse Triton backend",
    )
    if not inputs.shape[0]:
        return inputs.new_empty((0, n))
    return _prepared_native_forward(
        inputs,
        payload,
        ends,
        views,
        sharq_triton_sparse_product,
    )


def _cusparselt_forward(inputs, payload, ends, selector):
    """Run the cuSPARSELt pair48 product with the native dense residual."""
    n, _, views = _native_forward_geometry(
        inputs,
        payload,
        selector,
        backend="cuSPARSELt backend",
    )
    if not inputs.shape[0]:
        return inputs.new_empty((0, n))

    try:
        from .sharq_cusparselt_runtime import sharq_cusparselt_status
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "SharQ cuSPARSELt execution requires its runtime status probe"
        ) from exc
    available, reason = sharq_cusparselt_status(inputs.device)
    if not available:
        raise RuntimeError(reason or "SharQ cuSPARSELt backend is unavailable")

    return _prepared_native_forward(
        inputs,
        payload,
        ends,
        views,
        sharq_cusparselt_sparse_product,
    )


def _dense_native_forward(inputs, payload, ends, selector):
    """Apply both SharQ branches as dense block-scaled NVFP4 products."""
    from mirai.core.moe.runtime.gemm import probe_backend
    status = probe_backend("sharq_nvfp4_dense_sm120", device=inputs.device)
    if not status.available:
        raise RuntimeError(status.reason)
    n, k = payload.meta.shape
    if k % 32:
        raise RuntimeError("SharQ dense SM120 requires row-aligned K divisible by 32")
    if not bool(torch.isfinite(inputs).all().item()):
        raise ValueError("SharQ activations must be finite")
    views = sharq_weight_scale_views(payload)
    pieces = []
    start = 0
    for expert, stop in enumerate(ends):
        if stop > start:
            rows = stop - start
            encoded = _dense_activation_payload(inputs[start:stop], selector=selector)
            weight_payload = _native_nvfp4_weight_payload(
                payload.codes[expert], views.dense[expert], n=n, k=k
            )
            outputs = []
            for codes, scales in ((encoded.sparse_codes, encoded.sparse_scales),
                                  (encoded.residual_codes, encoded.residual_scales)):
                outputs.append(_native_nvfp4_product(
                    codes,
                    scales,
                    payload.codes[expert],
                    views.dense[expert],
                    rows=rows,
                    n=n,
                    k=k,
                    activation_global_scale=encoded.global_scale,
                    weight_global_scale=views.global_scales[expert],
                    device=inputs.device,
                    weight_payload=weight_payload,
                ))
            pieces.append(outputs[0] + outputs[1])
        start = stop
    result = torch.cat(pieces) if pieces else inputs.new_empty((0, n), dtype=torch.float32)
    return result.to(inputs.dtype)


class _SharQGrouped(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, codes, scales, global_scales, meta, rule, ends, selector, backend):
        ctx.save_for_backward(codes, scales, global_scales)
        ctx.meta, ctx.ends, ctx.input_dtype = meta, ends, inputs.dtype
        payload = GroupedFP4Payload(codes, scales, global_scales, meta, rule)
        if backend == SharQBackend.SM120_PROVIDER:
            return _native_forward(inputs, payload, ends, selector)
        if backend == SharQBackend.SM120_DENSE:
            return _dense_native_forward(inputs, payload, ends, selector)
        if backend == SharQBackend.SM120_SPARSE_TRITON:
            return _sparse_triton_forward(inputs, payload, ends, selector)
        if backend == SharQBackend.SM120_CUSPARSELT:
            return _cusparselt_forward(inputs, payload, ends, selector)
        pieces = []
        start = 0
        for expert, stop in enumerate(ends):
            if stop > start:
                parts = sharq_decompose(inputs[start:stop], selector=selector)
                weight = dequantize_microscaling(codes[expert], scales[expert], global_scales[expert], meta,
                                                dtype=torch.float32, device=inputs.device)
                with torch.autocast(device_type=inputs.device.type, enabled=False):
                    pieces.append(parts.sparse @ weight.t() + parts.residual @ weight.t())
            start = stop
        result = torch.cat(pieces) if pieces else inputs.new_empty((0, meta.shape[0]), dtype=torch.float32)
        return result.to(inputs.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        codes, scales, global_scales = ctx.saved_tensors
        pieces = []
        start = 0
        for expert, stop in enumerate(ctx.ends):
            if stop > start:
                weight = dequantize_microscaling(codes[expert], scales[expert], global_scales[expert], ctx.meta,
                                                dtype=torch.float32, device=grad_output.device)
                with torch.autocast(device_type=grad_output.device.type, enabled=False):
                    pieces.append(grad_output[start:stop].float() @ weight)
            start = stop
        dx = torch.cat(pieces) if pieces else grad_output.new_empty((0, ctx.meta.shape[1]), dtype=torch.float32)
        return dx.to(ctx.input_dtype), None, None, None, None, None, None, None, None


def sharq_grouped_fp4(inputs: torch.Tensor, payload: GroupedFP4Payload, boundaries: torch.Tensor,
                      *, selector: str = "element24", native: bool = False,
                      backend: SharQBackend | str | None = None) -> torch.Tensor:
    """Apply routed SharQ with identity activation STE and frozen packed weights.

    The STE ignores the selection and rounding derivatives. Input gradients use
    the decoded frozen weight once; separate LoRA paths keep ordinary gradients.
    """
    payload.validate()
    if payload.meta.format != "nvfp4":
        raise ValueError("SharQ requires NVFP4 frozen weights")
    if inputs.ndim != 2 or not inputs.is_floating_point() or int(inputs.shape[1]) != payload.meta.shape[1]:
        raise ValueError("SharQ inputs must match the packed weight reduction dimension")
    if selector not in {"element24", "pair48"}:
        raise ValueError("SharQ selector must be element24 or pair48")
    if native and backend is not None:
        raise ValueError("SharQ native and backend cannot both be specified")
    try:
        selected = SharQBackend(backend) if backend is not None else (
            SharQBackend.SM120_PROVIDER if native else SharQBackend.REFERENCE
        )
    except ValueError as exc:
        raise ValueError("unknown SharQ backend") from exc
    if inputs.device != payload.codes.device or boundaries.device != inputs.device:
        raise ValueError("SharQ inputs, weights and boundaries must share a device")
    layout = _ends(boundaries, rows=int(inputs.shape[0]), columns=int(inputs.shape[1]), fmt="nvfp4")
    if len(layout.ends) != int(payload.codes.shape[0]):
        raise ValueError("SharQ group count must match packed expert weights")
    return _SharQGrouped.apply(inputs, payload.codes, payload.scales, payload.global_scales,
                                payload.meta, payload.nvfp4_scale_rule, layout.ends, selector, selected)
