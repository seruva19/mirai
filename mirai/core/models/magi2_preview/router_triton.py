"""MAGI-2 inference routing and optional host-visible group boundaries."""

from functools import lru_cache

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = tl = None


@lru_cache(maxsize=1)
def _mapped_offsets_kernel():
    @triton.jit
    def write_offsets(source, address, count, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        end = tl.load(source + i, mask=i < count, other=0)
        dst = address.to(tl.pointer_type(tl.int64))
        tl.store(dst + i, end.to(tl.int64), mask=i < count)

    return write_offsets


@lru_cache(maxsize=1)
def _host_device_pointer():
    import ctypes as ct
    import os

    try:
        driver = ct.WinDLL("nvcuda.dll") if os.name == "nt" else ct.CDLL("libcuda.so.1")
        resolve = driver.cuMemHostGetDevicePointer_v2
    except (OSError, AttributeError):
        return None
    resolve.argtypes = [ct.POINTER(ct.c_uint64), ct.c_void_p, ct.c_uint]
    resolve.restype = ct.c_int
    return resolve


def write_mapped_offsets(offsets, host):
    """Write small integer row ends once, leaving the device table in place."""
    import ctypes as ct

    if (triton is None or not offsets.is_cuda or not offsets.is_contiguous()
            or offsets.dtype not in (torch.int32, torch.int64) or offsets.ndim != 1
            or host.device.type != "cpu" or host.dtype != torch.int64 or not host.is_contiguous()
            or host.shape != offsets.shape or not 0 < host.nbytes <= 65536 or not host.is_pinned()
            or torch.cuda.is_current_stream_capturing()):
        return False
    resolve = _host_device_pointer()
    if resolve is None:
        return False
    address = ct.c_uint64()
    status = resolve(ct.byref(address), host.data_ptr(), 0)
    if status in (1, 801):  # Not mapped by the allocator or unsupported on this device.
        return False
    if status or not address.value:
        raise RuntimeError(f"CUDA mapped offset pointer resolution failed ({status}).")
    _mapped_offsets_kernel()[(triton.cdiv(offsets.numel(), 256),)](
        offsets, address.value, offsets.numel(), 256,
    )
    return True


def attach_inference_router(transformer: torch.nn.Module) -> None:
    from mirai.vendors.magi2_preview.model.magi2_preview import CoreMultiHeadMoE

    for module in transformer.modules():
        if isinstance(module, CoreMultiHeadMoE) and module.config.score_func == "sigmoid":
            module._mirai_inference_router = sigmoid_topk


def bitwise_topk_tie_keys(selection: torch.Tensor) -> torch.Tensor:
    """Encode float32 scores + expert index into deterministic monotonic int64 keys.

    Key layout: ``(float_key << 16) | (E - idx)`` where ``float_key`` maps IEEE-754
    float32 values monotonically to unsigned 32-bit integers (NaN -> +inf, -0.0 -> +0.0)
    so higher scores win and exact ties always break toward the lowest expert index.
    """
    experts = int(selection.shape[-1])
    if experts >= (1 << 16):
        raise ValueError(f"Bitwise tie-breaking supports < 65536 experts, got {experts}.")
    vals = selection.to(torch.float32)
    vals = torch.where(torch.isnan(vals), torch.full_like(vals, float("inf")), vals)
    vals = torch.where(vals == 0.0, torch.zeros_like(vals), vals)
    bits = vals.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    sign = (bits >> 31) & 1
    float_key = torch.where(sign == 0, bits ^ 0x80000000, (~bits) & 0xFFFFFFFF)
    lanes = torch.arange(experts, device=selection.device, dtype=torch.int64)
    return (float_key << 16) | (experts - lanes)


def bitwise_sigmoid_topk_reference(
    logits: torch.Tensor,
    bias: torch.Tensor,
    *,
    top_k: int,
    normalize: bool,
    norm_topk: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic PyTorch reference matching ``sigmoid_topk`` bitwise tie-breaking."""
    if norm_topk is None:
        norm_topk = top_k
    scores = torch.sigmoid(logits.to(torch.float32))
    selection = scores + bias.to(torch.float32)[:, None, :]
    keys = bitwise_topk_tie_keys(selection)
    chosen = torch.topk(keys, norm_topk, dim=-1, largest=True, sorted=True).indices
    chosen_scores = scores.gather(-1, chosen)
    if normalize:
        total = chosen_scores.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
        chosen_scores = chosen_scores / total
    return chosen_scores[..., :top_k].to(logits.dtype), chosen[..., :top_k].to(torch.int64)


def _next_power_of_2(n: int) -> int:
    return 1 << max(0, int(n) - 1).bit_length()


def sigmoid_topk(logits, bias, *, top_k: int, normalize: bool, norm_topk: int | None = None):
    heads, tokens, experts = logits.shape
    if experts >= (1 << 16):
        raise ValueError(f"MAGI-2 Triton router supports < 65536 experts, got {experts}.")
    if norm_topk is None:
        norm_topk = top_k
    if norm_topk != top_k:
        if not 1 <= top_k <= norm_topk <= experts:
            raise ValueError("Decoupled routing requires 1 <= top_k <= norm_topk <= num_experts.")
        if not normalize:
            raise ValueError("Decoupled routing requires normalize=True.")

    probabilities = logits.new_empty((heads, tokens, top_k))
    indices = torch.empty(probabilities.shape, dtype=torch.int64, device=logits.device)
    if tokens:
        _router_kernel()[(heads * tokens,)](
            logits.contiguous(), bias.float().contiguous(), probabilities, indices,
            tokens, experts, top_k, norm_topk, normalize, _next_power_of_2(experts),
            _next_power_of_2(norm_topk), num_warps=4,
        )
    return probabilities, indices

@lru_cache(maxsize=1)
def _router_kernel():
    if triton is None:
        raise RuntimeError("MAGI-2 Triton expert routing requires Triton.")

    @triton.jit
    def select(
        logits, bias, probabilities, indices, tokens,
        experts: tl.constexpr, top_k: tl.constexpr, norm_topk: tl.constexpr, normalize: tl.constexpr,
        block_experts: tl.constexpr, block_routes: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        lanes = tl.arange(0, block_experts)
        valid = lanes < experts
        scores = tl.sigmoid(tl.load(logits + row * experts + lanes, valid, other=0.0))
        head = row // tokens
        selection = scores + tl.load(bias + head * experts + lanes, valid, other=0.0)
        # Match descending Torch top-k's NaN ordering while retaining the
        # original score in the output. Normalize -0.0 -> +0.0 before bitcast
        # so equal zero scores tie deterministically by expert index.
        selection = tl.where(selection != selection, float("inf"), selection)
        selection = tl.where(selection == 0.0, 0.0, selection)
        # Deterministic bitwise tie-breaking: (float_key << 16) | (E - idx).
        # Monotonic uint32 order-preserving key for IEEE-754 float32 packed into
        # uint64 with (experts - lanes) in the low 16 bits so a single tl.max
        # breaks exact ties in favor of the lowest expert index.
        raw_bits = selection.to(tl.uint32, bitcast=True)
        sign_mask = tl.full((block_experts,), 0x80000000, tl.uint32)
        float_key = tl.where((raw_bits & sign_mask) == 0, raw_bits ^ sign_mask, ~raw_bits)
        packed_key = (float_key.to(tl.uint64) << 16) | (experts - lanes).to(tl.uint64)
        available = valid
        ranks = tl.arange(0, block_routes)
        chosen_scores = tl.full((block_routes,), 0, tl.float32)
        chosen_indices = tl.full((block_routes,), 0, tl.int32)
        zero_u64 = tl.full((block_experts,), 0, tl.uint64)
        for rank in tl.static_range(norm_topk):
            best_packed = tl.max(tl.where(available, packed_key, zero_u64), axis=0)
            chosen = experts - (best_packed & 0xFFFF).to(tl.int32)
            score = tl.sum(tl.where(lanes == chosen, scores, 0.0), axis=0)
            chosen_scores = tl.where(ranks == rank, score, chosen_scores)
            chosen_indices = tl.where(ranks == rank, chosen, chosen_indices)
            available = available & (lanes != chosen)
        if normalize:
            total = tl.sum(chosen_scores, axis=0)
            chosen_scores = chosen_scores / tl.where(total < 1.0e-12, 1.0e-12, total)
        tl.store(probabilities + row * top_k + ranks, chosen_scores, ranks < top_k)
        tl.store(indices + row * top_k + ranks, chosen_indices, ranks < top_k)

    return select
