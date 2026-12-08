"""Packed W4A8 and groupwise W8A8 projections."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


def _triton_enabled(x, use_triton):
    return (
        use_triton is not False
        and triton is not None
        and x.is_cuda
        and torch.cuda.get_device_capability(x.device)[0] >= 8
    )


def pad_w4_shard_width(width: int, tp_size: int) -> int:
    """Return the physical W4 activation width of one tensor-parallel rank."""
    if width < 1 or tp_size < 1 or width % tp_size:
        raise ValueError("Positive width must divide evenly by the positive TP size")
    return ((width // tp_size + 127) // 128) * 128


def _check_w4(k, group_size):
    if k <= 0 or k % 128 or group_size != 16:
        raise ValueError("Planar W4 requires positive K divisible by 128 and groups of 16")


def pack_signmag_w4_planar_k128(
    weight_fp: torch.Tensor,
    group_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode W = signed_nibble * integer_group_scale * float_channel_scale."""
    k = weight_fp.shape[-1]
    _check_w4(k, group_size)
    groups = weight_fp.float().unflatten(-1, (-1, group_size))
    maxima = groups.abs().amax(dim=-1)
    channel = maxima.amax(dim=-1) / (7 * 255)
    channel = torch.where(channel > 0, channel, 1)
    scales = (maxima / (7 * channel[..., None])).round().clamp(1, 255).to(torch.uint8)
    integers = (groups / (scales.float() * channel[..., None])[..., None]).round()
    integers = integers.clamp(-7, 7).flatten(-2)
    nibbles = integers.abs().to(torch.uint8) | ((integers < 0).to(torch.uint8) << 3)
    low, high = nibbles.unflatten(-1, (-1, 128)).chunk(2, dim=-1)
    return (low | (high << 4)).flatten(-2), scales, channel


def _signed_nibbles(qweight):
    tiles = qweight.unflatten(-1, (-1, 64))
    nibbles = torch.cat((tiles & 15, tiles >> 4), dim=-1).flatten(-2)
    mag = (nibbles & 7).to(torch.int8)
    return torch.where((nibbles & 8) != 0, -mag, mag)


def unpack_signmag_w4_planar_k128(
    qweight: torch.Tensor,
    group_scale: torch.Tensor,
    channel_scale: torch.Tensor,
    group_size: int = 16,
) -> torch.Tensor:
    _check_w4(qweight.shape[-1] * 2, group_size)
    return (
        _signed_nibbles(qweight).float()
        * group_scale.float().repeat_interleave(group_size, dim=-1)
        * channel_scale.float()[..., None]
    )


def dynamic_quantize_activation_int8(
    x: torch.Tensor,
    inv_smooth: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    smoothed = x.float() if inv_smooth is None else x.float() * inv_smooth.float()
    row_scale = smoothed.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127
    return (smoothed / row_scale).round().clamp(-127, 127).to(torch.int8), row_scale


if triton is not None:

    @triton.jit
    def _quantized_dot(
        X,
        W,
        G,
        Y,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        GROUP: tl.constexpr,
        PACKED: tl.constexpr,
        EXPERT_IDS=None,
        OFFSETS=None,
        GROUPED: tl.constexpr = False,
    ):
        if GROUPED:
            segment = tl.program_id(2)
            expert = tl.load(EXPERT_IDS + segment).to(tl.int64)
            start = tl.load(OFFSETS + segment).to(tl.int64)
            end = tl.load(OFFSETS + segment + 1).to(tl.int64)
            W += expert * N * (K // 2)
            G += expert * N * (K // GROUP)
        else:
            start, end = 0, M
        tile_start = start + tl.program_id(0) * 16
        rows = tile_start + tl.arange(0, 16)
        cols = tl.program_id(1) * 32 + tl.arange(0, 32)
        if PACKED:
            lanes = tl.arange(0, 128)
            accum = tl.full((16, 32), 0, tl.float32)
            correction = tl.full((16, 32), 0, tl.float32)
            for block in range(K // 128):
                ks = block * 128 + lanes
                a = tl.load(X + rows[:, None] * K + ks[None, :], rows[:, None] < end, 0)
                packed = tl.load(
                    W + cols[None, :] * (K // 2) + (block * 64 + lanes[:, None] % 64),
                    cols[None, :] < N,
                    0,
                ).to(tl.int32)
                nibble = tl.where(lanes[:, None] < 64, packed & 15, packed >> 4)
                magnitude = nibble & 7
                signed = tl.where((nibble & 8) == 0, magnitude, -magnitude)
                scale = tl.load(
                    G + cols[None, :] * (K // 16) + ks[:, None] // 16,
                    cols[None, :] < N,
                    0,
                ).to(tl.int32)
                low = tl.dot(a, (signed * (scale & 15)).to(tl.int8))
                high = tl.dot(a, (signed * (scale >> 4)).to(tl.int8))
                # Each 128-column integer dot fits INT32. Compensate for
                # rounding as the tiles accumulate into FP32.
                tile = (low + 16 * high).to(tl.float32) - correction
                updated = accum + tile
                correction = (updated - accum) - tile
                accum = updated
        else:
            lanes = tl.arange(0, triton.next_power_of_2(max(GROUP, 32)))
            accum = tl.full((16, 32), 0, tl.float32)
            for group in range(K // GROUP):
                ks = group * GROUP + lanes
                a = tl.load(
                    X + rows[:, None] * K + ks[None, :],
                    (rows[:, None] < end) & (lanes[None, :] < GROUP),
                    0,
                )
                b = tl.load(
                    W + cols[None, :] * K + ks[:, None],
                    (cols[None, :] < N) & (lanes[:, None] < GROUP),
                    0,
                )
                scale = tl.load(G + cols * (K // GROUP) + group, cols < N, 0)
                accum = tl.fma(tl.dot(a, b).to(tl.float32), scale[None, :], accum)
        tl.store(
            Y + rows[:, None] * N + cols[None, :],
            accum,
            (rows[:, None] < end) & (cols[None, :] < N),
        )


def _integer_dot(x, w):
    if x.device.type == "cpu":
        return x.int() @ w.int().transpose(-1, -2)
    return (x.double() @ w.double().transpose(-1, -2)).to(torch.int64).to(torch.int32)


def _quant_matmul(x, weight, scales, group_size, *, packed, use_triton):
    k = x.shape[-1]
    n = weight.shape[0]
    flat = x.reshape(-1, k).contiguous()
    if flat.shape[0] and _triton_enabled(x, use_triton):
        result = torch.empty(
            (flat.shape[0], n),
            device=x.device,
            dtype=torch.float32,
        )
        _quantized_dot[(triton.cdiv(flat.shape[0], 16), triton.cdiv(n, 32))](
            flat,
            weight.contiguous(),
            scales.contiguous(),
            result,
            flat.shape[0],
            n,
            k,
            group_size,
            packed,
        )
    elif packed:
        # Keep the unsigned scale in integer arithmetic without narrowing scaled W4 to INT8.
        signed = _signed_nibbles(weight).int()
        scaled = signed * scales.int().repeat_interleave(group_size, dim=-1)
        accumulator_dtype = torch.int64 if x.device.type == "cpu" else torch.float64
        result = torch.zeros((flat.shape[0], n), device=x.device, dtype=accumulator_dtype)
        for start in range(0, k, 128):
            columns = slice(start, start + 128)
            result.add_(_integer_dot(flat[:, columns], scaled[:, columns]))
        result = result.float()
    else:
        activations = flat.unflatten(-1, (-1, group_size)).transpose(0, 1)
        weights = weight.unflatten(-1, (-1, group_size)).transpose(0, 1)
        group_dots = _integer_dot(activations, weights).float()
        # A wider product and sum emulate one FP32 rounding per kernel FMA.
        result = group_dots.new_zeros(flat.shape[0], n)
        for group_dot, scale in zip(group_dots, scales.T):
            result = (result.double() + group_dot.double() * scale.double()).float()
    return result.reshape(*x.shape[:-1], n)


class _FP32ScaleModule(nn.Module):
    _fp32_buffers: tuple[str, ...] = ()

    def _apply(self, fn, recurse=True):
        originals = {name: self._buffers[name] for name in self._fp32_buffers}
        super()._apply(fn, recurse=recurse)
        for name, original in originals.items():
            converted = self._buffers[name]
            if converted.dtype != torch.float32:
                self._buffers[name] = (
                    converted.float() if original.is_meta else original.to(converted.device)
                )
        return self


class _SignMagProjection(_FP32ScaleModule):
    _fp32_buffers = ("channel_scale", "inv_smooth")

    def __init__(
        self,
        in_features,
        out_features,
        batch_shape,
        bias,
        group_size,
        *,
        device,
        use_triton,
    ):
        super().__init__()
        packed_in = ((in_features + 127) // 128) * 128
        _check_w4(packed_in, group_size)
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.use_triton = use_triton
        self.register_buffer(
            "qweight",
            torch.zeros(
                (*batch_shape, out_features, packed_in // 2),
                dtype=torch.uint8,
                device=device,
            ),
        )
        self.register_buffer(
            "group_scale",
            torch.ones(
                (*batch_shape, out_features, packed_in // group_size),
                dtype=torch.uint8,
                device=device,
            ),
        )
        self.register_buffer(
            "channel_scale",
            torch.ones(
                (*batch_shape, out_features),
                dtype=torch.float32,
                device=device,
            ),
        )
        self.register_buffer(
            "inv_smooth",
            torch.ones(
                (*batch_shape, in_features),
                dtype=torch.float32,
                device=device,
            ),
        )
        self.register_buffer(
            "bias",
            torch.zeros(
                (*batch_shape, out_features),
                dtype=torch.float32,
                device=device,
            )
            if bias
            else None,
        )

    def _load_float(self, weight, bias, inv_smooth):
        with torch.no_grad():
            if inv_smooth is not None:
                self.inv_smooth.copy_(inv_smooth)
            # W acts on x * inv_smooth, so store the reciprocal factor in W.
            corrected = weight.float() / self.inv_smooth.unsqueeze(-2)
            corrected = F.pad(corrected, (0, self.qweight.shape[-1] * 2 - self.in_features))
            qweight, group_scale, channel_scale = pack_signmag_w4_planar_k128(
                corrected,
                self.group_size,
            )
            self.qweight.copy_(qweight)
            self.group_scale.copy_(group_scale)
            self.channel_scale.copy_(channel_scale)
            if bias is not None:
                self.bias = (
                    bias.detach()
                    .to(
                        device=weight.device,
                        dtype=torch.bfloat16 if bias.dtype == torch.bfloat16 else torch.float32,
                    )
                    .clone()
                )
        return self

    def _project(self, x, qweight, group_scale, channel_scale, inv_smooth, bias, use_triton):
        if x.shape[-1] != self.in_features:
            raise ValueError("Activation width must match in_features")
        quantized, row_scale = dynamic_quantize_activation_int8(x, inv_smooth)
        padding = qweight.shape[-1] * 2 - self.in_features
        if padding:
            quantized = F.pad(quantized, (0, padding))
        output = _quant_matmul(
            quantized,
            qweight,
            group_scale,
            self.group_size,
            packed=True,
            use_triton=self.use_triton if use_triton is None else use_triton,
        ).float() * (row_scale * channel_scale.float())
        return output if bias is None else output + bias.float()


class SignMagW4A8Linear(_SignMagProjection):
    def __init__(
        self,
        in_features,
        out_features,
        bias=False,
        group_size=16,
        *,
        device=None,
        use_triton=None,
    ):
        super().__init__(
            in_features, out_features, (), bias, group_size, device=device, use_triton=use_triton
        )

    @classmethod
    def from_float(cls, weight, bias=None, inv_smooth=None, group_size=16, *, use_triton=None):
        out_features, in_features = weight.shape
        return cls(
            in_features,
            out_features,
            bias is not None,
            group_size,
            device=weight.device,
            use_triton=use_triton,
        )._load_float(weight, bias, inv_smooth)

    def forward(self, x, *, use_triton=None, output_dtype=None):
        return self._project(
            x,
            self.qweight,
            self.group_scale,
            self.channel_scale,
            self.inv_smooth,
            self.bias,
            use_triton,
        ).to(output_dtype or x.dtype)


class GroupedSignMagW4A8Linear(_SignMagProjection):
    def __init__(
        self,
        num_experts,
        in_features,
        out_features,
        bias=False,
        group_size=16,
        *,
        device=None,
        use_triton=None,
    ):
        super().__init__(
            in_features,
            out_features,
            (num_experts,),
            bias,
            group_size,
            device=device,
            use_triton=use_triton,
        )
        self.num_experts = num_experts

    @classmethod
    def from_float(cls, weight, bias=None, inv_smooth=None, group_size=16, *, use_triton=None):
        num_experts, out_features, in_features = weight.shape
        return cls(
            num_experts,
            in_features,
            out_features,
            bias is not None,
            group_size,
            device=weight.device,
            use_triton=use_triton,
        )._load_float(weight, bias, inv_smooth)

    def forward_expert(self, x, expert_id, *, use_triton=None, output_dtype=None):
        if not 0 <= expert_id < self.num_experts:
            raise IndexError("Expert ID out of range")
        return self._project(
            x,
            self.qweight[expert_id],
            self.group_scale[expert_id],
            self.channel_scale[expert_id],
            self.inv_smooth[expert_id],
            None if self.bias is None else self.bias[expert_id],
            use_triton,
        ).to(output_dtype or x.dtype)

    def forward_grouped(self, x_sorted, expert_ids, offsets, *, use_triton=None, output_dtype=None):
        ids = expert_ids.tolist()
        bounds = offsets.tolist()
        if (
            len(bounds) != len(ids) + 1
            or bounds[0] != 0
            or bounds[-1] != x_sorted.shape[0]
            or any(start > stop for start, stop in zip(bounds, bounds[1:]))
        ):
            raise ValueError("Offsets must delimit the sorted rows for each expert ID")
        if any(not 0 <= expert < self.num_experts for expert in ids):
            raise IndexError("Expert ID out of range")
        if x_sorted.ndim != 2 or x_sorted.shape[-1] != self.in_features:
            raise ValueError("Expected sorted activations with shape [rows, in_features]")
        return self._forward_grouped(
            x_sorted, expert_ids, offsets, ids, bounds, use_triton, output_dtype
        )

    def _forward_grouped(
        self, x_sorted, expert_ids, offsets, ids, bounds, use_triton, output_dtype
    ):
        enabled = self.use_triton if use_triton is None else use_triton
        if x_sorted.shape[0] and _triton_enabled(x_sorted, enabled):
            return self._triton_grouped(x_sorted, expert_ids, offsets, bounds).to(
                output_dtype or x_sorted.dtype
            )
        chunks = [
            self.forward_expert(
                x_sorted[start:stop], expert, use_triton=use_triton, output_dtype=output_dtype
            )
            for expert, start, stop in zip(ids, bounds, bounds[1:])
            if start != stop
        ]
        if not chunks:
            return x_sorted.new_empty((0, self.out_features), dtype=output_dtype or x_sorted.dtype)
        return torch.cat(chunks, dim=0)

    def _triton_grouped(self, x, expert_ids, offsets, bounds):
        expert_ids = expert_ids.to(device=x.device, dtype=torch.long).contiguous()
        offsets = offsets.to(device=x.device, dtype=torch.long).contiguous()
        row_experts = expert_ids.repeat_interleave(offsets.diff(), output_size=x.shape[0])
        quantized, row_scale = dynamic_quantize_activation_int8(
            x, self.inv_smooth.index_select(0, row_experts)
        )
        k = self.qweight.shape[-1] * 2
        if k != self.in_features:
            quantized = F.pad(quantized, (0, k - self.in_features))
        quantized = quantized.contiguous()
        n = self.out_features
        dots = torch.empty((x.shape[0], n), device=x.device, dtype=torch.float32)
        largest = max(end - start for start, end in zip(bounds, bounds[1:]))
        _quantized_dot[(triton.cdiv(largest, 16), triton.cdiv(n, 32), len(bounds) - 1)](
            quantized,
            self.qweight.contiguous(),
            self.group_scale.contiguous(),
            dots,
            x.shape[0],
            n,
            k,
            self.group_size,
            True,
            expert_ids,
            offsets,
            True,
        )
        output = dots.float() * (row_scale * self.channel_scale.index_select(0, row_experts))
        return (
            output if self.bias is None else output + self.bias.index_select(0, row_experts).float()
        )


def deshard_tp4_column(weight: torch.Tensor) -> torch.Tensor:
    return weight.flatten(0, 1)


def deshard_tp4_qkv(weight: torch.Tensor, *, tp_size: int | None = None) -> torch.Tensor:
    """Concatenate rank-local, per-head interleaved [H_local, 3, D] rows."""
    if weight.ndim not in {2, 3}:
        raise ValueError("Expected TP-sharded fused QKV weights or biases")
    ranks, rows = weight.shape[:2]
    if ranks < 1 or rows < 1 or rows % 3 or (tp_size is not None and ranks != tp_size):
        raise ValueError("Expected complete interleaved QKV heads per TP rank")
    return deshard_tp4_column(weight)


def deshard_tp4_row(weight: torch.Tensor) -> torch.Tensor:
    return weight.transpose(0, 1).flatten(1, 2)


def deshard_tp4_expert_fc1(weight: torch.Tensor) -> torch.Tensor:
    return weight.transpose(0, 1).flatten(1, 2)


def deshard_tp4_expert_fc2(weight: torch.Tensor) -> torch.Tensor:
    return weight.permute(1, 2, 0, 3).flatten(2, 3)


class TP4EmulatedW4A8Linear(_FP32ScaleModule):
    _fp32_buffers = ()

    def __init__(
        self,
        in_features,
        out_features,
        tp_mode="column",
        tp_size=4,
        bias=False,
        *,
        device=None,
        use_triton=None,
    ):
        super().__init__()
        if tp_size < 1 or tp_mode not in {"column", "row"}:
            raise ValueError("Expected positive tp_size and column or row mode")
        if (out_features if tp_mode == "column" else in_features) % tp_size:
            raise ValueError("Sharded dimension must divide evenly by tp_size")
        self.tp_mode = tp_mode
        self.tp_size = tp_size
        self.in_features = in_features
        self.out_features = out_features
        local_in = in_features // tp_size if tp_mode == "row" else in_features
        local_out = out_features // tp_size if tp_mode == "column" else out_features
        self.shards = nn.ModuleList(
            SignMagW4A8Linear(local_in, local_out, device=device, use_triton=use_triton)
            for _ in range(tp_size)
        )
        self.register_buffer("bias", torch.zeros(out_features, device=device) if bias else None)

    def forward(self, x, *, use_triton=None, output_dtype=None):
        if x.shape[-1] != self.in_features:
            raise ValueError("Activation width must match in_features")
        if self.tp_mode == "column":
            result = torch.cat(
                [
                    shard(x, use_triton=use_triton, output_dtype=torch.float32)
                    for shard in self.shards
                ],
                dim=-1,
            )
        else:
            result = sum(
                shard(part, use_triton=use_triton, output_dtype=torch.float32)
                for shard, part in zip(self.shards, x.chunk(self.tp_size, dim=-1))
            )
        if self.bias is not None:
            result = result + self.bias.float()
        return result.to(output_dtype or x.dtype)


class _RouterProjection(nn.Linear):
    def __init__(self, hidden_size, router_hidden, *, device):
        super().__init__(hidden_size, router_hidden, bias=False, device=device)

    def forward(self, x):
        return super().forward(x.to(self.weight.dtype))


class TP4EmulatedRouter(_FP32ScaleModule):
    _fp32_buffers = ("expert_bias",)

    def __init__(
        self, hidden_size, router_hidden=None, num_experts=256, top_k=8, tp_size=4, *, device=None
    ):
        super().__init__()
        if not 1 <= top_k <= num_experts or tp_size < 1:
            raise ValueError("Expected 1 <= top_k <= num_experts and positive tp_size")
        router_hidden = hidden_size // tp_size if router_hidden is None else router_hidden
        if router_hidden < 1:
            raise ValueError("Router hidden width must be positive")
        self.top_k = top_k
        self.proj_r = nn.ModuleList(
            _RouterProjection(hidden_size, router_hidden, device=device) for _ in range(tp_size)
        )
        self.gate_r = nn.ParameterList(
            nn.Parameter(torch.empty(num_experts, router_hidden, device=device))
            for _ in range(tp_size)
        )
        for gate in self.gate_r:
            nn.init.normal_(gate, std=router_hidden**-0.5)
        self.register_buffer(
            "expert_bias", torch.zeros(num_experts, device=device, dtype=torch.float32)
        )

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = sum(
                F.linear(F.gelu(proj(x)).float(), gate.float())
                for proj, gate in zip(self.proj_r, self.gate_r)
            )
        scores = logits.sigmoid()
        indices = torch.topk(scores + self.expert_bias, self.top_k, dim=-1).indices
        weights = scores.gather(-1, indices)
        return indices, weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6), logits


def _route_assignments(expert_ids):
    flat_ids = expert_ids.flatten()
    order = flat_ids.argsort(stable=True)
    ids, counts = flat_ids[order].unique_consecutive(return_counts=True)
    offsets = F.pad(counts.cumsum(0), (1, 0))
    return order // expert_ids.shape[-1], order, ids, offsets


class _ExpertShard(nn.Module):
    def __init__(self, num_experts, hidden_size, local_hidden, *, device, use_triton):
        super().__init__()
        self.fc1 = GroupedSignMagW4A8Linear(
            num_experts,
            hidden_size,
            local_hidden,
            device=device,
            use_triton=use_triton,
        )
        self.fc2 = GroupedSignMagW4A8Linear(
            num_experts,
            local_hidden,
            hidden_size,
            device=device,
            use_triton=use_triton,
        )


class TP4EmulatedGroupedW4A8MLP(nn.Module):
    def __init__(
        self,
        hidden_size,
        expert_hidden_dim,
        num_experts,
        tp_size=4,
        *,
        device=None,
        use_triton=None,
    ):
        super().__init__()
        local_hidden = pad_w4_shard_width(expert_hidden_dim, tp_size)
        self.shards = nn.ModuleList(
            _ExpertShard(
                num_experts,
                hidden_size,
                local_hidden,
                device=device,
                use_triton=use_triton,
            )
            for _ in range(tp_size)
        )

    def forward(self, x, topk_idx, topk_weights, *, use_triton=None):
        flat = x.reshape(-1, x.shape[-1])
        rows, order, ids, offsets = _route_assignments(topk_idx)
        routed = flat.index_select(0, rows)
        # The route is unchanged across both projections and all ranks.
        host_ids, bounds = ids.tolist(), offsets.tolist()
        if host_ids and (host_ids[0] < 0 or host_ids[-1] >= self.shards[0].fc1.num_experts):
            raise IndexError("Expert ID out of range")
        route = (ids, offsets, host_ids, bounds)
        result = sum(
            shard.fc2._forward_grouped(
                F.gelu(shard.fc1._forward_grouped(routed, *route, use_triton, None)),
                *route,
                use_triton,
                torch.float32,
            )
            for shard in self.shards
        )
        weighted = result * topk_weights.flatten()[order, None].float()
        return (
            torch.zeros_like(flat, dtype=torch.float32)
            .index_add(0, rows, weighted)
            .reshape_as(x)
            .to(x.dtype)
        )


class GroupInt8Linear(_FP32ScaleModule):
    _fp32_buffers = ("weight_scale",)

    def __init__(
        self, in_features, out_features, bias=False, group_size=64, *, device=None, use_triton=None
    ):
        super().__init__()
        if group_size < 1 or in_features < 1:
            raise ValueError("Expected positive input and group sizes")
        groups = (in_features + group_size - 1) // group_size
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.use_triton = use_triton
        self.register_buffer(
            "weight",
            torch.zeros(
                (out_features, groups * group_size),
                dtype=torch.int8,
                device=device,
            ),
        )
        self.register_buffer(
            "weight_scale",
            torch.ones(
                (out_features, groups),
                dtype=torch.float32,
                device=device,
            ),
        )
        self.register_buffer(
            "bias",
            torch.zeros(
                out_features,
                dtype=torch.float32,
                device=device,
            )
            if bias
            else None,
        )

    @classmethod
    def from_float(cls, weight, bias=None, group_size=64, *, use_triton=None):
        out_features, in_features = weight.shape
        module = cls(
            in_features,
            out_features,
            bias is not None,
            group_size,
            device=weight.device,
            use_triton=use_triton,
        )
        with torch.no_grad():
            padded = F.pad(weight.float(), (0, module.weight.shape[-1] - in_features))
            integers, scales = dynamic_quantize_activation_int8(
                padded.unflatten(-1, (-1, group_size)),
            )
            module.weight.copy_(integers.flatten(-2))
            module.weight_scale.copy_(scales.squeeze(-1))
            if bias is not None:
                module.bias.copy_(bias)
        return module

    def forward(self, x, *, use_triton=None, output_dtype=None):
        if x.shape[-1] != self.in_features:
            raise ValueError("Activation width must match in_features")
        integers, row_scale = dynamic_quantize_activation_int8(x)
        padding = self.weight.shape[-1] - self.in_features
        if padding:
            integers = F.pad(integers, (0, padding))
        output = (
            _quant_matmul(
                integers,
                self.weight,
                self.weight_scale,
                self.group_size,
                packed=False,
                use_triton=self.use_triton if use_triton is None else use_triton,
            )
            * row_scale
        )
        if self.bias is not None:
            output = output + self.bias.float()
        return output.to(output_dtype or x.dtype)
