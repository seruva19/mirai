"""CPU layout and admission contract for dense MAGI-2 refiner weight staging."""

from __future__ import annotations

import torch


def _model():
    from mirai.core.models.magi2_preview.contracts.refiner_fixed_attention_cpu import (
        _install_flash_attn_stub,
    )

    _install_flash_attn_stub()
    from mirai.vendors.magi2_preview.common.magi2_config import Magi2RefinerModelConfig
    from mirai.vendors.magi2_preview.model.magi2_refiner import Transformer

    config = Magi2RefinerModelConfig(
        num_layers=4, hidden_size=64, head_dim=16, num_query_groups=2,
        video_in_channels=8, audio_in_channels=6, text_in_channels=7,
        mm_layers=[0], local_attn_layers=[], post_norm_layers=[1],
        enable_attn_gating=True,
    )
    config.num_heads_q = 4
    config.num_heads_kv = 2
    model = Transformer(config).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _rejected(action, match: str) -> None:
    try:
        action()
    except ValueError as error:
        if match not in str(error):
            raise AssertionError(f"Expected {match!r}, got {error!s}") from error
    else:
        raise AssertionError(f"Expected rejection containing {match!r}")


def main() -> None:
    from mirai.core.models.magi2_preview.refiner_weight_staging import describe_refiner_weight_layout

    model = _model()
    layout = describe_refiner_weight_layout(model)
    assert len(layout.layers) == 4
    assert layout.layers[0] != layout.layers[1]
    assert layout.layers[1] != layout.layers[2]
    assert layout.layers[2] == layout.layers[3]
    assert layout.slot_bytes == max(layer.size_bytes for layer in layout.layers)
    assert layout.pinned_bytes == sum(field.size_bytes for layer in layout.layers for field in layer.fields)
    for layer, declared in zip(model.block.layers, layout.layers, strict=True):
        parameters = tuple(layer.named_parameters(remove_duplicate=False))
        assert len(parameters) == len(declared.fields)
        prior_end = 0
        for (name, tensor), field in zip(parameters, declared.fields, strict=True):
            assert (field.name, field.shape, field.dtype) == (name, tuple(tensor.shape), tensor.dtype)
            assert field.offset_bytes >= prior_end
            assert field.offset_bytes % tensor.element_size() == 0
            assert field.size_bytes == tensor.numel() * tensor.element_size()
            prior_end = field.offset_bytes + field.size_bytes
        assert declared.size_bytes == prior_end

    layer = model.block.layers[0]
    hook = layer.register_forward_pre_hook(lambda module, args: None)
    try:
        _rejected(lambda: describe_refiner_weight_layout(model), "hooks")
    finally:
        hook.remove()
    global_hook = torch.nn.modules.module.register_module_forward_hook(lambda module, args, output: None)
    try:
        _rejected(lambda: describe_refiner_weight_layout(model), "global module hooks")
    finally:
        global_hook.remove()

    layer.attention.linear_qkv.lora_A = torch.nn.Parameter(torch.ones(1), requires_grad=False)
    _rejected(lambda: describe_refiner_weight_layout(model), "LoRA")
    del layer.attention.linear_qkv.lora_A
    layer.register_buffer("packed_weight", torch.ones(1, dtype=torch.uint8))
    _rejected(lambda: describe_refiner_weight_layout(model), "buffers or packed")
    del layer.packed_weight
    original = model.block.layers[1].attention.pre_norm.weight
    model.block.layers[1].attention.pre_norm.weight = layer.attention.pre_norm.weight
    _rejected(lambda: describe_refiner_weight_layout(model), "tied parameter")
    model.block.layers[1].attention.pre_norm.weight = original

    old = layer.attention.pre_norm.weight
    model.pre_adapter.register_buffer("weight_alias", old.detach())
    _rejected(lambda: describe_refiner_weight_layout(model), "parameter-buffer aliases")
    del model.pre_adapter.weight_alias

    class PackedLinear(torch.nn.Module):
        pass

    original_projection = layer.mlp.up_gate_proj
    layer.mlp.up_gate_proj = PackedLinear().eval()
    _rejected(lambda: describe_refiner_weight_layout(model), "packed modules")
    layer.mlp.up_gate_proj = original_projection
    backing = torch.empty(old.numel() * 2, dtype=old.dtype)
    layer.attention.pre_norm.weight = torch.nn.Parameter(backing[:old.numel()], requires_grad=False)
    _rejected(lambda: describe_refiner_weight_layout(model), "unaliased parameters")
    layer.attention.pre_norm.weight = old
    old.requires_grad_(True)
    _rejected(lambda: describe_refiner_weight_layout(model), "frozen dense")
    old.requires_grad_(False)
    assert describe_refiner_weight_layout(model) == layout
    print("MAGI-2 refiner dense staging CPU layout contract passed")


if __name__ == "__main__":
    main()
