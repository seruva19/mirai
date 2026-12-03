"""Agnes packed video/audio/text layout for sparse attention."""

from contextlib import contextmanager

from mirai.core.models.basa_attention import coordinate_layout


def agnes_basa_layout(coordinates, modalities, cu_seqlens):
    return coordinate_layout(coordinates, modalities, cu_seqlens, video_modality=0)


def bind_agnes_basa(transformer, policy):
    if getattr(transformer, "_mirai_block_sparse_policy", None) is not None:
        raise ValueError("Agnes sparse attention cannot share another sparse binding.")
    transformer._mirai_basa_layout_factory = agnes_basa_layout
    for index, layer in enumerate(transformer.block.layers):
        layer.attention._mirai_basa_policy = policy
        layer.attention._mirai_basa_layer = index


def bind_agnes_block_sparse(transformer, policy):
    if policy.selector == "west":
        raise ValueError("Agnes block-sparse attention cannot use WEST without Agnes calibration.")
    layers = tuple(transformer.block.layers)
    if (not layers or getattr(transformer, "_mirai_basa_layout_factory", None) is not None
            or getattr(transformer, "_mirai_block_sparse_policy", None) is not None
            or any(getattr(layer.attention, "_mirai_basa_policy", None) is not None
                   or getattr(layer.attention, "_mirai_block_sparse_policy", None) is not None
                   or str(layer.attention.backend).strip().lower() != "auto" for layer in layers)):
        raise ValueError("Agnes block-sparse attention requires an unshared automatic backend.")
    transformer._mirai_basa_layout_factory = agnes_basa_layout
    transformer._mirai_block_sparse_policy = policy
    for index, layer in enumerate(layers):
        layer.attention._mirai_block_sparse_policy = policy
        layer.attention._mirai_block_sparse_layer = index


@contextmanager
def bind_agnes_block_sparse_run(transformer, seed):
    from mirai.core.models.block_sparse_video_attention import BlockSparseRun

    policy = getattr(transformer, "_mirai_block_sparse_policy", None)
    layers = tuple(transformer.block.layers)
    if (policy is None or not layers or getattr(transformer, "_mirai_block_sparse_run", None) is not None
            or any(getattr(layer.attention, "_mirai_block_sparse_run", None) is not None
                   or getattr(layer.attention, "_mirai_block_sparse_policy", None) is not policy
                   or str(layer.attention.backend).strip().lower() != "auto" for layer in layers)):
        raise ValueError("Agnes block-sparse attention requires an unshared configured inference run.")
    run = BlockSparseRun(policy, seed)
    if policy.selector != "none":
        from mirai.core.models.bsa_selectors import SelectorRun

        run.selector = SelectorRun(policy.selector, run.clip)
    transformer._mirai_block_sparse_run = run
    try:
        for layer in layers:
            layer.attention._mirai_block_sparse_run = run
        yield run
    finally:
        for layer in layers:
            if getattr(layer.attention, "_mirai_block_sparse_run", None) is run:
                del layer.attention._mirai_block_sparse_run
        if getattr(transformer, "_mirai_block_sparse_run", None) is run:
            del transformer._mirai_block_sparse_run
        run.clear()
