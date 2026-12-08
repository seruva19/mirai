"""Native Vidu-S3 editing backbone, quantized projections, codecs, and pipeline."""

from __future__ import annotations

from .assets import ViduS3Assets
from .backbone import CaptionEmbedding, ViduS3BackboneConfig, ViduS3KVCache, ViduS3MoEBackbone
from .checkpoints import (
    ViduS3CheckpointError,
    ViduS3CheckpointSpec,
    inspect_vidu_s3_checkpoint,
    load_vidu_s3_backbone,
    load_vidu_s3_refiner,
    materialize_block_to_disk_shard,
    save_vidu_s3_checkpoint,
)
from .ops import (
    GroupedSignMagW4A8Linear,
    GroupInt8Linear,
    SignMagW4A8Linear,
    TP4EmulatedGroupedW4A8MLP,
    TP4EmulatedRouter,
    TP4EmulatedW4A8Linear,
    deshard_tp4_column,
    deshard_tp4_expert_fc1,
    deshard_tp4_expert_fc2,
    deshard_tp4_qkv,
    deshard_tp4_row,
    dynamic_quantize_activation_int8,
    pack_signmag_w4_planar_k128,
    unpack_signmag_w4_planar_k128,
)
from .pipeline import ViduS3ModelFamilyProvider, ViduS3Pipeline, ViduS3RefinerContext
from .refiner import (
    LatentUpscaler,
    RefinerBlock,
    ViduS3EditingRefiner,
    ViduS3RefinerConfig,
    deterministic_refiner_noise,
)
from .rotary import apply_rotary_emb_3d, build_video_rope_freqs
from .vae import (
    LightVAEDecoder,
    Wan22VideoEncoder,
    pad_video_frames_4k_plus_1,
    trim_video_frames,
)

__all__ = [
    "CaptionEmbedding",
    "GroupInt8Linear",
    "GroupedSignMagW4A8Linear",
    "LatentUpscaler",
    "LightVAEDecoder",
    "RefinerBlock",
    "SignMagW4A8Linear",
    "TP4EmulatedGroupedW4A8MLP",
    "TP4EmulatedRouter",
    "TP4EmulatedW4A8Linear",
    "ViduS3Assets",
    "ViduS3BackboneConfig",
    "ViduS3CheckpointError",
    "ViduS3CheckpointSpec",
    "ViduS3EditingRefiner",
    "ViduS3KVCache",
    "ViduS3MoEBackbone",
    "ViduS3ModelFamilyProvider",
    "ViduS3Pipeline",
    "ViduS3RefinerConfig",
    "ViduS3RefinerContext",
    "Wan22VideoEncoder",
    "apply_rotary_emb_3d",
    "build_video_rope_freqs",
    "deshard_tp4_column",
    "deshard_tp4_expert_fc1",
    "deshard_tp4_expert_fc2",
    "deshard_tp4_qkv",
    "deshard_tp4_row",
    "deterministic_refiner_noise",
    "dynamic_quantize_activation_int8",
    "inspect_vidu_s3_checkpoint",
    "load_vidu_s3_backbone",
    "load_vidu_s3_refiner",
    "materialize_block_to_disk_shard",
    "pack_signmag_w4_planar_k128",
    "pad_video_frames_4k_plus_1",
    "save_vidu_s3_checkpoint",
    "trim_video_frames",
    "unpack_signmag_w4_planar_k128",
]
