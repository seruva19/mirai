# Vidu-S3

Native single-GPU integration for
[GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3) Editing-Pro (`125B`
total / `16B` active sparse-MoE) and the `refiner/editing` (`6B` INT8) stage.
The denoiser is a 29-layer multimodal DiT (`hidden_size = 4096`, 32 attention
heads, `head_dim = 128`, 48 latent channels, `patch_size = (1, 1, 1)`, 24 fps)
with a dense GELU FFN (`24576`) on layer `0`, Top-8 routed 256-expert sparse-MoE
layers `1–28` (`expert_hidden_dim = 1920`, padded to `512` per TP4 rank in
W4A8), 4-chunk tanh AdaMod with sandwich RMSNorm, and per-axis 3D video RoPE
`(32, 48, 48)` (base `256.0`) plus segment RoPE. All modules in
[`mirai/core/models/vidu_s3/`](../mirai/core/models/vidu_s3/) are a clean-room
Apache-2.0 implementation following the published tensor specification and
`arXiv:2612.05429`, with no vendored upstream Vidu-S3 source and no Diffusers
dependency.

## Checkpoints and dependencies

All external components load strictly offline (`local_files_only = true`).
Place the checkpoints under `./models/vidu-s3/` or override paths under
`[model.params.family_params]`:

1. `editing-pro/backbone/quantized/` —
   [GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3) W4A8 Editing-Pro
   shards (~76.1 GiB) with `config.json`, `export_manifest.json`, and
   `model.safetensors.index.json`.
2. `refiner/editing/quantized/` —
   [GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3) INT8 (`G=64` /
   `G=128`) Editing Refiner (~7.9 GiB).
3. `lightvae/decoder.safetensors` —
   [GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3) pruned 48-channel
   LightVAE EMA decoder (~0.26 GiB).
4. `vae/Wan2.2_VAE.pth` —
   [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)
   video encoder (Apache-2.0).
5. `text_encoder/` —
   [google/t5gemma-9b-9b-prefixlm-it](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it)
   encoder-only shards and tokenizer (~17.3 GiB).

**License notices:**

- **Vidu-S3 weights (`GensPI/Vidu-S3`):** governed by the Vidu S3 Community
  Model License Agreement, including Excluded Territories (**EU, UK, US, South
  Korea**) and redistribution restrictions. Mirai does not ship or redistribute
  Vidu-S3 weights or source files.
- **T5Gemma (`google/t5gemma-9b-9b-prefixlm-it`):** governed by the Gemma Terms
  of Use.
- **Wan2.2 VAE (`Wan-AI/Wan2.2-TI2V-5B`):** Apache-2.0.

## Configurations

Setting `model.type = "vidu-s3"` loads the native Vidu-S3 provider and defaults
(`fps = 24.0`, `sink_frames = 1`, `cache_frames = 7`, `cfg_scale = 1.0`,
`steps = 2`, `scheduler = "euler"`).

Shipped example profiles:

- [`inference_editing_pro_disk_stream.toml`](../configs/vidu_s3/inference_editing_pro_disk_stream.toml) —
  direct-shard NVMe disk-streaming inference with NF4 T5Gemma staging
  (16–32 GiB VRAM, 96 GiB RAM).
- [`inference_editing_pro_offload.toml`](../configs/vidu_s3/inference_editing_pro_offload.toml) —
  RAM block-swap inference (24–32 GiB VRAM, 128+ GiB RAM).
- [`train_qlora_w4a8_disk_stream.toml`](../configs/vidu_s3/train_qlora_w4a8_disk_stream.toml) —
  experimental opt-in QLoRA-W4A8 training with direct-shard disk streaming and
  standard gradient checkpointing.

## Inference

```bash
python scripts/infer.py \
  --config configs/vidu_s3/inference_editing_pro_disk_stream.toml \
  --input-video source.mp4 \
  --reference-image ref1.png \
  --reference-image ref2.png \
  --prompt "Transform the scene into cel-shaded animation" \
  --refine
```

- **Task & sampling:** `video_to_video` with `denoising_strength = 1.0`,
  `cfg_scale = 1.0`, fixed 2-pass causal Euler (`1.0 -> 0.75 -> 0.0`), and
  `0..2` ordered `reference_images` (`--reference-image`). Pass
  `--preserve-input-audio` (`inference.preserve_input_audio = true`) to remux
  the source audio track into the output video via `ffmpeg`.
- **Causal KV cache (`ViduS3KVCache`):** `prefill_editing` caches static
  reference and caption KV states once; per-frame chunks reuse source KV across
  Euler steps and retain `sink_frames = 1` pinned frame plus a FIFO sliding
  window of `cache_frames - sink_frames = 6` frames with dynamic window RoPE.
- **Refiner (`--refine`):** 1-step `t = 0.5` 4-block FP32 `LatentUpscaler`
  (2x Conv3d + 2D pixel-shuffle + bilinear skip) followed by the 24-layer
  `GroupInt8Linear` windowed refiner (`hidden_size = 4096`, `ffn_hidden_size =
  10880`, SwiGLU `21760`) over `[previous_lr, current_lr]` with high-resolution
  reference conditioning.
- **Precision & residency:** Supports single-GPU TP4-emulated planar K128 W4A8
  weights (FP32 accumulation across ranks) or unsharded BF16 weights.
  `memory.weight_residency_strategy = "stream_disk"` with
  `memory.stream_disk_direct_shards = true` streams read-only mmap slices
  directly from the published safetensors shards without duplicating per-block
  files on disk.
- **Measured single-GPU inference envelopes:**
  - *SM120 (`384x384 -> 768x768 @ 24 fps`, 33 frames / 9 latent chunks, 2 live
    FIFO KV-cache evictions):* End-to-end CLI run with `stream_disk`, NF4
    `T5Gemma-9B`, and `--refine` completes in `238.1 s` at `13.21 GiB` peak
    NVML VRAM and `87.21 GiB` peak host VmHWM (`14.5 s/chunk` Editing-Pro
    steady-state, `5.9 s/chunk` Refiner).
  - *A100-SXM4-40GB / `83 GiB` host RAM (`stream_disk_direct_shards = true`):*
    29-layer direct-shard mmap load completes in `3.53 s` cold (`0.34 s` warm)
    with `0` materialized `block_*.safetensors` copies. On real `vidu_blocks.1`
    (`576` tokens, 256 routed experts, top-8), the zero-sync grouped Triton MoE
    fast path runs in `70.4 ms` vs `779.5 ms` reference (`11.07x`, `max_abs =
    1.5e-5` BF16; `x_qkv` `max_abs = 0.0`). Full CLI inference with 2 reference
    images, `--preserve-input-audio`, and `--refine` (`1664x960`, 9 frames)
    peaks at `19.91 GiB` NVML VRAM and `57.74 GiB` host VmHWM while preserving
    the source AAC audio track.

## Training

By default, `vidu-s3` fails closed for training (`supports_training = false`)
because the publicly released Editing-Pro weights are a 2-step distilled W4A8
checkpoint without an undistilled `t in [0, 1]` base or teacher release. All
training, dry-run, dataset caching, calibration, and loss-based evaluation
entrypoints reject `vidu-s3` unless opt-in distilled training is explicitly
enabled.

Experimental opt-in QLoRA-W4A8 adapter training is gated behind
`model.params.allow_distilled_training = true`:

- **Objectives (`model.params.vidu_s3_training_objective`):**
  - `euler_2step` (default): differentiable 2-step causal Euler rollout
    (`1.0 -> 0.75 -> 0.0`) in latent space.
  - `grid_velocity_1step`: single-step velocity loss on the distilled timestep
    grid `t in {1.0, 0.75}`.
  - Supports paired `source_latents -> target_latents` batches as well as
    single-video caches (`source_latents = target_latents`).
- **Adapters & routing:** Attaches LoRA over frozen W4A8 projections with
  memory-safe on-the-fly active-expert dequantization in backward. Supports
  attention/dense projections, TP-factorized per-expert LoRA across the 256
  routed experts (`attention_only`, `attention_and_dense`, `all_with_experts`),
  and optional router LoRA via `adapter.train_router = true`. Trainable LoRA
  weights remain GPU-resident while frozen W4A8 blocks stream from disk.
- **Measured 29-layer QLoRA envelope (A100-SXM4-40GB / `83 GiB` host RAM):**
  Full 29-layer `euler_2step` training (`rank = 8`, `all_with_experts`,
  `train_router = true`, `570` trainable tensors / `713.72M` parameters) over
  `stream_disk_direct_shards = true` with `gradient_checkpointing = "standard"`
  peaks at `15.90 GiB` NVML VRAM (`14.00 GiB` PyTorch allocated) and
  `70.63 GiB` host VmHWM with `0` materialized per-block shard files and
  `570/570` finite nonzero gradients across attention, dense, expert, and
  router adapters. The saved adapter (`1361.5 MiB`) round-trips end-to-end
  through `scripts/infer.py --adapter`.

## Model-specific features

- **Vidu-S3 Editing-Pro native inference** — Native single-GPU `ViduS3Pipeline`
  and `ViduS3ModelFamilyProvider` for Editing-Pro (`125B/16B` W4A8) and
  `refiner/editing` (`6B` INT8).
- **Vidu-S3 QLoRA-W4A8 adapter training** — Experimental opt-in LoRA training
  over the frozen W4A8 Editing-Pro backbone, disabled unless
  `model.params.allow_distilled_training = true`.
