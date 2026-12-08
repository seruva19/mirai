# Vidu-S3 (`vidu-s3`)

Native single-GPU inference support for `GensPI/Vidu-S3` Editing-Pro (`125B` total / `16B` active sparse-MoE) and the `refiner/editing` (`6B` INT8) stage.

## Training

**Training support is currently in progress (WIP).** At this stage, `vidu-s3` is registered on the **inference-only** sparse-MoE track (`supports_training = false`) because the publicly released Editing-Pro weights are a 2-step distilled W4A8 checkpoint without an undistilled `t in [0, 1]` base/teacher release. All training, dry-run, dataset caching, calibration, and loss-based evaluation entrypoints fail closed before loading weights while single-GPU few-step adapter training is developed separately. `ViduS3MoEBackbone` already preserves a differentiable `timestep_embed` for arbitrary `t in [0, 1]` and unsharded BF16 loading via TP4 de-sharding helpers.

## Inference

- **Task:** `video_to_video` with `denoising_strength = 1.0`, `cfg_scale = 1.0`, 2-pass causal Euler (`1.0 -> 0.75 -> 0.0`), and `0..2` ordered `reference_images` (`--reference-image`).
- **Refiner (`--refine`):** 1-step `t = 0.5` `LatentUpscaler` (2x FP32 residual Conv3d + 2D pixel-shuffle + bilinear skip) + 24-layer `GroupInt8Linear` (`G=64` attention/fc2, `G=128` SwiGLU fc1) windowed refiner over `[previous_lr, current_lr]` with HR `reference_latent` conditioning.
- **Architecture provenance:** Clean-room Apache-2.0 implementation in [`mirai/core/models/vidu_s3/`](../mirai/core/models/vidu_s3/) following the published tensor specification and `arXiv:2612.05429`. No upstream Vidu-S3 source code is vendored.

## Architecture summary

- **Backbone (`ViduS3MoEBackbone`):** 29 layers (`hidden_size = 4096`, `32` heads, `head_dim = 128`, `48` latent channels, `patch_size = (1, 1, 1)`, `24 fps`), 4-chunk tanh AdaMod with sandwich RMSNorm, per-axis 3D video RoPE `(32, 48, 48)` (base `256.0`) + segment RoPE. Layer `0` uses a dense GELU MLP (`24576`); layers `1..28` use sparse MoE (`256` experts, `top-8`, GELU, `expert_hidden_dim = 1920`, padded to `512`/shard in W4A8); caption branches use `condition_ffn_hidden_size = 16320` (padded to `4096`/shard in W4A8) and learned Q/K RMSNorm. Supports single-GPU TP4 emulation (`[4, ...]` pre-sharded W4A8 planar K128 weights accumulated in FP32) or unsharded BF16 weights.
- **Refiner (`ViduS3EditingRefiner`):** 24 layers (`hidden_size = 4096`, `32` heads, `ffn_hidden_size = 10880`, SwiGLU `21760` with `G=128` fc1 and `G=64` attention/fc2) preceded by a 4-block, 256-channel FP32 `LatentUpscaler`.
- **Causal KV-cache (`ViduS3KVCache`):** `prefill_editing` pins static reference and caption KV states once; per-frame chunks reuse cached source KV across Euler steps and commit KV into `history`, retaining `sink_frames = 1` pinned frame plus a FIFO sliding window of `cache_frames - sink_frames = 6` frames with dynamic window RoPE.
- **Codecs:** Standalone Apache-2.0 `Wan22VideoEncoder` (`Wan2.2_VAE.pth`) and pruned `LightVAEDecoder` (`lightvae/decoder.safetensors`, EMA `dim = 64`), verified end-to-end against published checkpoints.

## Measured single-GPU telemetry

Verified single-process end-to-end on a single SM120 GPU (`17` frames = `5` latent chunks, `384x384` base -> `768x768` refined, `weight_residency_strategy = "stream_disk"`, `blocks_to_swap = 29`, `async`, BF16 `T5Gemma-9B` encoder):

| Stage | Wall time (cold 1st run) | Peak VRAM (reserved / allocated) | Host RSS / Peak VmHWM |
|---|---:|---:|---:|
| `T5Gemma-9B` encoder (BF16, staged) | `65.9 s` | `17.25 / 17.25 GiB` | `3.91 / 27.04 GiB` |
| `Wan2.2_VAE.pth` encode (video + ref) | `10.2 s` | `1.09 / 0.92 GiB` | `4.40 / 27.04 GiB` |
| `Editing-Pro` 125B W4A8 `stream_disk` build (one-time shard split) | `405.0 s` | `0.20 / 0.18 GiB` | `4.26 / 27.04 GiB` |
| `Editing-Pro` sampling (`5` chunks, 2-pass Euler) | `325.6 s` total (`241.7 s` cold JIT+prefill, **`14.5 s/chunk`** steady-state: `9.5 s` @ `t=1.0` + `5.0 s` @ `t=0.75`) | `11.47 / 8.34 GiB` | `78.89–80.47 GiB` (mmap page cache; `4.19 GiB` after release) |
| `LightVAE` decode Base `384p` (EMA) | `1.21 s` | `0.63 / 0.52 GiB` | `4.19 GiB` |
| `Refiner/editing` 6B INT8 (`384p -> 768p`, `5` chunks) | `29.6 s` (**`5.9 s/chunk`**) | `10.05 / 9.05 GiB` | `4.20 GiB` |
| `LightVAE` decode Refined `768p` (EMA) | `0.26 s` | `2.65 / 1.77 GiB` | `4.20 GiB` |

- Overall single-GPU envelope fits comfortably within **96 GiB host RAM + 32 GiB VRAM** (`17.25 GiB` peak VRAM with BF16 `T5Gemma-9B`, or **`13.21 GiB`** NVML peak VRAM end-to-end with `T5Gemma-9B` NF4).
- Verified full CLI (`scripts/infer.py` + `configs/vidu_s3/inference_editing_pro_disk_stream.toml` + `--refine`) on a `33`-frame (`9`-chunk, `2` live FIFO KV-cache evictions) `384x384 -> 768x768 @ 24 fps` clip: **`238.1 s` total wall time**, **`13.21 GiB` peak VRAM** (NVML), **`87.21 GiB` peak VmHWM** (`0.24 s` warm `stream_disk` reload).

## Offline assets and licensing

All external components are loaded strictly offline (`local_files_only = true`). Place the downloaded checkpoints under `./models/vidu-s3/` (or override paths in `[model.params.family_params]`):

1. `editing-pro/backbone/quantized/` (`GensPI/Vidu-S3`, ~76.1 GiB W4A8 shards + `config.json`, `export_manifest.json`, `model.safetensors.index.json`)
2. `refiner/editing/quantized/` (`GensPI/Vidu-S3`, ~7.9 GiB INT8 G64/G128)
3. `lightvae/decoder.safetensors` (`GensPI/Vidu-S3`, ~0.26 GiB LightVAE 48-channel decoder)
4. `vae/Wan2.2_VAE.pth` (`Wan-AI/Wan2.2-TI2V-5B`, Apache-2.0 video encoder)
5. `text_encoder/` (`google/t5gemma-9b-9b-prefixlm-it`, encoder-only shards 1-4 + tokenizer, ~17.3 GiB)

### License notices

- **Vidu-S3 weights (`GensPI/Vidu-S3`):** distributed under the Vidu S3 Community Model License Agreement, which includes Excluded Territories (**EU, UK, US, South Korea**) and redistribution terms. Mirai does not ship or redistribute Vidu-S3 weights or source files.
- **T5Gemma (`google/t5gemma-9b-9b-prefixlm-it`):** subject to Gemma Terms of Use.
- **Wan2.2 VAE (`Wan-AI/Wan2.2-TI2V-5B`):** Apache-2.0.

## Profiles

- **NVMe disk-streaming (96 GiB RAM, 16-32 GiB VRAM, NF4 text encoder):** [`configs/vidu_s3/inference_editing_pro_disk_stream.toml`](../configs/vidu_s3/inference_editing_pro_disk_stream.toml)
- **RAM block-swap (128+ GiB RAM, 24-32 GiB VRAM):** [`configs/vidu_s3/inference_editing_pro_offload.toml`](../configs/vidu_s3/inference_editing_pro_offload.toml)

```bash
python scripts/infer.py \
  --config configs/vidu_s3/inference_editing_pro_disk_stream.toml \
  --input-video source.mp4 \
  --reference-image ref1.png \
  --reference-image ref2.png \
  --prompt "Transform the scene into cel-shaded animation" \
  --refine
```

## Model-specific features

- **Vidu-S3 Editing-Pro native inference** — Native single-GPU `ViduS3Pipeline` and `ViduS3ModelFamilyProvider` (inference-only sparse-MoE `editing-pro` + `refiner/editing`).
