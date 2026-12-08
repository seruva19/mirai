# Vidu-S3 (`vidu-s3`)

Native single-GPU inference support for `GensPI/Vidu-S3` Editing-Pro (`125B` total / `16B` active sparse-MoE) and the `refiner/editing` (`6B` INT8) stage.

## Training

`vidu-s3` is an **inference-only** sparse-MoE family (`supports_training = false`). All training, dry-run, dataset caching, calibration, and loss-based evaluation entrypoints fail closed before loading weights. `ViduS3MoEBackbone` retains a differentiable `timestep_embed` for arbitrary `t in [0, 1]` and unsharded BF16 loading via TP4 de-sharding helpers.

## Inference

- **Task:** `video_to_video` with `denoising_strength = 1.0`, `cfg_scale = 1.0`, 2-step causal Euler (`1.0 -> 0.75 -> 0.0`), and `0..2` ordered `reference_images` (`--reference-image`).
- **Refiner (`--refine`):** 1-step `t = 0.5` `LatentUpscaler` (2x FP32 Conv3d) + 24-layer `GroupInt8Linear` (`G=64`) windowed refiner over `[previous_lr, current_lr]` with HR `reference_latent` conditioning.
- **Architecture provenance:** Clean-room Apache-2.0 implementation in [`mirai/core/models/vidu_s3/`](../mirai/core/models/vidu_s3/) following the tensor specification and `arXiv:2612.05429`. No upstream Vidu-S3 source code is vendored.

## Architecture summary

- **Backbone (`ViduS3MoEBackbone`):** 29 layers (`hidden_size = 4096`, `32` heads, `head_dim = 128`, `48` latent channels, `24 fps`). Layer `0` uses a dense GELU MLP (`24576`); layers `1..28` use sparse MoE (`256` experts, `top-8`, GELU, `expert_hidden_dim = 1920`); caption branches use `condition_ffn_hidden_size = 16320` and learned Q/K layer normalization. Supports single-GPU TP4 emulation (`[4, ...]` pre-sharded W4A8 planar K128 weights accumulated in FP32) or unsharded BF16 weights.
- **Refiner (`ViduS3EditingRefiner`):** 24 layers (`hidden_size = 4096`, `32` heads, `ffn_hidden_size = 10880`, `GroupInt8Linear` G=64) preceded by a 4-block, 256-channel FP32 `LatentUpscaler`.
- **Causal KV-cache (`ViduS3KVCache`):** `prefill_editing` pins static reference and caption KV states once; per-frame chunks commit clean `t = 0` KV states into `history` retaining `sink_frames = 1` pinned frame plus a FIFO sliding window of `cache_frames - sink_frames = 6` frames.
- **Codec status:** `Wan22VideoEncoder` and `LightVAEDecoder` validate checkpoint state dicts fail-closed; full real-checkpoint parity against published `Wan2.2_VAE.pth` and `lightvae/decoder.safetensors` weights requires GPU verification.

## Offline assets and licensing

All external components are loaded strictly offline (`local_files_only = true`). Place the downloaded checkpoints under `./models/vidu-s3/` (or override paths in `[model.params.family_params]`):

1. `editing-pro/backbone/quantized/` (`GensPI/Vidu-S3`, ~76.1 GiB W4A8 shards + `config.json`, `export_manifest.json`, `model.safetensors.index.json`)
2. `refiner/editing/quantized/` (`GensPI/Vidu-S3`, ~7.9 GiB INT8 G64)
3. `lightvae/decoder.safetensors` (`GensPI/Vidu-S3`, ~0.26 GiB LightVAE 48-channel decoder)
4. `vae/Wan2.2_VAE.pth` (`Wan-AI/Wan2.2-TI2V-5B`, Apache-2.0 video encoder)
5. `text_encoder/` (`google/t5gemma-9b-9b-prefixlm-it`, T5Gemma encoder + tokenizer)

### License notices

- **Vidu-S3 weights (`GensPI/Vidu-S3`):** distributed under the Vidu S3 Community Model License Agreement, which includes Excluded Territories (**EU, UK, US, South Korea**) and redistribution terms. Mirai does not ship or redistribute Vidu-S3 weights or source files.
- **T5Gemma (`google/t5gemma-9b-9b-prefixlm-it`):** subject to Gemma Terms of Use.
- **Wan2.2 VAE (`Wan-AI/Wan2.2-TI2V-5B`):** Apache-2.0.

## Profiles

- **RAM block-swap (128+ GiB RAM, 24-32 GiB VRAM):** [`configs/vidu_s3/inference_editing_pro_offload.toml`](../configs/vidu_s3/inference_editing_pro_offload.toml)

```bash
python scripts/infer.py \
  --config configs/vidu_s3/inference_editing_pro_offload.toml \
  --input-video source.mp4 \
  --reference-image ref1.png \
  --reference-image ref2.png \
  --prompt "Transform the scene into cel-shaded animation" \
  --refine
```

## Model-specific features

- **Vidu-S3 Editing-Pro native inference** — Native single-GPU `ViduS3Pipeline` and `ViduS3ModelFamilyProvider` (inference-only sparse-MoE `editing-pro` + `refiner/editing`).
