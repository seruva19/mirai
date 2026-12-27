# Vidu-S3

| Property | Value |
|---|---|
| **Model type** | `vidu-s3` |
| **Scale** | `125B` total / `16B` active sparse-MoE Editing-Pro + `6B` INT8 `refiner/editing` |
| **Supported tasks** | `video_to_video` (`0..2` ordered `--reference-image`, `--preserve-input-audio`), optional `--refine` |
| **Target VRAM / RAM (GiB)** | Direct-shard streaming for 24 / 64 and 32 / 96. Partial RAM swap for 80+ / 160+. |
| **Training** | Fail-closed by default; experimental opt-in QLoRA-W4A8 (`model.params.allow_distilled_training = true`) |

**On this page:**
[1. Download weights](#checkpoints-and-dependencies) ·
[2. Choose hardware](#configurations) ·
[3. Run inference](#inference) ·
[4. Train an adapter](#training) ·
[5. Speed tuning and troubleshooting](#speed-tuning-and-troubleshooting) ·
[6. Model-specific features](#model-specific-features) ·
[Architecture and tuning](#architecture-and-tuning)

---

## Checkpoints and dependencies

All external components load strictly offline (`local_files_only = true`).
Place checkpoints under `./models/vidu-s3/` or override paths under
`[model.params.family_params]`:

```text
./models/vidu-s3/
├── editing-pro/backbone/quantized/  # GensPI/Vidu-S3 W4A8 shards (~76.1 GiB) + config.json,
│                                    # export_manifest.json, model.safetensors.index.json
├── refiner/editing/quantized/       # GensPI/Vidu-S3 INT8 (G=64 / G=128) Editing Refiner (~7.9 GiB)
├── lightvae/
│   └── decoder.safetensors          # GensPI/Vidu-S3 pruned 48-ch LightVAE EMA decoder (~0.26 GiB)
├── vae/
│   └── Wan2.2_VAE.pth               # Wan-AI/Wan2.2-TI2V-5B video encoder (Apache-2.0)
└── text_encoder/                    # google/t5gemma-9b-9b-prefixlm-it encoder-only shards + tokenizer (~17.3 GiB)
```

Download sources:
- [GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3) (`editing-pro/backbone/quantized/`, `refiner/editing/quantized/`, `lightvae/decoder.safetensors`)
- [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) (`vae/Wan2.2_VAE.pth`)
- [google/t5gemma-9b-9b-prefixlm-it](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) (`text_encoder/`)

> [!IMPORTANT]
> **License notices:**
> - **Vidu-S3 weights (`GensPI/Vidu-S3`):** governed by the Vidu S3 Community
>   Model License Agreement, including Excluded Territories (**EU, UK, US,
>   South Korea**) and redistribution restrictions. Mirai does not ship or
>   redistribute Vidu-S3 weights or source files.
> - **T5Gemma (`google/t5gemma-9b-9b-prefixlm-it`):** governed by the Gemma
>   Terms of Use.
> - **Wan2.2 VAE (`Wan-AI/Wan2.2-TI2V-5B`):** Apache-2.0.

Before running offline, verify that each backbone shard listed in the index
is present alongside the export manifest. Check the decoder, VAE and tokenizer
paths separately and include the refiner weights for `--refine`.

---

## Configurations

**Measured hardware.** SM120 (`13.21 GiB` VRAM / `87.21 GiB` VmHWM, `384×384 → 768×768`); A100 `40 GB` / `83 GiB` RAM (`19.91 GiB` VRAM / `57.74 GiB` VmHWM inference `1664×960`, `15.90 GiB` VRAM / `70.63 GiB` VmHWM 29-layer QLoRA).

### Shipped profiles

Hardware targets list VRAM / host RAM in GiB. Measurements apply only to
the hardware and workloads described below.

> [!NOTE]
> Inference timings and VRAM below come from RTX PRO 6000 Blackwell (96 GiB).
> The separate 6B INT8 Refiner measured **0.58 s @ 8.17 GiB VRAM**.
> These measurements do not establish host RAM requirements or full video wall time.

| Profile | Mode | VRAM / RAM (GiB) | Residency & Precision | Highlights |
|---|---|---|---|---|
| [`inference_editing_pro_24gb_64gb_ram.toml`](../configs/vidu_s3/inference_editing_pro_24gb_64gb_ram.toml) | Inference (V2V) | 24 / 64 | W4A8, Direct-shard `stream_disk`, 29 synchronous swaps | NF4 text encoder, 8 GiB pinned cap. Start with 9 frames without `--refine`. The cap does not limit total RSS. **9.04 s @ 3.81 GiB VRAM** |
| [`inference_editing_pro_disk_stream_32gb_96gb_ram.toml`](../configs/vidu_s3/inference_editing_pro_disk_stream_32gb_96gb_ram.toml) | Inference (V2V) | 32 / 96 (16–32 GiB VRAM range). **Measured** on SM120 and A100 | W4A8, `stream_disk` + `stream_disk_direct_shards = true` | Direct-shard NVMe mmap (0 block copies) + NF4 T5Gemma staging. **10.66 s @ 6.50 GiB VRAM** |
| [`inference_editing_pro_80gb_fast.toml`](../configs/vidu_s3/inference_editing_pro_80gb_fast.toml) | Inference (V2V) | 80–96 / 160+ | W4A8, RAM `block_swap` | 7 asynchronous swaps leave 22 backbone blocks resident. **3.81 s @ 63.94 GiB VRAM** |
| [`train_qlora_w4a8_disk_stream_24gb_64gb_ram.toml`](../configs/vidu_s3/train_qlora_w4a8_disk_stream_24gb_64gb_ram.toml) | Training (Experimental) | 24 / 64 (unmeasured target) | W4A8, Direct-shard streaming | Rank-4 attention only, single-step grid loss. Host RSS depends on mapped pages. |
| [`train_qlora_w4a8_80gb_fast.toml`](../configs/vidu_s3/train_qlora_w4a8_80gb_fast.toml) | Training (Experimental) | 80–96 / 160+ (unmeasured target) | W4A8, 9 asynchronous RAM swaps | Rank-8 expert and router adapters, two-step Euler |
| [`train_qlora_w4a8_disk_stream_32gb_96gb_ram.toml`](../configs/vidu_s3/train_qlora_w4a8_disk_stream_32gb_96gb_ram.toml) | Training (Experimental) | 32 / 96. **Measured** on A100 `40 GB` / `83 GiB` RAM (`15.90 GiB` NVML VRAM, `70.63 GiB` VmHWM) | W4A8, `stream_disk` + `stream_disk_direct_shards = true` | Opt-in QLoRA-W4A8 (`allow_distilled_training = true`) with standard gradient checkpointing |

### How settings resolve

Setting `model.type = "vidu-s3"` loads the native Vidu-S3 provider and defaults
(`fps = 24.0`, `sink_frames = 1`, `cache_frames = 7`, `cfg_scale = 1.0`,
`steps = 2`, `scheduler = "euler"`).

---

## Inference

```bash
python scripts/infer.py \
  --config configs/vidu_s3/inference_editing_pro_disk_stream_32gb_96gb_ram.toml \
  --input-video source.mp4 \
  --reference-image ref1.png \
  --reference-image ref2.png \
  --prompt "Transform the scene into cel-shaded animation" \
  --refine
```

For a short run on the 24 / 64 target, use

```bash
python scripts/infer.py \
  --config configs/vidu_s3/inference_editing_pro_24gb_64gb_ram.toml \
  --input-video source.mp4 --frames 9 \
  --prompt "Turn the scene into a watercolor painting."
```

### Profile validation and optional inputs

Validate the profile before loading weights. For the adapter example, set
`ADAPTER` to a compatible checkpoint and match its training preset.

```bash
python scripts/infer.py --config configs/vidu_s3/inference_editing_pro_disk_stream_32gb_96gb_ram.toml --dry-run
python scripts/infer.py --config configs/vidu_s3/inference_editing_pro_disk_stream_32gb_96gb_ram.toml --input-video source.mp4 --adapter "$ADAPTER" --prompt "A sailboat at sunset." --out outputs/adapter.mp4
```

### Inference settings

- **Task & sampling:** `video_to_video` with `denoising_strength = 1.0`,
  `cfg_scale = 1.0`, fixed 2-pass causal Euler (`1.0 -> 0.75 -> 0.0`), and
  `0..2` ordered `reference_images` (`--reference-image`). Pass
  `--preserve-input-audio` (`inference.preserve_input_audio = true`) to remux
  the source audio track into the output video via `ffmpeg`.
- **Causal KV cache (`ViduS3KVCache`):** `prefill_editing` caches static
  reference and caption KV states once; per-frame chunks reuse source KV across
  Euler steps and retain `sink_frames = 1` pinned frame plus a FIFO sliding
  window of `cache_frames - sink_frames = 6` frames with dynamic window RoPE.
  Optional inference-only compression is controlled by
  `family_params.kv_cache_quantization` (`"disabled"` default, `"int8"`, or
  `"int4"`).
- **Refiner (`--refine`):** 1-step `t = 0.5` 4-block FP32 `LatentUpscaler`
  (2x Conv3d + 2D pixel-shuffle + bilinear skip) followed by the 24-layer
  `GroupInt8Linear` windowed refiner (`hidden_size = 4096`, `ffn_hidden_size = 10880`,
  SwiGLU `21760`) over `[previous_lr, current_lr]` with high-resolution
  reference conditioning.
- **Precision:** Supports single-GPU TP4-emulated planar K128 W4A8
  weights (FP32 accumulation across ranks), unsharded BF16 weights, or
  experimental frozen NVFP4 projections and grouped experts
  (`family_params.gemm_backend = "nvfp4"`). NVFP4 requires a separately
  converted NVFP4 backbone checkpoint (from a BF16 backbone via
  `quantize_vidu_s3_backbone_nvfp4` and `save_vidu_s3_checkpoint`); the
  published W4A8 checkpoint uses incompatible tensor keys.
- **Residency:** `memory.weight_residency_strategy = "stream_disk"` with
  `memory.stream_disk_direct_shards = true` streams read-only mmap slices
  directly from the published safetensors shards without duplicating per-block
  files on disk.

### Measured single-GPU inference envelopes

| Hardware | Workload | Timing & Throughput | Peak NVML VRAM | Peak Host VmHWM |
|---|---|---|---:|---:|
| **SM120** | `384×384 → 768×768 @ 24 fps`, `33` frames / `9` latent chunks, 2 live FIFO KV-cache evictions, `stream_disk`, NF4 `T5Gemma-9B`, `--refine` | `238.1 s` total (`14.5 s/chunk` Editing-Pro steady-state, `5.9 s/chunk` Refiner) | `13.21 GiB` | `87.21 GiB` |
| **A100-SXM4-40GB** / `83 GiB` RAM | `1664×960`, `9` frames, 2 reference images, `--preserve-input-audio`, `--refine`, `stream_disk_direct_shards = true` | 29-layer direct-shard mmap load `3.53 s` cold (`0.34 s` warm), `0` materialized `block_*.safetensors`; AAC audio preserved | `19.91 GiB` | `57.74 GiB` |

*Microbenchmark on A100-SXM4-40GB (`vidu_blocks.1`, `576` tokens, `256` routed
experts, `top-8`): zero-sync grouped Triton MoE fast path runs in `70.4 ms` vs
`779.5 ms` reference (`11.07x`, `max_abs = 1.5e-5` BF16; `x_qkv` `max_abs = 0.0`).*

---

## Training

### Prepare the dataset and cache

Set `model.params.allow_distilled_training = true`. Put target videos at the
top level of `dataset.path`. A target alone is an identity pair. Use a matching
`.txt` caption or a same-stem JSON sidecar such as `edit.json` for `edit.mp4`.

```json
{
  "captions": ["Replace the vase with <Image1> and the painting with <Image2>."],
  "source_video": "inputs/original.mp4",
  "reference_images": ["inputs/vase.png", "inputs/painting.png"]
}
```

Both media fields are optional. Paths resolve relative to the sidecar. Keep
auxiliary files in a subdirectory so the scanner only sees targets. Supply
0–2 images in prompt order and synchronized videos with matching frame counts
in the selected prefix. Use `dataset.clips_per_video = 1`. Without buckets,
the encoder reads up to 33 frames and rounds spatial dimensions down to
multiples of 16 (minimum 16). With buckets it selects the configured grid.
The last frame repeats as needed to reach a length of `4k+1`. All images
use the target resolution. Batch records with matching latent grids together.

```bash
python scripts/cache.py --config configs/vidu_s3/train_qlora_w4a8_disk_stream_32gb_96gb_ram.toml
```

Caching uses local Wan2.2 and T5Gemma assets in separate GPU stages and
honors `inference.text_encoder_weight_quantization` or its family override.
A per-sample `.pt` can contain a floating `[48,T,H,W]` latent or a mapping
with `latent` (also `latents` or `target_latents`), optional `source_latents`,
`reference_latents` shaped `[R,48,1,H,W]`, and `text_embed` shaped `[S,3584]`.
Include embeddings to bypass text encoding. Training reads the resulting
`dataset.cache_path` directly without loading the VAE or text encoder.

For an experimental comparison, train all three objectives on the same
registered split with fixed adapter settings and seeds. Compare held-out
two-step editing results, step latency and peak device and host memory across
clip lengths. Use `tests/test_vidu_s3_qlora.py` for the CPU contracts and
`tests/test_vidu_s3_ops_fastpath.py` for CUDA rotary gradient parity.

### Validate, launch and resume

Set `model.path`, `dataset.path` and `logging.output_dir` for your run.
For the resume command, set `CHECKPOINT` to a saved training checkpoint.

> [!WARNING]
> By default, `vidu-s3` fails closed for training (`supports_training = false`)
> because the publicly released Editing-Pro weights are a 2-step distilled W4A8
> checkpoint without an undistilled `t in [0, 1]` base or teacher release. All
> training, dry-run, dataset caching, calibration, and loss-based evaluation
> entrypoints reject `vidu-s3` unless `model.params.allow_distilled_training = true`
> is explicitly set.

Experimental opt-in QLoRA-W4A8 adapter training (`configs/vidu_s3/train_qlora_w4a8_disk_stream_32gb_96gb_ram.toml`):

```bash
python scripts/train.py --config configs/vidu_s3/train_qlora_w4a8_disk_stream_32gb_96gb_ram.toml --dry-run
python scripts/train.py --config configs/vidu_s3/train_qlora_w4a8_disk_stream_32gb_96gb_ram.toml
python scripts/train.py --config configs/vidu_s3/train_qlora_w4a8_disk_stream_32gb_96gb_ram.toml --resume "$CHECKPOINT"
```

- **Objectives (`model.params.vidu_s3_training_objective`):**
  - `euler_2step` *(default)*: differentiable 2-step causal Euler rollout
    (`1.0 -> 0.75 -> 0.0`) in latent space.
  - `grid_velocity_1step`: single-step velocity loss on the distilled timestep
    grid `t in {1.0, 0.75}`.
  - `causal_single_chunk` samples a shared latent frame index uniformly per
    training batch and cycles indices during evaluation. Each preceding frame
    uses the clean target mixed with Gaussian noise at 0.75 and the aligned
    source. The inference KV commit and eviction rules apply. This is teacher
    forcing, so the prefix can differ from a generated trajectory. Only the
    selected frame contributes velocity loss at 1.0 or 0.75. Its loss mask
    follows the slice. The differentiable frame count and KV window are bounded.
    Full input tensors still scale with clip length and prefill time with the
    sampled index. MaskDiT is available only for the grid objective.
  - All objectives retain gradients through ordered reference and caption
    projections. Mixed reference counts run per sample within the batch.
  - Supports paired `source_latents -> target_latents` batches as well as
    single-video caches (`source_latents = target_latents`).
- **Adapters & routing:** Attaches LoRA over frozen W4A8 projections with
  memory-safe on-the-fly active-expert dequantization in backward. Supports
  attention/dense projections, TP-factorized per-expert LoRA across the `256`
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

---

## Speed tuning and troubleshooting

| Symptom | What to check |
|---|---|
| Training rejected | Use a training profile with explicit distilled training consent and a matching cache. |
| High disk traffic | Use local NVMe for direct shards. Check host RSS and test nine frames before adding the Refiner. |
| Missing audio | Supply an input with an audio track and enable `--preserve-input-audio` with FFmpeg on PATH. |

## Model-specific features

- **Vidu-S3 Editing-Pro native inference** — Native single-GPU `ViduS3Pipeline`
  and `ViduS3ModelFamilyProvider` for Editing-Pro (`125B/16B` W4A8) and
  `refiner/editing` (`6B` INT8).
- **Vidu-S3 QLoRA-W4A8 adapter training** — Experimental opt-in LoRA training
  over the frozen W4A8 Editing-Pro backbone, disabled unless
  `model.params.allow_distilled_training = true`.

---

## Architecture and tuning

Native single-GPU integration for
[GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3) Editing-Pro (`125B`
total / `16B` active sparse-MoE) and the `refiner/editing` (`6B` INT8) stage.
All modules in [`mirai/core/models/vidu_s3/`](../mirai/core/models/vidu_s3/)
are a clean-room Apache-2.0 implementation following the published tensor
specification and `arXiv:2612.05429`, with no vendored upstream Vidu-S3 source
and no Diffusers dependency.

### Backbone

29-layer multimodal DiT (`hidden_size = 4096`, `32` attention heads, `head_dim = 128`, `48` latent channels, `patch_size = (1, 1, 1)`, `24` fps): dense GELU FFN (`24576`) on layer `0` + top-8 routed `256`-expert sparse-MoE layers `1–28` (`expert_hidden_dim = 1920`, padded to `512` per TP4 rank in W4A8), 4-chunk tanh AdaMod with sandwich RMSNorm, per-axis 3D video RoPE `(32, 48, 48)` (base `256.0`) + segment RoPE.

### Residency tuning

Host-RAM `block_swap` without disk streaming on a 24–32 GiB GPU targets
128+ GiB of RAM (unmeasured target). The 80+ / 160+ profiles keep more blocks
resident. For short 24 / 64 trials, use direct-shard streaming.
