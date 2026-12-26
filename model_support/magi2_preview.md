# MAGI-2 Preview

| Property | Value |
|---|---|
| **Model type / variant** | `magi2-preview` (`magi2-preview-114b-a6b`) |
| **Scale** | `114B` total / `6B` active parameters per token |
| **Supported tasks** | Text-to-Video (`text_to_video`), First-Frame Image-to-Video (`image_to_video`), optional `1920×1088` Refiner (`--refine`) |
| **Target VRAM / RAM (GiB)** | Packed NF4 disk streaming for 24 / 64, NF4 RAM swap or NVFP4 streaming for 32 / 96, resident NF4 for 80+ / 160+. |
| **Training** | LoRA-only (`adapter.type = "lora"`: `attn_only`, `attn_router`, `attn_router_routed_experts`); experimental PERFT-E extension and routed-expert ESFT selection |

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

### Dependencies

Standard Mirai requirements cover core MAGI-2 execution (`tqdm`, `scipy`,
`pydantic-settings`, `unfoldNd`, `einops`, pinned `transformers`,
`bitsandbytes`). Note the following platform and optional packages:

- **Triton:** PyPI Triton is Linux-only; Windows users require a manual Triton
  build.
- **`accelerate`:** Included in `pyproject.toml` for
  Transformers device-mapped quantized Qwen3.5 loading
  (`inference.text_encoder_weight_quantization = "int8"` or `"nf4"`).
- **Attention backends (optional):** Upstream `MagiAttention`, `MagiCompiler`,
  and `FlashAttention` are optional. Preview training uses differentiable
  Torch/FlexAttention; Refiner prefers `MagiAttention` if installed and falls
  back to portable FlexAttention. Distributed `MagiAttention` is never required.

### Checkpoint layout

`scripts/download.py` has no MAGI-2 preset. Download the
[sand-ai/MAGI-2-preview](https://huggingface.co/sand-ai/MAGI-2-preview) snapshot
locally and set `model.path` to the snapshot root (or directly to `preview/`):

```text
./models/MAGI-2-preview/
├── preview/                       # model.safetensors.index.json + shards (~228 GB BF16, validated before run)
├── text_encoder/                  # Qwen3.5 (used for both inference and training cache)
├── vae/
│   └── Wan2.2_VAE.pth             # Wan2.2 48-channel video VAE (training cache and I2V reference)
├── turbo_vae/
│   ├── TurboV3-Wan22-TinyShallow_7_7.json
│   └── checkpoint.ckpt
└── refiner/                       # Optional: model.safetensors.index.json + shards (validated only on --refine;
                                   # vendored architecture source: magi2_refiner.json)
```

Review the snapshot and component licenses before use. To fetch the full
snapshot with the Hugging Face CLI, run

```bash
hf download sand-ai/MAGI-2-preview --local-dir ./models/MAGI-2-preview
```

Check that every shard named in the preview index is present. Repeat for
the refiner index if you use `--refine`.

---

## Configurations

**Measured hardware.** H100 `80 GB` (native & `39–40%` allocator-capped `128 GiB` host / `32 GiB` device envelopes), RTX PRO 6000 Blackwell `96 GB`.

### Shipped profiles

Hardware targets list VRAM / host RAM in GiB. Measurements apply only to
the hardware and workloads described below.

| Profile | Mode | VRAM / RAM (GiB) | Residency & Precision | Highlights |
|---|---|---|---|---|
| [`inference_nvfp4_80gb_fast.toml`](../configs/magi2_preview/inference_nvfp4_80gb_fast.toml) | Inference (T2V) | 80–96 / 160+ | Resident NVFP4 | RTX PRO 6000 Blackwell (96 GiB), batched CFG, 57 frames at 256×448. **~4.45–5.11 s/it**, 71.04 GiB denoiser weights (56.95 experts + 14.09 other blocks). Allow extra VRAM for activations. |
| [`inference_nvfp4_pingpong_32gb_96gb_ram.toml`](../configs/magi2_preview/inference_nvfp4_pingpong_32gb_96gb_ram.toml) | Inference (T2V) | 32 / 96 | NVFP4 ping-pong, 5 resident layers | SM120, **6.542 s/step**, 29.06 / 30.53 GiB VRAM, 74.45 GiB RSS, cosine 0.9990, 99.81% of 96 GB full-VRAM speed. |
| [`inference_nvfp4_pingpong_24gb_96gb_ram.toml`](../configs/magi2_preview/inference_nvfp4_pingpong_24gb_96gb_ram.toml) | Inference (T2V) | 24 / 96 | NVFP4 ping-pong, 0 resident layers | SM120, **6.547 s/step**, 21.15 / 22.61 GiB VRAM, 84.23 GiB RSS, cosine 0.9990, 99.74% of 96 GB full-VRAM speed. |
| [`inference_nvfp4_pingpong_24gb_64gb_ram.toml`](../configs/magi2_preview/inference_nvfp4_pingpong_24gb_64gb_ram.toml) | Inference (T2V) | 24 / 64 (unmeasured target) | NVFP4 ping-pong, 12 pinned host layers | NVMe to pinned RAM to VRAM. Target RSS ≤56 GiB. |
| [`inference_nvfp4_disk_stream_32gb_96gb_ram.toml`](../configs/magi2_preview/inference_nvfp4_disk_stream_32gb_96gb_ram.toml) | Inference (T2V) | 32 / 96 (unmeasured target) | NVFP4 direct I/O, 44 GiB cache | 10 resident layers, staged INT8 text encoder. |
| [`inference_nvfp4_disk_stream_24gb_64gb_ram.toml`](../configs/magi2_preview/inference_nvfp4_disk_stream_24gb_64gb_ram.toml) | Inference (T2V) | 24 / 64 (unmeasured target) | NVFP4 direct I/O, 32 GiB cache | 5 resident layers. |
| [`train_nvfp4_pingpong_32gb_96gb_ram.toml`](../configs/magi2_preview/train_nvfp4_pingpong_32gb_96gb_ram.toml) | Training | 32 / 96 | NVFP4 ping-pong, 7 resident layers | SM120, **5.29 s/step** steady (256×448×17, LoRA r=16, `adamw_8bit_sr`), 27.91 / 28.58 GiB VRAM, 59.3 / 70.5 GiB RSS. Block staging cap excludes the pinned NVFP4 suffix. |
| [`inference_nf4_disk_stream_24gb_64gb_ram.toml`](../configs/magi2_preview/inference_nf4_disk_stream_24gb_64gb_ram.toml) | Inference (T2V) | 24 / 64 (unmeasured target) | Packed NF4, 40 synchronous disk swaps | Matching NF4 artifact at `memory.frozen_weight_packed_state_path`, 12 GiB cache, 256×448×17 |
| [`inference_nf4_80gb_fast.toml`](../configs/magi2_preview/inference_nf4_80gb_fast.toml) | Inference (T2V) | 80–96 / 160+ (unmeasured target) | Resident NF4 | Staged NF4 text encoder |
| [`inference_offload_32gb_96gb_ram.toml`](../configs/magi2_preview/inference_offload_32gb_96gb_ram.toml) | Inference (T2V) | 32 / 96 (unmeasured target) | On-load NF4, `block_swap` (`blocks_to_swap = 40`, `async`), chunk `512` | `flex`, staged INT8 Qwen3.5, `minimum_system_memory_gib = 12.0` reserve, `max_pinned_host_gib = 4.0` cap |
| [`inference_nf4.toml`](../configs/magi2_preview/inference_nf4.toml) | Inference (T2V) | 32 / 96 (unmeasured target) | On-load NF4, `block_swap`, chunk `256` | Triton SwiGLU7, staged NF4 Qwen3.5, `minimum_system_memory_gib = 12.0` reserve |
| [`inference_i2v_nf4.toml`](../configs/magi2_preview/inference_i2v_nf4.toml) | Inference (I2V) | 32 / 96 (unmeasured target) | On-load NF4, `block_swap` | `inference.task = "image_to_video"`, staged NF4 Qwen3.5 + Wan2.2 reference conditioning |
| [`inference_offload.toml`](../configs/magi2_preview/inference_offload.toml) | Inference (T2V) | Target 80–96 GiB VRAM / 384 GiB free RAM reserve plus model and runtime allocations (unmeasured target) | BF16, `block_swap` (`blocks_to_swap = 40`) | Batched CFG, non-resident text encoder and VAE, `minimum_system_memory_gib = 384.0` reserve |
| [`train_nf4_disk_stream_24gb_64gb_ram.toml`](../configs/magi2_preview/train_nf4_disk_stream_24gb_64gb_ram.toml) | Training | 24 / 64 (unmeasured target) | Packed NF4, 40 synchronous disk swaps | Matching NF4 artifact at `memory.frozen_weight_packed_state_path`, 12 GiB cache, 256×448×17 |
| [`train_offload_32gb_96gb_ram.toml`](../configs/magi2_preview/train_offload_32gb_96gb_ram.toml) | Training | 32 / 96 (unmeasured target) | On-load NF4, `block_swap` (`blocks_to_swap = 31`), chunk `512` | `flex`, `segmented_recompute`, Triton SwiGLU7, `max_pinned_host_gib = 4.0` cap |
| [`train_nf4_80gb_fast.toml`](../configs/magi2_preview/train_nf4_80gb_fast.toml) | Training | 80–96 / 160+ (unmeasured target) | Resident NF4, chunk `256` | Rank-16 `attn_router` LoRA, `minimum_system_memory_gib = 12.0` reserve, `max_pinned_host_gib = 16.0` cap |
| [`train_offload.toml`](../configs/magi2_preview/train_offload.toml) | Training | Target 80–96 GiB VRAM / 384 GiB free RAM reserve plus model and runtime allocations (unmeasured target) | BF16, `block_swap` (`blocks_to_swap = 40`) | `256×448×17` training / `121`-frame preview, `minimum_system_memory_gib = 384.0` reserve |

### How settings resolve

Setting `model.type = "magi2-preview"` resolves configuration in three layers:

1. [`mirai/config/defaults/magi2_preview.toml`](../mirai/config/defaults/magi2_preview.toml)
   (`variant = "magi2-preview-114b-a6b"`, `strict_native_assets = true`,
   `flow_shift = 7.0`, `family_params.audio_tokens = -1`).
2. [`mirai/config/presets/magi2_preview_offload.toml`](../mirai/config/presets/magi2_preview_offload.toml)
   — inherited by all shipped profiles (BF16, `gradient_checkpointing = "standard"`,
   `blocks_to_swap = 40`, `block_swap_mode = "async"`, prefetch depth `1`,
   rank-8 `attn_router` LoRA, `minimum_system_memory_gib = 384.0`,
   `max_pinned_host_gib = 224.0`).
3. Your chosen profile and user overrides.

> [!NOTE]
> NVFP4 profiles need a matching artifact at `memory.frozen_weight_packed_state_path`.
> A separate 40-block NVFP4 streaming run used Linux [`io_uring`](#disk-streaming-hybrid-execution-and-runtime-optimizations),
> a 24 GiB cache and staged INT8 text encoding. SM120 peaked at 25.82 GiB VRAM
> and 59.08 GiB host RSS (448×256, 12 steps), with visual parity against BF16
> text encoding and a 64 GiB cache. The direct I/O profiles use different budgets.

### Host-RAM and block-swap planning

The 32 / 96 NF4 block-swap profiles are unmeasured targets with a 12 GiB
free RAM reserve and a reduced 4 GiB pinned memory cap. The 40-block
inference run on a 128 GiB host with a 48 GiB pinned cap reached 112.64 GiB
peak RSS. The 68 GiB estimate covers packed loading only. The pinned cap
does not bound pageable allocations or total RSS.

- `memory.weight_residency_strategy = "block_swap"` keeps immutable frozen
  blocks in host RAM and streams layers onto the GPU on demand; it never
  silently falls back to `"stream_disk"`.
- Pinned host memory is capped at
  `min(free_ram - minimum_system_memory_gib, max_pinned_host_gib)`, with
  overflow placed in pageable host RAM without changing tensor values.
- `training.gradient_checkpointing` accepts only `"off"` or `"standard"` (a
  single whole-block recompute switch; `"selective"` and `"aggressive"` are
  rejected).
- Unified-memory hosts such as DGX Spark (`128 GiB` unified) require a custom
  measured residency budget because the block-swap profiles assume separate host
  and device memory pools.

---

## Inference

Inference uses the same native denoiser and residency path as training.
Defaults come from `ModelFamilyProvider.generation_defaults()` (`896×512`,
`249` frames, `100` Flow-UniPC steps, CFG `5.0`, vendored negative prompt);
explicit CLI flags override them. Set `model.path` in your chosen profile
before running.

### Quickstart commands

```bash
# Default shipped BF16 offload profile (uses generation_defaults)
python scripts/infer.py \
  --config configs/magi2_preview/inference_offload.toml \
  --prompt "A cinematic drone shot over a misty mountain ridge at sunrise." \
  --out outputs/clip.mp4

# 32 / 96 at 512x512x57
python scripts/infer.py \
  --config configs/magi2_preview/inference_offload_32gb_96gb_ram.toml \
  --prompt "A cinematic drone shot over a misty mountain ridge at sunrise." \
  --width 512 --height 512 --frames 57 --steps 5 \
  --out outputs/magi2_32gb.mp4

# First-frame Image-to-Video (bounded 256x448x57 workload)
python scripts/infer.py \
  --config configs/magi2_preview/inference_i2v_nf4.toml \
  --input-image first.png \
  --prompt "A red paper boat drifts gently across a pond." \
  --frames 57 --height 256 --width 448 \
  --out outputs/boat.mp4
```

### Profile validation and optional inputs

Validate the profile before loading weights. For the adapter example, set
`ADAPTER` to a compatible checkpoint and match its training preset.

```bash
python scripts/infer.py --config configs/magi2_preview/inference_offload.toml --dry-run
python scripts/infer.py --config configs/magi2_preview/inference_offload.toml --adapter "$ADAPTER" --prompt "A sailboat at sunset." --out outputs/adapter.mp4
```

### Inference settings

On the 32 / 96 NF4 offload profile, all 40 blocks stream asynchronously with 1-block
prefetch (`memory.block_swap_prefetch_depth = 1`), fused Triton SwiGLU7, and
staged INT8 Qwen3.5 (`inference.stage_text_encoder_before_denoiser = true`,
incompatible with `inference.keep_text_encoder_resident = true`;
`inference.keep_vae_resident = false`). On larger GPUs, reduce
`inference.blocks_to_swap` while retaining `block_swap_mode = "async"`,
`weight_residency_strategy = "block_swap"`, and
`memory.block_swap_prefetch_depth = 1`. Quantized Qwen3.5 conditioning is
explicitly lossy; measured embedding cosine similarity versus BF16 is
`0.99922` (INT8) and `0.99253` (NF4).

### First-frame I2V

First-frame conditioning (`inference.task = "image_to_video"`, `--input-image`,
following upstream commit
[`f68a0f9`](https://github.com/SandAI-org/MAGI-2-preview/commit/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61))
encodes a local image via `Wan2.2_VAE.pth` (`eager=True`, `ref_image_type`
`"original"` or `"square"`) plus a pooled Qwen3.5 `<Figure 1>` embedding,
labels the reference as the first frame in the positive prompt, and passes it
through the released CFG policy. External audio inputs are rejected.

> [!NOTE]
> The first decoded frame is **generated by the model**, not copied verbatim
> from `--input-image`. Both Wan2.2 and NF4 Qwen3.5 are staged before placing
> the block-swapped transformer; passing `--refine` reuses the sampled video
> and text embeddings.

For paired Text-to-Video and Image-to-Video benchmarking on one exclusive GPU
(after setting `model.path` in the NF4 profiles and supplying
`models/benchmark/first.png`), run:

```bash
python inference/bench.py \
  --matrix inference/magi2_preview/benchmark_i2v_a100.toml \
  --out outputs/bench/a100-40gb
```

Repeat on an 80 GB GPU with a separate `--out` directory. Each run appends to
`timings.jsonl` with GPU model, load/conditioning/denoise/decode times, peak
CUDA allocation and reservation, and peak host RSS.

### Generation length and output frame rate

MAGI-2 uses a 25 fps preview timeline with temporal stride 8
(`vae_stride = [8, 16, 16]`, `time_pos_fps = 3.125`). Requested preview frame
counts follow `8 * (T - 1) + 1`, with native horizon `T = 32` (`249` frames,
~10 s); `T > 32` belongs to refiner space and is rejected on preview. The
empirical preview generation envelope is `T = 8..32` (`57..249` frames).
Training caches accept any `8n + 1` length, while `logging.sample_frame_count`
must stay inside the preview generation envelope. Preview TurboVAE decodes at
half rate `4 * (T - 1) + 1` frames (`12.5 fps` writer default), while
`--refine` outputs full `25 fps`:

| Requested `--frames` | Latent `T` | Preview output (`12.5 fps` default) | Duration | Refiner output (`25 fps`) |
|---:|---:|---:|---:|---:|
| `57` | `8` | `29` frames | `2.3 s` | `57` frames |
| `121` | `16` | `61` frames | `4.9 s` | `121` frames |
| `249` | `32` | `125` frames | `10.0 s` | `249` frames |

### Measured single-GPU inference envelopes

#### H100 80 GB

Measured on PyTorch `2.9.1+cu128` (`pyproject.toml` pins `2.8.0`); numbers are
hardware- and workload-specific.

| Configuration | Shape & Steps | Denoise Time | Per Step | Peak Allocated VRAM | Peak Host RSS |
|---|---|---:|---:|---:|---:|
| Resident, native FA3 | `512×512×57`, 5 steps | `13.23 s` | `2.65 s/step` | `71,362 MiB` | — |
| 20-block async swap, native FA3 | `896×512×249`, 5 steps | `74.81 s` | `14.96 s/step` | `70,141 MiB` | `112.43 GiB` |
| 128/32 profile (40-block async, portable FlexAttention, 39% allocator cap) | `512×512×57`, 5 steps | `20.82 s` | `4.16 s/step` | `26,368 MiB` | `112.64 GiB` |

#### NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, `sm_120`)

Measured via `inference/bench.py` at commit `73854b9` on PyTorch `2.14.1+cu130`,
Triton `3.8.0`, FlashInfer `0.7.6.post1`, and `bitsandbytes 0.49.2` with
resident NF4 packed experts and FlexAttention (first-run denoise includes
compile overhead):

| Workload | Shape & Steps | Denoise Time | Decode Time | Peak Allocated VRAM | Peak Host RSS |
|---|---|---:|---:|---:|---:|
| Resident NF4, FlexAttention (Text-to-Video) | `512×512×57`, 5 steps | `29.01 s` | `6.45 s` | `78,904 MiB` | `111.26 GiB` |
| Resident NF4, FlexAttention + Triton router (Text-to-Video) | `512×512×57`, 5 steps | `27.09 s` | `3.81 s` | `78,904 MiB` | `109.01 GiB` |
| Resident NF4, FlexAttention (Text-to-Video) | `256×448×57`, 6 steps | `27.67 s` | `6.23 s` | `77,272 MiB` | `109.78 GiB` |
| Resident NF4, FlexAttention (First-frame I2V) | `256×448×57`, 6 steps | `28.02 s` | `6.32 s` | `77,432 MiB` | `108.15 GiB` |

Also verified end-to-end on the same Blackwell commit and stack: experimental
BASA + branch cache + Triton router (`256×448×57`, 6 steps, `23 s` denoise),
30-layer Refiner both eager and `refiner_cuda_graph = "resident"`, and
experimental RhymeFlow Euler (`0.5`). Full-transformer `sampler_graph = "required"`
rejects NF4 and targets the fused `fp4`/`gguf`/`int4` families instead.

### Solvers, CFG, attention, and caching

- **Solvers & CFG:** Native Flow-UniPC (`logging.sample_solver = "unipc"` /
  `--scheduler unipc`). `inference.cfg_mode` supports `"batched"` (`B = 2`) and
  experimental `"paired"` (two `B = 1` branches per layer sharing one residency
  pass). `inference.cfg_interval`, `inference.uncond_reuse_stride`, and
  `"paired"` require `inference.expert_feature_cache = "off"`.
- **Cache compatibility:** `inference.expert_feature_cache` requires `memory.moe_kernel_backend = "grouped"`.
  `inference.diffusion_cache_threshold > 0` reuses whole branch predictions
  within the drift bound.
- **Experimental RhymeFlow**
  (`inference.rhymeflow_keyframe_density < 1.0`) uses Euler with
  `cfg_mode = "batched"` and `sampler_graph = "off"`.
- **Attention & sparse modes:** `model.attention_backend` supports `auto`
  (Hopper FA3 with local sink correction when installed, else portable
  FlexAttention), `flex` (sink-aware trainable backward), experimental `flash4`
  (packed FA4 with LSE), experimental `sage2` (inference-only packed
  SageAttention-2 with natural-log LSE sink correction, `softcap <= 0`), and
  experimental low-bit inference backends `vc_fp8*`, `mx_fp4*`, `qk4v8_mpfa*`
  (rejects `sage`, `open_vc`, `flashinfer_nvfp4_sm120`, and VSQA).
- **Experimental sparse attention:** `sparse_attention_mode`
  (`basa`, `ab_sparse`, `hva`, `spade`) requires `cfg_mode = "batched"`,
  `attention_backend = "auto"`, and `sampler_graph = "off"`;
  `sparse_attention_mode = "basa"` rejects `--refine`.
- **Prompt rewriter & audio ablation:** Structured prompt rewriting
  (`inference.prompt_rewriter = "magi2_structured"`) calls an OpenAI-compatible
  chat endpoint configured via `MIRAI_MAGI2_REWRITER_BASE_URL` and
  `MIRAI_MAGI2_REWRITER_MODEL` (optional: `MIRAI_MAGI2_REWRITER_API_KEY`,
  `MIRAI_MAGI2_REWRITER_CACHE_DIR`). Compare automatic versus zero Gaussian
  audio tokens with:
  ```bash
  python -m mirai.core.models.magi2_preview.audio_ab \
    --config configs/magi2_preview/inference_offload.toml \
    --output audio-ab --prompt "A kite over the sea" --seed 17 --seed 23
  ```

### Refiner stage

The Refiner (`--refine`, default-off) is a separate 30-layer dense transformer
(`refiner/`, no routed experts) operating on a finished preview latent at
`25 fps` (`8 * (T - 1) + 1` output frames, zero audio tokens via the
`magi2_refiner_audio_noise_scale = -1` sentinel). Both `refiner/` and refiner
flags are validated before base denoise starts.

**Processing stages:**
1. Trilinear latent upsampling (`align_corners=True`) from `[48, T, H, W]` to
   `[48, 2T - 1, H', W']` (default `1920×1088`).
2. Single variance-preserving corruption `x * sigma + n * sqrt(1 - sigma^2)` at
   a fixed zero-terminal-SNR index.
3. Short Flow-UniPC pass with conditional and unconditional branches executed
   as two `B = 1` forwards sharing each staged layer.
4. TurboVAE decode (`magi2_refiner_vae_stride = [4, 16, 16]`) with
   geometry-bounded temporal chunking (`7/7` preview or `2/2` at 1088p;
   override via `family_params.vae_decode_chunk_size`, plus experimental CPU
   spatial tiling via `family_params.vae_decode_tile_size` and
   `family_params.vae_decode_tile_overlap`).

> [!WARNING]
> **VRAM requirement:** Preview releases off device before the Refiner
> allocates, yet full `1920×1088` (`63×68×120` latents) exceeds `32 GiB` VRAM
> (`7.85 GiB` attention output workspace + `19.43 GiB` live tensors). On a
> `32 GiB` GPU, reduce `--refiner-height` and `--refiner-width` to multiples
> of `16`. To refine at full `1920×1088`, move the saved preview latent to a
> GPU with sufficient VRAM (such as an `80 GiB` H100) and run
> `--decode-latent ... --refine` there.

```bash
# Single-process Preview + Refiner (requires adequate VRAM for 1920x1088, or lower --refiner-height/--refiner-width)
python scripts/infer.py --config configs/magi2_preview/inference_offload.toml \
  --refine --prompt "..." --out outputs/clip.mp4

# Two-process / cross-hardware boundary via saved preview latent
python scripts/infer.py --config configs/magi2_preview/inference_offload.toml \
  --prompt "..." --out outputs/preview.mp4
python scripts/infer.py --config configs/magi2_preview/inference_offload.toml \
  --decode-latent outputs/preview.pt --refine --prompt "..." --out outputs/refined.mp4
```

- **Measured H100 `80 GiB` 1088p envelope:** warm paired CFG
  `55.33–58.94 s/step` (vs `71.47 s` separate), strict-shard validation
  `71.04 s` (`62,266 MiB` VRAM, `425.71 GiB` RSS), 5-step refine `324.76 s`
  (`65,315 MiB` VRAM).
- **Refiner CUDA graph (experimental):** `family_params.refiner_cuda_graph`
  (`off` / `resident` / `staged`) captures per-branch `B = 1` transformer
  compute; requires `family_params.refiner_weight_quantization = "none"` and no
  refiner block swap. Set `MIRAI_MAGI2_REFINER_FIXED_ATTENTION=1` for
  fixed-range attention capture.

| Refiner CLI flag | Behavior & Defaults |
|---|---|
| `--refine` | Enables second-stage Refiner pass after Preview sampling (default-off). |
| `--refiner-steps`, `--refiner-cfg`, `--refiner-shift` | Use the released Refiner profile when unset (`--refiner-shift` falls back to preview `shift`). |
| `--refiner-scheduler` | Accepts `unipc` only; other solvers are rejected. |
| `--refiner-height`, `--refiner-width` | Default `1088` / `1920`; must be multiples of `16`. |
| `--decode-latent <path>` | Runs Refiner / decode from a saved preview `.pt` latent. |

*`--refiner-t-thresh` and `--refiner-sigma-tail-steps` are rejected because
Refiner uses single table-index re-noising.*

---

## Training

### Prepare the dataset and cache

Pair each video with a UTF-8 caption using the same stem, for example
`data/videos/boat.mp4` and `data/videos/boat.txt`. Use raw captions, `8n + 1` frames and spatial dimensions divisible by 16.

To build the cache explicitly with the training profile, run

```bash
python scripts/cache.py --config configs/magi2_preview/train_offload.toml
```

### Validate, launch and resume

Set `model.path`, `dataset.path` and `logging.output_dir` for your run.
For the resume command, set `CHECKPOINT` to a saved training checkpoint.

The commands below use BF16 offload. For NF4, substitute the matching
[shipped profile](#shipped-profiles) in all three commands.

```bash
# 1. Dry-run validation
python scripts/train.py --config configs/magi2_preview/train_offload.toml --dry-run

# 2. Launch training
python scripts/train.py --config configs/magi2_preview/train_offload.toml

# 3. Resume from checkpoint
python scripts/train.py --config configs/magi2_preview/train_offload.toml \
  --resume "$CHECKPOINT"

# Optional (experimental): calibrate clip/timestep routing batches for T2V flow matching,
# then set training.routing_batch_profile = "routes.json"
python -m scripts.tools.calibrate_routing_batches \
  --config configs/magi2_preview/train_offload_32gb_96gb_ram.toml --output routes.json \
  --max-samples 256 --cache-experts 128 --timestep-bins 8
```

### Adapters, compilation, and native dataset caching

- **LoRA (`adapter.type = "lora"`, `adapter.rank > 0`):** Base weights stay
  frozen and only LoRA factors are saved (`rank_dropout` and
  `lora_parameter_dropout` are rejected).
  - `attn_only` *(default target)*: `.attention.linear_qkv`,
    `.attention.linear_proj`.
  - `attn_router` *(used at rank 8 by the shipped offload preset)*: adds
    `.mlp.moe_mlp.gate`. Because MAGI-2 has no native balance or z-loss,
    monitor router training with `model.params.moe_routing_health = true`.
  - `attn_router_routed_experts`: adds individual expert projections; requires
    uniform packed experts, `memory.moe_kernel_backend = "grouped"`,
    `memory.moe_routed_gemm = "disabled"`, `family_params.expert_cpu_max_tokens = 0`,
    and is compatible with `family_params.expert_int8_checkpoint`. Supports
    `adapter.expert_selection = "routing_topk"`,
    `adapter.sparse_expert_export = true`, and
    `family_params.expert_compact_lora = true` (compacts selected rows before
    optimizer construction). `"esft_gate"` and `"esft_token"` calibrate
    flattened head-local expert affinity from downstream samples, support LoRA
    only for this preset, and are rejected for presets without routed expert
    targets.
- **PERFT-E (experimental, default-off):** Parallel low-rank experts configured
  via `adapter.perft_e_enabled`, `adapter.perft_e_experts`,
  `adapter.perft_e_top_k`, and `adapter.perft_e_rank`. The adapter-owned router
  contribution is added at each multi-head MoE boundary, trains with the other
  LoRA parameters, participates in `set_lora_scale`, is saved in adapter
  checkpoints, and is independent of target preset and packed/pruned expert
  host.
- **Regional compilation & SAGE:** `training.compile = true` with
  `compile_scope = "regional"` compiles 3 mHC regions per layer while leaving
  residency hooks, attention, and expert dispatch outside capture. Experimental
  SAGE CFG alignment (`Magi2SageRuntime`, see
  [`CONFIG_REFERENCE.md`](../CONFIG_REFERENCE.md)) supports `attn_only`,
  `attn_router`, and `attn_router_routed_experts` with frozen FP8, NVFP4 or NF4
  experts and explicit `bmm` or `torch_grouped` execution. SAGE supports
  standard checkpointing and host-backed `layer_pingpong` for packed expert
  LoRA. Disable compilation when using SAGE.
- **Native dataset caching:** Set `dataset.caption_format = "raw"`,
  `dataset.auto_preprocess_cache = true`, and
  `dataset.preprocess_raw_media_to_pt = true` for lazy Qwen3.5 prompt encoding
  and video-latent encoding via `vae/Wan2.2_VAE.pth`. Clips are trimmed to
  `8n + 1` frames across `dataset.frame_buckets` and spatial multiples of `16`;
  precomputed `.pt` latents have shape `[48, T, H, W]`.

### Measured single-GPU training envelopes

All measurements below use batch size `1`, rank-16 `attn_router` LoRA, BF16
compute, NF4 packed experts, and whole-block recomputation (H100 step times
report synchronized wall time excluding startup; hardware- and
workload-specific):

| Hardware & Stack | Workload & Residency | Step Time / Loss | Peak Allocated VRAM | Peak Reserved VRAM | Peak Process RSS |
|---|---|---|---:|---:|---:|
| **H100 80 GB** | `256×448×17`, 31 swapped blocks, 384-group dequant | `3.80 s` median | `29,421 MiB` | — | `69.84 GiB` |
| **H100 80 GB** (40% allocator cap) | `512×512×33` (`[48, 9, 32, 32]`), FlexAttention, 31 swap, 512-group dequant, `segmented_recompute`, Triton SwiGLU7 | `7.88 s` late median (steps 2–6) | `30,679 MiB` | — | `69.88 GiB` |
| **RTX PRO 6000 Blackwell Server Edition (96 GB, `sm_120`)** (`73854b9`, Torch `2.14.1+cu130`, Triton `3.8.0`, FlashInfer `0.7.6.post1`, `bitsandbytes 0.49.2`, `paged_adamw_8bit`) | `256×448×17`, 16 swapped blocks, 384-group dequant, `segmented_recompute`, Triton SwiGLU7, 5 steps (`skipped_steps = 0`) | Loss `0.694 → 0.321` | `45,814 MiB` | `48,284 MiB` | `68.16 GiB` |

*Direct-restore startup on H100 (`model.hash_snapshot_contents = false`; set
`true` for full bytewise hashing): `57.49 s` startup (`8.20 s` build/restore +
`2.98 s` adapter attach + `46.32 s` residency staging), `98.38 s` 1-step total.*

### Routing-collapse telemetry

Set `model.params.moe_routing_health = true` (default `false`) to enable
detached `no_grad` diagnostics across all `36 × 12 = 432` `(layer, head)`
routing surfaces (5 scalars reduced on device per surface, threshold at `1/5`
of the `1/256` uniform baseline, following
[arXiv:2605.19378](https://arxiv.org/abs/2605.19378)). Does not alter forward
outputs, eval, or inference; sets `emits_router_metrics = true` only when
enabled. Implementation:
[`routing_collapse.py`](../mirai/core/models/magi2_preview/routing_collapse.py)
and [`collapse.py`](../mirai/core/moe/monitoring/collapse.py).
`moe_expert_output_cossim` is unavailable because the tap observes selected
top-k indices rather than the full router score matrix; router-update underflow
uses the shared gradient-breakdown path.

<details>
<summary>Routing-collapse telemetry metrics lookup table</summary>

| Metric | Meaning |
|---|---|
| `moe_minority_expert_share` | Mean share of routed slots held by each router’s least-used expert |
| `moe_normalized_minority_share` | Share divided by `1 / num_experts`; `1.0` is balanced |
| `moe_dead_expert_fraction` | Mean fraction of experts receiving zero routed slots |
| `moe_underused_expert_fraction` | Mean fraction below the health baseline |
| `moe_collapsed_router_fraction` / `moe_collapsed_router_count` | Routers under baseline this step |
| `moe_worst_normalized_minority_share` | Worst router’s normalized minority share |
| `moe_max_collapse_duration` | Longest consecutive collapsed run, in steps |
| `moe_collapse_rebound_count` | Routers recovering above baseline after sustained collapse |
| `moe_collapse_plateau_fraction` | Collapsed routers whose share stopped moving over the window |
| `moe_deadlocked_layer_count*` / `moe_max_deadlock_duration*` | Shared dominant-side deadlock counters, including depth quartiles |

</details>

### Empty-prompt Qwen artifact

Optional standalone artifact storing the unquantized BF16 Qwen3.5 encoder’s
FP32 output for the literal empty string, along with token IDs, attention mask,
checksums, and text-encoder tree identity. It does **not** enable SAGE training
or change native CFG (ordinary unconditioned CFG uses zero text tokens).

<details>
<summary>Generate and verify the standalone empty-prompt Qwen artifact</summary>

```bash
python -m mirai.core.models.magi2_preview.empty_conditioning \
  --model-path /path/to/magi2-snapshot \
  --output /path/to/empty-qwen.safetensors --device cuda

python -c 'from mirai.core.models.magi2_preview.empty_conditioning import load_magi2_empty_conditioning; c = load_magi2_empty_conditioning("/path/to/empty-qwen.safetensors", model_path="/path/to/magi2-snapshot"); b = c.batch(2); print(b["magi2"].shape, b["text_mask"].shape)'
```

</details>

---

## Speed tuning and troubleshooting

| Symptom | What to check |
|---|---|
| BF16 fails the RAM check | Check the 384 GiB free reserve plus model allocations. Choose a packed profile if needed. |
| Packed state rejected | Match the quantization format and source checkpoint to the artifact before retrying. |
| Refiner exceeds VRAM | Lower both dimensions to multiples of 16 or refine a saved preview latent separately. |
| Slow first iteration | Time steady-state steps separately from compilation and text encoding. |

## Model-specific features

### Training, residency, and inference core

- **MAGI-2 Preview single-GPU adapter training** — Adapter-only LoRA
  optimization with native preview-transformer weights and gradients.
  [(repo)](https://github.com/SandAI-org/MAGI-2-preview)
- **Host-resident MAGI-2 block streaming** — Frozen blocks stream under the
  configured residency policy while adapters stay on device.
- **Intra-block routed expert offload** — `memory.block_swap_transfer_strategy = "routed_experts"`
  keeps attention and shared experts resident during async CUDA block swap
  (Refiner uses whole-block transfers).
- **Grouped MAGI-2 expert execution** — Evaluates the flattened `3072`-group
  head/expert axis without a per-expert Python loop.
- **Tiled MAGI-2 attention with sink gradients** — Optional dense base attention
  with bounded score tiles and probability recomputation in backward.
- **Trainable MAGI-2 attention** — `model.attention_backend = "flex"` provides
  sink-aware document-masked training with sink gradients.
  [(FlexAttention)](https://pytorch.org/blog/flexattention/)
- **MAGI-2 routing-collapse telemetry** — Opt-in detached per-step health
  diagnostics across all 432 `(layer, head)` routing surfaces.
- **Native MAGI-2 inference** — Native single-GPU sampling with Hopper FA3
  local sink correction or portable FlexAttention fallback.
- **Paired MAGI-2 Preview CFG** — Experimental per-layer `B=1` conditional and
  unconditional execution sharing one residency pass.
- **Native MAGI-2 refiner staging** — Optional full-rate temporal/spatial
  second stage with chunked single-GPU projections replacing 8-rank CP.
- **Native MAGI-2 refiner window attention** — Prefers `torch.ops.magi2` or
  single-GPU MagiAttention on Hopper and falls back to sparse FlexAttention
  range-union masks without materializing full 1080p masks.
  [(FlexAttention)](https://pytorch.org/blog/flexattention/)
- **Spatial TurboVAE decoding** — Experimental overlapping CPU latent tiles
  with weighted blending.
- **MAGI-2 local audio export** — Experimental joint MP4 and standalone PCM WAV decoding with a local Stable Audio VAE.
- **MAGI-2 audio-token ablation** — Paired seeded comparison (`audio_ab.py`) of
  automatic vs zero Gaussian audio-token counts.

### Packed storage, compression, and streaming

- **NF4-packed MAGI-2 routed experts** — On-load or directly restored NF4
  routed expert stores with segmented dequantization.
- **Additional MAGI-2 packed expert formats** — Experimental `gguf_iq1`,
  `gguf_iq2`, `gguf_iq3`, `gguf_iq4`, `fp8`, `nvfp4`, `mxfp4`, and `int4`
  routed expert storage.
- **Mixed MAGI-2 expert precision** — Per-group, per-projection packing from a
  lineage-bound v2 plan with optional block Hadamard rotation.
- **Fused GGUF IQ1 grouped expert projection** — Experimental default-off fused
  IQ1_M grouped projection for MAGI-2 packed experts.
- **Learned orthogonal expert quantization rotations** — Experimental
  artifact-bound SpinQuant-style rotations for MAGI-2 packed experts.
- **Packed MAGI-2 companion projections** — On-load `fp8` or `nf4` packing for
  attention, shared-expert, and dense MLP weights.
- **Packed MAGI-2 RMSNorm weights** — `int8` RMSNorm storage with per-modality
  FP32 scales reconstructed to FP32.
- **Packed MAGI-2 router weights** — `int8_per_channel` router storage
  reconstructed to FP32 while preserving router LoRA and bias buffers.
- **Packed MAGI-2 Refiner projections** — Experimental `fp8` or `nf4` Refiner
  linear weight storage decoded to BF16 on execution.
- **Packed routed expert LoRA** — `attn_router_routed_experts` on uniform
  packed experts with optional `routing_topk` selection, sparse export, and
  `expert_compact_lora`.
- **Head-local MAGI-2 expert pruning** — Experimental source-bound per-head
  pruning (AIMER, REAP, DIET) with dense-model adapter portability.
- **Head-local hierarchical expert merging** — Experimental per-head
  output-clustered expert merging with logical-to-physical routing aliases.
- **MAGI-2 shared-basis expert storage** — Factorized shared basis + expert
  coefficients reconstructed on demand by the grouped backend.
- **MAGI-2 mixture-basis expert storage** — Fitted gate/up mixture bases paired
  with packed down projections (`fp8` default).
- **Head-local expert working sets for packed streaming** — Seeded per-head
  training candidate subsets held across optimizer steps with optional anneal.
- **Hybrid CPU/CUDA packed expert execution** — Static token-threshold or
  roofline-scheduled CPU execution for low-token expert groups.
- **INT8 expert activation checkpointing** — Compresses segmented-recompute
  saved activations with optional pinned offload and LZ4 or bitpack coding.
- **Speculative expert prefetch** — Lookahead host-cache warming for upcoming
  expert layers via sampled residual routing.

- **MAGI-2 first-frame image conditioning** — Uses the released Preview reference-image path (`inference.task = "image_to_video"`).
- **Packed MAGI-2 grouped SwiGLU** — Experimental packed input gradients, segmented recompute, expert LoRA, native SM120 activation quantization, persistent GEMM warmup, and compute-island capture for supported packs.
- **Native MAGI-2 transformer graph sampling** — Explicit fixed-layout batched preview mode capturing the full transformer with staged packed experts (experimental).
- **Inference-decoupled MAGI-2 top-k** — Experimental inference-only execution/normalization top-k split with per-layer and timestep schedules, bounded expert-union telemetry, and fixed-graph rejection. Lowering `inference.moe_inference_topk` (for example `3` with `moe_inference_norm_topk = 6`) speeds up denoising (~1.55×) but noticeably blurs fine details; keep it opt-in rather than default.

---

## Architecture and tuning

Native single-GPU training and inference for
[sand-ai/MAGI-2-preview](https://huggingface.co/sand-ai/MAGI-2-preview) using
plain `torch.nn.Module` components in
[`mirai/vendors/magi2_preview`](../mirai/vendors/magi2_preview) (Diffusers is
not imported for loading or execution). Mirai overrides upstream distributed
defaults (`engine_config.cp_size = 8`, `engine_config.ep_size = 8` → `1`),
stages frozen blocks in host RAM and streams them onto one GPU on demand. Full
BF16 checkpoints (~228 GB) require large host RAM for uncompressed offload;
packing the routed expert stack (for example with NF4) reduces both storage and
host memory by ~4×.

### Backbone

40 layers (`hidden_size = 3072`, `head_dim = 128`): 4 dense + 36 multi-head sparse-MoE (`12 × 256` experts, `top-6`).

### Model-specific configuration

Only keys with MAGI-2-specific values or contracts are summarized here. Full
schemas and shared keys live in [`CONFIG_REFERENCE.md`](../CONFIG_REFERENCE.md).

| Key | MAGI-2 Preview values and behavior |
|---|---|
| `model.type` | `magi2-preview` (alias `magi-2-preview`). |
| `model.path` | Snapshot root (`preview/`, `text_encoder/`, `vae/`, `turbo_vae/`, optional `refiner/`) or `preview/` directly. |
| `model.attention_backend` | `auto`, `flex` (sink-aware training), experimental `flash4` (packed FA4 with LSE), experimental `sage2` (inference-only SageAttention-2 with LSE sink correction, `softcap <= 0`), or inference low-bit `vc_fp8*` / `mx_fp4*` / `qk4v8_mpfa*`. Rejects `sage`, `open_vc`, `flashinfer_nvfp4_sm120`, and VSQA. |
| `model.params.variant` | `magi2-preview-114b-a6b`. |
| `model.params.strict_native_assets` | Requires complete validated native assets (`true` in shipped preset). |
| `model.params.flow_shift` | Preset `7.0` (matches release `evaluation_config.shift`). |
| `model.params.moe_routing_health` | Enables the detached 432-surface routing-collapse tap (`false` default; gates `emits_router_metrics`). |
| `model.params.expert_precision_calibration` | `imatrix`, `alphaq`, or `contrast` for `calibrate_expert_precision.py`. |
| `family_params.config_path` / `refiner_config_path` | Optional JSON overrides for vendored `magi2_preview.json` / `magi2_refiner.json`. |
| `family_params.audio_tokens` | Integer Gaussian audio-track length. Default `-1` uses `8 × (latent_frames − 1) + 1`. Zero omits audio tokens and positive integers fix the length. |
| `family_params.companion_weight_quantization` | `none` (default), `fp8`, or `nf4` (CUDA + bitsandbytes) for attention, shared-expert, and dense MLP weights. |
| `family_params.norm_weight_quantization` | `none` (default) or `int8` for frozen RMSNorm weights. |
| `family_params.nf4_fuse_gate_up` | `true` exports v3 interleaved gate/up NF4 artifacts (loader also accepts v2). |
| `family_params.expert_nvfp4_native_layout` | `true` exports v9 contraction-major NVFP4 artifacts for `scaled_mm_fp4`. |
| `family_params.expert_fused_fp4` / `expert_fused_gguf` / `expert_fused_int4` | Experimental Triton fused-dequant grouped GEMMs (`nvfp4`/`mxfp4`, `gguf_iq2`/`iq3`/`iq4`, `int4`). |
| `family_params.expert_fused_nf4` | Experimental Triton grouped NF4 forward and dX with tile-local double dequantization. Requires standard autograd and nonpersistent execution. |
| `family_params.expert_fused_fp8` | Experimental Triton FP8 weight decoding inside grouped forward and dX projections. Uses FP16/BF16 inputs with FP32 accumulation. |
| `family_params.expert_persistent_packed` / `expert_packed_graph_cache_size` | Persistent Triton packed grid and resident power-of-two CUDA Graph cache (`0..8`; requires `full_dequant`, no block swap). |
| `family_params.sampler_graph` / `sampler_graph_pinned_gib` | Full-transformer batched preview CUDA graph (`off` / `required`) and host pinned snapshot budget (`<= max_pinned_host_gib`). |
| `family_params.paged_graph_input_workspace_pages` | Optional 64 KiB pages reserved inside the paged arena for contiguous graph inputs/intermediates (`0` default). |
| `family_params.expert_router_backend` | `torch` (default) or experimental `triton` for CUDA inference sigmoid routing. |
| `family_params.expert_contextual_lookahead` | Default false. Requires positive `memory.packed_stream_online_lookahead_rank`. On ordinary and layerwise training forwards, predict the next layer from up to 24 video, 4 audio and 4 text/time positions with clip timestep, modality and normalized grid coordinates. Alignment padding maps back to valid tokens. The probe uses a separate random generator and optimizer. Compare against residual-only probes on held-out clips. |
| `family_params.expert_pinned_staging_gib` / `expert_prefetch_lookahead` | Host-backed stream staging ring (`0..6` GiB) and lookahead depth (`0`, `1`, or `2`). |
| `family_params.expert_read_gap_bytes` | Experimental maximum gap per merged demand or speculative host read, integer `0..33554432` (default `0`, off). Requires host-backed packed `stream_disk` with a positive cache. Smaller gaps are prioritized. Extra data is capped per batch at 25% of missing bytes or 32 MiB, whichever is smaller, and is discarded unless `memory.packed_stream_share_host_runs=true` can admit the merged contiguous read as one shared slab (retaining gap rows until evicted). Start with request latency times sustained bytes/s. Compare `merged_read_requests_saved`, `merged_read_extra_bytes`, peak RAM and step time on the same route trace. |
| `family_params.expert_cpu_max_tokens` | Static token threshold (`0..10`) for hybrid CPU/CUDA packed execution (`0` disables; required for `roofline`). |
| `family_params.expert_int8_checkpoint*` | `expert_int8_checkpoint`, `_offload`, `_lz4`, `_bitpack` for INT8 segmented-recompute activation compression. |
| `family_params.expert_working_set_*` | `fraction`, `hold_steps` (`4`), `anneal_steps` (`0`) for head-local packed-stream training subsets. |
| `family_params.expert_ready_window` | Experimental, default `0` (off), or `2..32` nonempty segments. Requires cached host-backed packed streaming and uniform weights. Within each window, compute complete host-cache hits first and offer the oldest displaced read to the bounded warm-up queue. Output and input-gradient slices retain their original positions. Applies to segmented grouped projections and SwiGLU forward/recompute with multiple segments. Single-segment, fused packed kernels and routed Triton calls do not use this scheduler. Compare `ready_segment_bypasses` (absent at zero), wait time, physical reads and peak memory. A cache hit at planning time can be evicted before use. |
| `family_params.shared_expert_overlap` | Experimental, default false. In grouped packed streaming with positive `memory.packed_stream_prefetch_depth`, submit the first routed projection's fields and compute both shared branches before consuming them. Requires ordinary device execution without graph capture, expert feature caching, relay, or INT8 activation checkpoints. The earlier shared result can increase peak VRAM. |
| `family_params.expert_lora_overlap` | Default false. With routed expert LoRA, a packed range reader and positive `memory.packed_stream_prefetch_depth`, submit the active expert's frozen projection before computing its LoRA delta. The grouped path adds the delta after the base projection as usual. Compare transfer wait and peak memory with the same depth and this flag off. |
| `family_params.expert_lora_group_size` | Experimental, default `0` or `2..32` experts. Batch equal-length runs with matching active adapters in routed order, skipping empty groups without padding. Works with compact factors and prefetch overlap. The B projection adds directly to the base result via `baddbmm`. Check numerical differences for both LoRA factors, especially with BF16. Larger runs increase temporary activation memory. |
| `family_params.attention_tile_size` | Experimental, default `0`. Set `1..1024` for dense base attention with bounded score tiles and first-order backward. Requires auto attention and sampler graph off. Compare peak VRAM and step time with FlexAttention. `Magi2TiledAttentionBackend.estimate_traffic` reports logical K/V reads per forward or backward pass, the largest single score tile and saved FP32 output and normalization bytes. Actual peak memory includes multiple tiles and temporary buffers. |
| `family_params.expert_lora_fused_add` | Experimental, default `false`. Apply the LoRA B projection in the packed kernel for grouped runs with rank up to 256. Requires standard autograd and fused FP8, INT4, FP4 or GGUF. Check gradient differences and peak VRAM. |
| `family_params.expert_lora_padding_percent` | Experimental integer `0..100`, default `0`. Requires grouping when positive. Allow unequal lengths within a run by limiting extra adapter rows as a percentage of actual rows. Frozen projections remain unpadded. Check peak VRAM and step time before enabling. |
| `family_params.expert_compact_lora` | Compacts selected routed-expert LoRA rows before optimizer build (with `routing_topk` or ESFT + `sparse_expert_export`). |
| `family_params.expert_rotation_group_size` | `0` (off), `4`, `16`, `64`, or `256` for block Hadamard expert input rotation (v6 artifacts). |
| `family_params.expert_shared_basis_rank` / `expert_mixture_basis_*` | Shared-basis rank and mixture-basis (`rank`, `count`, `steps`, `down_format`) expert factorization. |
| `family_params.expert_pruning_plan_path` / `*_adapter_source_plan_path` / `expert_consolidation_plan_path` | Source-bound head-local pruning plan, dense-base adapter portability plan, and hierarchical merge plan. |
| `family_params.refiner_subfolder` | Snapshot subdirectory for refiner shards (`refiner` default; relative path only). |
| `family_params.refiner_attention_backend` | `auto` (`torch.ops.magi2` -> Hopper MagiAttention -> portable FlexAttention), `native_flex`, `vendor_eager`, or experimental `range_flash4` (packed FA4 with LSE, up to 16,384 K / 8,192 Q rows). |
| `family_params.refiner_query_chunk_size` | Experimental query chunk bound for `refiner_attention_backend = "native_flex"` (`0` default). |
| `family_params.refiner_head_chunk_size` | Experimental GQA head chunk width for refiner attention (`0` default; multiple of `num_heads_q // num_heads_kv`; incompatible with `refiner_cuda_graph`). |
| `family_params.refiner_cpu_activations` | Experimental host CPU staging for refiner Q/K/V/gate buffers and inactive paired-CFG branch states (`false` default; incompatible with `refiner_cuda_graph`). |
| `family_params.refiner_weight_quantization` | Experimental `none` (default), `fp8`, or `nf4` Refiner linear storage. |
| `family_params.refiner_block_swap_mode` | `sync` (default) or `async`, independent of `inference.block_swap_mode`. |
| `family_params.refiner_cuda_graph` | Experimental `off` (default), `resident`, or `staged` Refiner CUDA graph capture (`refiner_weight_quantization = "none"`, no refiner swap; pair with `MIRAI_MAGI2_REFINER_FIXED_ATTENTION=1`). |
| `family_params.vae_decode_chunk_size` / `vae_decode_tile_size` / `vae_decode_tile_overlap` | TurboVAE temporal window override (`0` auto: 7/7 preview, 2/2 1088p) and experimental spatial tile size (`0` off) / overlap (`4`). |
| `memory.frozen_weight_quantization` | `none`, `nf4`, `gguf_iq1`, `gguf_iq2`, `gguf_iq3`, `gguf_iq4`, `fp8`, `nvfp4`, `mxfp4`, or `int4`. |
| `memory.quantize_experts_on_load` | Packs routed experts shard by shard during load (also applies `memory.expert_precision_plan_path` when set). |
| `memory.moe_kernel_backend` | `auto`, `torch` (BF16 only; rejected when packed), or `grouped`. |
| `memory.moe_gemm_backend*` / `moe_routed_gemm` / `moe_activation_backend` / `moe_expert_autograd` | `auto`/`bmm`/`torch_grouped` (+ `scaled_mm_fp4` forward), `moe_routed_gemm` (`disabled`/`triton`), `moe_activation_backend` (`torch`/`triton` SwiGLU7), `moe_expert_autograd` (`standard`/`segmented_recompute`/`relay_per_expert`). |
| `memory.expert_weight_access` / `expert_dequant_chunk_size` | `auto`/`disabled`/`full_dequant`, `chunked_dequant` (positive chunk on flattened 3072 axis), or `active_group_dequant` (packed experts only). |
| `memory.unified_paged_vram_pool*` / `nvfp4_scale_rule` / `expert_transfer_profile_path` | Paged VRAM arena (`pool`, `pool_gib`, `direct_fp4`), NVFP4 scaling rule, and transfer profile artifact. |
| `adapter.type` / `adapter.target_preset` | `lora` only; `attn_only`, `attn_router`, or `attn_router_routed_experts`. |
| `dataset.caption_format` | `raw` (native Qwen3.5 cache encoding). |
| `training.gradient_checkpointing` / `training.routing_batch_profile` | `off` or `standard` (`selective`/`aggressive` rejected); optional clip/timestep routing profile JSON. |
| `inference.task` | `text_to_video` or `image_to_video` (`--input-image`; external audio rejected). |
| `inference.cfg_mode` / `cfg_interval` / `uncond_reuse_stride` / `diffusion_cache_threshold` | `batched` (`B=2`) or experimental `paired` (`B=1` per layer); CFG interval/reuse require `expert_feature_cache = "off"`. |
| `inference.moe_inference_topk` / `moe_inference_norm_topk` | Experimental decoupled inference top-k (`0` keeps checkpoint `top-6`); reducing `moe_inference_topk` (e.g. `3/6`) accelerates denoising (~1.55×) with visible blur, so leave disabled by default. |
| `inference.stage_text_encoder_before_denoiser` / `text_encoder_weight_quantization` | Sequential Qwen3.5 staging (`none`/`int8`/`nf4`; `int8`/`nf4` require `accelerate`; incompatible with `keep_text_encoder_resident = true`). |
| `inference.prompt_rewriter` | `none` (default) or `magi2_structured` (`MIRAI_MAGI2_REWRITER_*` env vars). |
| `inference.refiner_blocks_to_swap` | Independent refiner block-swap count (usable with paged base preview + `weight_residency_strategy = "block_swap"`). |
| `logging.sample_solver` / `--scheduler` | `unipc` (native Flow-UniPC; experimental RhymeFlow uses Euler). |

For multi-range misses, `expert_read_sparse` counts separate reads,
`expert_read_mixed` counts partially merged plans and `expert_read_full`
counts single spans covering all misses, excluding unused outer rows.
When average gap cost exceeds 87.5% of the saved request price, a switch
to more merging may wait for a second matching decision (`expert_read_held`).
Demand and speculative reads maintain separate histories per field. Each
decision uses current misses and respects the same byte limits.

### Architecture

Default architecture source:
[`mirai/vendors/magi2_preview/configs/magi2_preview.json`](../mirai/vendors/magi2_preview/configs/magi2_preview.json)
(override via `model.params.family_params.config_path`).

- **Layers:** 40 blocks (`hidden_size = 3072`, `head_dim = 128`) — dense
  multimodal blocks at indices `0, 1, 38, 39` and 36 multi-head sparse-MoE
  blocks at `2..37`.
- **Multi-head sparse MoE:** `12` independent routing heads × `256` experts per
  head (`top-6` per token), flattened into a `3072`-group axis
  (`head * num_experts + expert`). `d_head = 256`,
  `expert_intermediate_size = 1280` (`W_gate`/`W_up` `[3072, 256, 1280]`,
  `W_down` `[3072, 1280, 256]`, `swiglu7` gated-product combiner), plus
  `num_shared_experts = 2` always-on shared experts (global + modality-specific,
  intermediate `1280`).
- **Routing & residuals:** `sigmoid` logits with learned per-expert
  `router.expert_bias` shifting top-k selection only (aux-loss-free; no balance
  or z-loss); selected probabilities are L1-normalized (`route_norm = true`) ×
  `route_scale = 4.9`. Multi-stream hyper-connections (mHC: `num_stream = 4`,
  `alpha_init = 0.01`), `sink_token_num = 1`, per-head output gating
  (`attn_gating.enable = true`), softcapping disabled.

### Expert execution, packing, and streaming

#### Grouped BF16 and packed execution

- **`memory.moe_kernel_backend`:** `"auto"` or `"torch"` (default vendored
  reference BF16 loop) versus `"grouped"` (sorts routed tokens once, runs
  grouped GEMM on frozen `W_gate`/`W_up`/`W_down` with custom projection
  backward computing `dX` while routing, SwiGLU7, and weighted combine use
  native autograd). Packed experts have no dense projection weights, so `"auto"`
  resolves to `"grouped"` and explicit `"torch"` is rejected.
- **Grouped primitive dispatch:** `memory.moe_gemm_backend`,
  `memory.moe_gemm_backend_forward`, and `memory.moe_gemm_backend_dx` accept
  `"auto"`, `"bmm"`, or `"torch_grouped"` (`"persistent"` and `"deepgemm_fp8"`
  are rejected; `memory.moe_gemm_backend_dw` is unused because experts are
  frozen). `"auto"` selects public `torch.nn.functional.grouped_mm` (SM80+) or
  private `torch._grouped_mm` (SM90+) when every operand stride is a 16-byte
  multiple and `d_head`/`expert_intermediate_size` are multiples of 8 for BF16
  (one-time attach check with no per-call downgrade), otherwise `"bmm"`.
- **Blackwell FP4 forward (experimental, forward-only):**
  `memory.moe_gemm_backend_forward = "scaled_mm_fp4"` runs K-packed Triton
  block-scaled MMA on consumer Blackwell for uniform `mxfp4` (widths divisible
  by 32), and separately supports native-layout `nvfp4` (widths divisible by
  16), with standard autograd, `memory.moe_routed_gemm = "disabled"`, and
  backward handled by the configured dequantizing backend.
- **Activation, routing, autograd & weight access:**
  - `memory.moe_activation_backend = "triton"` fuses exact FP32 SwiGLU7 forward
    and backward on CUDA (`"torch"` is the reference).
  - `memory.moe_routed_gemm = "triton"`; `memory.moe_expert_autograd` accepts
    `"standard"`, `"segmented_recompute"` (rematerializes packed segments in
    backward), or experimental `"relay_per_expert"`.
  - `model.params.family_params.expert_router_backend = "triton"` enables
    experimental CUDA inference sigmoid routing with ties broken by lower
    expert ID.
  - `memory.expert_weight_access` applies only to packed experts: `"auto"` /
    `"disabled"` / `"full_dequant"` dequantize the whole 3072-group axis per
    projection; `"chunked_dequant"` uses `memory.expert_dequant_chunk_size`
    groups and immediately frees each dense buffer; `"active_group_dequant"`
    touches only flattened groups hit by current routes (`"active_dequant"` and
    `"fused_kernel"` are rejected). Frozen weights never enter autograd, and
    backward deterministically rematerializes segments under `torch.no_grad`.
    Unconsumed shared MoE keys fail closed when set to non-default values
    (`memory.expert_device_cache_gib` is unconsumed because packed experts are
    owned by block residency or the paged arena).

#### Packed expert formats, export, and direct restore

`memory.frozen_weight_quantization` packs `moe_mlp.W_gate`, `moe_mlp.W_up`, and
`moe_mlp.W_down` across all 36 MoE layers in 9 uniform formats: `nf4` (requires
`bitsandbytes` CUDA 4-bit ops), `gguf_iq1` (`IQ1_M`, `1.75 bpw`), `gguf_iq2`,
`gguf_iq3`, `gguf_iq4`, `fp8`, `nvfp4`, `mxfp4`, and signed linear `int4` (1
FP32 scale per 32 weights). `memory.quantize_experts_on_load = true` removes dense expert parameters before
opening shards and packs one routed tensor at a time from safetensors, avoiding
the ~228 GB host-memory spike.

Direct restore via `memory.frozen_weight_packed_state_path` validates variant,
subfolder, topology, group count, block size, shapes, dtypes, and buffer
inventory, and unmaps layer shards one by one without duplicating the ~53 GB
payload:

```bash
python scripts/tools/export_compressed_weights_packed_state.py \
  --config configs/magi2_preview/train_offload_32gb_96gb_ram.toml \
  --output /path/to/magi2-preview-nf4
```

*H100 `256×448×17` probe (hardware- and workload-specific): `210 s` export
(`56,084,859,648` B), `330 s` time to reach step 1 via direct restore,
`29,563 MiB` peak VRAM, `69.42 GiB` peak RSS, `3.67 s/step` late median.*

- **Artifact layouts & fused kernels:** `family_params.nf4_fuse_gate_up = true`
  writes v3 interleaved gate/up NF4 with independent scales (v2 separate
  artifacts remain readable). `family_params.expert_nvfp4_native_layout = true`
  writes v9 contraction-major artifacts for `scaled_mm_fp4`
  (`memory.nvfp4_scale_rule` selects block scaling; older v4 uses the
  dequantizing path). Fused Triton kernels avoid dense materialization in both
  forward and `dX` (FP16/BF16 CUDA, standard autograd,
  `memory.moe_routed_gemm = "disabled"`):
  - `family_params.expert_fused_fp4` → `nvfp4` / `mxfp4`
  - `family_params.expert_fused_gguf` → `gguf_iq2` / `gguf_iq3` / `gguf_iq4`
  - `family_params.expert_fused_int4` → `int4`
  - `family_params.expert_fused_nf4` → `nf4` (default false). Double-quantized
    NF4 uses one codebook pair and independent nested scales per matrix.
    Supports uniform unrotated weights, separate or paired gate/up, and
    reference packed backward. Disable persistent grids and graph caching.
  - `family_params.expert_fused_fp8` → `fp8` (default false). One row-major
    E4M3 payload and FP32 scale grid serve both directions. The backward
    kernel transposes each decoded tile in place within the program.
    Requires uniform unrotated weights, standard expert autograd and
    reference packed backward. Paged graphs and activation quantization
    are unsupported with this option.
  When a fused projection spans multiple nonempty expert segments, each
  segment writes its own row range directly into the final output buffer.
  This avoids a second full output allocation for concatenation in both
  forward and input-gradient projections.
  For paired gate/up weights, Triton SwiGLU7 reads the two row slices
  directly. Segmented recompute writes both derivatives into the paired
  layout consumed by the input-gradient projection.
- `family_params.expert_persistent_packed = true` runs a persistent Triton grid
  skipping empty groups. For up to 4096 groups per segment, eager CUDA
  execution builds local row boundaries and cumulative tile counts in one
  kernel and reuses them for the input gradient. This retains one row
  offset and one int32 tile count per group per saved plan.
  `family_params.expert_packed_graph_cache_size`
  (`1..8`) configures resident power-of-two CUDA Graph buckets (requires
  `expert_persistent_packed = true`, `expert_weight_access = "full_dequant"`,
  and no block swap).

#### Disk streaming, hybrid execution, and runtime optimizations

- **`memory.weight_residency_strategy = "stream_disk"`:** Streams requested
  expert groups from `memory.frozen_weight_packed_state_path` via
  `memory.packed_stream_backend`:
  - `staged`: host-backed range reader for uniform, mixed-precision,
    shared-basis, and mixture-basis stores.
  - `direct_io`: Linux `O_DIRECT` or Windows `FILE_FLAG_NO_BUFFERING` on 4096 B aligned exports. With `packed_stream_zero_copy_reads=true`, contiguous aligned reads without a host cache can use the pinned CUDA staging slots directly.
  - `io_uring`: Linux aligned reads (`MIRAI_PACKED_IO_URING_LIBRARY`,
    `MIRAI_PACKED_IO_URING_MODE` in `legacy`, `fixed`, `fixed_sqpoll`,
    `fixed_sqpoll_hugepages` — requires reserved 2 MiB HugeTLB page and SQPOLL
    kernel support; unavailable modes fail at startup).
  - `gds`: GPUDirect Storage (KvikIO `raw_read_async`, `gds_async_read_ops`)
    into bounded aligned CUDA slots bypassing host RAM; optional
    `MIRAI_PACKED_CUDA_ARENA=raw` backs slots outside the PyTorch caching
    allocator (requires CuPy). Raw packed prefetch slots record completion
    on the consuming CUDA stream. The next upload prefers a completed slot
    before waiting on a busy one. Host staging slots can be refilled after
    their own H2D transfers complete.
- **Stream tuning & synthetic probe:** `memory.packed_stream_cache_gib`,
  `memory.packed_stream_prefetch_depth`, `memory.expert_transfer_profile_path`,
  `family_params.expert_pinned_staging_gib` (`0..6`), and experimental
  `family_params.expert_prefetch_lookahead` (`1` or `2` future layers via
  sampled residual routing; requires host-backed stream + positive cache).
  With layerwise device row preference, optional
  `training.layerwise_device_return_costs` compares measured disk and D2H
  costs before restoring eligible host misses from an idle CUDA stream.
  This applies only while a layer still owns the packed rows.
  With lossless pages, `training.layerwise_window_prefetch_policy = "page_prefix"`
  speculatively reads half-pages under the window prefetch budget.
  Every requested page is fully restored and checked before use, including
  during recomputation and backward.
  Linux synthetic storage probe (no checkpoint required; `--packed-stream-backend gds`
  requires a CUDA GDS host; depth `0` measures demand-only):
  ```bash
  python -m scripts.agent.probe_moe_runtime \
    --packed-stream-probe-dir ./packed-probe-gen5 \
    --packed-stream-storage-label gen5-single \
    --packed-stream-backend direct_io \
    --packed-stream-prefetch-depth 2
  ```
  Add `--packed-stream-compare-cache-bytes 8388608` for a matched comparison
  with an 8 MiB partial host cache. Choose a positive value below the packed
  payload size. The synthetic weights must also fit entirely on the execution
  device for the resident run and in RAM for the full-cache run. The runs use
  identical FP8 fields, routes and inputs, checking both outputs and input
  gradients against the resident run. The RAM control must show cache hits
  and zero file reads during steady state. Only the first inference sample
  starts with an empty reader. The OS page cache can already be warm.

  `comparison.critical_path` estimates storage-path cost from uncached minus
  full-cache median time and host staging from full-cache minus resident time.
  Staging includes reader overhead and any H2D transfer. GDS uses a separate
  staged baseline for these differences and reports its own time saving.
  Negative differences are retained. The largest component is inconclusive
  for fewer than three samples, nonmonotonic medians or overlapping ranges
  for the leading components. These are diagnostic estimates, not hardware
  timers. Repeat `--packed-stream-disk NAME` for selected names from
  `psutil.disk_io_counters(perdisk=True)` to also record system-wide disk
  reads per phase. Other processes contribute to these counters. Avoid
  counting both a partition and its parent disk.

  To search window size, expert segment size and prefetch depth together,
  run the same synthetic probe separately with
  `--packed-stream-calibration grid.json --benchmark-warmup 1 --benchmark-iterations 3`.
  Example grid for four or more groups:

  ```json
  {
    "gradient_accumulation": 3,
    "windows": [1, 2, 3],
    "segment_groups": [1, 2, 4],
    "prefetch_depths": [0, 1, 2],
    "host_limit_mib": 8192,
    "device_limit_mib": 4096,
    "host_bytes_per_micro": 1048576,
    "device_bytes_per_micro": 0,
    "reuse_mib": 1
  }
  ```

  Set accumulation to the training value and reserve per-microbatch bytes
  for boundaries and other live tensors outside this synthetic layer. Each
  trial runs the same number of microbatches, including a partial final
  window. It tests no-grad forward and rematerialized input gradients against
  individual resident experts before timing. Routes repeat across microbatches,
  favoring reuse. The probe filters by sampled process RSS and peak allocated
  PyTorch device memory plus the window reserves. Short RSS spikes and
  external device allocations can escape these checks. Leave headroom.
  The limits filter recommendations and do not enforce allocator quotas.
  Inspect rejected candidates and the median time per accumulation before
  trying the recommendation with layerwise accumulation and streamed weights.
  A null recommendation means no candidate fit. No configuration is modified.

  For interactive workstations optionally add
  `"workstation": {"max_gap_ms": 75, "max_prefetch_queued": 8}` to the grid.
  The probe runs a private 16 ms Win32 message timer on Windows or a timed
  thread on other platforms. It records the largest dispatch gap including
  the partial intervals at either end and the nearest-rank p95 of complete
  intervals. This measures scheduling delays in the probe process. It cannot
  guarantee another application's response time or display latency. No user
  input is observed. A candidate needs at least 20 complete intervals, so
  increase iterations if the report says `insufficient_dispatch_samples`.
  The queue limit covers peak outstanding reader prefetch entries, including
  warmup. The report includes process CPU seconds and device-wide GPU joules
  when the optional NVML energy counter is available. Compare equal iteration
  counts under similar background load. Both limits filter recommendations
  only and do not throttle an active training session.
- **Hybrid CPU/CUDA (experimental):** Set
  `family_params.expert_cpu_max_tokens = 1..10`, or `0` with
  `memory.expert_cpu_offload_policy = "roofline"` and
  `memory.expert_cpu_roofline_profile_path` (optional FP8 CPU library is
  inference-only). Requires host-backed packed stream, `segmented_recompute`,
  `moe_routed_gemm = "disabled"`, and BF16/`bmm`; canonical FP32 slot-order
  accumulation preserves combine ordering. For training, generate a v2
  profile with `--training-lora-rank` matching the upstream adapter rank.
  Only locally cached groups with a measured full-path win at their exact
  row count can run on CPU. This excludes routed expert adapters.
- **INT8 activation checkpointing (experimental):** Requires packed experts,
  `segmented_recompute`, and `expert_cpu_max_tokens = 0`.
  `family_params.expert_int8_checkpoint = true` saves routed activations as
  INT8 + FP32 scales (approximate `dX`); add
  `family_params.expert_int8_checkpoint_offload = true` for pinned-host async
  offload, and at most one of `family_params.expert_int8_checkpoint_lz4 = true`
  (CUDA nvCOMP, `>= 64 KiB`) or
  `family_params.expert_int8_checkpoint_bitpack = true`.
- **Head-local working sets (experimental, training-only):** Requires host-backed packed
  stream, positive cache, and `expert_weight_access = "active_group_dequant"`.
  `family_params.expert_working_set_fraction < 1.0` restricts training
  candidates per head for `family_params.expert_working_set_hold_steps`
  (default `4`), optionally annealed over
  `family_params.expert_working_set_anneal_steps`. Eval and inference always use
  the full router (use `family_params.expert_pruning_plan_path` or
  `family_params.expert_consolidation_plan_path` to reduce inference expert sets).

#### Paged VRAM arena and CUDA graph sampling

- **Paged VRAM arena (experimental):** Requires
  `family_params.expert_persistent_packed = true`,
  `memory.expert_weight_access = "full_dequant"`, uniform packed fields, no
  expert adapters/aliases, no base block swap, and no resident expert graph
  cache. Routed experts stay in host RAM and share one bounded VRAM arena
  (`memory.unified_paged_vram_pool = true`, `memory.unified_paged_vram_pool_gib > 0`),
  released before refinement or on session close.
- **Direct FP4 page-table reads (separate from full-transformer capture):**
  `memory.unified_paged_vram_direct_fp4 = true` requires `nvfp4`/`mxfp4` and
  **`family_params.sampler_graph = "off"`**; it reads packed fields through
  device page tables during per-layer graph replay, omitting the gather
  workspace.
- **Arena workspace & full-transformer sampler graph (experimental):**
  `family_params.paged_graph_input_workspace_pages > 0` reserves contiguous
  64 KiB pages inside the arena for routed rows, group ends, intermediates, and
  persistent-kernel tile metadata (default `0` keeps separate tensors).
  `family_params.sampler_graph = "required"` captures native batched
  Text-to-Video preview with fixed BF16-source packed layouts (two-branch and
  conditional-only layouts for scheduled CFG; output proxy, CFG blend, and
  Flow-UniPC run outside capture; never falls back to eager). Requires positive
  `family_params.sampler_graph_pinned_gib <= max_pinned_host_gib` covering one
  private pinned snapshot above `minimum_system_memory_gib`, and rejects
  `unified_paged_vram_direct_fp4`, `paired` CFG, RhymeFlow, sparse attention,
  caches, chunking, swapping, hooks, and already-initialized eager arenas:

```toml
[model.params.family_params]
expert_fused_int4 = true
expert_persistent_packed = true
sampler_graph = "required"
sampler_graph_pinned_gib = 64.0

[memory]
frozen_weight_quantization = "int4"
frozen_weight_quantization_strategy = "compressed_weights"
moe_kernel_backend = "grouped"
expert_weight_access = "full_dequant"
weight_residency_strategy = "disabled"
unified_paged_vram_pool = true
unified_paged_vram_pool_gib = 8.0
max_pinned_host_gib = 64.0

[training]
blocks_to_swap = 0

[inference]
blocks_to_swap = 0
cfg_mode = "batched"
```

Both sampler capture and the paged arena release at the preview boundary before
the separate Refiner loads eagerly. `inference.refiner_blocks_to_swap` can swap
Refiner blocks under `memory.weight_residency_strategy = "block_swap"` without
enabling base block swap.

#### Structural compression, pruning, and merging

- **Non-expert packing:** `family_params.companion_weight_quantization = "fp8" | "nf4"`
  packs attention, shared experts, and dense MLPs shard by shard while
  preserving modality dispatch and attention LoRA.
  `family_params.norm_weight_quantization = "int8"` packs RMSNorm with one FP32
  scale per modality/pattern (reconstructed to FP32).
  `memory.router_quantization = "int8_per_channel"` reconstructs to FP32, leaves
  LoRA and bias unaffected, and router calibration artifacts are unavailable.
- **Mixed precision & block Hadamard rotation (experimental):** v2 precision
  plans map flattened head-major `expert_id` and `w1`/`w2`/`w3` to `bf16`,
  `nf4`, `gguf_iq1`, `gguf_iq2`, `gguf_iq3`, `fp8`, or `nvfp4`. Build plans on
  a dense checkpoint via `scripts/tools/calibrate_expert_precision.py` with
  `model.params.expert_precision_calibration` in `{"imatrix", "alphaq", "contrast"}`
  (for example `--formats gguf_iq1,gguf_iq2,gguf_iq3,nvfp4,fp8,bf16`). Applying
  `memory.expert_precision_plan_path` requires `memory.quantize_experts_on_load = true`;
  exported v5 artifacts restore via `memory.frozen_weight_packed_state_path`
  with `memory.expert_precision_plan_path` unset.
  `family_params.expert_rotation_group_size` enables block Hadamard expert
  input rotation when set to `4`, `16`, `64`, or `256` (`0` disables; must
  match calibration and load for v6 artifacts).
- **Basis factorization (experimental):** `family_params.expert_shared_basis_rank > 0`
  factorizes routed projections on load (reloadable via
  `memory.frozen_weight_packed_state_path` alongside the original checkpoint).
  `family_params.expert_mixture_basis_rank > 0` fits gate/up mixtures with
  `family_params.expert_mixture_basis_count = 4`,
  `family_params.expert_mixture_basis_steps = 1000`, and
  `family_params.expert_mixture_basis_down_format = "fp8"`.

<details>
<summary>Head-local pruning (AIMER, REAP, DIET) and hierarchical merging CLIs & Python APIs</summary>

- **Pruning contract (experimental):** `family_params.expert_pruning_plan_path`
  applies against the original checkpoint with an equal retained count per head
  preserving `top-k`; supports `attn_only` training and composes with
  `quantize_experts_on_load`, mixed precision, and packed export/restore. To
  load a pruned `attn_only` adapter onto the dense checkpoint, leave
  `family_params.expert_pruning_plan_path` unset and set
  `family_params.expert_pruning_adapter_source_plan_path`.
- **AIMER (data-free):** `build_magi2_aimer_pruning_plan(transformer, keep_fraction=...)`
  and `build_magi2_aimer_pruning_plan_from_shards(transformer, checkpoint_dir, keep_fraction=...)`.
- **REAP (dataset, dense base):** Set `expert_pruning = "prune"`,
  `expert_pruning_criterion = "reap"`, calibrate and pass head-major `scores()`
  to the plan builder:
  ```bash
  python scripts/tools/calibrate_expert_pruning.py \
    --config <config> --output <scores.safetensors> --steps <count>
  ```
- **DIET (inference CFG, dense base):** Set `expert_pruning_criterion = "diet"`
  and convert via `build_magi2_diet_pruning_plan_from_evidence` (or per-head
  `capture_magi2_diet_head` + `select_magi2_diet_pruning_plan`):
  ```bash
  python scripts/tools/calibrate_diet.py \
    --config <config> --manifest <requests.json> \
    --output <scores.safetensors> --samples-per-layer <count>
  ```
- **Hierarchical merging (experimental, head-local):** Set
  `model.params.expert_consolidation = "hierarchical_output"`, calibrate on the
  dense base via `scripts/tools/calibrate_expert_consolidation.py`, and convert
  via `build_magi2_hierarchical_merge_plan_from_evidence` (or per-head
  `observe_magi2_hierarchical_merge_head` →
  `build_magi2_hierarchical_merge_plan` → `apply_magi2_hierarchical_merge`,
  saved via `Magi2ExpertConsolidationPlan`).
  `family_params.expert_consolidation_plan_path` supports dense or on-load
  packed/exported loading and `attn_only` LoRA; unfused grouped execution
  reuses outputs when routes alias the same physical expert.

</details>


#### Lossless packed pages

For an existing, immutable MAGI-2 Preview packed expert directory, prepare
each physical shard once in a separate process. Keep enough free space for
a second copy plus the page index. Example for a directory containing only
the selected expert shards:

```python
from pathlib import Path
from mirai.core.models.compressed_weights.packed.packed_pages import prepare_packed_pages

for shard in sorted(Path("packed").glob("*.safetensors")):
    prepare_packed_pages(shard, rows_per_page=8)
```

The MRPage v1 sidecar interleaves field pages by group number. Each page
holds up to 32 MiB. DEFLATE is used only when it saves at least 5% by
default. Set `min_saving=1` for raw pages. Optional `rates=(disk, decode)`
in bytes/ms also requires a lower estimated serial service time.
`cluster_page_order(group_count, observations)` builds a physical permutation
from sequences of co-requested page group IDs. Supply it as `order` to
preparation. Group numbers refer to pages, not individual expert IDs.
The offset index preserves the original tensor order for forward and backward.

To keep weights beside their scales, pass e.g.
`field_bundles=[("W_gate_nf4", "W_gate_nf4_absmax", "W_gate_nf4_nabsmax", "W_gate_nf4_offset")]`
using exact names from the same shard. Include any layer prefix. Each bundle
requires distinct fields with matching first dimensions and row semantics.
Bundled group IDs count windows of `rows_per_page` rows even if a large
field needs multiple pages. Within each window, fields are written in the
specified order, followed by unbundled pages in name order. Omit shared
codebooks and other tensors without an expert dimension.

For layerwise access, use one bundle per expert module and set
`bundle_major=True` to store all its windows together. The same index
supports both traversal directions. Host warm-up keeps the submitted
module order and scans each consecutive module's fields in physical page
order per primary shard. Keep keys from each module together using the
packed `module:field` naming convention. Replicas with different layouts
may see a different seek order. Demand reads retain their original order.

Use `field_compression` to replace the global compression policy for exact
shard keys. Import `PageCompression` from the same module. For example,
`field_compression={"codes": PageCompression(min_saving=1), "scale": PageCompression(level=3, min_saving=0.1)}`
stores codes raw and tries DEFLATE level 3 on scale pages with a 10% savings
threshold. Each override has independent optional `rates=(disk, decode)`
in bytes/ms. Supply calibrated rates in the override to enforce a serial
cost limit. Unlisted fields use the global settings.

For reads overlapping matrix multiplication, use `OverlappedPageCompression`
as a field override. Supply `rates=(disk, decode)` in bytes/ms under load
and measure the same GEMM alongside raw reads and alongside compressed reads
with decoding. Divide each GEMM duration by the corresponding uncompressed
page size in MiB to obtain `raw_gemm_ms_per_mib` and `decode_gemm_ms_per_mib`.
The policy compares the longer of compute and page service for each path
and keeps raw storage on ties. The default adds read and decode time.
Use `pipelined=True` only for steady-state access with observed overlap
between reading one page and decoding another. This option changes the
offline estimate only. It does not start additional runtime workers.

Use one writer per artifact. Rerunning verifies completed shards and skips
re-encoding them. Incomplete temporary files are ignored. A different
packing policy requires a separate directory. Keep the original shards
in place and retain their existing manifest. Enable the prepared copy with
`packed_stream_lossless_pages = true` under `[memory]` on a staged
`stream_disk` profile. The default reader ignores sidecars.

Compare against ordinary staged reads with the same cache, routes and
training configuration. Separate startup verification from steady-state
traffic. Report physical bytes, decompression cost, host memory, full-step
latency and numerical parity. Sparse requests may read more bytes per
expert because an entire page must be decoded.
The reader reports `page_source_validation_bytes` at startup,
`page_payload_bytes` before decoding and `page_decoded_bytes` after
decoding. The latter counts full pages including unused rows. Separate
`page_compressed_reads` and `page_raw_reads` count successful page loads.

#### Profiled reads across shard replicas

For host-backed streaming, place an optional `manifest.json.local_layout.json`
beside the MAGI-2 manifest. For a generic `model.index.json`, use
`model.local_layout.json`. Merge the following example into the local layout,
keeping existing shard locations. Each copy must have the original filename.

```json
{
  "shard_replicas": {"layer_000.safetensors": ["mirror/layer_000.safetensors"]},
  "replica_io": {
    "extent_bytes": 4194304,
    "roots": {
      ".": {"bandwidth_gbps": 3, "latency_us": 80, "controller": "a", "controller_gbps": 4},
      "mirror": {"bandwidth_gbps": 5, "latency_us": 50, "controller": "b", "controller_gbps": 6}
    }
  }
}
```

Use actual directory paths and measured decimal GB/s and microseconds.
Assign the same controller ID and bandwidth to roots sharing an uplink.
Reserve bandwidth for other workloads in the supplied rates. Queue estimates
cover this reader only. The profile splits requests into 4 KiB aligned
extent sizes between 64 KiB and 32 MiB, with up to 256 extents per wave.
The last piece can be shorter. Both primary and replica directories must
be profiled. GDS bypasses this path.

Startup verifies each replicated shard against the original using SHA-256.
Keep artifacts immutable while open. Account for `replica_validation_bytes`
separately. Compare `replica_lane_N_bytes` (issued payload, in roots order),
total physical reads and step latency against the unprofiled configuration.
In a traffic trace, `replica_lane` distinguishes physical offsets on different
copies, including copies with distinct lossless page layouts. The feature
is experimental. No shard is copied automatically.

#### Offline packed traffic estimates

The Python API in `mirai.core.models.compressed_weights.packed.packed_trace`
captures calls to `borrow_packed_fields` in the current execution context.
Wrap a representative step with `capture_packed_demand(max_rows=...)` and
retain the yielded list. The limit counts field-row pairs and raises
`OverflowError` on overflow. Records contain opaque field IDs, sizes and
group indices. Treat routing information as private.

For demand-side accounting with host-backed or GDS reads, use the same module:

```python
from mirai.core.models.compressed_weights.packed.packed_trace import (
    capture_packed_traffic, summarize_packed_traffic,
)

with capture_packed_traffic(max_rows=100_000, max_reads=200_000) as requests:
    run_step()  # caller's layerwise training step
for phase, totals in summarize_packed_traffic(requests).items():
    print(phase, totals.amplification)
```

Each request links opaque field and row IDs to shard ranges and an optional
CUDA event on the consumer stream. Query `ready` after submission. This
marks data availability, not first use by a kernel. The scope never waits
on this event. `submitted_ns` is a host timestamp. Batched read latencies
share a start time and must not be summed. Offsets refer to requested
ranges for ordinary reads and physical sidecar pages for lossless reads.
Storage bytes include reported alignment overhead. They count reader I/O,
which can be served by the OS page cache.

For MAGI-2 grouped execution, `route_id` identifies one top-k decision
across token chunks, associated prefetches and grouped backward reads.
During layerwise capture, `RoutingRecord.trace_route_ids` follows the
order of `expert_indices`. Replaying that record during reconstruction
or gradient computation preserves the IDs. IDs are local to the process.
Reads outside a grouped decision, including forecasts for future layers,
can have `route_id=None`. A new grouped call without a traced routing
record receives a fresh ID.

To correlate grouped training memory with reads, pass empty lists as
`saves` and `decodes` to `capture_packed_traffic`. Each list has a separate
`max_rows` limit. `summarize_grouped_saves(saves)` groups explicit tensor
saves by phase, operation, role and device. It reports logical tensor
bytes and backing storage bytes, counting views of one allocation once
within each group. Filter records by layer or route before summarizing
to compare SwiGLU gate/up retention with segmented MLP input retention.
The scope records MAGI-2 grouped custom autograd saves before compression
or offload. It leaves existing saved-tensor hooks in place. These cumulative
volumes exclude ordinary PyTorch operations and do not measure peak VRAM.

`summarize_expert_decodes(decodes)` reports logical weight bytes for
materialized and fused projections in each phase. Native FP4 calls count
as fused, using the input activation dtype to express the equivalent dense
weight volume for the submitted groups. This does not measure hardware
traffic. The logical totals include one submission per resident, staged,
paged or sequential packed MLP graph replay. `graph_bytes` is the subset
from those replays. Graph setup and capture warm-up are excluded. Distinct
bytes and amplification are unknown for device-only IDs by default.

For a separate diagnostic pass, set `decode_tiles=True` and supply an empty
`decodes` list to `capture_packed_traffic`. This copies group boundaries
and device-only IDs to pinned host buffers and waits for their events
when the scope exits. Inspect records after exit. For grouped Triton
projections, `row_tiles` counts 16-row tiles per group, including graph
bucket padding. `tiled_fused_bytes` weights each matrix by its tile count.
`tile_amplification` divides that volume by the bytes of distinct active
fused matrices, excluding empty groups. These metrics are unknown for
phases containing native hardware projections or sequential graph stages
with internal route boundaries. Use a separate run for timing.

Layerwise calls label forward, checkpoint reconstruction, replay and
backward, including grouped autograd workers carrying this scope. Set
`include_prefetch=True` to include staged prefetch and host cache warm-up
under their submission phase. Each executed host read batch has
`host_warm=True` and lists missing rows only. Merged gaps still count
towards storage traffic. These records count as prefetches and are excluded
from demand lifetimes. Drain workers within the capture before summarizing.

**Direct reads.** For GDS, `gds=True` marks direct requests. Each completed aligned window
records its file offset, payload and storage size once, including windows
split into multiple DMA operations. VRAM lookahead uses the same prefetch
flag. GDS traffic does not count towards host-to-device copies.

**Cancellation.** Cancelled lookahead records carry `cancelled=True` and include the acknowledged bytes
of individual operations before cancellation. Their payload counts only
the overlap with requested bytes. Short reads leave an incomplete trace
for diagnosis and prevent summarization. Unrelated threads are outside this scope.

Compare isolated demand with reader snapshot deltas before interpreting mixed workloads.
Each phase reports bytes relative to its distinct requested field rows.
Decoded bytes count compressed sidecar pages only. Summarize separate
slices for cold and steady steps within the same capture. By default
`max_reads` equals `max_rows`. Both limits raise on overflow.

To compare reader traffic with OS disk counters, select distinct physical
devices from `psutil.disk_io_counters(perdisk=True, nowrap=False)`. Include
all replicas and avoid counting both a volume and its backing disks.

```python
from mirai.core.models.compressed_weights.packed.packed_trace import capture_packed_disk_traffic

with capture_packed_disk_traffic(disks=device_names, max_rows=100_000, max_reads=200_000) as sample:
    run_step()  # include worker completion in the measured interval
print(sample.comparison.device_bytes, sample.comparison.reader_bytes, sample.comparison.difference_bytes)
```

This includes executed prefetches. The difference is system-wide disk bytes
minus traced bytes. OS caching can make it negative. Read-ahead, metadata,
dataset traffic and other processes can make it positive. Capture isolated
intervals with stable device names. Missing or decreasing counters invalidate
the comparison. This diagnostic adds two counter queries and no CUDA waits.

Use `packed_row_lifetimes(requests)` on a single step for first and last
request IDs and reuse across consecutive microbatches in each layer and
phase. To count top-k assignments during MAGI-2 layerwise forward, wrap
the same step in `capture_route_histograms(bins=16, max_cells=1_000_000)`.
The yielded records contain counts by head and logical expert before alias
mapping. Each head contributes one cell per expert. Timesteps are clamped
to [0, 1] and binned uniformly. Mixed-bin batches use -1. This optional
diagnostic copies timesteps to CPU and can synchronize CUDA. Keep it off
when measuring step time.

Pass the list, a sequence of compute durations in milliseconds (one per
call) and candidate `ReplayPlan` objects to `choose_replay_plan` with
`staging_bytes` and an optional `max_pause_ms`. Supply calibrated disk and
link bytes per millisecond. Each plan models serial disk and link lanes,
an initially empty pair of row caches, and ideal lookahead in units of
calls. The staging limit covers the rolling sum of link payloads. Set
`disk_busy_ms` and `link_busy_ms` to ordered, disjoint pairs of start and
end times in milliseconds from trace start. Each interval pauses the lane
while competing work occupies its full bandwidth. Blocked time is reported
separately from transfer service. Partial contention, allocator overhead,
packing kernels and reader-specific bypasses are excluded.

`compare_replay_schedules(trace, compute_ms, plan)` compares demand-only,
configured lookahead, full scans and known future addresses under the same
staging limit. Full scans charge one sequential read of each field with a
miss per call. Only demanded rows enter the caches and cross the link.
Captured records include physical row counts for this comparison. The
relaxed minimum allows simultaneous disk and link service from time zero,
with no request overhead or evictions. It bounds the time needed to supply
each prefix of the trace and may be unattainable. These estimates do not
change runtime settings.

Use `policy="lru"` for recency, `"next_use"` for future distance or
`"value"` to rank by remaining uses times estimated service time per byte.
The latter two require the complete trace. A link batch counts as late
when its last byte arrives after the preceding compute ends, including
cold-start stalls. These byte counts refer to modeled demand.

### NF4 block-swap tuning

The measured 32 GiB device / 128 GiB host runs used a
`max_pinned_host_gib = 48.0` cap. Inference used 40 asynchronous swaps at
`512×512×57` for five steps. Training used 31 swaps at `512×512×33`.
Both used on-load NF4, chunk `512` and FlexAttention.

- For experimental inference on that target, swap 37 blocks (3 resident)
  with `block_swap_transfer_strategy = "flat_ring"`, `moe_routed_gemm = "triton"`
  and `expert_feature_cache = "branch"` (`drift = 0.02`, `span = 1`).
- For experimental training, keep 31 swaps and combine `flat_ring` with
  `moe_routed_gemm = "triton"`.
- Another training option uses on-load NF4, `block_swap` with
  `blocks_to_swap = 24`, chunk `256`, rank-16 `attn_router` LoRA,
  `minimum_system_memory_gib = 12.0` and `max_pinned_host_gib = 16.0`.
