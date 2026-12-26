# Agnes Video 2.0

| Property | Value |
|---|---|
| **Model type / variant** | `agnes-video` (`agnes-video-2.0-moe-28b-a15b`) |
| **Scale** | `28.721B` stored / `15.299B` active parameters (excluding text encoder and VAEs) |
| **Supported tasks** | `text_to_video`, `image_to_video`, `video_to_video`, `audio_to_video` (joint audio/video) |
| **Target VRAM / RAM (GiB)** | BF16 RAM swap for 24 / 64 and 32 / 96 inference or training. Resident BF16 targets 80+ / 160+. |
| **Training** | LoRA (`adapter.type = "lora"`, `BF16` / `FP16` / `FP32`); frozen-weight quantization and `stream_disk` are **not** declared capabilities |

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

System prerequisites: **FFmpeg** and **FFprobe** are required for synchronized
cache extraction and audio/video muxing (RGB video + mono audio).

The 7 Hugging Face checkpoint files are byte ranges of one PyTorch archive.
The converter verifies release sizes and SHA-256 digests, loads with
`weights_only=True`, and writes indexed safetensors without overwriting an
existing directory (pass `--include-source-code` to `scripts/download.py` to
also fetch `inference_code/`, `LICENSE`, `NOTICE`, and `README.md`):

```bash
# 1. Download and convert the 7-part Agnes release archive
python scripts/download.py --variant agnes-video-2.0-moe --output-dir ./models/agnes-release
python -m mirai.core.models.agnes_video.checkpoints ./models/agnes-release/checkpoint_parts ./models/agnes-video

# 2. Download T5Gemma 9B (public encoder-only mirror), Wan2.2 VAE (VAE-only), and OmniVAE audio DAC
python scripts/download.py --variant agnes-t5gemma-9b-9b-ul2 --mirror --output-dir ./models/agnes-video/text_encoder
python scripts/download.py --variant agnes-wan2.2-ti2v-5b --output-dir ./models/agnes-video/vae
python scripts/download.py --variant agnes-omnivae --output-dir ./models/agnes-video/omni
git clone https://github.com/OpenMOSS/OmniVAE ./models/agnes-video/OmniVAE
git -C ./models/agnes-video/OmniVAE checkout d30e99d2d21f9461e394237ee98fc55ae0c011c2
```

Native audio imports [OpenMOSS/OmniVAE](https://github.com/OpenMOSS/OmniVAE)'s
DAC source directly (directory containing `omnivae`, directly or under `vae/`)
without installing OmniVAE's training or video stack. After running the
downloads above, point `model.path = "./models/agnes-video"` and wire the
OmniVAE paths in your config:

```toml
[model]
path = "./models/agnes-video"

[model.params.family_params]
audio_vae_path = "./models/agnes-video/omni/models/vae/audio_only/recon"
audio_vae_code_root = "./models/agnes-video/OmniVAE"
```

Expected layout under `model.path` (`./models/agnes-video` default):

```text
./models/agnes-video/
├── model.safetensors.index.json   # Converted unpruned indexed safetensors + shards
├── text_encoder/                  # T5Gemma 9B encoder-only snapshot (family_params.text_encoder_path)
├── vae/
│   └── Wan2.2_VAE.pth             # Wan2.2 48-ch video VAE (family_params.video_vae_path)
├── audio_vae/ (or omni/models/vae/audio_only/recon/)  # family_params.audio_vae_path
└── OmniVAE/                       # Pinned OpenMOSS/OmniVAE checkout (family_params.audio_vae_code_root)
```

> [!NOTE]
> **Licenses:** Agnes weights are Apache-2.0 (this does **not** cover external
> components). T5Gemma 9B is governed by the **Gemma Terms of Use**.

Check the converted shards and encoder and codec paths against the layout above.
Run [released-weight validation](#released-weight-validation) to test the complete setup.

---

## Configurations

**Measured hardware.** RTX PRO 6000 Blackwell `96 GB` resident BF16 (`61,925 MiB` / `~60.47 GiB` VRAM & `60.17 GiB` tracked RSS training; `72,634 MiB` / `~70.93 GiB` VRAM & `54.34 GiB` RSS inference).

### Shipped profiles

Hardware targets list VRAM / host RAM in GiB. Measurements apply only to
the hardware and workloads described below.

> [!NOTE]
> Inference timings and VRAM below come from RTX PRO 6000 Blackwell (96 GiB).
> The three BF16 runs produced bit-exact results. The resident `80gb_fast` profile is `inference.toml`.
> These measurements do not establish host RAM requirements or full video wall time.

| Profile | Mode | VRAM / RAM (GiB) | Residency & Precision | Highlights |
|---|---|---|---|---|
| [`inference_24gb_64gb_ram.toml`](../configs/agnes_video/inference_24gb_64gb_ram.toml) | Inference (T2V) | 24 / 64 | BF16, 40 synchronous RAM swaps | Sequential CFG. Start at 256×448×17 and check host RSS before increasing duration. **2.53 s @ 1.80 GiB VRAM** |
| [`inference_32gb_96gb_ram.toml`](../configs/agnes_video/inference_32gb_96gb_ram.toml) | Inference (T2V) | 32 / 96 | BF16, 30 synchronous RAM swaps | Sequential CFG. Start at 256×448×17 and check host RSS before increasing duration. **1.48 s @ 15.65 GiB VRAM** |
| [`inference.toml`](../configs/agnes_video/inference.toml) | Inference (T2V) | 80–96 / 160+ (resident BF16) | BF16, `weight_residency_strategy = "disabled"` | `cfg_mode = "sequential"`, non-resident text encoder and VAE. **0.11 s @ 53.8 GiB VRAM** |
| [`train_bf16.toml`](../configs/agnes_video/train_bf16.toml) | Training (T2V) | 80–96 / 160+ (96 GB Blackwell, 0.58 s/step at 256×448×17) | BF16, `weight_residency_strategy = "disabled"` (`blocks_to_swap = 0`) | `gradient_checkpointing = "standard"`, rank-32 `attn_mlp` LoRA, `256×448`, `frame_buckets = [17, 33]`, `sample_solver = "unipc"`, `sample_frame_count = 121` |
| [`train_32gb_96gb_ram.toml`](../configs/agnes_video/train_32gb_96gb_ram.toml) | Training (T2V) | 32 / 96 (unmeasured target) | BF16, 30 synchronous RAM swaps | Standard checkpointing, rank-16 LoRA, batch 1, 256×448×17 |
| [`train_24gb_64gb_ram.toml`](../configs/agnes_video/train_24gb_64gb_ram.toml) | Training (T2V) | 24 / 64 (unmeasured target) | BF16, 40 synchronous swaps | Rank-8 LoRA, 17 frames at 256×448 |
| [`train_i2v.toml`](../configs/agnes_video/train_i2v.toml) | Training (I2V) | 80–96 / 160+ (unmeasured target) | BF16, `weight_residency_strategy = "disabled"` (`blocks_to_swap = 0`) | `strategy.type = "image_to_video"`, `strategy.params.first_frame_conditioning_p = 1.0`, rank-32 `attn_mlp` LoRA |

### How settings resolve

Setting `model.type = "agnes-video"` loads
[`mirai/config/defaults/agnes_video.toml`](../mirai/config/defaults/agnes_video.toml)
(`variant = "agnes-video-2.0-moe-28b-a15b"`, `strict_native_assets = true`,
`flow_shift = 5.0`, `latent_channels = 48`, `num_experts = 3`,
`experts_per_token = 1`, `family_params.fps = 30.0`,
`family_params.allow_missing_audio = false`, `adapter.type = "lora"`,
`adapter.target_preset = "attn_only"`, `adapter.train_router = false`).

---

## Inference

```bash
python scripts/infer.py \
  --config configs/agnes_video/inference.toml \
  --prompt "A small sailboat crossing a calm lake at sunset."
```

For a short run on the 24 / 64 target, use

```bash
python scripts/infer.py \
  --config configs/agnes_video/inference_24gb_64gb_ram.toml \
  --width 448 --height 256 --frames 17 \
  --prompt "A sailboat crosses a calm lake at sunset."
```

### Profile validation and optional inputs

Validate the profile before loading weights. For the adapter example, set
`ADAPTER` to a compatible checkpoint and match its training preset.

```bash
python scripts/infer.py --config configs/agnes_video/inference.toml --dry-run
python scripts/infer.py --config configs/agnes_video/inference.toml --adapter "$ADAPTER" --prompt "A sailboat at sunset." --out outputs/adapter.mp4
python scripts/infer.py --config configs/agnes_video/inference.toml --task i2v --input-image first.png --prompt "The boat drifts away." --out outputs/image.mp4
python scripts/infer.py --config configs/agnes_video/inference.toml --task v2v --input-video source.mp4 --prompt "Paint the harbor in watercolor." --out outputs/video.mp4
python scripts/infer.py --config configs/agnes_video/inference.toml --task a2v --input-audio music.wav --prompt "Waves follow the rhythm." --out outputs/audio.mp4
```

### Inference settings

- **Defaults & tasks:** `448×256`, `121` frames at `30.0` fps, `32` steps,
  `cfg_scale = 5.0`, `flow_shift = 5.0`, `scheduler = "unipc"`. Tasks:
  `text_to_video`, `image_to_video` (pins encoded first frame at every
  denoising step), `video_to_video`, and `audio_to_video` (`inference.input_audio`
  is optional fixed audio for image/video conditioning and required for
  `audio_to_video`).
- **Solvers and CFG:** Audio and video evolve with
  independent solver histories. Guided inference uses the released shifted
  sigma grid and UniPC (`family_params.audio_guidance_scale = 5.0` default;
  `family_params.guidance_low_scale = 2.0` default after sigma reaches `0.5`,
  while earlier steps use the requested CFG scale); `cfg_scale = 1` runs the
  released stochastic unguided update with fresh noise each step. Both
  `inference.cfg_mode = "sequential"` and `"batched"` are supported.
- **Adapters and experts:** Unmerged LoRA deltas stay in activation space (`--adapter` works; `--merge` is
  unsupported), and Top-1 sparse experts use padded batched GEMM during no-grad
  inference.
- **Negative prompt:** Omitting `--negative-prompt` applies the released Agnes negative
  text; an explicit non-empty string overrides it; an **empty prompt is
  rejected** because T5Gemma produces zero tokens.
- **Frame geometry, audio timeline & latents:** Inference requests require
  positive frame counts and spatial dimensions divisible by `32`. The first
  frame is a timeline anchor: a `61`-frame request at `30` fps spans `2` s,
  generates `100` OmniVAE audio tokens, and exports `60` video frames with
  `96,000` audio samples at `48 kHz` (1-frame requests retain 1 frame); `5` s
  at `30` fps = `151` internal frames (`38` latent frames decode to `149`,
  final frame repeated to export `150` frames with `240,000` audio samples).
  Saved `.pt` latents are versioned joint-media payloads (v1 readable)
  retaining both modalities and timeline metadata. Video VAE runs in
  `model.dtype`; OmniVAE audio decode runs in FP32 with scoped deterministic
  cuDNN execution; FFmpeg muxes RGB video + mono audio.
- **Precision, residency, attention & acceleration:** Inference prepares frozen
  DiT parameters and floating buffers (including norm weights and RoPE bands)
  in `model.dtype` while keeping trainable LoRA matrices in FP32.
- **Block swapping:** Under
  `block_swap` (`inference.blocks_to_swap > 0`), `phase_aware` planning is
  rejected. `inference.keep_text_encoder_resident`,
  `inference.keep_vae_resident`, and `inference.stage_text_encoder_before_denoiser`
  control component lifetime.
- **Attention backends:** `model.attention_backend` supports `auto`
  (training selects a fused backend only when backward is available; inference
  selects FA3 on Hopper, FA2 when installed, else SDPA), `cudnn`, `flash`,
  `flash3`, `flash4`, `flex`, `sage`, `sage2`, and inference low-bit `vc_fp8*`,
  `mx_fp4*`, `qk4v8_mpfa*`, `mx_fp4_sequence_v_triton_fused`. `open_vc`, VSQA,
  and FlashInfer DiT QK-norm/RoPE ops are unsupported/rejected;
  `flashinfer_nvfp4_sm120` fails closed on Agnes's GQA layout (`40` query heads
  / `8` KV groups) because `packed_attention_flashinfer` requires equal MHA
  Q/K/V shapes.
  - **Sparse T2V inference (experimental):** `inference.sparse_attention_mode`
    (`basa`, `ab_sparse`, `hva`, `spade`), `inference.sparse_attention_selector = "west"`
    (`scripts/tools/calibrate_west.py`), `inference.hva_anchor_backend`, and
    `inference.bsa_execution_planner` (`wavealign`, `tessera`, `flex`,
    `triton_csr`) require `model.attention_backend = "auto"` and
    `inference.cfg_mode = "sequential"`.
  - **RhymeFlow (experimental):** Asynchronous joint audio/video Euler sampling
    across all four tasks (`inference.rhymeflow_keyframe_density < 1.0`,
    optional `inference.rhymeflow_similarity_threshold`); requires
    `scheduler = "euler"`, `cfg_mode = "sequential"`, dense
    `attention_backend = "auto"`, and an eager resident denoiser within the
    `24 GiB` K/V cache budget (synthetic CUDA contract:
    `mirai/core/models/agnes_video/contracts/rhymeflow_gpu.py`).

### Measured single-GPU inference on RTX PRO 6000 Blackwell

Resident BF16 `inference/bench.py` matrix (`256×448×61`, `8` steps; `72,634 MiB`
peak allocated VRAM, `54.34 GiB` peak host RSS across all rows):

| Mode | Denoise Time | Decode Time | Wall Time |
|---|---:|---:|---:|
| Dense `auto` (`unipc` / sequential) | `15.29 s` | `2.76 s` | `55.96 s` |
| Dense `auto` (`unipc` / batched) | `14.75 s` | `2.68 s` | `55.39 s` |
| `basa` block-sparse (`unipc` / sequential) | `15.43 s` | `2.67 s` | `56.03 s` |
| `rhymeflow` (`0.5`, `euler` / sequential) | `14.87 s` | `2.73 s` | `55.50 s` |
| `mx_fp4_sequence_v_triton_fused` (`unipc` / sequential) | `22.71 s` | `3.44 s` | `65.36 s` |

---

## Training

### Prepare the dataset and cache

Pair each video with a UTF-8 caption using the same stem, for example
`data/videos/boat.mp4` and `data/videos/boat.txt`. Use clips with audio and `4n + 1` frames. Check the audio VAE paths before encoding.

To build the cache explicitly with the training profile, run

```bash
python scripts/cache.py --config configs/agnes_video/train_bf16.toml
```

### Validate, launch and resume

Set `model.path`, `dataset.path` and `logging.output_dir` for your run.
For the resume command, set `CHECKPOINT` to a saved training checkpoint.

```bash
python scripts/train.py --config configs/agnes_video/train_bf16.toml --dry-run
python scripts/train.py --config configs/agnes_video/train_bf16.toml
python scripts/train.py --config configs/agnes_video/train_bf16.toml --resume "$CHECKPOINT"
```

- **Modalities & loss:** Joint training consumes video latents
  `[B, 48, T, H, W]`, audio latents `[B, L, 128]`, and T5Gemma hidden states of
  width `3584` (up to `640` tokens). Audio and video share one corruption sigma
  with independent Gaussian noise; loss weights both modalities by valid
  element counts and excludes padded audio tokens.
- **Strategies & dataset caching:** Supports joint audio/video `text_to_video`
  and `image_to_video` (pins clean first latent frame and excludes it from
  video loss while keeping audio loss active; configured via
  `strategy.params.first_frame_conditioning_p`). Cache preprocessing stores
  `video_latents` `[48, T, H, W]` (training cache frames retain the `4n + 1`
  constraint) and `audio_latents` `[L, 128]`.
- **Adapters & router training:** Only `adapter.type = "lora"` is supported
  with target presets `attn_only`, `attn_mlp`, and `all` (adds modality
  embedders and output heads). Modality-split projections use per-modality LoRA
  factors (`ModalityLoRALinear`, which ignores `init`, `rslora`, and `dora`);
  runtime adapter merging (`--merge`) and timestep rank schedules are
  unsupported. Because Top-1 renormalization yields zero task gradient into the
  router, enabling `adapter.train_router = true` requires positive
  `model.params.moe_aux_loss_weight` with `model.params.moe_aux_loss_type` in
  `{"model_native", "switch"}` and `model.params.moe_balance_scope = "microbatch"`;
  router z-loss, similarity loss, and non-default `[memory]` MoE optimization
  policies are rejected.
- **Precision:** `model.dtype` selects BF16, FP16, or FP32 compute
  without changing adapter base lineage (expert inputs/outputs remain BF16;
  FP16/BF16 residual additions can promote to FP32; trainable LoRA factors stay
  FP32; training retains checkpoint storage precision). Residency supports
  `"disabled"` or RAM `"block_swap"` (`sync` or `async`, with standard
  `BlockSwapManager` planner, prefetch, and transfer options; backward swapping
  requires `training.gradient_checkpointing = "standard"`). Frozen-weight
  quantization and `stream_disk` are not declared capabilities of this provider.

### Measured single-GPU training on RTX PRO 6000 Blackwell

- **Performance measurement — Resident BF16 LoRA training (`train_bf16.toml`, `256×448×17`, batch `1`, rank-32 `attn_mlp`, `5` steps):**
  `0.58 s/step` (steps 2–5: `[0.58, 0.58, 0.58, 0.57]`), `61,925 MiB` peak
  allocated VRAM (`62,096 MiB` reserved), `60.17 GiB` tracked peak host RSS.

---

## Speed tuning and troubleshooting

| Symptom | What to check |
|---|---|
| Audio decode or mux fails | Check both OmniVAE paths and run `ffmpeg -version` in the active shell. |
| Host memory fills during swaps | Start with 17 frames and monitor RSS. Use resident BF16 when it fits. |
| Router receives no gradient | Check the auxiliary loss weight and microbatch balance scope below. |

## Model-specific features

- **Agnes Video 2.0 native integration** — Native multimodal denoising,
  activation-space LoRA, synchronized cache tensors, and joint
  latent/audio-video output contracts.

---

## Architecture and tuning

Native single-GPU joint audio/video training and inference for
[Agnes-AI/Agnes-Video-2.0-MoE](https://huggingface.co/Agnes-AI/Agnes-Video-2.0-MoE)
(pinned release commit `fc3971e378b53c766baa06898bfe84d7a56653ea`, `28.721B`
stored / `15.299B` active parameters excluding text encoder and VAEs). Native
loading and execution have no Diffusers dependency.

### Backbone

40-layer joint audio/video DiT (`hidden_size = 5120`, `40` query heads / `8` KV groups GQA): modality-split layers `0–3`, `36–39` + top-1 3-expert sparse-MoE layers `4–35`; `48`-ch video latents (`[B, 48, T, H, W]`) + `128`-ch audio latents (`[B, L, 128]`), T5Gemma width `3584` (up to `640` tokens), `flow_shift = 5.0`, `fps = 30.0`.

### Family configuration

Keys under `[model.params.family_params]` (shared training, adapter, memory, and
inference keys are documented in [`CONFIG_REFERENCE.md`](../CONFIG_REFERENCE.md)):

| Key | Default | Meaning |
| --- | --- | --- |
| `text_encoder_path` | `<model.path>/text_encoder` | Local T5Gemma encoder and tokenizer assets |
| `video_vae_path` | `<model.path>/vae/Wan2.2_VAE.pth` | Native Wan2.2 VAE checkpoint |
| `audio_vae_path` | `<model.path>/audio_vae` | OmniVAE audio checkpoint/config directory |
| `audio_vae_code_root` | `<model.path>/OmniVAE` | Directory containing `omnivae`, directly or under `vae/` |
| `fps` | `30.0` | Shared cache and output video frame rate |
| `allow_missing_audio` | `false` | Explicitly encode silence when training media has no audio |
| `audio_guidance_scale` | `5.0` | Audio CFG scale; audio/video solver histories are independent |
| `guidance_low_scale` | `2.0` | Video CFG scale after sigma reaches `0.5`; earlier steps use the requested CFG scale |

Inference requests use positive frame counts and spatial dimensions divisible
by 32; training cache frames retain the `4n + 1` constraint. The first frame is
the timeline anchor: a 61-frame request at 30 fps spans 2 seconds, generates
100 OmniVAE audio tokens, and exports 60 video frames with 96,000 audio samples
at 48 kHz (single-frame requests retain 1 frame). For 5 seconds at 30 fps, use
151 internal frames: 38 latent frames decode to 149 frames, and the final frame
is repeated to export 150 frames with 240,000 audio samples. Joint latent
artifacts preserve the requested timeline (version 1 artifacts remain readable).
Cache preprocessing resamples video to `fps`, extracts synchronized audio over
the same interval, binds encoder and source identities into cache lineage, and
stores `video_latents` `[48, T, H, W]` and `audio_latents` `[L, 128]`.

### Released-weight validation

Configure `MIRAI_AGNES_TRAIN_CONFIG`, `MIRAI_AGNES_TRAIN_REPORT`,
`MIRAI_AGNES_INFERENCE_CONFIG`, and `MIRAI_AGNES_INFERENCE_REPORT` (missing
configs or assets report `incomplete`; `native_inference` also requires
`adapter.init_from` pointing to an existing adapter artifact such as the
`.adapter.pt` emitted by `native_train_step`):

```bash
python -m mirai.core.models.agnes_video.contracts.native_train_step \
  --config configs/agnes_video/train_bf16.toml --output ./validation/train.json

python -m mirai.core.models.agnes_video.contracts.native_inference \
  --config "$MIRAI_AGNES_INFERENCE_CONFIG" --output ./validation/inference.json --steps 32 --frames 61
```

#### Measurement environment and correctness checks

Collected at commit `73854b9` on `1×` NVIDIA RTX PRO 6000 Blackwell Server
Edition (`96 GB`, `sm_120`, PyTorch `2.14.1+cu130`, Triton `3.8.0`, FlashInfer
`0.7.6.post1`, `bitsandbytes 0.49.2`):

- **Executable correctness contracts (released weights):** `native_train_step`
  (exact bit-for-bit step-2 checkpoint-resume equivalence under deterministic
  CUDA execution) passed; `native_inference` (`33` frames @ `256×448`, `8`
  steps, T5Gemma 9B + `28.7B` DiT + Wan2.2 VAE + OmniVAE DAC + FFmpeg A/V mux +
  `adapter_scale` `0` vs `1`) passed.

### RAM swap tuning

An unmeasured BF16 training alternative uses 30 synchronous RAM swaps
(`weight_residency_strategy = "block_swap"`, `blocks_to_swap = 30`,
`block_swap_mode = "sync"`), `gradient_checkpointing = "standard"`, rank-32
`attn_mlp` LoRA at `256×448` and `frame_buckets = [17, 33]`.
