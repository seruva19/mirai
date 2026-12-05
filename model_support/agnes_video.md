# Agnes Video 2.0

Native integration for the unpruned
[Agnes-Video-2.0-MoE](https://huggingface.co/Agnes-AI/Agnes-Video-2.0-MoE)
checkpoint. The denoiser is a 40-layer joint audio/video DiT (`hidden_size = 5120`,
40 query heads / 8 KV groups) with modality-split multimodal layers `0–3` and
`36–39` and Top-1 routed 3-expert sparse-MoE layers `4–35` (`28.721B` stored
parameters, `15.299B` active parameters excluding text encoder and VAEs). Native
loading and execution have no Diffusers dependency.

## Checkpoints and dependencies

The pinned release is `fc3971e378b53c766baa06898bfe84d7a56653ea`. Its seven
checkpoint files are byte ranges of one PyTorch archive. The converter verifies
release sizes and SHA-256 digests, loads with `weights_only=True`, and writes
indexed safetensors without overwriting an existing directory:

```bash
python scripts/download.py --variant agnes-video-2.0-moe --output-dir ./models/agnes-release
python -m mirai.core.models.agnes_video.checkpoints ./models/agnes-release/checkpoint_parts ./models/agnes-video
```

Pass `--include-source-code` to `scripts/download.py` if you also want the
release's `inference_code/`, `LICENSE`, `NOTICE`, and `README.md`.

Point `model.path` at the converted directory. Auxiliary components are obtained
separately: T5Gemma 9B (governed by Gemma terms; Agnes's Apache-2.0 license does
not cover external components), Wan2.2 VAE, and OmniVAE audio weights and source.
FFmpeg and FFprobe are required for synchronized cache extraction and A/V muxing.

```bash
python scripts/download.py --variant agnes-t5gemma-9b-9b-ul2 --mirror --output-dir ./models/agnes-video/text_encoder
python scripts/download.py --variant agnes-wan2.2-ti2v-5b --output-dir ./models/agnes-video/vae
python scripts/download.py --variant agnes-omnivae --output-dir ./models/agnes-video/omni
git clone https://github.com/OpenMOSS/OmniVAE ./models/agnes-video/OmniVAE
git -C ./models/agnes-video/OmniVAE checkout d30e99d2d21f9461e394237ee98fc55ae0c011c2
```

`--mirror` fetches the declared public T5Gemma mirror and writes an encoder-only
snapshot; Wan2.2 and OmniVAE downloads fetch only the required VAE assets. The
native audio path imports OmniVAE's DAC source directly without installing
OmniVAE's training or video stack. Configure the downloaded audio paths under
`[model.params.family_params]`:

```toml
[model.params.family_params]
audio_vae_path = "./models/agnes-video/omni/models/vae/audio_only/recon"
audio_vae_code_root = "./models/agnes-video/OmniVAE"
```

## Configurations

Setting `model.type = "agnes-video"` without a named `preset` automatically
loads [`mirai/config/defaults/agnes_video.toml`](../mirai/config/defaults/agnes_video.toml)
(`variant = "agnes-video-2.0-moe-28b-a15b"`, `flow_shift = 5.0`,
`latent_channels = 48`, `num_experts = 3`, `experts_per_token = 1`,
`fps = 30.0`, `adapter.target_preset = "attn_only"`).

Shipped example profiles:

- [`train_bf16.toml`](../configs/agnes_video/train_bf16.toml) — resident BF16
  T2V LoRA training.
- [`train_block_swap.toml`](../configs/agnes_video/train_block_swap.toml) —
  RAM block-swap T2V LoRA training (`blocks_to_swap = 30`).
- [`train_i2v.toml`](../configs/agnes_video/train_i2v.toml) — resident BF16
  first-frame I2V LoRA training.
- [`inference.toml`](../configs/agnes_video/inference.toml) — native T2V
  inference.

## Training

```bash
python scripts/train.py --config configs/agnes_video/train_bf16.toml --dry-run
python scripts/train.py --config configs/agnes_video/train_bf16.toml
```

- **Modalities & loss:** Joint training consumes video latents `[B, 48, T, H, W]`,
  audio latents `[B, L, 128]`, and T5Gemma hidden states of width `3584` (up to
  640 tokens). Audio and video share one corruption sigma with independent
  Gaussian noise; loss weights both modalities by valid element counts and
  excludes padded audio tokens.
- **Strategies:** `text_to_video` and `image_to_video`. Image conditioning pins
  the clean first latent frame and excludes it from video loss while keeping
  audio loss active; `strategy.params.first_frame_conditioning_p` controls
  conditioning probability.
- **Adapters & routing:** Only `adapter.type = "lora"` is supported, with target
  presets `attn_only`, `attn_mlp`, and `all` (which adds modality embedders and
  output heads). Modality-split projections use per-modality LoRA factors
  (`ModalityLoRALinear`, which ignores `init`, `rslora`, and `dora`); runtime
  adapter merging (`--merge`) and timestep rank schedules are unsupported.
  `adapter.train_router = true` adds router adapters; because Top-1
  renormalization yields zero task gradients into the router, router training
  requires a positive `model.params.moe_aux_loss_weight` with
  `moe_aux_loss_type` in `{"model_native", "switch"}` and
  `moe_balance_scope = "microbatch"`. Router z-loss, similarity loss, and
  non-default `[memory]` MoE optimization policies are rejected.
- **Precision & residency:** `model.dtype` selects BF16, FP16, or FP32 compute
  without changing adapter base lineage; expert inputs/outputs remain BF16,
  FP16/BF16 residual additions can promote to FP32, trainable LoRA factors stay
  FP32, and training retains checkpoint storage precision. Weight residency
  supports `disabled` or RAM `block_swap` (`sync` or `async`, with standard
  `BlockSwapManager` planner, prefetch, and transfer options); backward swapping
  requires `training.gradient_checkpointing = "standard"`. Frozen-weight
  quantization and `stream_disk` are not declared capabilities of this provider.

## Inference

```bash
python scripts/infer.py \
  --config configs/agnes_video/inference.toml \
  --prompt "A small sailboat crossing a calm lake at sunset."
```

- **Defaults & prompts:** Family generation defaults are `448×256`, `121` frames
  at `30.0` fps, `32` steps, `cfg_scale = 5.0`, `flow_shift = 5.0`, and
  `scheduler = "unipc"`. Omitting `--negative-prompt` applies the released Agnes
  negative text; an explicit non-empty prompt overrides it, while an empty
  prompt is rejected because T5Gemma produces zero tokens.
- **Tasks & conditioning:** Supports `text_to_video`, `image_to_video`,
  `video_to_video`, and `audio_to_video`. `inference.input_audio` supplies an
  optional fixed audio track for image/video conditioning and is required for
  `audio_to_video`. Image conditioning pins the encoded first frame at every
  denoising step.
- **Solvers, CFG & artifacts:** Audio and video evolve with independent solver
  histories. Guided inference uses the released shifted sigma grid and UniPC;
  `cfg_scale = 1` uses the released stochastic unguided update with fresh noise
  each step. Both `inference.cfg_mode = "sequential"` and `"batched"` are
  supported. Unmerged LoRA deltas stay in activation space (`--adapter` works;
  `--merge` is unsupported), and Top-1 sparse experts use padded batched GEMM
  during no-grad inference. Saved `.pt` latents are versioned joint-media
  payloads retaining both modalities and timeline metadata; video VAE runs in
  `model.dtype`, OmniVAE audio decode runs in FP32 with scoped deterministic
  cuDNN execution, and FFmpeg muxes RGB video + mono audio.
- **Precision & residency:** Inference prepares frozen DiT parameters and
  floating buffers (including norm weights and RoPE bands) in `model.dtype`
  while keeping trainable LoRA matrices in FP32. Inference supports RAM block
  swapping (`memory.weight_residency_strategy = "block_swap"` with
  `inference.blocks_to_swap > 0`; `phase_aware` planning is rejected) plus
  `inference.keep_text_encoder_resident`, `keep_vae_resident`, and
  `stage_text_encoder_before_denoiser`.
- **Attention & sparse attention:** `model.attention_backend` uses the shared
  backend contract (`auto`, `cudnn`, `flash`, `flash3`, `flash4`, `flex`,
  `sage`, `sage2`, `flashinfer_nvfp4_sm120`, and inference low-bit `vc_fp8*`,
  `mx_fp4*`, `qk4v8_mpfa*`); `open_vc` and VSQA backends are rejected. Training
  `auto` selects a fused backend only when its backward pass is available;
  inference `auto` follows the released per-sequence order (FlashAttention-3 on
  Hopper, FlashAttention-2 when installed, otherwise SDPA). For experimental
  sparse T2V inference under `attention_backend = "auto"` and
  `cfg_mode = "sequential"`, Agnes supports `inference.sparse_attention_mode`
  (`"basa"`, `"ab_sparse"`, `"hva"`, `"spade"`), modular selectors
  (`sparse_attention_selector`, including `"west"` with
  `scripts/tools/calibrate_west.py`), `hva_anchor_backend`, and
  `bsa_execution_planner` (`"wavealign"`, `"tessera"`, `"flex"`,
  `"triton_csr"`). FlashInfer DiT QK-norm/RoPE ops are not supported.
- **RhymeFlow (experimental):** Setting
  `inference.rhymeflow_keyframe_density < 1.0` (with optional
  `inference.rhymeflow_similarity_threshold`) enables asynchronous
  selected-frame joint audio/video Euler sampling across `t2v`, `i2v`, `v2v`,
  and `a2v`. It requires `scheduler = "euler"`, `cfg_mode = "sequential"`, dense
  `attention_backend = "auto"`, and an eager resident denoiser within the 24 GiB
  K/V cache budget.

## Released-weight validation

Executable CUDA contracts verify joint LoRA training, exact checkpoint-resume
equivalence, native audio/video generation, and adapter-scale effects (runtime
correctness checks, not quality benchmarks or hardware recommendations):

```bash
python -m mirai.core.models.agnes_video.contracts.native_train_step --config ./train.toml --output ./validation/train.json
python -m mirai.core.models.agnes_video.contracts.native_inference --config ./inference.toml --output ./validation/inference.json --steps 32 --frames 61
```

`native_inference` requires `adapter.init_from` in the config pointing to an
existing adapter artifact (such as the `.adapter.pt` emitted by
`native_train_step`), otherwise it reports `incomplete`. For manifest-driven
validation, set `MIRAI_AGNES_TRAIN_CONFIG`, `MIRAI_AGNES_TRAIN_REPORT`,
`MIRAI_AGNES_INFERENCE_CONFIG`, and `MIRAI_AGNES_INFERENCE_REPORT`; missing
configs or assets report `incomplete`. Synthetic CUDA RhymeFlow coverage lives
in `mirai/core/models/agnes_video/contracts/rhymeflow_gpu.py`.

### Measured RTX PRO 6000 Blackwell (SM120) envelopes

Measured on released 28.7B weights at commit `73854b9` on one NVIDIA RTX PRO
6000 Blackwell Server Edition (96 GB, `sm_120`) under PyTorch `2.14.1+cu130`,
Triton `3.8.0`, FlashInfer `0.7.6.post1`, and `bitsandbytes 0.49.2`:

- **Released-weight contracts:** Both `native_train_step` (exact bit-for-bit
  step-2 checkpoint-resume equivalence under deterministic CUDA execution) and
  `native_inference` (`33` frames at `256×448`, 8 steps, T5Gemma 9B + 28.7B DiT
  + Wan2.2 VAE + OmniVAE DAC + FFmpeg A/V mux + `adapter_scale` 0 vs 1) passed.
- **Resident BF16 LoRA training** (`256×448×17`, batch 1, rank-32 `attn_mlp`, 5
  steps): `0.58 s/step` (steps 2–5: `[0.58, 0.58, 0.58, 0.57]`), `61,925 MiB`
  peak allocated VRAM (`62,096 MiB` reserved), `60.17 GiB` tracked peak host
  RSS.
- **Resident BF16 inference (`inference/bench.py`, `256×448×61`, 8 steps):**

| Arm / mode | Scheduler / CFG | Denoise time | Decode time | Wall time | Peak allocated VRAM | Peak host RSS |
|---|---|---:|---:|---:|---:|---:|
| Dense `auto` | `unipc` / sequential | 15.29 s | 2.76 s | 55.96 s | 72,634 MiB | 54.34 GiB |
| Dense `auto` | `unipc` / batched | 14.75 s | 2.68 s | 55.39 s | 72,634 MiB | 54.34 GiB |
| `basa` block-sparse | `unipc` / sequential | 15.43 s | 2.67 s | 56.03 s | 72,634 MiB | 54.34 GiB |
| `rhymeflow` (`0.5`) | `euler` / sequential | 14.87 s | 2.73 s | 55.50 s | 72,634 MiB | 54.34 GiB |
| `mx_fp4_sequence_v_triton_fused` | `unipc` / sequential | 22.71 s | 3.44 s | 65.36 s | 72,634 MiB | 54.34 GiB |

`flashinfer_nvfp4_sm120` fails closed on Agnes's GQA layout (`40` query heads /
`8` KV groups) because `packed_attention_flashinfer` requires equal MHA Q/K/V
shapes.

## Model-specific features

- **Agnes Video 2.0 native integration** — Native multimodal denoising,
  activation-space LoRA, synchronized cache tensors, and joint
  latent/audio-video output contracts.

## Family configuration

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
