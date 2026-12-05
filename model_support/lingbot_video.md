# LingBot Video

Native training and inference support targets the sparse-MoE `30B-A3B` release
(48 layers, `hidden_size = 2048`, 16 heads, 128 routed experts, Top-8 routing,
1 shared expert); inference also supports the eight-step DMD student checkpoint.
The provider loads attributed native modules directly; Diffusers is not a
runtime dependency.

## Download

Download the public teacher/training
[`robbyant/lingbot-video-moe-30b-a3b`](https://huggingface.co/robbyant/lingbot-video-moe-30b-a3b)
snapshot without a token:

```bash
python scripts/download.py \
  --variant lingbot-video-moe-30b-a3b \
  --output-dir models/lingbot-video-moe-30b-a3b
```

Set `HF_TOKEN` only when the selected repository requires authentication. For
the eight-step student checkpoint, see [DMD student checkpoint](#dmd-student-checkpoint).

## Presets

Configs with `model.type = "lingbot-video"` merge over
[`defaults/lingbot_video.toml`](../mirai/config/defaults/lingbot_video.toml),
which supplies the family identity and architecture defaults (`latent_channels = 16`,
`hidden_size = 2048`, `num_layers = 48`, `attention_heads = 16`, `patch_size = 2`,
`num_experts = 128`, `experts_per_token = 8`, `shared_experts = 1`), then apply
any named preset before user overrides:

| Preset | Purpose & key overrides |
|---|---|
| [`lingbot_video.toml`](../mirai/config/presets/lingbot_video.toml) | Resident BF16 training defaults: `dtype = "bf16"`, `attention_backend = "auto"`, `flow_shift = 3.0`, `moe_aux_loss_weight = 0.01`, `moe_router_z_loss_weight = 0.0`, `strategy = "text_to_video"`, `gradient_checkpointing = "off"`, `optimizer = "adamw"` (`lr = 1e-4`). |
| [`lingbot_video_offload.toml`](../mirai/config/presets/lingbot_video_offload.toml) | Memory-constrained training defaults: `int8` compressed experts on load (`chunked_dequant`, chunk 16), `block_swap` (`blocks_to_swap = 48`, `async`, `block_swap_backward = true`, `block_swap_prefetch_depth = 1`), `gradient_checkpointing = "aggressive"`, `paged_adamw_8bit` (`allow_fallback = false`, `trainable_parameter_offload = false`), rank-32 `attn_router_routed_experts` LoRA, sequence aux loss + router z-loss + bias balancing, `cuda_memory_fraction = 0.85`, `minimum_system_memory_gib = 16.0`. |
| [`lingbot_video_inference_bf16.toml`](../mirai/config/presets/lingbot_video_inference_bf16.toml) | Resident BF16 inference defaults: disabled frozen-weight quantization and residency offload, `cfg_mode = "batched"`, `prompt_rewriter = "lingbot_json"`, `keep_text_encoder_resident = true`, `keep_vae_resident = true`. |

## Training

Shipped training profiles:

- [`train_bf16.toml`](../configs/lingbot_video/train_bf16.toml) — resident BF16
  frozen base with native routed-expert execution.
- [`train_nf4.toml`](../configs/lingbot_video/train_nf4.toml) — NF4 compressed
  frozen base with 48-block async swapping, chunk-16 expert reconstruction, and
  `paged_adamw_8bit`.
- [`train_nf4_32gb.toml`](../configs/lingbot_video/train_nf4_32gb.toml) —
  measured 128 GiB RAM / 32 GiB VRAM profile combining NF4 on load,
  `paged_adamw_8bit`, aggressive activation checkpointing, 20-block async
  phase-aware swapping with flat-ring transfers, chunk-32 dequantization, and a
  16 GiB pinned-host ceiling.
- [`train_w4a8.toml`](../configs/lingbot_video/train_w4a8.toml) — experimental
  frozen routed-expert W4 storage with A8/INT8 forward execution
  (`memory.moe_kernel_backend = "w4a8_int8"`). Requires CUDA SM80+ and Triton;
  input gradients use high-precision reconstructed weights. Set
  `memory.moe_kernel_backend = "torch"` for the weight-only dequantized
  reference.

Set `[model].path`, `[dataset].path`, and `[logging].output_dir`, then validate,
train, or resume:

```bash
python scripts/train.py --config configs/lingbot_video/train_nf4.toml --dry-run
python scripts/train.py --config configs/lingbot_video/train_nf4.toml
python scripts/train.py --config configs/lingbot_video/train_nf4.toml --resume <checkpoint-path>
```

- **Adapters & expert layout:** Supported LoRA target presets are `attn_only`,
  `shared_mlp_only`, `attn_shared_mlp`, `routed_experts_only`,
  `attn_routed_experts`, `attn_router_routed_experts`, and `all_linear` (DoRA,
  LoRA-FA, sparse delta, adaptive ranks/GoRA, and timestep rank masks are also
  supported). Routed experts declare `w1` gate, `w3` up, and `w2` down with a
  SiLU gated-product combiner; packed artifacts, learned rotations, and FlexMoE
  transforms validate this canonical graph explicitly.
- **Attention & quantization:** Native BSHD attention and packed sequence
  metadata use the shared backend registry in
  [`CONFIG_REFERENCE.md`](../CONFIG_REFERENCE.md). Frozen base weights support
  `fp8`, `int8`, `nf4`, `gguf_iq4`/`iq3`/`iq2`, `mxfp8_e4m3`, `mxfp4`, `nvfp4`,
  and expert-only `w4a8`.
- **Conditioning strategies:** Supports `text_to_video`, `image_to_video`,
  `hybrid_conditioning` (requires precomputed `clip_embed` alongside cached
  `text_embeds`; the native raw-video cache does not synthesize `clip_embed`),
  and staged `multi_task_video`. Raw video caches through the native VAE and
  structured Qwen3-VL text path (`dataset.caption_format = "lingbot_json"`).
- **Multi-task curriculum (T2I:T2V:I2V):** Set
  `strategy.type = "multi_task_video"`, assign a canonical `training_task` to
  every registered sample, and configure `training.curriculum.task_mix_schedule`.
  LingBot uses `BCTHW` latents: one-frame T2I records require precomputed
  LingBot-compatible latents, while I2V masks and preserves frame 0. Dynamic
  resolution/frame stages feed actual latent shapes into
  `model.params.flow_shift_mode = "dynamic"`:

```toml
[strategy]
type = "multi_task_video"
params = { first_frame_conditioning_p = 1.0 }

[training.curriculum]
enabled = true
resolution_schedule = { "0" = "256x256", "1000" = "512x512" }
frame_schedule = { "0" = 1, "1000" = 33 }

[training.curriculum.task_mix_schedule."0"]
text_to_image = 1

[training.curriculum.task_mix_schedule."1000"]
text_to_video = 6
image_to_video = 3
```

### Measured 32 GiB training envelope

Measurements for [`train_nf4_32gb.toml`](../configs/lingbot_video/train_nf4_32gb.toml)
on one H100 80 GB with a 30.88 GiB allocator cap (establishes memory envelope;
timing is H100-specific, not a consumer-GPU throughput claim):

| Measured workload | Training rate | Peak process VRAM | Peak host RSS |
|---|---:|---:|---:|
| Batch 1, grad accum 2, rank-32 `attn_router_routed_experts` LoRA, 17f @ 256×448 (late-step median) | 6.16 s/step | 32,420 MiB | 28.93 GiB |
| Batch 1, grad accum 2, rank-32 `attn_router_routed_experts` LoRA, 33f dominated by 384×688 (steps 2–6 median) | 11.35 s/step | 29,631 MiB | 29.63 GiB |

Measured `train_nf4_32gb.toml` envelope at commit `73854b9` on one NVIDIA RTX
PRO 6000 Blackwell Server Edition (96 GB, `sm_120`, PyTorch `2.14.1+cu130`,
Triton `3.8.0`, FlashInfer `0.7.6.post1`, `bitsandbytes 0.49.2`):

| Measured workload | Training rate | Peak allocated VRAM | Peak process RSS |
|---|---:|---:|---:|
| Batch 1, grad accum 2, rank-32 `attn_router_routed_experts` LoRA, 17f @ 256×448 (steps 2–5 mean) | 4.00 s/step | 19,322 MiB (`20,324 MiB` reserved) | 25.04 GiB (`29.77 GiB` tracked) |

## Inference

Shipped inference profiles:

- [`inference_bf16.toml`](../configs/lingbot_video/inference_bf16.toml) —
  resident BF16 denoiser with batched CFG and resident text encoder and VAE.
- [`inference_bf16_block_swap.toml`](../configs/lingbot_video/inference_bf16_block_swap.toml) —
  uncompressed BF16 denoiser streamed from host RAM (`blocks_to_swap = 40`,
  `async`, prefetch 1) with text encoder and VAE released between phases.
- [`inference_nf4_32gb.toml`](../configs/lingbot_video/inference_nf4_32gb.toml) —
  resident NF4 denoiser (`chunked_dequant` chunk 16, `moe_pad_backend = "vectorized"`,
  `moe_reorder_backend = "triton_pack"`, `moe_restore_backend = "triton"`) with
  non-resident text encoder and VAE (`keep_*_resident = false`).
- [`inference_nf4_refiner_32gb.toml`](../configs/lingbot_video/inference_nf4_refiner_32gb.toml) —
  measured 32 GiB base-plus-1080p refiner profile applying NF4 on load to both
  DiTs (`memory.refiner_frozen_weight_quantization = "nf4"`), Triton MoE
  packing/restoration, and provider-native VAE tiling (`inference.vae_tiling`,
  `vae_tile_size`, `vae_tile_stride`; disabled by default).

Measured base-plus-refiner envelope on one H100 80 GB with a 30.88 GiB allocator
cap (output decoded and visually checked; H100-specific timing):

| Measured workload | Wall time | Base denoise | Refine | Decode | Peak process VRAM | Peak host RSS |
|---|---:|---:|---:|---:|---:|---:|
| 480×832×17 base (25 steps) + 1920×1088×17 refiner (8 steps) | 367.19 s | 68.31 s | 239.72 s | 6.32 s | 23,973 MiB | 49.13 GiB |

Measured inference envelopes at commit `73854b9` on one NVIDIA RTX PRO 6000
Blackwell Server Edition (96 GB, `sm_120`, PyTorch `2.14.1+cu130`, Triton
`3.8.0`, FlashInfer `0.7.6.post1`, `bitsandbytes 0.49.2`):

- **`inference_nf4_refiner_32gb.toml`** (`480×832×17`, 25 base steps +
  `1920×1088×17`, 8 refiner steps): `386.5 s` total wall time.
- **`distilled-4step`** (`lightx2v/LightLingBot-Video` v2, `480×832×17`, 4
  steps): `27.1 s` total wall time.
- **`dmd-8step`** (`robbyant/lingbot-video-moe-dmd-30b-a3b`, `480×832×121`, 8
  steps, CFG 1, 24 FPS): `106.3 s` total wall time.
- **Resident BF16 `inference/bench.py` matrix** (`480×832×17`, 12 steps;
  `66,378 MiB` peak allocated VRAM, `59.36 GiB` peak host RSS):

| Arm / mode | Denoise time | Decode time |
|---|---:|---:|
| `auto` (sequential CFG) | 29.50 s | 2.72 s |
| `basa` | 20.97 s | 1.45 s |
| `rhymeflow` (`euler`) | 19.07 s | 1.45 s |
| `flashinfer_nvfp4_sm120` | 37.25 s | 1.49 s |
| `flashinfer_dit_ops` | 40.56 s | 4.16 s |

`hva` with `bsa_execution_planner = "triton_csr"` fails closed at `480×832×17`
when `merge_work` exceeds `_admit_triton_csr_selector` bounds (use `wavealign`
or `flex` at this grid size).

### CLI usage and tasks

Default generation profile: BF16, `832×480`, `33` frames at `24` FPS,
Flow-UniPC (`25` steps), CFG `3.0`, and flow shift `3.0`. Native Euler
(`--scheduler euler --steps 40`), Flow-UniPC, and DPM++ 2M solvers are
available. Use `scripts/infer.py` with a TOML config, or the family entrypoint
`inference/lingbot_video/generate.py` (which adds `@<path>` prompt reading,
`--quant nf4`, `--batch-prompts <jsonl>`, `--keep-text-encoder-resident`,
`--keep-vae-resident`, `--compile`, `--raw`, and `--refine` / `--refiner-*`):

```bash
python inference/lingbot_video/generate.py \
  --prompt @prompt.json \
  --adapter <adapter-path> \
  --adapter-preset attn_router_routed_experts \
  --out outputs/clip.mp4
```

Without `--config`, `generate.py` defaults to `--adapter-preset attn_routed_experts`
(`rank = 32`, `alpha = 32`); pass `--adapter-preset attn_router_routed_experts`
(or `--config`) when loading adapters trained with the shipped `train_*.toml`
profiles.

Supported tasks on `inference/lingbot_video/generate.py` (and via
`inference.task` / `--task` on `scripts/infer.py`):

- `--task t2v` — text-to-video MP4.
- `--task t2i` — single-frame PNG (`--frames` forced to `1`; rejects `--refine`).
- `--task ti2v --input-image <image>` — cover-resizes and center-crops frame 0,
  encodes its native VAE latent, adds Qwen3-VL image tokens to both CFG
  branches, and pins the conditioned prefix before every forward and after every
  solver step.
- `--task v2v --input-video <video> --denoising-strength <0..1>` — encodes
  source frames via native VAE posterior mode, mixes source and noise at the
  first retained flow sigma, and runs the remaining solver tail.

```bash
python inference/lingbot_video/generate.py --task t2i --prompt @prompt.json --out outputs/frame.png
python inference/lingbot_video/generate.py --task ti2v --input-image first_frame.png --prompt @prompt.json --out outputs/conditioned.mp4
python inference/lingbot_video/generate.py --task v2v --input-video source.mp4 --denoising-strength 0.55 --prompt @prompt.json --out outputs/transformed.mp4
```

T2I and TI2V follow the released pipeline
[(repo)](https://github.com/Robbyant/lingbot-video); V2V adapts the
source-latent strength schedule from
[(DiffSynth-Studio PR #1545)](https://github.com/modelscope/DiffSynth-Studio/pull/1545).

### Prompt and negative-prompt contract

The DiT consumes captions serialized into the VLM chat template, so the exact
byte string is the conditioning (`mirai/core/models/lingbot_video/prompting.py`):

- **Structured JSON prompts** (`--prompt @prompt.json` on `generate.py`, or a
  JSON object passed to `--prompt` on either entrypoint) are unwrapped from
  their `caption` envelope and stripped of runtime-only keys (`duration`, `fps`,
  `height`, `width`, `num_frames`, `resolution`, `ratio`) without re-wrapping.
  (`scripts/infer.py` does not read files via `@<path>`.)
- **Plain text** is wrapped into minimal `comprehensive_description` with an
  empty `camera_movement_description`. Mirai does not ship the release's LLM
  rewriter or synthesize `prominent_elements` / `camera_info` from plain text.
- **Negative prompts & defaults:** `ModelFamilyProvider.generation_defaults()`
  provides the released negative prompt
  (`mirai/core/models/lingbot_video/default_negative_prompt.json`, forwarded
  byte-for-byte), step count, CFG scale, and solver whenever `--negative-prompt`,
  `--steps`, `--cfg-scale`, or `--scheduler` is omitted. Passing
  `--negative-prompt ""` disables the family default with a warning.

Under `inference.prompt_rewriter = "lingbot_json"`,
`dataset.caption_format = "lingbot_json"` (cache-encode time, bound into cache
lineage), and `generate.py` without `--raw`, parsed captions are validated
before model loading against the three-block release schema
(`rewriter/system_prompts.py`, `VIDEO_STEP2_MAP`, `assets/cases/` in the
[repo](https://github.com/Robbyant/lingbot-video)):

| Field | Type | Contents |
|---|---|---|
| `comprehensive_description` | object | `scene_content_description` and `camera_movement_description` (both strings; camera string may be empty). |
| `prominent_elements` | list of objects | Per-subject `name`, `description`, `actions` (list of `{timestamp, action}`), `location`, `relative_size`, `shape_and_color`, `texture`, `pose`, `expression`, `clothing`, `is_cluster`, `number_of_objects` (human-only descriptors stay present and blank for non-human subjects). |
| `camera_info` | object | `color`, `frame_size`, `shot_type_angle`, `lens_size`, `composition`, `lighting`, `lighting_type` from the rewriter's closed vocabularies. |

Wrong field types raise an error naming the field and expected/actual types;
missing blocks emit `LingBotCaptionWarning` and proceed (standard for bare
sentences). Bypass resolution entirely with `--raw` (`generate.py`) or
`inference.prompt_rewriter = "none"` / `--prompt-rewriter none`
(`scripts/infer.py`).

### Distilled 4-step LoRA and DMD student checkpoint

For the [LightLingBot-Video distilled LoRA](https://huggingface.co/lightx2v/LightLingBot-Video),
use `--inference-profile distilled-4step` (four Euler steps, CFG `1`, rank/alpha
`128`, unit LoRA scale, `attn_shared_mlp` target preset; explicit CLI flags
override defaults):

```bash
python inference/lingbot_video/generate.py \
  --model-root <model-root> \
  --adapter <lightlingbot-v2.safetensors> \
  --inference-profile distilled-4step \
  --prompt @prompt.json \
  --out outputs/clip.mp4
```

#### DMD student checkpoint

The Apache-2.0
[`robbyant/lingbot-video-moe-dmd-30b-a3b`](https://huggingface.co/robbyant/lingbot-video-moe-dmd-30b-a3b)
checkpoint uses the release's eight-step `dmd_student` sampler (distinct from
the `distilled-4step` LoRA profile):

```bash
python scripts/download.py \
  --variant lingbot-video-moe-dmd-30b-a3b \
  --output-dir models/lingbot-video-moe-dmd-30b-a3b

python inference/lingbot_video/generate.py \
  --inference-profile dmd-8step \
  --prompt @prompt.json \
  --out outputs/dmd-clip.mp4
```

`dmd-8step` defaults to `121` frames at `480×832` and `24` FPS, and enforces
`dmd_student`, `8` steps, CFG `1`, flow shift `3.0`, and `--task t2v` or
`ti2v` (recipe overrides and `t2i`/`v2v`/`--refine` fail before model load).
Follows the upstream
[DMD student sampling guide](https://github.com/Robbyant/lingbot-video/blob/dd5c231e793406c6a8893e9e4307008a9c2adfe4/docs/en/dmd_student_sampling.md)
and Apache-2.0
[scheduler source](https://github.com/Robbyant/lingbot-video/blob/dd5c231e793406c6a8893e9e4307008a9c2adfe4/lingbot_video/scheduling_dmd_student.py).

### Experimental inference and attention acceleration

Opt-in experimental features wired through the LingBot provider (full
compatibility matrices in [`CONFIG_REFERENCE.md`](../CONFIG_REFERENCE.md)):

- **FlashInfer DiT & NVFP4 attention:** `inference.flashinfer_dit_ops = true`
  fuses QK RMSNorm + RoPE on compatible dense BF16 grids (sequential CFG);
  `model.attention_backend = "flashinfer_nvfp4_sm120"` selects packed SM120
  NVFP4 attention.
- **Block-sparse & shifted-window attention (BSA / BASA / ALLOT / WEST):**
  `inference.sparse_attention_mode` (`"basa"`, `"ab_sparse"`, `"hva"`,
  `"spade"`), `bsa_execution_planner` (`"wavealign"`, `"tessera"`, `"flex"`,
  `"triton_csr"`), `allot_plan_path` (`scripts/tools/calibrate_allot.py`), and
  `sparse_attention_selector = "west"` (`scripts/tools/calibrate_west.py`).
  Incompatible with `--refine`.
- **VSQA (trainable + SM120 NVFP4 inference):** `model.params.vsqa_training = true`
  (`vsqa_cube`, `vsqa_sparsity`, `vsqa_quant_start_step`,
  `vsqa_sparse_start_step`, `vsqa_max_score_elements`) trains LoRA + coarse
  gates; checkpoint-bound inference uses `nvfp4_vsqa`, `nvfp4_vsqa_native_qk`,
  `nvfp4_vsqa_compiled_efq`, `nvfp4_vsqa_triton_efq`, or `nvfp4_vsqa_cuda`
  (incompatible with `--compile` on inference, `flashinfer_dit_ops` in
  training, and `router_quantization`).
- **CECAR, SpecPrefetch, Learned Expert Prefetch & ESEA:**
  `inference.cecar_predictor_path` (`scripts/tools/calibrate_cecar.py`, INT8
  experts + LRU device cache), `inference.spec_prefetch_artifact_path`
  (`capture_spec_prefetch.py`, `profile_spec_prefetch.py`,
  `calibrate_spec_prefetch.py`), `inference.learned_expert_prefetch*`
  (`calibrate_learned_expert_prefetch.py`), and `inference.esea_schedule_path`
  (`calibrate_esea.py`).
- **RhymeFlow:** `inference.rhymeflow_keyframe_density < 1.0` (with optional
  `rhymeflow_similarity_threshold`) enables asynchronous selected-frame Euler
  sampling (dense `auto` attention, `patch_size[0] == 1`).

## Model-specific features

- **Intra-block routed expert offload** — Set
  `memory.block_swap_transfer_strategy = "routed_experts"` with async CUDA
  block swap. Attention, router, and shared experts stay resident while routed
  weights transfer (exclusive block-swap ownership; incompatible with trainable
  parameter offload, expert device cache, and SGLang backends; swapped experts
  must use registered weight buffers; training previews reuse the training swap
  count; the Refiner uses whole-block transfers).
- **Native sparse-MoE pipeline** — Family-owned loading, latent validation,
  conditioning, forward loss, adapter injection, and inference hooks.
  [(paper)](https://arxiv.org/abs/2607.07675)
  [(repo)](https://github.com/Robbyant/lingbot-video)
- **Strict snapshot validation** — Checks shard indexes, component identities,
  tensor roles, and released dimensions before execution.
  [(repo)](https://github.com/Robbyant/lingbot-video)
- **Structured prompt alignment** — Preserves the release's system/user schema
  and validates resolved captions before model loading (rejecting wrong field
  types by name and warning on missing blocks).
  [(repo)](https://github.com/Robbyant/lingbot-video)
- **Native text encoder and VAE** — Native family components for training caches
  and inference without Diffusers.
  [(repo)](https://github.com/Robbyant/lingbot-video)
- **Native T2I and TI2V conditioning** — Single-frame T2I and first-frame TI2V
  preserving native VAE and Qwen3-VL visual-token semantics.
  [(repo)](https://github.com/Robbyant/lingbot-video)
- **Native refiner staging** — Hands off base latents to the released refinement
  DiT with native solver, resolution, and optional VAE tiling semantics.
  [(repo)](https://github.com/Robbyant/lingbot-video)

## Model-specific configuration

Only keys whose accepted values or behavior are specific to LingBot Video are
listed here. Shared training, MoE, adapter, memory, and inference keys remain in
[`CONFIG_REFERENCE.md`](../CONFIG_REFERENCE.md).

| key | LingBot Video values and behavior |
|---|---|
| `model.type` | `lingbot-video`. |
| `model.path` | Snapshot root containing the native denoiser plus text-encoder, processor, VAE, and optional `refiner/` component directories. |
| `model.params.variant` | `lingbot-video-moe-30b-a3b` (training/standard inference) or `lingbot-video-moe-dmd-30b-a3b` (checkpoint-bound eight-step DMD inference). |
| `model.params.denoiser_subfolder` | Native denoiser component (normally `transformer`); included in cache and checkpoint lineage. |
| `model.params.text_encoder_path` | Optional override for the Qwen3-VL text-encoder asset directory (empty resolves from `model.path`). |
| `model.params.strict_native_assets` | Requires complete released native assets and snapshot validation (`true` in shipped configs). |
| `model.params.vae_chunk_size` | Native causal VAE temporal chunk size (`16` default). |
| `model.params.inference_routing_telemetry` | Enables detached inference top-k trace capture for `scripts/infer.py --routing-trace-out`. |
| `model.params.inference_routing_telemetry_layer_stride` | Retains every Nth router layer in the inference trace. |
| `model.params.moe_expert_backend` | Native routed-expert executor: `grouped_mm`, `loop`, or optional `sglang_triton`. |
| `model.params.moe_pad_backend` | Grouped-token padding path: `auto`, `loop`, or `vectorized`. |
| `model.params.moe_reorder_backend` | Route packing path: `sort` or CUDA/Triton `triton_pack`. |
| `model.params.moe_restore_backend` | Expert-output restore path: `scatter`, `chunked_scatter`, or CUDA/Triton `triton`. |
| `model.params.moe_restore_chunk_size` | Route rows per bounded `chunked_scatter` restore operation. |
| `model.params.moe_fused_qkv_linear` | Enables native fused QKV projection when compatible with loaded tensor layout. |
| `model.params.inference_bf16_fastmath` | Enables family-owned optional BF16 inference fast-math path. |
| `memory.refiner_frozen_weight_quantization` | Optional frozen-weight quantization for the refiner DiT (all packed formats except `w4a8`). |
| `dataset.caption_format` | `lingbot_json` resolves and schema-checks each training caption at cache time. |
| `inference.prompt_rewriter` | `lingbot_json` applies the same caption resolution and schema check to inference prompts. |

## DIET expert pruning

DIET is an experimental opt-in offline transform: paired CFG deletion responses
and cosine-distance ODL select survivors while retaining original router IDs and
groups. Evaluate quality on held-out prompts before adopting a pruned base.

```toml
[model.params]
expert_pruning = "prune"
expert_pruning_criterion = "diet"

[memory]
expert_weight_access = "active_dequant"
```

Point `memory.frozen_weight_packed_state_path` at the packed base and supply a
JSON calibration manifest (all requests share one finite CFG scale `> 1`):

```json
[{"prompt":"A boat crossing a quiet lake", "negative_prompt":"",
  "seed":42, "steps":20, "cfg_scale":3.0,
  "frames":17, "height":256, "width":256}]
```

```bash
python scripts/tools/calibrate_diet.py --config config.toml --manifest prompts.json --output diet.safetensors --samples-per-layer 32
python scripts/tools/prune_diet.py --config config.toml --packed-state base.safetensors --calibration diet.safetensors --output diet-base.safetensors --keep-fraction 0.75
```

- `--samples-per-layer` is the total paired-row budget across all requests and
  steps (must be `>=` number of requests). Calibration evaluates packed experts
  one at a time under `active_dequant` using the GPU lease.
- `--layer-counts counts.json` overrides `--keep-fraction` with explicit module
  counts satisfying group-routing and top-k bounds. Evidence must cover every
  packed grouped-expert module and match the exact source fingerprint.
- For training or inference, point `memory.frozen_weight_packed_state_path` at
  `diet-base.safetensors` with both DIET keys enabled and
  `memory.expert_weight_access = "active_dequant"`. DIET supports baseline
  native token-choice routing only; combinations with other routing extensions,
  transformed pools, or topology mismatches fail explicitly.
