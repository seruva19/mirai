# LingBot Video

| Property | Value |
|---|---|
| **Model type / variants** | `lingbot-video` (`lingbot-video-moe-30b-a3b`, inference-only `lingbot-video-moe-dmd-30b-a3b`) |
| **Scale** | `30B` total / `3B` active parameters (`30B-A3B` sparse-MoE) |
| **Supported tasks** | `t2v` / `text_to_video`, `t2i`, `ti2v`, `v2v`, optional 1080p Refiner (`--refine`), distilled 4-step LoRA & DMD 8-step student |
| **Target VRAM / RAM (GiB)** | NF4 inference targets 24 / 64 with RAM swap or 32 / 96 resident. Resident BF16 targets 80+ / 160+. |
| **Training** | LoRA / QLoRA (`nf4`, `int8`, experimental `w4a8`), DoRA, LoRA-FA, sparse delta, adaptive ranks / GoRA, timestep rank masks; `text_to_video`, `image_to_video`, `hybrid_conditioning`, staged `multi_task_video` |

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

The public teacher checkpoint
[robbyant/lingbot-video-moe-30b-a3b](https://huggingface.co/robbyant/lingbot-video-moe-30b-a3b)
downloads without a token (set `HF_TOKEN` only when the selected repository
requires authentication):

```bash
python scripts/download.py \
  --variant lingbot-video-moe-30b-a3b \
  --output-dir models/lingbot-video-moe-30b-a3b
```

Expected snapshot layout (set `model.path = "./models/lingbot-video-moe-30b-a3b"`
in your profile; defaults fall back to `./models/lingbot_video`):

```text
models/lingbot-video-moe-30b-a3b/
├── transformer/                   # Native denoiser (model.params.denoiser_subfolder)
├── text_encoder/                  # Qwen3-VL text encoder (overridable via model.params.text_encoder_path)
├── processor/                     # Tokenizer / vision-language processor
├── vae/                           # Native causal VAE (model.params.vae_chunk_size = 16 default)
└── refiner/                       # Optional 1080p refiner component directory
```

Check the teacher and DMD model cards for the license terms of each checkpoint.
Keep `model.params.strict_native_assets = true` to validate shard indexes and
component identities. See [model-specific features](#model-specific-features).

---

## Configurations

**Measured hardware.** `32 GiB` VRAM + `128 GiB` RAM envelope (`train_nf4_32gb_96gb_ram.toml`, `inference_nf4_refiner_32gb_96gb_ram.toml` on H100 `30.88 GiB` cap & RTX PRO 6000 Blackwell `96 GB`); resident BF16 on `96 GB` Blackwell.

### Shipped profiles

Hardware targets list VRAM / host RAM in GiB. Measurements apply only to
the hardware and workloads described below.

| Profile | Mode | VRAM / RAM (GiB) | Residency & Precision | Highlights |
|---|---|---|---|---|
| [`inference_nf4_24gb_64gb_ram.toml`](../configs/lingbot_video/inference_nf4_24gb_64gb_ram.toml) | Inference | 24 / 64 (unmeasured target) | On-load NF4, 20 synchronous RAM swaps, chunk 16 | Sequential CFG, non-resident text encoder and VAE |
| [`inference_nf4_32gb_96gb_ram.toml`](../configs/lingbot_video/inference_nf4_32gb_96gb_ram.toml) | Inference | 32 / 96 (unmeasured target) | On-load NF4, `weight_residency_strategy = "disabled"`, chunk `16` | `moe_pad_backend = "vectorized"`, `moe_reorder_backend = "triton_pack"`, `moe_restore_backend = "triton"`, non-resident text encoder and VAE |
| [`inference_nf4_refiner_32gb_96gb_ram.toml`](../configs/lingbot_video/inference_nf4_refiner_32gb_96gb_ram.toml) | Inference | 32 / 96. **Measured** with 32 GiB VRAM / 128 GiB RAM, H100 367.19 s total | On-load NF4 + `refiner_frozen_weight_quantization = "nf4"` | Triton MoE packing and restoration (`moe_pad_backend = "vectorized"`, `moe_reorder_backend = "triton_pack"`, `moe_restore_backend = "triton"`), `vae_tiling = true`, `vae_tile_size = 480`, `vae_tile_stride = 384` (disabled by default in provider) |
| [`inference_bf16_80gb_fast.toml`](../configs/lingbot_video/inference_bf16_80gb_fast.toml) | Inference | 80–96 / 160+ (unmeasured target) | BF16, `weight_residency_strategy = "disabled"` | `cfg_mode = "batched"`, `prompt_rewriter = "lingbot_json"`, resident text encoder and VAE, `denoising_strength = 1.0` |
| [`inference_bf16_block_swap.toml`](../configs/lingbot_video/inference_bf16_block_swap.toml) | Inference | 32 / 96 (unmeasured target) | BF16, `block_swap` (`blocks_to_swap = 40`, `async`, prefetch `1`) | Non-resident text encoder and VAE, `cuda_memory_fraction = 0.95`, `minimum_system_memory_gib = 8.0` |
| [`inference_distilled_4step_nf4_32gb_96gb_ram.toml`](../configs/lingbot_video/inference_distilled_4step_nf4_32gb_96gb_ram.toml) | Inference | 32 / 96 (unmeasured target) | Resident NF4, chunk `16` | Rank-128 `attn_shared_mlp` LoRA on the teacher. Pass `--adapter` and `--inference-profile distilled-4step`. |
| [`train_nf4_32gb_96gb_ram.toml`](../configs/lingbot_video/train_nf4_32gb_96gb_ram.toml) | Training | 32 / 96. **Measured** with 32 GiB VRAM / 128 GiB RAM, H100 6.16 s/step at 256×448×17 | On-load NF4, `block_swap` (`blocks_to_swap = 20`, `async`), chunk `32`, `phase_aware`, `flat_ring` | Aggressive activation checkpointing, `gradient_accumulation = 2`, `paged_adamw_8bit` (`allow_fallback = false`), rank-32 `attn_router_routed_experts`, `max_pinned_host_gib = 16.0`, `frame_buckets = [17, 33]` |
| [`train_nf4_24gb_64gb_ram.toml`](../configs/lingbot_video/train_nf4_24gb_64gb_ram.toml) | Training | 24 / 64 (unmeasured target) | On-load NF4, `block_swap` (`blocks_to_swap = 48`, `async`), chunk `16` | Inherits `lingbot_video_offload`, rank-32 `attn_router_routed_experts`, `frame_buckets = [17, 33]` |
| [`train_bf16.toml`](../configs/lingbot_video/train_bf16.toml) | Training | 80–96 / 160+ (unmeasured target) | BF16, `weight_residency_strategy = "disabled"` (`blocks_to_swap = 0`) | Native routed-expert execution, `gradient_checkpointing = "aggressive"`, `cuda_memory_fraction = 0.95`, rank-32 `attn_router_routed_experts` |
| [`train_w4a8.toml`](../configs/lingbot_video/train_w4a8.toml) | Training (experimental) | 24 / 64 (unmeasured target) | `frozen_weight_quantization = "w4a8"`, `moe_kernel_backend = "w4a8_int8"`, chunk `4`, `blocks_to_swap = 48` | Requires CUDA SM80+ and Triton; input gradients use high-precision reconstructed weights (`moe_kernel_backend = "torch"` for weight-only reference) |

### How settings resolve

Configuration resolves in order: **family defaults → named preset (if selected)
→ user overrides**. Setting `model.type = "lingbot-video"` loads
[`mirai/config/defaults/lingbot_video.toml`](../mirai/config/defaults/lingbot_video.toml)
(`variant = "lingbot-video-moe-30b-a3b"`, `strict_native_assets = true`,
`latent_channels = 16`, `hidden_size = 2048`, `num_layers = 48`,
`attention_heads = 16`, `patch_size = 2`, `num_experts = 128`,
`experts_per_token = 8`, `shared_experts = 1`), then applies one of three
presets under `mirai/config/presets/`:

- **[`lingbot_video.toml`](../mirai/config/presets/lingbot_video.toml):** resident BF16 (`dtype = "bf16"`,
  `attention_backend = "auto"`, `flow_shift = 3.0`, `moe_aux_loss_weight = 0.01`,
  `moe_router_z_loss_weight = 0.0`, `strategy.type = "text_to_video"`,
  `batch_size = 1`, `max_steps = 3`, `gradient_checkpointing = "off"`,
  `loss_function = "mse"`, `objective = "flow_matching"`, `optimizer.type = "adamw"`,
  `lr = 0.0001`, `logging.output_dir = "./outputs/lingbot_video"`).
- **[`lingbot_video_offload.toml`](../mirai/config/presets/lingbot_video_offload.toml):** `moe_aux_loss_type = "sequence"`,
  `moe_aux_loss_weight = 0.01`, `moe_router_z_loss_weight = 0.0001`,
  `moe_bias_update_rate = 0.001`, `moe_bias_centering = true`,
  `gradient_checkpointing = "aggressive"`, `gradient_cpu_offload = false`,
  `optimizer_cpu_offload = false`, `activation_cpu_offload = false`,
  `block_swap_mode = "async"`, `block_swap_backward = true`,
  `blocks_to_swap = 48`, `paged_adamw_8bit` (`allow_fallback = false`,
  `lr = 0.0001`), rank-32 / alpha-32.0 `attn_router_routed_experts` LoRA,
  `dataset` (`auto_preprocess_cache = true`, `preprocess_raw_media_to_pt = true`,
  `max_cache_skip_ratio = 0.5`, `frame_buckets = [33]`), `memory`
  (`frozen_weight_quantization = "int8"`,
  `frozen_weight_quantization_strategy = "compressed_weights"`,
  `quantize_experts_on_load = true`, `expert_weight_access = "chunked_dequant"`,
  `expert_dequant_chunk_size = 16`, `weight_residency_strategy = "block_swap"`,
  `block_swap_prefetch_depth = 1`, `moe_kernel_backend = "auto"`,
  `cuda_memory_fraction = 0.85`, `minimum_system_memory_gib = 16.0`,
  `trainable_parameter_offload = false`).
- **[`lingbot_video_inference_bf16.toml`](../mirai/config/presets/lingbot_video_inference_bf16.toml):** resident BF16 inference
  (`frozen_weight_quantization = "none"`,
  `frozen_weight_quantization_strategy = "disabled"`,
  `weight_residency_strategy = "disabled"`, `cfg_mode = "batched"`,
  `prompt_rewriter = "lingbot_json"`, `keep_text_encoder_resident = true`,
  `keep_vae_resident = true`).

---

## Inference

For resident NF4 on the 32 / 96 target, pass the prompt directly.

```bash
python scripts/infer.py \
  --config configs/lingbot_video/inference_nf4_32gb_96gb_ram.toml \
  --prompt "A sailboat crosses a calm lake at sunset." --frames 17
```

For a short run on the unmeasured 24 / 64 target, use

```bash
python scripts/infer.py \
  --config configs/lingbot_video/inference_nf4_24gb_64gb_ram.toml \
  --width 448 --height 256 --frames 17 \
  --prompt "A sailboat crosses a calm lake at sunset."
```

### Profile validation and optional inputs

Validate the profile before loading weights. For the adapter example, set
`ADAPTER` to a compatible checkpoint and match its training preset.

```bash
python scripts/infer.py --config configs/lingbot_video/inference_nf4_32gb_96gb_ram.toml --dry-run
python scripts/infer.py --config configs/lingbot_video/inference_nf4_32gb_96gb_ram.toml --adapter "$ADAPTER" --prompt "A sailboat at sunset." --out outputs/adapter.mp4
python scripts/infer.py --config configs/lingbot_video/inference_nf4_refiner_32gb_96gb_ram.toml --refine --frames 17 --prompt "A sailboat at sunset." --out outputs/refined.mp4
```

### CLI usage and tasks

Family BF16 inference defaults are `832×480`, `33` frames at `24` FPS, `25`
Flow-UniPC steps, CFG `3.0`, and flow shift `3.0` (supported solvers: Euler,
Flow-UniPC, and DPM++ 2M). Use `inference/lingbot_video/generate.py` (supports
`@<path>` prompt files) or `scripts/infer.py` (selects tasks via
`inference.task` or `--task`; does **not** read files via `@<path>`; supports
`--routing-trace-out`). Without `--config`, `generate.py` defaults to
`--adapter-preset attn_routed_experts` (`rank = 32`, `alpha = 32`), so pass
`--adapter-preset attn_router_routed_experts` (or `--config`) when loading
adapters trained with shipped `train_*.toml` profiles:

```bash
# Text-to-Video with trained adapter
python inference/lingbot_video/generate.py \
  --prompt @prompt.json \
  --adapter "$ADAPTER" \
  --adapter-preset attn_router_routed_experts \
  --out outputs/clip.mp4

# Text-to-Image (released-pipeline T2I; forces --frames 1; rejects --refine)
python inference/lingbot_video/generate.py --task t2i --prompt @prompt.json --out outputs/frame.png

# Text/Image-to-Video (released-pipeline TI2V: cover-resizes & center-crops frame 0, encodes native VAE latent,
# adds Qwen3-VL image tokens to both CFG branches, pins conditioned prefix before every forward and after every solver step)
python inference/lingbot_video/generate.py --task ti2v --input-image first_frame.png --prompt @prompt.json --out outputs/conditioned.mp4

# Video-to-Video (--denoising-strength in 0..1: encodes source frames via native VAE posterior mode,
# mixes source & noise at first retained flow sigma, and runs the remaining solver tail; DiffSynth-Studio PR #1545)
python inference/lingbot_video/generate.py --task v2v --input-video source.mp4 --denoising-strength 0.55 --prompt @prompt.json --out outputs/transformed.mp4
```

Additional `generate.py` options include `--scheduler euler --steps 40`,
`--quant nf4`, `--batch-prompts <jsonl>`, `--keep-text-encoder-resident`,
`--keep-vae-resident`, `--compile`, `--raw`, `--refine` / `--refiner-*`, and
`--negative-prompt ""` (use `--prompt-rewriter none` on `scripts/infer.py`).
See [DiffSynth-Studio PR #1545](https://github.com/modelscope/DiffSynth-Studio/pull/1545)
for the V2V source-latent schedule reference.

### Prompt and negative-prompt contract

The DiT consumes captions serialized into the VLM chat template, so the exact
byte string is the conditioning
([`mirai/core/models/lingbot_video/prompting.py`](../mirai/core/models/lingbot_video/prompting.py)):

- **Structured JSON prompts** (`--prompt @prompt.json` on `generate.py`, or an
  inline JSON object passed to `--prompt` on either entrypoint) are unwrapped
  from their `caption` envelope and stripped of runtime-only keys (`duration`,
  `fps`, `height`, `width`, `num_frames`, `resolution`, `ratio`) and serialized
  without re-wrapping (`scripts/infer.py` does not read files via `@<path>`).
- **Plain-text prompts** are wrapped into minimal `comprehensive_description`
  with an empty `camera_movement_description`. Mirai does not ship the
  release's LLM rewriter or synthesize `prominent_elements` / `camera_info`
  from plain text.
- **Negative prompts & defaults:** `ModelFamilyProvider.generation_defaults()`
  provides the released negative prompt
  ([`mirai/core/models/lingbot_video/default_negative_prompt.json`](../mirai/core/models/lingbot_video/default_negative_prompt.json),
  forwarded byte-for-byte), step count, CFG scale, and solver whenever
  `--negative-prompt`, `--steps`, `--cfg-scale`, or `--scheduler` is omitted.
  Passing `--negative-prompt ""` disables the family default with a warning.
- **`lingbot_json` schema validation:** Under
  `inference.prompt_rewriter = "lingbot_json"`,
  `dataset.caption_format = "lingbot_json"` (cache-encode time, bound into
  cache lineage), and `generate.py` without `--raw` (or `scripts/infer.py`
  without `--prompt-rewriter none`), parsed captions are validated before model
  loading against the three-block release schema (`rewriter/system_prompts.py`,
  `VIDEO_STEP2_MAP`, `assets/cases/` in the
  [repo](https://github.com/Robbyant/lingbot-video)). Wrong field types raise
  an error naming the field and expected/actual types; missing blocks emit
  `LingBotCaptionWarning` and proceed.

<details>
<summary>Expected <code>lingbot_json</code> structured prompt schema (3 blocks)</summary>

| Field | Type | Contents |
|---|---|---|
| `comprehensive_description` | object | `scene_content_description` and `camera_movement_description` (both strings; camera string may be empty). |
| `prominent_elements` | list of objects | Per-subject `name`, `description`, `actions` (list of `{timestamp, action}`), `location`, `relative_size`, `shape_and_color`, `texture`, `pose`, `expression`, `clothing`, `is_cluster`, `number_of_objects` (human-only descriptors stay present and blank for non-human subjects). |
| `camera_info` | object | `color`, `frame_size`, `shot_type_angle`, `lens_size`, `composition`, `lighting`, `lighting_type` from the rewriter's closed vocabularies. |

</details>

### Distilled 4-step LoRA and DMD student checkpoint

- **Distilled 4-step LoRA (`--inference-profile distilled-4step`):** Built for
  [lightx2v/LightLingBot-Video](https://huggingface.co/lightx2v/LightLingBot-Video)
  (e.g. v2 `<lightlingbot-v2.safetensors>`). Defaults to `4` Euler steps, CFG
  `1` (unconditional pass and negative-prompt encoding skipped), flow shift `3`,
  rank/alpha `128`, unit LoRA scale, and `attn_shared_mlp` target preset
  (explicit CLI flags override defaults). A ready-to-use 32 GiB NF4 config ships
  at `configs/lingbot_video/inference_distilled_4step_nf4_32gb_96gb_ram.toml`:
  ```bash
  python inference/lingbot_video/generate.py \
    --config configs/lingbot_video/inference_distilled_4step_nf4_32gb_96gb_ram.toml \
    --adapter lightlingbot-v2.safetensors \
    --inference-profile distilled-4step \
    --prompt @prompt.json \
    --out outputs/clip.mp4
  ```

#### DMD student checkpoint

The Apache-2.0 checkpoint
[robbyant/lingbot-video-moe-dmd-30b-a3b](https://huggingface.co/robbyant/lingbot-video-moe-dmd-30b-a3b)
follows the upstream Apache-2.0
[DMD student sampling guide](https://github.com/Robbyant/lingbot-video/blob/dd5c231e793406c6a8893e9e4307008a9c2adfe4/docs/en/dmd_student_sampling.md)
and
[`scheduling_dmd_student.py`](https://github.com/Robbyant/lingbot-video/blob/dd5c231e793406c6a8893e9e4307008a9c2adfe4/lingbot_video/scheduling_dmd_student.py).
`--inference-profile dmd-8step` defaults to `121` frames at `480×832` and
`24` FPS, and **enforces** `dmd_student`, `8` steps, CFG `1`, flow shift `3.0`,
and `--task t2v` or `ti2v` (recipe overrides and `t2i` / `v2v` / `--refine`
fail before model load):

```bash
python scripts/download.py \
  --variant lingbot-video-moe-dmd-30b-a3b \
  --output-dir models/lingbot-video-moe-dmd-30b-a3b

python inference/lingbot_video/generate.py \
  --inference-profile dmd-8step \
  --prompt @prompt.json \
  --out outputs/dmd-clip.mp4
```

### Experimental inference and attention acceleration

#### Measured inference envelopes

H100 Refiner timings below are H100-specific (decoded output visually checked);
Blackwell rows were collected at commit `73854b9` on `1×` NVIDIA RTX PRO 6000
Blackwell Server Edition (`96 GB`, `sm_120`, PyTorch `2.14.1+cu130`, Triton
`3.8.0`, FlashInfer `0.7.6.post1`, `bitsandbytes 0.49.2`):

| Hardware & Stack | Profile / Mode | Shape & Steps | Denoise Time | Decode Time | Total Wall Time | Peak Process VRAM | Peak Host RSS |
|---|---|---|---:|---:|---:|---:|---:|
| **H100 80 GB** (`30.88 GiB` cap) | `inference_nf4_refiner_32gb_96gb_ram.toml` (base + 1080p Refiner) | `480×832×17` (25) + `1920×1088×17` (8) | `68.31 s` base / `239.72 s` refine | `6.32 s` | `367.19 s` | `23,973 MiB` | `49.13 GiB` |
| **RTX PRO 6000 Blackwell 96 GB** (`73854b9`) | `inference_nf4_refiner_32gb_96gb_ram.toml` | `480×832×17` (25) + `1920×1088×17` (8) | — | — | `386.5 s` | — | — |
| **RTX PRO 6000 Blackwell 96 GB** (`73854b9`) | `distilled-4step` (`LightLingBot-Video` v2) | `480×832×17`, 4 steps | — | — | `27.1 s` | — | — |
| **RTX PRO 6000 Blackwell 96 GB** (`73854b9`) | `dmd-8step` (`lingbot-video-moe-dmd-30b-a3b`, CFG 1, 24 FPS) | `480×832×121`, 8 steps | — | — | `106.3 s` | — | — |

Resident BF16 `inference/bench.py` matrix on **RTX PRO 6000 Blackwell Server Edition (96 GB, `sm_120`)** at commit `73854b9` (PyTorch `2.14.1+cu130`, Triton `3.8.0`, FlashInfer `0.7.6.post1`, `bitsandbytes 0.49.2`; `480×832×17`, 12 steps; `66,378 MiB` peak allocated VRAM, `59.36 GiB` peak host RSS):

| Mode | Denoise Time | Decode Time |
|---|---:|---:|
| `auto` (sequential CFG) | `29.50 s` | `2.72 s` |
| `basa` | `20.97 s` | `1.45 s` |
| `rhymeflow` (`euler`) | `19.07 s` | `1.45 s` |
| `flashinfer_nvfp4_sm120` | `37.25 s` | `1.49 s` |
| `flashinfer_dit_ops` | `40.56 s` | `4.16 s` |

<details>
<summary>Experimental execution kernels, sparse attention, prefetching, VSQA, and RhymeFlow constraints</summary>

| Kernel setting | Options or requirements |
|---|---|
| `model.params.moe_expert_backend` | `grouped_mm`, `loop`, `sglang_triton` |
| `moe_pad_backend` | `auto`, `loop`, `vectorized` |
| `moe_reorder_backend` | `sort`, `triton_pack` |
| `moe_restore_backend` | `scatter`, `chunked_scatter`, `triton`. Set `model.params.moe_restore_chunk_size` separately. |
| Projection and BF16 math | `moe_fused_qkv_linear`, `inference_bf16_fastmath` |
| `model.attention_backend = "flashinfer_nvfp4_sm120"` | Packed SM120 attention |
| `inference.flashinfer_dit_ops = true` | QK RMSNorm + RoPE fusion on compatible dense BF16 grids with sequential CFG |

- **Sparse attention & block planners:** `inference.sparse_attention_mode`
  (`basa`, `ab_sparse`, `hva`, `spade`), `inference.bsa_execution_planner`
  (`wavealign`, `tessera`, `flex`, `triton_csr`), `inference.allot_plan_path`
  (`scripts/tools/calibrate_allot.py`), and
  `inference.sparse_attention_selector = "west"`
  (`scripts/tools/calibrate_west.py`). Incompatible with `--refine`. Note that
  `hva` with `bsa_execution_planner = "triton_csr"` fails closed at
  `480×832×17` when `merge_work` exceeds `_admit_triton_csr_selector` bounds
  (use `wavealign` or `flex` at that grid size).
- **VSQA (`model.params.vsqa_training = true` / `nvfp4_vsqa*`):** Supports
  checkpoint-bound VSQA inference (`nvfp4_vsqa`, `nvfp4_vsqa_native_qk`,
  `nvfp4_vsqa_compiled_efq`, `nvfp4_vsqa_triton_efq`, `nvfp4_vsqa_cuda`) and
  LoRA + coarse-gate training (`vsqa_cube`, `vsqa_sparsity`,
  `vsqa_quant_start_step`, `vsqa_sparse_start_step`, `vsqa_max_score_elements`).
  Incompatible with `--compile` on inference, `flashinfer_dit_ops` in training,
  and `router_quantization`.
- **RhymeFlow:** Asynchronous selected-frame Euler sampling via
  `inference.rhymeflow_keyframe_density < 1.0` and optional
  `inference.rhymeflow_similarity_threshold`; requires dense `auto` attention
  and `patch_size[0] == 1`.
- **Routing telemetry & prefetch calibration tools:**
  `model.params.inference_routing_telemetry` /
  `inference_routing_telemetry_layer_stride`, `inference.cecar_predictor_path`
  (requires INT8 experts plus an LRU device cache; calibrated with
  `scripts/tools/calibrate_cecar.py`), `inference.spec_prefetch_artifact_path`
  (`capture_spec_prefetch.py`, `profile_spec_prefetch.py`,
  `calibrate_spec_prefetch.py`), `inference.learned_expert_prefetch*`
  (`calibrate_learned_expert_prefetch.py`), and `inference.esea_schedule_path`
  (`calibrate_esea.py`).

</details>

---

## Training

### Prepare the dataset and cache

Pair each video with a UTF-8 caption using the same stem, for example
`data/videos/boat.mp4` and `data/videos/boat.txt`. Check the caption format before encoding. The `lingbot_json` format requires schema-valid captions.

To build the cache explicitly with the training profile, run

```bash
python scripts/cache.py --config configs/lingbot_video/train_nf4_24gb_64gb_ram.toml
```

### Validate, launch and resume

For the resume command, set `CHECKPOINT` to a saved training checkpoint.

Set `model.path`, `dataset.path`, and `logging.output_dir` in your profile,
then validate and launch:

```bash
python scripts/train.py --config configs/lingbot_video/train_nf4_24gb_64gb_ram.toml --dry-run
python scripts/train.py --config configs/lingbot_video/train_nf4_24gb_64gb_ram.toml
python scripts/train.py --config configs/lingbot_video/train_nf4_24gb_64gb_ram.toml --resume "$CHECKPOINT"
```

- **Conditioning strategies (`strategy.type`):** `text_to_video`,
  `image_to_video` (masks and preserves frame 0; supports
  `strategy.params = { first_frame_conditioning_p = 1.0 }`),
  `hybrid_conditioning` (requires precomputed `clip_embed` alongside cached
  `text_embeds`; native raw-video cache does not synthesize `clip_embed`), and
  staged `multi_task_video` (T2I:T2V:I2V curriculum; one-frame T2I records
  require precomputed LingBot-compatible `BCTHW` latents and every registered
  sample requires canonical `training_task`). Dynamic resolution/frame stages
  feed actual latent shapes into `model.params.flow_shift_mode = "dynamic"`:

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
- **Adapters & frozen-weight formats:** Adapter target presets include
  `attn_only`, `shared_mlp_only`, `attn_shared_mlp`, `routed_experts_only`,
  `attn_routed_experts`, `attn_router_routed_experts`, and `all_linear`, plus
  DoRA, LoRA-FA, sparse delta, adaptive ranks / GoRA, and timestep rank masks.
  Supported `memory.frozen_weight_quantization` formats: `fp8`, `int8`, `nf4`,
  `gguf_iq4`, `gguf_iq3`, `gguf_iq2`, `mxfp8_e4m3`, `mxfp4`, `nvfp4`, and
  expert-only `w4a8` (`memory.refiner_frozen_weight_quantization` supports all
  packed formats except `w4a8`). Packed artifacts, learned rotations, and
  FlexMoE transforms explicitly validate the canonical `w1`/`w3`/`w2` SiLU
  gated-product graph.

### Measured 32 GiB training envelope

All measurements below run `configs/lingbot_video/train_nf4_32gb_96gb_ram.toml` (batch
size `1`, `gradient_accumulation = 2`, rank-32 `attn_router_routed_experts`
LoRA):

| Hardware & Stack | Workload | Step Time | Peak VRAM | Peak Host RSS |
|---|---|---:|---:|---:|
| **H100 80 GB** (`30.88 GiB` allocator cap, `128 GiB` RAM envelope) | `17` frames @ `256×448` (late-step median) | `6.16 s/step` | `32,420 MiB` (process) | `28.93 GiB` |
| **H100 80 GB** (`30.88 GiB` allocator cap, `128 GiB` RAM envelope) | `33` frames dominated by `384×688` (steps 2–6 median) | `11.35 s/step` | `29,631 MiB` (process) | `29.63 GiB` |
| **RTX PRO 6000 Blackwell Server Edition (96 GB, `sm_120`)** (`73854b9`, PyTorch `2.14.1+cu130`, Triton `3.8.0`, FlashInfer `0.7.6.post1`, `bitsandbytes 0.49.2`) | `17` frames @ `256×448` (steps 2–5 mean) | `4.00 s/step` | `19,322 MiB` alloc (`20,324 MiB` reserved) | `25.04 GiB` (`29.77 GiB` tracked) |

---

## Speed tuning and troubleshooting

| Symptom | What to check |
|---|---|
| Refiner runs out of VRAM | Start with the base model alone. Enable VAE tiling for high-resolution decode. |
| Adapter shape mismatch | Match the training preset, including router targets, and verify the teacher or DMD checkpoint. |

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

---

## Architecture and tuning

Native single-GPU training and inference for
[robbyant/lingbot-video-moe-30b-a3b](https://huggingface.co/robbyant/lingbot-video-moe-30b-a3b)
(`30B-A3B` sparse-MoE) and inference-only support for the checkpoint-bound
8-step DMD student
[robbyant/lingbot-video-moe-dmd-30b-a3b](https://huggingface.co/robbyant/lingbot-video-moe-dmd-30b-a3b)
([upstream repo](https://github.com/Robbyant/lingbot-video)). Mirai loads
attributed native modules directly; Diffusers is not a runtime dependency.

### Backbone

48 layers (`hidden_size = 2048`, `attention_heads = 16`, `latent_channels = 16`, `patch_size = 2`), `128` routed experts (`top-8`) + `1` shared expert (`w1` gate, `w3` up, `w2` down with SiLU gated-product combiner), native BSHD attention & packed sequence metadata ([`CONFIG_REFERENCE.md`](../CONFIG_REFERENCE.md)).

### Model-specific configuration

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

### DIET expert pruning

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

Set `DIET_CONFIG` to the edited profile path. Point
`memory.frozen_weight_packed_state_path` at the packed base and supply a
JSON calibration manifest (all requests share one finite CFG scale `> 1`):

```json
[{"prompt":"A boat crossing a quiet lake", "negative_prompt":"",
  "seed":42, "steps":20, "cfg_scale":3.0,
  "frames":17, "height":256, "width":256}]
```

```bash
python scripts/tools/calibrate_diet.py --config "$DIET_CONFIG" --manifest prompts.json --output diet.safetensors --samples-per-layer 32
python scripts/tools/prune_diet.py --config "$DIET_CONFIG" --packed-state base.safetensors --calibration diet.safetensors --output diet-base.safetensors --keep-fraction 0.75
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
