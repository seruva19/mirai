# MAGI-2 Preview

Native single-GPU training and inference support for SandAI's
[MAGI-2 Preview](https://huggingface.co/sand-ai/MAGI-2-preview) transformer.
The provider loads vendored modules under `mirai/vendors/magi2_preview`
directly as plain `torch.nn.Module` graphs; Diffusers is not imported for
loading or execution.

The upstream release targets multi-device execution
(`engine_config.cp_size = engine_config.ep_size = 8`). Mirai forces both to
`1`, stages frozen blocks in host RAM, and streams transformer layers onto one
GPU on demand. Because the BF16 checkpoint is roughly `228 GB`, uncompressed
offload requires a large-RAM host; packing the routed expert stack (for example
NF4) shrinks storage and host memory by roughly `4×` — see
[Expert execution, packing, and streaming](#expert-execution-packing-and-streaming).

## Architecture

Values come from
[`magi2_preview.json`](../mirai/vendors/magi2_preview/configs/magi2_preview.json)
(default `model.params.family_params.config_path`):

- **Scale:** `114B` total parameters, `6B` active per token; `40` transformer
  layers (`hidden_size = 3072`, `head_dim = 128`), with dense multimodal layers
  `0, 1, 38, 39` and `36` multi-head sparse-MoE layers `2..37`.
- **Multi-head MoE:** `12` independent routing heads per MoE layer × `256`
  experts/head (`top-6` per token), flattened onto a `3072`-group
  `head * num_experts + expert` axis. Expert width is `d_head = 256` and
  `expert_intermediate_size = 1280` (`W_gate`/`W_up` `[3072, 256, 1280]`,
  `W_down` `[3072, 1280, 256]`, `swiglu7` gated-product combiner).
- **Shared experts:** `2` always-on paths (`num_shared_experts = 2`,
  intermediate size `1280`): global + modality-specific.
- **Routing:** `sigmoid` logits with a learned per-expert `router.expert_bias`
  that shifts top-k selection only (aux-loss-free balancing; no balance or
  z-loss term). Selected probabilities are L1-normalized (`route_norm = true`)
  and scaled by `route_scale = 4.9`.
- **Residual stream & attention:** Multi-stream hyper-connections (mHC) with
  `num_stream = 4`, `alpha_init = 0.01`; attention sinks (`sink_token_num = 1`)
  and per-head output gating (`attn_gating.enable = true`); softcapping off.

## Install and download

Standard Mirai installation covers the required runtime stack (`triton` on
Linux, `tqdm`, `scipy`, `pydantic-settings`, `unfoldNd`, `einops`, pinned
`transformers`, `bitsandbytes`). Because PyPI Triton is Linux-only, Windows
hosts need a manual Windows Triton build. `accelerate` is not in
`pyproject.toml`, so install `accelerate` when enabling Transformers
device-mapped quantized Qwen3.5 loading
(`inference.text_encoder_weight_quantization = "int8"` or `"nf4"`).

Upstream `MagiAttention`, `MagiCompiler`, and `FlashAttention` packages are
optional, not required: Preview training uses Mirai's differentiable Torch /
PyTorch FlexAttention implementation, and the optional Refiner uses
MagiAttention only when installed while retaining a portable FlexAttention
fallback. Distributed MagiAttention extensions are never required.

`scripts/download.py` does not ship a MAGI-2 variant. Download
[`sand-ai/MAGI-2-preview`](https://huggingface.co/sand-ai/MAGI-2-preview) and
point `model.path` at the snapshot root (or directly at `preview/`):

- `preview/` — `model.safetensors.index.json` and shards (validated before run).
- `text_encoder/` — Qwen3.5 text encoder (inference and training cache).
- `vae/Wan2.2_VAE.pth` — native Wan2.2 VAE (training cache and I2V reference).
- `turbo_vae/` — `TurboV3-Wan22-TinyShallow_7_7.json` and `checkpoint.ckpt`.
- `refiner/` — `model.safetensors.index.json` and shards (optional, validated
  only when `--refine` is requested; architecture comes from vendored
  `magi2_refiner.json`).

## Presets and profiles

Configs with `model.type = "magi2-preview"` merge
[`defaults/magi2_preview.toml`](../mirai/config/defaults/magi2_preview.toml)
(`variant = "magi2-preview-114b-a6b"`, `strict_native_assets = true`,
`flow_shift = 7.0`, `family_params.audio_tokens = -1`), then the shipped preset
[`magi2_preview_offload.toml`](../mirai/config/presets/magi2_preview_offload.toml)
(BF16, `gradient_checkpointing = "standard"`, `blocks_to_swap = 40`, `async`,
prefetch `1`, rank-8 `attn_router` LoRA, `minimum_system_memory_gib = 384.0`,
`max_pinned_host_gib = 224.0`), then user overrides.

All shipped profiles inherit `preset = "magi2_preview_offload"`:

| Profile | Role & key settings |
|---|---|
| [`train_offload.toml`](../configs/magi2_preview/train_offload.toml) | Full BF16 host-offload LoRA (`blocks_to_swap = 40`, `min_sys = 384 GiB`, `256×448`, `17f`, preview `121f`). |
| [`train_nf4.toml`](../configs/magi2_preview/train_nf4.toml) | On-load NF4 routed experts (`blocks_to_swap = 24`, chunk `256`, rank-16 `attn_router`, `min_sys = 12 GiB`, `max_pinned = 16 GiB`). |
| [`train_offload_32gb.toml`](../configs/magi2_preview/train_offload_32gb.toml) | Measured 128 GiB RAM / 32 GiB VRAM LoRA (`flex`, NF4, `blocks_to_swap = 31`, chunk `512`, `segmented_recompute`, Triton SwiGLU7, `512×512×33`, `max_pinned = 48 GiB`). |
| [`train_offload_32gb_experimental.toml`](../configs/magi2_preview/train_offload_32gb_experimental.toml) | Adds `block_swap_transfer_strategy = "flat_ring"` and `moe_routed_gemm = "triton"` over `train_offload_32gb.toml`. |
| [`inference_offload.toml`](../configs/magi2_preview/inference_offload.toml) | Full BF16 T2V offload (`batched` CFG, non-resident text encoder/VAE). |
| [`inference_nf4.toml`](../configs/magi2_preview/inference_nf4.toml) | On-load NF4 T2V (`chunk = 256`, Triton SwiGLU7, staged NF4 Qwen3.5, `min_sys = 12 GiB`). |
| [`inference_i2v_nf4.toml`](../configs/magi2_preview/inference_i2v_nf4.toml) | On-load NF4 first-frame I2V (`inference.task = "image_to_video"`, staged NF4 Qwen3.5 + Wan2.2 reference). |
| [`inference_offload_32gb.toml`](../configs/magi2_preview/inference_offload_32gb.toml) | Measured 128 GiB RAM / 32 GiB VRAM T2V (`flex`, NF4, all `40` blocks swapped, chunk `512`, staged INT8 Qwen3.5, `max_pinned = 48 GiB`). |
| [`inference_offload_32gb_experimental.toml`](../configs/magi2_preview/inference_offload_32gb_experimental.toml) | Adds `blocks_to_swap = 37` (3 resident blocks), `flat_ring`, `moe_routed_gemm = "triton"`, and `expert_feature_cache = "branch"` (`drift = 0.02`, `span = 1`). |

### Host-RAM and block-swap planning

`memory.weight_residency_strategy = "block_swap"` keeps immutable frozen blocks
in host RAM and copies layers on demand (`stream_disk` is an explicit separate
opt-in, never an automatic fallback). Page-locked staging is capped at
`min(free_ram - minimum_system_memory_gib, max_pinned_host_gib)`; overflow
stays in pageable RAM without changing tensor values. `training.gradient_checkpointing`
accepts `"off"` or `"standard"` only (the vendored block has a single
whole-block recompute switch; `selective` and `aggressive` are rejected).

**DGX Spark (128 GiB unified):** The 128/32 profiles assume separate host and
device memory pools; unified-memory hosts require their own measured residency
budget.

## Expert execution, packing, and streaming

### Grouped BF16 and packed execution

Native BF16 training uses the vendored per-expert reference loop by default
(`memory.moe_kernel_backend = "auto"` or `"torch"`). Setting
`memory.moe_kernel_backend = "grouped"` flattens every `(head, expert)` pair
onto the `3072`-group axis, sorts routed tokens once, and evaluates frozen
`W_gate`/`W_up`/`W_down` via grouped GEMM while routing, SwiGLU7 activation,
and weighted combine remain in native autograd (custom autograd computes `dX`
only). Packed experts have no dense `W_gate`/`W_up`/`W_down`, so `auto`
resolves to `grouped` and explicit `torch` is rejected.

- **Grouped primitives (`memory.moe_gemm_backend`, `memory.moe_gemm_backend_forward`,
  `memory.moe_gemm_backend_dx`):**
  MAGI-2 accepts `auto`, `bmm`, and `torch_grouped` (`persistent` and
  `deepgemm_fp8` are rejected; `moe_gemm_backend_dw` is unused because experts
  are frozen). `auto` selects `torch.nn.functional.grouped_mm` (SM80+) or
  private `torch._grouped_mm` (SM90+) when every operand stride is a 16-byte
  multiple (`d_head` and `expert_intermediate_size` multiples of 8 for BF16),
  checked once on attach with no per-call downgrade; otherwise `bmm`.
- **Blackwell block-scaled FP4 (`moe_gemm_backend_forward = "scaled_mm_fp4"`):**
  Experimental forward path for uniform `mxfp4` (widths divisible by 32; uses
  K-packed Triton block-scaled MMA on consumer Blackwell) and native-layout
  `nvfp4` (widths divisible by 16). Requires standard expert autograd and
  `moe_routed_gemm = "disabled"`; backward uses the configured dequantizing
  backend.
- **Kernels & autograd:** `memory.moe_activation_backend = "triton"` fuses
  exact FP32 SwiGLU7 forward/backward on CUDA (`torch` is the reference).
  `memory.moe_routed_gemm = "triton"` selects routed Triton GEMM;
  `memory.moe_expert_autograd` supports `"standard"`, `"segmented_recompute"`
  (rematerializes packed segments in backward), and experimental
  `"relay_per_expert"`. `model.params.family_params.expert_router_backend = "triton"`
  enables experimental CUDA inference sigmoid routing (ties broken by lower
  expert ID).
- **Dequantization access (`memory.expert_weight_access`, packed experts only):**
  - `auto`, `disabled`, `full_dequant`: dequantizes the whole 3072-group axis
    per projection.
  - `chunked_dequant`: dequantizes `memory.expert_dequant_chunk_size` groups
    per segment and frees each dense buffer immediately.
  - `active_group_dequant`: dequantizes only flattened groups hit by current
    routes.
  - `active_dequant` and `fused_kernel`: rejected.
- **Fail-closed policy contract:** Unconsumed shared MoE policy keys (including
  `memory.expert_device_cache_gib`, since packed MAGI-2 experts are owned by
  block residency or the paged arena) fail closed when set to non-default
  values. Frozen weights never enter autograd; backward deterministically
  re-materializes segments under `torch.no_grad`.

### Packed expert formats, export, and direct restore

`memory.frozen_weight_quantization` packs `moe_mlp.W_gate`, `moe_mlp.W_up`, and
`moe_mlp.W_down` across the 36 MoE layers using nine uniform formats: `nf4`
(requires `bitsandbytes` CUDA 4-bit ops; ~4× smaller than BF16), `gguf_iq1`
(IQ1_M, 1.75 bpw), `gguf_iq2`, `gguf_iq3`, `gguf_iq4`, `fp8`, `nvfp4`, `mxfp4`,
and `int4` (signed linear INT4, one FP32 scale per 32 weights).

- **On-load packing (`memory.quantize_experts_on_load = true`):** Removes dense
  expert parameters before opening shards and packs one routed tensor at a time
  from safetensors, avoiding the ~228 GB host-RAM spike.
- **Export & direct restore (`memory.frozen_weight_packed_state_path`):**
  Export once and restore layer shards directly (manifest checks variant,
  subfolder, topology, group count, block size, shapes, dtypes, and buffer
  inventory; unmaps shards one by one without duplicating the ~53 GB payload):

```bash
python scripts/tools/export_compressed_weights_packed_state.py \
  --config configs/magi2_preview/train_offload_32gb.toml \
  --output /path/to/magi2-preview-nf4
```

  On the measured H100 `256×448×17` probe, one-time export took `210 s`
  (`56,084,859,648` packed bytes) and direct restore reached step 1 in `330 s`
  (`29,563 MiB` peak VRAM, `69.42 GiB` peak RSS, `3.67 s/step` late median;
  hardware- and workload-specific).
- **Layout flags & artifact versions:**
  - `family_params.nf4_fuse_gate_up = true` writes v3 interleaved gate/up NF4
    artifacts with independent scales (v2 separate artifacts remain readable).
  - `family_params.expert_nvfp4_native_layout = true` writes v9
    contraction-major NVFP4 artifacts for `scaled_mm_fp4` (`memory.nvfp4_scale_rule`
    selects block scaling); older v4 artifacts use the dequantizing path.
  - Fused Triton packed GEMMs (avoiding dense weight materialization for
    forward and `dX`, requiring FP16/BF16 CUDA activations, standard autograd,
    `moe_routed_gemm = "disabled"`): `family_params.expert_fused_fp4`
    (`nvfp4`/`mxfp4`), `expert_fused_gguf` (`gguf_iq2`/`iq3`/`iq4`), and
    `expert_fused_int4` (`int4`). Add `expert_persistent_packed = true` for a
    persistent Triton grid skipping empty groups, and
    `expert_packed_graph_cache_size` (`1..8`) for resident power-of-two CUDA
    Graph buckets (requires `full_dequant`, persistent packed GEMM, and no
    block swap).

### Disk streaming, hybrid execution, and runtime optimizations

- **Disk streaming (`memory.weight_residency_strategy = "stream_disk"`):**
  Streams requested expert groups from `frozen_weight_packed_state_path` via
  `memory.packed_stream_backend`:
  - `staged` — host-backed range reader (uniform, mixed-precision, shared-basis,
    and mixture-basis stores).
  - `direct_io` — Linux `O_DIRECT` aligned (4096 B) reads into host memory.
  - `io_uring` — aligned reads via `MIRAI_PACKED_IO_URING_LIBRARY` and
    `MIRAI_PACKED_IO_URING_MODE` (`legacy`, `fixed`, `fixed_sqpoll`, or
    `fixed_sqpoll_hugepages` requiring a reserved 2 MiB HugeTLB page and SQPOLL
    kernel support; unavailable modes fail at startup).
  - `gds` — GPUDirect Storage via KvikIO `raw_read_async` into bounded aligned
    CUDA slots bypassing host RAM (`gds_async_read_ops`). Optional
    `MIRAI_PACKED_CUDA_ARENA=raw` backs slots outside the PyTorch caching
    allocator (requires CuPy).
  - Shared knobs: `memory.packed_stream_cache_gib`,
    `memory.packed_stream_prefetch_depth`, `memory.expert_transfer_profile_path`,
    `family_params.expert_pinned_staging_gib` (`0..6`), and experimental
    `family_params.expert_prefetch_lookahead` (`1` or `2` future layers via
    sampled residual routing; requires host-backed stream + positive cache).
- **Synthetic storage probe (Linux, no checkpoint required):**

```bash
python -m scripts.agent.probe_moe_runtime \
  --packed-stream-probe-dir ./packed-probe-gen5 \
  --packed-stream-storage-label gen5-single \
  --packed-stream-backend direct_io \
  --packed-stream-prefetch-depth 2
```

  Also accepts `--packed-stream-backend gds` on CUDA GDS hosts and depth `0`
  for demand-only comparison.
- **Hybrid CPU/CUDA packed execution (experimental):** Set
  `family_params.expert_cpu_max_tokens` (`1..10`) to run low-token groups on
  CPU, or set `expert_cpu_max_tokens = 0` with
  `memory.expert_cpu_offload_policy = "roofline"` and
  `memory.expert_cpu_roofline_profile_path` (optional inference-only FP8 CPU
  library). Requires host-backed packed stream, `segmented_recompute`,
  `moe_routed_gemm = "disabled"`, and BF16/`bmm`. Canonical FP32 slot-order
  accumulation preserves combine ordering.
- **INT8 expert activation checkpointing (experimental):** With packed experts
  and `segmented_recompute` (`expert_cpu_max_tokens = 0`),
  `family_params.expert_int8_checkpoint = true` saves routed activations as
  INT8 + FP32 scales (approximate `dX`). Add `expert_int8_checkpoint_offload = true`
  for pinned-host async offload, plus at most one compression mode:
  `expert_int8_checkpoint_lz4 = true` (CUDA nvCOMP, `>= 64 KiB`) or
  `expert_int8_checkpoint_bitpack = true`.
- **Head-local working sets (experimental):** With host-backed packed stream,
  positive cache, and `active_group_dequant`,
  `family_params.expert_working_set_fraction < 1.0` restricts training
  candidates per head for `expert_working_set_hold_steps` (default `4`) and
  optionally anneals over `expert_working_set_anneal_steps`; eval uses the full
  router.

### Paged VRAM arena and CUDA graph sampling

- **Paged expert arena (experimental):** Combine persistent packed modes
  (`expert_persistent_packed = true`, `expert_weight_access = "full_dequant"`,
  uniform packed fields, no expert adapters/aliases, no base block swap or
  resident expert graph cache) with `memory.unified_paged_vram_pool = true` and
  `memory.unified_paged_vram_pool_gib > 0`. Routed experts stay in host RAM and
  share one bounded VRAM arena released before refinement or on session close.
  - `memory.unified_paged_vram_direct_fp4 = true` (requires `nvfp4`/`mxfp4` and
    `sampler_graph = "off"`) reads packed fields directly through device page
    tables during per-layer graph replay, omitting the gather workspace.
  - `family_params.paged_graph_input_workspace_pages > 0` reserves contiguous
    64 KiB pages inside the arena for routed rows, group ends, intermediates,
    and persistent-kernel tile metadata (default `0` keeps separate tensors).
- **Full-transformer preview CUDA graph (`sampler_graph = "required"`, experimental):**
  Captures native batched T2V preview with fixed BF16-source packed layouts
  (2-branch + conditional-only layouts for scheduled CFG; output proxy, CFG
  blend, and Flow-UniPC run outside capture). Never falls back to eager.
  Requires positive `sampler_graph_pinned_gib <= max_pinned_host_gib` (covers
  one private pinned snapshot above `minimum_system_memory_gib`) and rejects
  `direct_fp4`, `paired` CFG, RhymeFlow, sparse attention, caches, chunking,
  swapping, hooks, or already-initialized eager arenas:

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

  Refinement can follow preview: the sampler capture and paged arena release at
  the preview boundary before the separate refiner loads eagerly (and
  `inference.refiner_blocks_to_swap` may swap the refiner under
  `weight_residency_strategy = "block_swap"` without enabling base block swap).

### Structural compression, pruning, and merging

- **Companion, RMSNorm, and router packing:**
  - `family_params.companion_weight_quantization = "fp8"|"nf4"` packs
    attention, shared-expert, and dense MLP projections shard by shard
    (preserving modality dispatch and attention LoRA).
  - `family_params.norm_weight_quantization = "int8"` packs RMSNorm weights
    (FP32 scale per modality/pattern, reconstructed to FP32).
  - `memory.router_quantization = "int8_per_channel"` packs router weights
    (reconstructed to FP32; LoRA/bias unaffected; router calibration artifacts
    unavailable).
- **Mixed expert precision & Hadamard rotation (experimental):** Supply a
  version-2 `memory.expert_precision_plan_path` mapping flattened head-major
  `expert_id` and `w1`/`w2`/`w3` to `bf16`, `nf4`, `gguf_iq1`/`iq2`/`iq3`,
  `fp8`, or `nvfp4` (with `quantize_experts_on_load = true`; exports v5
  artifacts restored with `frozen_weight_packed_state_path` and plan path
  unset). Build plans on a dense checkpoint with
  `scripts/tools/calibrate_expert_precision.py` using
  `model.params.expert_precision_calibration` in `{"imatrix", "alphaq", "contrast"}`
  and `--formats gguf_iq1,gguf_iq2,gguf_iq3,nvfp4,fp8,bf16`. Set
  `family_params.expert_rotation_group_size` (`4`, `16`, `64`, or `256`) for
  block Hadamard input rotation (v6 artifacts; must match calibration and load).
- **Shared-basis & mixture-basis experts (experimental):**
  `family_params.expert_shared_basis_rank > 0` factorizes routed projections
  on load (reloadable via `frozen_weight_packed_state_path` alongside the
  original checkpoint). `expert_mixture_basis_rank > 0` fits gate/up mixtures
  (`expert_mixture_basis_count = 4`, `expert_mixture_basis_steps = 1000`,
  `expert_mixture_basis_down_format = "fp8"`).
- **Head-local expert pruning (experimental):** Set
  `family_params.expert_pruning_plan_path` against the original checkpoint
  (equal retained count per head preserving top-k; use `attn_only` for
  training; composable with `quantize_experts_on_load`, mixed precision, and
  packed export/restore). To run a pruned model's `attn_only` LoRA on the
  original dense checkpoint, leave `expert_pruning_plan_path` unset and set
  `family_params.expert_pruning_adapter_source_plan_path`.
  - *AIMER (data-free):* `build_magi2_aimer_pruning_plan(transformer, keep_fraction=...)`
    or `build_magi2_aimer_pruning_plan_from_shards(transformer, checkpoint_dir, keep_fraction=...)`.
  - *REAP (dataset):* `python scripts/tools/calibrate_expert_pruning.py --config <config> --output <scores.safetensors> --steps <count>`
    (`expert_pruning = "prune"`, `expert_pruning_criterion = "reap"`, dense
    base); pass head-major `scores()` to the plan builder.
  - *DIET (inference CFG):* `python scripts/tools/calibrate_diet.py --config <config> --manifest <requests.json> --output <scores.safetensors> --samples-per-layer <count>`
    (`expert_pruning_criterion = "diet"`, dense base) ->
    `build_magi2_diet_pruning_plan_from_evidence`, or per-head Python helpers
    `capture_magi2_diet_head` + `select_magi2_diet_pruning_plan`.
- **Head-local hierarchical expert merging (experimental):** Set
  `model.params.expert_consolidation = "hierarchical_output"`, run
  `scripts/tools/calibrate_expert_consolidation.py` on the dense base, convert
  via `build_magi2_hierarchical_merge_plan_from_evidence` (or per-head
  `observe_magi2_hierarchical_merge_head` -> `build_magi2_hierarchical_merge_plan`
  -> `apply_magi2_hierarchical_merge`, saved via `Magi2ExpertConsolidationPlan`),
  and load with `family_params.expert_consolidation_plan_path` (dense or
  on-load packed/exported; `attn_only` LoRA; unfused grouped execution reuses
  outputs when routes alias the same physical expert).

## Training

Validate, train, or resume with [`train_offload.toml`](../configs/magi2_preview/train_offload.toml),
[`train_nf4.toml`](../configs/magi2_preview/train_nf4.toml), or
[`train_offload_32gb.toml`](../configs/magi2_preview/train_offload_32gb.toml):

```bash
python scripts/train.py --config configs/magi2_preview/train_offload.toml --dry-run
python scripts/train.py --config configs/magi2_preview/train_offload.toml
python scripts/train.py --config configs/magi2_preview/train_offload.toml --resume <checkpoint-path>
```

- **Adapters:** LoRA only (`adapter.type = "lora"`, `adapter.rank > 0`;
  `rank_dropout` and `lora_parameter_dropout` are rejected). Base weights are
  frozen and only LoRA factors are saved:
  - `attn_only` (default): `.attention.linear_qkv`, `.attention.linear_proj`.
  - `attn_router`: adds `.mlp.moe_mlp.gate` (no native balance/z-loss; monitor
    with `moe_routing_health = true`).
  - `attn_router_routed_experts`: adds individual expert projections on uniform
    packed experts (`grouped`, `moe_routed_gemm = "disabled"`,
    `expert_cpu_max_tokens = 0`; compatible with `expert_int8_checkpoint`).
    Pair with `adapter.expert_selection = "routing_topk"` or an ESFT mode,
    `adapter.sparse_expert_export = true`, and
    `family_params.expert_compact_lora = true` to compact selected rows before
    optimizer construction. ESFT (`"esft_gate"` or `"esft_token"`) calibrates
    flattened head-local expert affinity from downstream samples and supports
    LoRA only for this preset; it remains rejected for presets without routed
    expert targets.
  - Experimental PERFT-E-style parallel low-rank experts are default-off
    (`adapter.perft_e_enabled`) with `adapter.perft_e_experts`,
    `adapter.perft_e_top_k`, and `adapter.perft_e_rank`. The adapter-owned
    router contribution is added at each multi-head MoE boundary, trains with
    the other LoRA parameters, participates in `set_lora_scale`, and is
    included in adapter checkpoints. It is independent of the target preset
    and the packed/pruned expert host.
- **Regional compilation & SAGE:** `training.compile = true` with
  `compile_scope = "regional"` compiles the three mHC regions per layer
  (leaving residency hooks, attention, and expert dispatch outside capture).
  Experimental SAGE CFG alignment (`Magi2SageRuntime`, see
  [`CONFIG_REFERENCE.md`](../CONFIG_REFERENCE.md)) supports `attn_only`,
  `attn_router`, and FP8+`bmm` `attn_router_routed_experts`.
- **Routing-aware batching (experimental):** Profile clip/timestep routes and
  enable `training.routing_batch_profile = "routes.json"` for T2V flow matching:

```bash
python -m scripts.tools.calibrate_routing_batches --config train.toml \
  --output routes.json --max-samples 256 --cache-experts 128 --timestep-bins 8
```

- **Native cache:** `dataset.caption_format = "raw"`; `dataset.auto_preprocess_cache = true`
  (and `dataset.preprocess_raw_media_to_pt = true`) encodes prompts lazily via
  Qwen3.5 and video latents via `vae/Wan2.2_VAE.pth` (trimmed to `8n + 1`
  frames across `dataset.frame_buckets` and spatial multiples of 16;
  precomputed `.pt` latents use shape `[48, T, H, W]`).

### Measured H100 training envelopes

Single-H100 80 GB, batch size 1, rank-16 `attn_router` LoRA, BF16 compute, NF4
packed experts, whole-block recomputation (synchronized wall time excluding
startup; hardware- and workload-specific):

| Cache workload | Memory policy | Step time | Peak allocated VRAM | Peak process RSS |
|---|---|---:|---:|---:|
| `256×448×17` | 31 swapped blocks, 384-group dequant | 3.80 s median | 29,421 MiB | 69.84 GiB |
| `512×512×33` (`[48, 9, 32, 32]`) | FlexAttention, 31 swapped blocks, 512-group dequant, `segmented_recompute`, Triton SwiGLU7, 40% cap | 7.88 s late median (steps 2–6) | 30,679 MiB | 69.88 GiB |

With a direct packed artifact and `model.hash_snapshot_contents = false`,
startup through residency staging measured `57.49 s` (`8.20 s` build/restore,
`2.98 s` adapter attach, `46.32 s` residency staging) and a complete 1-step
run took `98.38 s` (`hash_snapshot_contents = true` restores full bytewise
hashing).

### Measured RTX PRO 6000 Blackwell (SM120) training envelope

Measured at commit `73854b9` on one NVIDIA RTX PRO 6000 Blackwell Server
Edition (96 GB, `sm_120`) under PyTorch `2.14.1+cu130`, Triton `3.8.0`,
FlashInfer `0.7.6.post1`, and `bitsandbytes 0.49.2` (batch size 1, rank-16
`attn_router` LoRA, BF16 compute, NF4 packed experts, `paged_adamw_8bit`, 5
steps, `skipped_steps = 0`, loss `0.694 → 0.321`):

| Cache workload | Memory policy | Peak allocated VRAM | Peak reserved VRAM | Peak process RSS |
|---|---|---:|---:|---:|
| `256×448×17` | 16 swapped blocks, 384-group dequant, `segmented_recompute`, Triton SwiGLU7 | 45,814 MiB | 48,284 MiB | 68.16 GiB |

### MAGI-2 routing-collapse telemetry

`model.params.moe_routing_health = true` (default `false`) attaches a detached
`no_grad` observer across all `36 × 12 = 432` routing surfaces
([`routing_collapse.py`](../mirai/core/models/magi2_preview/routing_collapse.py),
[`collapse.py`](../mirai/core/moe/monitoring/collapse.py)) without modifying
forward outputs or eval/inference paths (`emits_router_metrics = true` only
when enabled). Each surface reduces to five scalars on device against a
minority-share baseline of one fifth of uniform `1 / 256`
([arXiv:2605.19378](https://arxiv.org/abs/2605.19378)):

| Metric | Meaning |
|---|---|
| `moe_minority_expert_share` | Mean share of routed slots held by each router's least-used expert |
| `moe_normalized_minority_share` | Same share divided by uniform `1/num_experts` (`1.0` is balanced) |
| `moe_dead_expert_fraction` | Mean fraction of experts receiving zero routed slots |
| `moe_underused_expert_fraction` | Mean fraction of experts below the health baseline |
| `moe_collapsed_router_fraction` / `moe_collapsed_router_count` | Routers under baseline this step |
| `moe_worst_normalized_minority_share` | Worst router's normalized minority share |
| `moe_max_collapse_duration` | Longest consecutive collapsed run (steps) |
| `moe_collapse_rebound_count` | Routers recovering above baseline after sustained collapse |
| `moe_collapse_plateau_fraction` | Collapsed routers whose share stopped moving over the window |
| `moe_deadlocked_layer_count*` / `moe_max_deadlock_duration*` | Shared dominant-side deadlock counters including depth quartiles |

`moe_expert_output_cossim` stays unavailable (the tap sees only selected top-k
indices, not the full router score matrix); router-update underflow uses the
shared gradient-breakdown path.

### Empty-prompt Qwen artifact

Optional standalone artifact storing the unquantized BF16 Qwen3.5 encoder's
FP32 output for the literal empty string plus token IDs, attention mask,
checksums, and text-encoder tree identity. Does not enable SAGE training or
change native CFG (native unconditioned CFG uses zero text tokens without this
artifact):

```bash
python -m mirai.core.models.magi2_preview.empty_conditioning \
  --model-path /path/to/magi2-snapshot \
  --output /path/to/empty-qwen.safetensors --device cuda
python -c 'from mirai.core.models.magi2_preview.empty_conditioning import load_magi2_empty_conditioning; c = load_magi2_empty_conditioning("/path/to/empty-qwen.safetensors", model_path="/path/to/magi2-snapshot"); b = c.batch(2); print(b["magi2"].shape, b["text_mask"].shape)'
```

## Inference

Inference uses the same native denoiser and residency path as training,
supporting `text_to_video` and `image_to_video`. `ModelFamilyProvider.generation_defaults()`
sets `896×512`, `249` frames, `100` Flow-UniPC steps, CFG `5.0`, and the
vendored released negative prompt (explicit CLI flags override):

```bash
python scripts/infer.py \
  --config configs/magi2_preview/inference_offload.toml \
  --prompt "..." \
  --out outputs/clip.mp4
```

[`inference_offload_32gb.toml`](../configs/magi2_preview/inference_offload_32gb.toml)
targets a 32 GiB GPU / 128 GiB host by streaming all `40` preview blocks
asynchronously with 1-block prefetch, NF4 experts, fused Triton SwiGLU7, and
staged INT8 Qwen3.5 (`stage_text_encoder_before_denoiser = true`; incompatible
with `keep_text_encoder_resident = true`; `inference.keep_vae_resident = false`).
On larger GPUs, start from the same profile and reduce `inference.blocks_to_swap`
while retaining `async`, `block_swap`, and `memory.block_swap_prefetch_depth = 1`.

Measured denoise-loop envelopes on one H100 80 GB (measured under PyTorch
`2.9.1+cu128`; `pyproject.toml` pins `torch==2.8.0`; 32 GiB row used portable
FlexAttention with a 39% allocator cap; workload- and hardware-specific):

| Profile | Workload | Denoise time | Time / step | Peak allocated VRAM | Peak process RSS |
|---|---|---:|---:|---:|---:|
| H100 resident, native FA3 | `512×512×57`, 5 steps | 13.23 s | 2.65 s | 71,362 MiB | — |
| H100 20-block async streaming, native FA3 | `896×512×249`, 5 steps | 74.81 s | 14.96 s | 70,141 MiB | 112.43 GiB |
| 128/32 envelope, all 40 blocks async | `512×512×57`, 5 steps | 20.82 s | 4.16 s | 26,368 MiB | 112.64 GiB |

Quantized Qwen3.5 conditioning is explicitly lossy (measured embedding cosine
vs BF16: `0.99922` for INT8, `0.99253` for NF4).

Measured `inference/bench.py` envelopes at commit `73854b9` on one NVIDIA RTX
PRO 6000 Blackwell Server Edition (96 GB, `sm_120`, PyTorch `2.14.1+cu130`,
Triton `3.8.0`, FlashInfer `0.7.6.post1`, `bitsandbytes 0.49.2`; resident NF4
packed experts with FlexAttention; first-run denoise includes compile overhead):

| Profile | Workload | Denoise time | Decode time | Peak allocated VRAM | Peak host RSS |
|---|---|---:|---:|---:|---:|
| Resident NF4, FlexAttention (T2V) | `512×512×57`, 5 steps | 29.01 s | 6.45 s | 78,904 MiB | 111.26 GiB |
| Resident NF4, FlexAttention + Triton router (T2V) | `512×512×57`, 5 steps | 27.09 s | 3.81 s | 78,904 MiB | 109.01 GiB |
| Resident NF4, FlexAttention (T2V) | `256×448×57`, 6 steps | 27.67 s | 6.23 s | 77,272 MiB | 109.78 GiB |
| Resident NF4, FlexAttention (First-frame I2V) | `256×448×57`, 6 steps | 28.02 s | 6.32 s | 77,432 MiB | 108.15 GiB |

Also verified end to end on RTX PRO 6000 Blackwell at `73854b9`: 30-layer
refiner (eager and `refiner_cuda_graph = "resident"`), BASA + branch expert
cache + Triton router (`256×448×57`, 6 steps, `23 s` denoise), and RhymeFlow
(`0.5`, Euler). Note that `sampler_graph = "required"` requires
`unified_paged_vram_pool` with a fused packed expert format (`fp4`/`gguf`/`int4`,
not `nf4`), and `sparse_attention_mode = "basa"` rejects `--refine`.

### First-frame I2V

The Preview checkpoint accepts a Wan2.2 image reference (`eager=True`,
`ref_image_type` `"original"` or `"square"`) and a pooled Qwen3.5 `<Figure 1>`
embedding. Mirai labels the reference as the first frame in the positive prompt
and passes it through the released CFG policy; the first decoded frame is
generated by the model. Supply a local image with `--input-image` (external
audio is rejected by the I2V contract):

```bash
python scripts/infer.py --config configs/magi2_preview/inference_i2v_nf4.toml \
  --input-image first.png --prompt "A red paper boat drifts gently across a pond." \
  --frames 57 --height 256 --width 448 --out outputs/boat.mp4
```

[`inference_i2v_nf4.toml`](../configs/magi2_preview/inference_i2v_nf4.toml)
stages Wan2.2 and NF4 Qwen3.5 before placing the block-swapped transformer
(install `accelerate` for Transformers' device-mapped NF4/INT8 Qwen loading).
`--refine` reuses the sampled video and text embeddings as in the
[SandAI I2V reference](https://github.com/SandAI-org/MAGI-2-preview/blob/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61/inference/pipeline/inference_engine.py).

For paired T2V/I2V benchmarking on one exclusive GPU, configure model paths in
the NF4 profiles, place a first frame at `models/benchmark/first.png`, and run:

```bash
python inference/bench.py --matrix inference/magi2_preview/benchmark_i2v_a100.toml \
  --out outputs/bench/a100-40gb
```

Repeat on an 80 GB GPU with a separate `--out` directory; `timings.jsonl`
records GPU model, load/conditioning/denoise/decode times, peak CUDA allocation
and reservation, and peak host RSS.

### Generation length and output frame rate

The preview transformer runs on a **25 fps timeline at temporal stride 8**
(`vae_stride = [8, 16, 16]`, `time_pos_fps = 3.125`): `T` latent frames span
`8 * (T - 1) + 1` requested frames (`--frames` must satisfy `8n + 1`). Latent
`T = 32` (`249` frames, ~10 s) is the native preview horizon (`T > 32` is
refiner space and rejected on preview); the empirical preview envelope is
**57 to 249 frames** (`T = 8..32`; training cache accepts any `8n + 1` length,
while `logging.sample_frame_count` must stay inside the generation envelope).

Preview-only TurboVAE decoding is **half-rate** (`4 * (T - 1) + 1` physical
frames, written at **12.5 fps** by default; `--refine` outputs full **25 fps**):

| `--frames` | Latent `T` | Preview decoded frames | Duration at 12.5 fps |
|---:|---:|---:|---:|
| 57 | 8 | 29 | 2.3 s |
| 121 | 16 | 61 | 4.9 s |
| 249 | 32 | 125 | 10.0 s |

### Solvers, CFG, attention, and caching

- **Solvers & CFG:** Native sampler uses Flow-UniPC (`--scheduler unipc`;
  `logging.sample_solver = "unipc"`). `inference.cfg_mode = "batched"` packs
  both branches into one `B=2` forward; experimental `"paired"` evaluates two
  `B=1` branches per layer over one residency cycle (requires
  `expert_feature_cache = "off"`). `inference.cfg_interval` and
  `inference.uncond_reuse_stride` also require `expert_feature_cache = "off"`.
  Experimental `inference.rhymeflow_keyframe_density < 1.0` enables RhymeFlow
  Euler sampling (batched CFG, `sampler_graph = "off"`).
- **Attention & sparse attention:** Preview `model.attention_backend` accepts
  `auto` (Hopper FA3 with local sink correction when installed, else portable
  FlexAttention), `flex` (sink-aware trainable backward), experimental `flash4`
  (packed FA4 with LSE), and experimental inference low-bit backends (`vc_fp8*`,
  `mx_fp4*`, `qk4v8_mpfa*`). `sage`, `sage2`, `open_vc`, `flashinfer_nvfp4_sm120`,
  and VSQA backends are rejected. Experimental sparse attention
  (`inference.sparse_attention_mode` in `{"basa", "ab_sparse", "hva", "spade"}`)
  requires batched CFG, `attention_backend = "auto"`, and `sampler_graph = "off"`.
- **Caching, prompt rewriting & audio ablation:** `inference.expert_feature_cache`
  requires `memory.moe_kernel_backend = "grouped"`. `inference.diffusion_cache_threshold > 0`
  reuses whole branch predictions within the drift bound. `inference.prompt_rewriter = "magi2_structured"`
  calls an OpenAI-compatible chat endpoint (`MIRAI_MAGI2_REWRITER_BASE_URL`,
  `MIRAI_MAGI2_REWRITER_MODEL`, optional `MIRAI_MAGI2_REWRITER_API_KEY` and
  `MIRAI_MAGI2_REWRITER_CACHE_DIR`). To compare automatic vs zero Gaussian audio
  tokens:

```bash
python -m mirai.core.models.magi2_preview.audio_ab \
  --config configs/magi2_preview/inference_offload.toml \
  --output audio-ab --prompt "A kite over the sea" --seed 17 --seed 23
```

### Refiner stage

The optional, default-off refiner is a separate 30-layer dense transformer
(`refiner/`, no routed experts) that upsamples a finished preview latent to
full `25` fps (`8 * (T - 1) + 1` frames) with zero audio tokens
(`magi2_refiner_audio_noise_scale = -1` sentinel):

1. **Resample:** Trilinearly interpolates `[48, T, H, W]` to
   `[48, 2T - 1, H', W']` (`align_corners=True`, default `1920×1088`).
2. **Re-noise:** Applies one variance-preserving corruption
   `x * sigma + n * sqrt(1 - sigma^2)` at a fixed zero-terminal-SNR index.
3. **Denoise:** Short Flow-UniPC pass with conditional/unconditional branches
   run as two `B=1` forwards sharing each staged layer.
4. **Decode:** TurboVAE (`magi2_refiner_vae_stride = [4, 16, 16]`) decodes to
   full `25` fps using geometry-bounded temporal chunking (`7/7` at preview,
   `2/2` at full `1920×1088`, overridable via `vae_decode_chunk_size`, plus
   experimental CPU spatial tiling via `vae_decode_tile_size` /
   `vae_decode_tile_overlap`).

- **Memory, graphs & measurements:** Preview releases off device before the
  refiner allocates. On one 80 GiB H100 (`63×68×120` 1088p latent), warm paired
  CFG measured `55.33–58.94 s/step` (vs `71.47 s` separate), strict-shard
  validation `71.04 s` (`62,266 MiB` VRAM, `425.71 GiB` RSS), and full 5-step
  refinement `324.76 s` (`65,315 MiB` VRAM). Full `1920×1088` exceeds 32 GiB
  VRAM (`7.85 GiB` attention output workspace + `19.43 GiB` live tensors); use
  smaller `--refiner-height`/`--refiner-width` on 32 GiB cards. Experimental
  `family_params.refiner_cuda_graph` (`"off"`, `"resident"`, `"staged"`;
  requires `refiner_weight_quantization = "none"` and no refiner block swap)
  captures per-branch `B=1` transformer compute; set
  `MIRAI_MAGI2_REFINER_FIXED_ATTENTION=1` for fixed-range attention capture.

Single-process or memory-bounded two-process refinement (validates `refiner/`
and flags before base denoise starts):

```bash
python scripts/infer.py --config configs/magi2_preview/inference_offload.toml \
  --refine --prompt "..." --out outputs/clip.mp4

# Two-process boundary via saved preview latent:
python scripts/infer.py --config configs/magi2_preview/inference_offload.toml \
  --prompt "..." --out outputs/preview.mp4
python scripts/infer.py --config configs/magi2_preview/inference_offload.toml \
  --decode-latent outputs/preview.pt --refine --prompt "..." --out outputs/refined.mp4
```

| Flag | MAGI-2 behavior when unset |
|---|---|
| `--refiner-steps`, `--refiner-cfg`, `--refiner-shift` | Uses released refiner profile (`--refiner-shift` falls back to preview `shift`). |
| `--refiner-height` / `--refiner-width` | `1088` / `1920` delivery target (multiples of 16). |
| `--refiner-scheduler` | `unipc` only (other solvers rejected). |
| `--refiner-t-thresh`, `--refiner-sigma-tail-steps` | **Rejected** (MAGI-2 uses single table-index re-noising). |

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
- **Inference-decoupled MAGI-2 top-k** — Experimental inference-only execution/normalization top-k split with per-layer and timestep schedules, bounded expert-union telemetry, and fixed-graph rejection.

## Model-specific configuration

Only keys with MAGI-2-specific values or contracts are summarized here. Full
schemas and shared keys live in [`CONFIG_REFERENCE.md`](../CONFIG_REFERENCE.md).

| Key | MAGI-2 Preview values and behavior |
|---|---|
| `model.type` | `magi2-preview` (alias `magi-2-preview`). |
| `model.path` | Snapshot root (`preview/`, `text_encoder/`, `vae/`, `turbo_vae/`, optional `refiner/`) or `preview/` directly. |
| `model.attention_backend` | `auto`, `flex` (sink-aware training), experimental `flash4` (packed FA4 with LSE), or inference low-bit `vc_fp8*` / `mx_fp4*` / `qk4v8_mpfa*`. Rejects `sage`, `sage2`, `open_vc`, `flashinfer_nvfp4_sm120`, and VSQA. |
| `model.params.variant` | `magi2-preview-114b-a6b`. |
| `model.params.strict_native_assets` | Requires complete validated native assets (`true` in shipped preset). |
| `model.params.flow_shift` | Preset `7.0` (matches release `evaluation_config.shift`). |
| `model.params.moe_routing_health` | Enables the detached 432-surface routing-collapse tap (`false` default; gates `emits_router_metrics`). |
| `model.params.expert_precision_calibration` | `imatrix`, `alphaq`, or `contrast` for `calibrate_expert_precision.py`. |
| `family_params.config_path` / `refiner_config_path` | Optional JSON overrides for vendored `magi2_preview.json` / `magi2_refiner.json`. |
| `family_params.audio_tokens` | Gaussian audio-track length (`-1` derives from frame count; `>= 0` fixes length). |
| `family_params.companion_weight_quantization` | `none` (default), `fp8`, or `nf4` (CUDA + bitsandbytes) for attention, shared-expert, and dense MLP weights. |
| `family_params.norm_weight_quantization` | `none` (default) or `int8` for frozen RMSNorm weights. |
| `family_params.nf4_fuse_gate_up` | `true` exports v3 interleaved gate/up NF4 artifacts (loader also accepts v2). |
| `family_params.expert_nvfp4_native_layout` | `true` exports v9 contraction-major NVFP4 artifacts for `scaled_mm_fp4`. |
| `family_params.expert_fused_fp4` / `expert_fused_gguf` / `expert_fused_int4` | Experimental Triton fused-dequant grouped GEMMs (`nvfp4`/`mxfp4`, `gguf_iq2`/`iq3`/`iq4`, `int4`). |
| `family_params.expert_persistent_packed` / `expert_packed_graph_cache_size` | Persistent Triton packed grid and resident power-of-two CUDA Graph cache (`0..8`; requires `full_dequant`, no block swap). |
| `family_params.sampler_graph` / `sampler_graph_pinned_gib` | Full-transformer batched preview CUDA graph (`off` / `required`) and host pinned snapshot budget (`<= max_pinned_host_gib`). |
| `family_params.paged_graph_input_workspace_pages` | Optional 64 KiB pages reserved inside the paged arena for contiguous graph inputs/intermediates (`0` default). |
| `family_params.expert_router_backend` | `torch` (default) or experimental `triton` for CUDA inference sigmoid routing. |
| `family_params.expert_pinned_staging_gib` / `expert_prefetch_lookahead` | Host-backed stream staging ring (`0..6` GiB) and lookahead depth (`0`, `1`, or `2`). |
| `family_params.expert_cpu_max_tokens` | Static token threshold (`0..10`) for hybrid CPU/CUDA packed execution (`0` disables; required for `roofline`). |
| `family_params.expert_int8_checkpoint*` | `expert_int8_checkpoint`, `_offload`, `_lz4`, `_bitpack` for INT8 segmented-recompute activation compression. |
| `family_params.expert_working_set_*` | `fraction`, `hold_steps` (`4`), `anneal_steps` (`0`) for head-local packed-stream training subsets. |
| `family_params.expert_compact_lora` | Compacts selected routed-expert LoRA rows before optimizer build (with `routing_topk` or ESFT + `sparse_expert_export`). |
| `family_params.expert_rotation_group_size` | `0` (off), `4`, `16`, `64`, or `256` for block Hadamard expert input rotation (v6 artifacts). |
| `family_params.expert_shared_basis_rank` / `expert_mixture_basis_*` | Shared-basis rank and mixture-basis (`rank`, `count`, `steps`, `down_format`) expert factorization. |
| `family_params.expert_pruning_plan_path` / `*_adapter_source_plan_path` / `expert_consolidation_plan_path` | Source-bound head-local pruning plan, dense-base adapter portability plan, and hierarchical merge plan. |
| `family_params.refiner_subfolder` | Snapshot subdirectory for refiner shards (`refiner` default; relative path only). |
| `family_params.refiner_attention_backend` | `auto` (`torch.ops.magi2` -> Hopper MagiAttention -> portable FlexAttention), `native_flex`, `vendor_eager`, or experimental `range_flash4` (packed FA4 with LSE, up to 16,384 K / 8,192 Q rows). |
| `family_params.refiner_query_chunk_size` | Experimental query chunk bound for `refiner_attention_backend = "native_flex"` (`0` default). |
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
| `inference.stage_text_encoder_before_denoiser` / `text_encoder_weight_quantization` | Sequential Qwen3.5 staging (`none`/`int8`/`nf4`; `int8`/`nf4` require `accelerate`; incompatible with `keep_text_encoder_resident = true`). |
| `inference.prompt_rewriter` | `none` (default) or `magi2_structured` (`MIRAI_MAGI2_REWRITER_*` env vars). |
| `inference.refiner_blocks_to_swap` | Independent refiner block-swap count (usable with paged base preview + `weight_residency_strategy = "block_swap"`). |
| `logging.sample_solver` / `--scheduler` | `unipc` (native Flow-UniPC; experimental RhymeFlow uses Euler). |
