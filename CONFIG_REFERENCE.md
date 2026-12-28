# Mirai config reference

The TOML config file is the single entry point to a training run. Every
behaviour toggle is a key documented here; there are no hidden constructor
arguments. Environment variables exist only as operational overrides for a small
perf/infra subset (see the appendix), never as the primary control surface.

This file is kept exhaustive by
[`tests/test_config_reference_coverage.py`](tests/test_config_reference_coverage.py),
which asserts the documented key set equals
[`mirai.config.schema.all_config_keys()`](mirai/config/schema.py) in
both directions. An undocumented key or a documented-but-nonexistent key fails
the suite.

## Merge order

[`load_config`](mirai/config/loader.py) resolves a run in three layers,
deep-merged left to right (later wins):

```
defaults/<family>.toml  →  presets/<preset>.toml  →  your config.toml
```

- The **defaults** file is chosen by the resolved model family's
  `config_defaults_name` (falls back to `defaults/moe.toml` when `model.type`
  is unset). It is always loaded and merged underneath your config, whether or
  not `preset` is set.
- The **preset** is `presets/<preset>.toml`, selected by the root `preset` key.
- Your file wins every conflict.

## Validation — three layers

Validation is deliberately split across three modules; a key can be rejected at
any layer.

1. **Shape / whitelist / coercion** —
   [`mirai/config/schema.py`](mirai/config/schema.py). Every table has a
   closed allowed-key set; an unknown key is a hard error with a "did you mean"
   hint. Example: `[training] batch_szie = 2` → `Unknown config key
   'training.batch_szie'. Did you mean 'batch_size'?`. Types are coerced here and
   path strings are rejected if they contain control characters.
2. **Cross-key contract rules** —
   [`mirai/core/training/runtime/contract.py`](mirai/core/training/runtime/contract.py).
   Numeric ranges, enum membership, and cross-key incompatibilities. Example:
   `training.activation_cpu_offload = true` with `training.compile = true` is
   rejected before runtime.
3. **Model-capability gating** —
   [`mirai/core/training/runtime/trainer.py`](mirai/core/training/runtime/trainer.py).
   Per-family
   rejection of memory features the resolved provider does not implement.
   Example: `memory.frozen_weight_packed_state_path` requires a supported
   packed `frozen_weight_quantization` format (`fp8`, `int8`, `nf4`,
   `gguf_iq4`–`gguf_iq1`, `mxfp8_e4m3`, `mxfp4`, `nvfp4`, or `w4a8`) **and**
   the family to declare the `packed_frozen_weight_state` capability; otherwise
   it is rejected before model construction.

Legend used below: **opt-in** = default is off/false/none/0/disabled;
**on** = active by default. "rc:" points to
[`runtime/contract.py`](mirai/core/training/runtime/contract.py); "tr:" points
to [`runtime/trainer.py`](mirai/core/training/runtime/trainer.py).

---

## Presets

`preset = "<name>"` selects `mirai/config/presets/<name>.toml`. Keys each preset
sets (on top of the family defaults file):

### `defaults/moe.toml` (shared MoE-video defaults, loaded before a family preset)

- `[model]`: type, path, dtype, attention_backend, hash_snapshot_contents
- `[model.params]`: variant, flow_shift, vae_chunk_size, strict_native_assets,
  num_experts, experts_per_token, shared_experts, hidden_size, num_layers,
  attention_heads, latent_channels, patch_size,
  moe_aux_loss_weight, moe_router_z_loss_weight
- `[strategy]`: type
- `[training]`: batch_size, gradient_accumulation, max_steps, objective,
  loss_function, gradient_checkpointing
- `[optimizer]`: type, lr, weight_decay
- `[adapter]`: type, target_preset, rank, alpha
- `[dataset]`: path, cache_path, frame_buckets
- `[logging]`: output_dir, save_every_n_steps, sample_every_n_steps
- `[memory]`: frozen_weight_quantization,
  frozen_weight_quantization_strategy, weight_residency_strategy,
  expert_weight_access, expert_dequant_chunk_size, quantize_experts_on_load,
  router_quantization, moe_kernel_backend, moe_expert_autograd,
  moe_activation_backend

Model-family preset inventories and their family-specific behavior belong in
the corresponding model-support reference.

---

## `[root]`

### `preset`

- **Type:** str?
- **Default:** none

Selects `presets/<preset>.toml` and triggers loading of the family defaults file
([`loader.py`](mirai/config/loader.py), lines 65–77). Omitting it parses your file
with dataclass defaults only.

## `[model]` — ModelConfig

### `type`

- **Type:** str
- **Default:** `"lingbot-video"`
- **Allowed / range:** must resolve to a registered sparse-MoE provider ([`runtime_policy.py`](mirai/config/runtime_policy.py))

Model-family selector; drives provider + defaults file ([`providers.py`](mirai/core/models/providers.py), [`loader.py`](mirai/config/loader.py)). Top-level `model.variant` is explicitly rejected — use `model.params.variant`.

### `path`

- **Type:** str
- **Default:** `"./models/lingbot_video"`
- **Allowed / range:** no control chars

Checkpoint root dir ([`base.py`](mirai/core/models/base.py), active model provider).

### `dtype`

- **Type:** str
- **Default:** `"bf16"`
- **Allowed / range:** `bf16`, `bfloat16`, `fp16`, `float16`, `f16`, `half`,
  `fp32`, `float32`, `f32`

Compute/param dtype ([`base.py`](mirai/core/models/base.py), models/*).

### `attention_backend`

- **Type:** str
- **Default:** `"auto"`
- **Allowed / range:** `auto`, `cudnn`, `flash`, `flash3`, `flash4`, `flex`, `sage`, `sage2`, `flashinfer_nvfp4_sm120`, `open_vc`, `vc_fp8`, `mx_fp4`, `mx_fp4_native_qk`, `mx_fp4_sequence_v`, `mx_fp4_sequence_v_native`, `mx_fp4_sequence_v_triton_pnq`, `mx_fp4_sequence_v_triton_fused`, `mx_fp4_sequence_v_cuda`, `vc_fp8_cuda`, `mx_fp4_cuda`, `nvfp4_vsqa`, `nvfp4_vsqa_native_qk`, `nvfp4_vsqa_compiled_efq`, `nvfp4_vsqa_triton_efq`, `qk4v8_mpfa`, `qk4v8_mpfa_native`, `nvfp4_vsqa_cuda`, `qk4v8_mpfa_cuda`

Model-agnostic attention kernel policy. `auto` uses PyTorch SDPA for
dense/masked attention; for packed variable-length attention it selects an
available FA4→FA3 kernel, then falls back to an exact per-sequence PyTorch SDPA
reference path. `cudnn` and `flash` force the corresponding PyTorch SDPA
backend; `flash3` and `flash4` require the official optional packages and
compatible CUDA capability. `flex` selects PyTorch FlexAttention, which has a
backward pass and therefore serves training as well as inference; packed
variable-length execution builds a document block mask so samples stay
isolated. MAGI-2 retains its per-head attention sinks, reuses document masks
for matching packed layouts, and omits the document mask when one document
covers all query and key tokens
([`flex_attention.py`](mirai/core/models/magi2_preview/flex_attention.py)).
Explicit backends fail rather than silently falling back; the low-bit reference
and any low-bit provider that declares mask support also accept masks.

`vc_fp8` and `mx_fp4` select experimental, inference-only eager PyTorch
references. The former jointly permutes keys and values by per-KV-head value
clusters, de-means value blocks, quantizes residuals and uses ExpCast for the
probability product while restoring means using unquantized softmax mass. The
latter applies normalized Q/K Hadamard rotation, E2M1 MXFP4 UOS and PNQ using
the same quantized exponential weights in numerator and denominator. Each
32-value UOS block uses an E8M0 scale of `2 ** ceil(log2(amax / 7.25))` and
nearest E2M1 levels up to 6. Masks retain
their original logical key positions; packed documents and GQA remain isolated.
MAGI-2 sink logits contribute to the denominator with zero values, while model
output gating remains outside attention. All-masked rows with no finite sink
produce zero. The reference materializes scores and clustering distances and
rejects either workspace above 4,194,304 elements. It synchronizes packed offsets
and does not support CUDA graph capture. Evaluate against default attention on
the target workload; the reference is not a fused kernel.
LingBot rejects a separate mask on its packed path and rejects combinations with
sparse attention policies, sparse caches, or attention-score capture.

`model.attention_backend = "open_vc"` explicitly selects the experimental,
default-off Open-VC backend for LingBot's unmasked, batch-one BF16 dense
self-attention with head dimension 128. Its native path uses the provider's
online K/V grouping; the low-level Python API also accepts a caller permutation,
while the deterministic reference requires one. The pinned implementation
normalizes by decoded ExpCast probabilities and requires Linux, SM100 or SM103,
CUDA 13, PyTorch 2.9 or newer, and the exact pinned source distribution. Masks,
sinks, softcap, causal or local windows, training, packed attention, context
parallelism, CUDA graph capture, and Q/K/V values outside the finite FP8 range
[-448, 448] are unsupported. MAGI-2 requires attention sinks and Agnes uses
packed grouped-query attention, so those family providers reject this backend.
It is selected explicitly and is never part of `auto`.

`mx_fp4_native_qk` uses packed MXFP4 hardware QK and the channel-axis value
quantization of `mx_fp4`. `mx_fp4_sequence_v` is a separate reference that
quantizes V in 32-value E2M1/E8M0 UOS blocks along the key sequence axis. Its
`mx_fp4_sequence_v_native` counterpart uses packed MXFP4 GEMMs for QK and PV;
softmax, PNQ quantization and denominator handling remain in PyTorch. The QK-only
path uses decoded probability weights directly. The native PV path derives packed
probabilities and their denominator from the same quantization. These two
`_native` modes require CUDA SM12x and Triton 3.6 or newer with `tl.dot_scaled`;
they are inference-only. They process one batch and query head at a time in query tiles,
retaining all keys and sinks in each row. The policy's `max_score_elements`
(default 4,194,304) bounds each materialized score or PNQ temporary, including
the PNQ row width rounded up to a multiple of 32. It is not a total-memory
limit; Q/K/V, payloads, outputs and concurrent temporaries are separate. A
request fails when the limit cannot fit one padded key-plus-sink row.

`mx_fp4_sequence_v_triton_pnq` is an experimental, default-off staged PNQ
backend. It retains the native MXFP4 QK/PV GEMMs, exact row-global PyTorch score
shifting and exponentiation, and PyTorch UOS scale calculation; Triton packs and
decodes PNQ values with E2M1 round-to-nearest-even. The denominator remains the
logical-width FP32 reduction over those same decoded probabilities. This stages
PNQ packing and decoding only; it does not fuse QK, softmax, and PV. It uses the
same SM12x and Triton capability guard as the existing native MXFP4 modes and is
not selected by `auto`.

`mx_fp4_sequence_v_triton_fused` is an experimental, default-off prototype for
native SM12x Triton inference. It routes through the lazy low-bit owner for
dense and packed LingBot and Agnes inference and packed MAGI-2 Preview
attention. Each CTA processes 16 query rows. Up to 256 key-plus-sink columns
fit in one tile padded to a power of two with a minimum width of 64. Longer
contexts use two passes over 64-column tiles, first finding the complete row
maximum and then accumulating PNQ/PV and the decoded denominator. The logical
row is capped at 32,768 columns. Q/K dimensions must be 64–256 and value
channels 16–128. Unsupported layouts or configurations fail closed. The
backend must be selected explicitly.

`mx_fp4_sequence_v_cuda` selects a distinct, explicitly registered fused provider
for the `MX_FP4_SEQUENCE_V` reference contract. For each query row, the provider
must compute one maximum across all key and sink logits before exponentiation;
tile-local shifts followed by rescaling do not preserve UOS quantization. It must
decode the E2M1/E8M0 PNQ probabilities and use those same decoded values in both
the PV numerator and the denominator. The denominator sums decoded probabilities
over keys and sinks, while only key probabilities multiply sequence-axis V.

`vc_fp8_cuda`, `mx_fp4_cuda` and `mx_fp4_sequence_v_cuda` select explicitly
registered kernel providers. Each fails if none is registered or if the provider
does not advertise its exact mode, actual CUDA capability, and requested
mask/GQA/sink/softcap features. `mx_fp4_cuda` retains the channel-axis `MX_FP4`
contract; the sequence-axis provider must advertise `MX_FP4_SEQUENCE_V`. No such
full attention kernel ships with Mirai. The CPU numerical contract is `python -m pytest
mirai/core/inference/contracts/lowbit_dit_attention.py -q`.
On an exclusive CUDA device, `python scripts/agent/probe_lowbit_dit_attention.py
--backend vc_fp8 --backend mx_fp4 --backend flash4 --backend sage2` records
synthetic FP32-dense error, latency and memory. It labels the first two as eager
references. For a registered provider add `--provider-factory module:factory`
and select `--backend vc_fp8_cuda`, `--backend mx_fp4_cuda` or
`--backend mx_fp4_sequence_v_cuda`; the sequence-axis provider also reports its
error against the paired `mx_fp4_sequence_v` reference. An unavailable requested
kernel fails the probe.

`qk4v8_mpfa` selects an experimental inference-only eager reference using
centered, block-scaled NVFP4 Q/K, rank-one score compensation, FP8 probability
and value operands, and FP32 accumulation. The score row constant is retained
for sink and softcap semantics. Packed documents, GQA, masks, and MAGI-2 sink
logits use the same logical contracts as the other low-bit references.

`qk4v8_mpfa_native` is a separate experimental, inference-only SM120 backend.
It uses PyTorch block-scaled NVFP4 QK and tensorwise E4M3 PV matmuls with the
same full-sequence Q/K centering, rank-one correction, full-sequence per-KV-head
V scale, and logical probability blocks as the reference. It tiles native QK,
bias, and attention scores along queries for each batch/head; the policy's
`max_score_elements` bounds each logical tile across all keys and sinks, and
fails closed when one complete key-plus-sink row cannot fit. The online
denominator uses the unrounded exponential; only the numerator operand is
rounded to E4M3. Global keys precede sink logits, and `value_block_size` keeps
the reference's key-plus-sink recurrence partition. Packed documents are
evaluated separately, and masks, GQA, sink logits, softcap and output dtype
follow the reference. Native K and E4M3 V retain the input KV-head count; each
physical NVFP4 key operand is shared across the query tiles and query-head
group assigned to that KV head. The eager reference retains its full-score allocation
and original total score limit; native quantized payloads and hardware padding
are additional workspace. Physical FP8 dimensions are zero-padded and trimmed.
Prepared E4M3 V blocks are retained per batch/KV head only when multiple query
heads reuse them and their padded storage fits an internal 64 MiB one-head
staging budget. Otherwise the native path packs each block when consumed.
CUDA graph capture, gradients and an empty value dimension are unsupported.
Both the NVFP4 and FP8 PyTorch backends must be available; incompatible
operators fail on use without a fallback. The synthetic fake-provider contract
is `python -m pytest
mirai/core/inference/contracts/nvfp4_sparse_attention.py -k native_mpfa -q`.
On an exclusive SM120 device, the strict synthetic parity contract is
`python -m pytest mirai/core/inference/contracts/nvfp4_sparse_attention_gpu.py
-k native_mpfa_strict_reference_parity -q`; it checks FP32 at 2e-4 and BF16 at
8e-3 absolute and relative tolerances. Target-workload quality and resource
measurements require a separate evaluation.

`nvfp4_vsqa` selects an experimental inference-only reference with 3-D cube
pooling, deterministic top-k selection, a model-provided gated coarse branch,
Zen score corrections for bidirectional attention, and EFQ E2M1 probability
operands with online row-max rescaling. Its fixed EFQ parameters are an
illustrative operating point, not calibration for a Mirai model. The same EFQ
operand updates both the numerator and denominator; block partition affects
approximation. A zero-sparsity request omits the coarse branch and provides a
full-budget limit. With quantization disabled this limit equals dense attention.
Sparse requests evaluate selected keys in bounded query chunks while retaining
the original key-tile and EFQ grouping. The policy's `max_score_elements` bounds
score-dependent workspace, including coarse routing and fine-score temporaries,
in FP32-element equivalents; input-sized Q/K/V and quantization buffers are
separate. This eager reference does not imply a native sparse kernel.

VSQA requires an explicit `VSQARequest` at fixed-length dispatch containing a
row-major video `VSQALayout` with its expected cube count, matching gate lineage,
and a finite model-produced gate of shape `[batch, video_tokens, query_heads,
value_dim]`. A declared suffix of global tokens remains visible to all queries;
its queries attend densely and do not receive the gated video coarse branch.
Sparse requests reject masks, sinks, softcap, causal and window semantics because
the coarse branch cannot preserve those semantics. Full-budget requests retain
them.

LingBot supports these explicit VSQA backends for single-sample, fixed-grid
native inference with a loaded Mirai VSQA LoRA adapter. Set
`model.params.vsqa_training=false`, select the backend, and retain the adapter's
`vsqa_cube`, `vsqa_sparsity`, stage boundaries and score limit in the inference
config. The checkpoint must contain every finite per-layer gate with matching
shapes and curriculum lineage, and its committed step must be greater than
`vsqa_sparse_start_step`. Use `inference.cfg_mode="sequential"`; packed batches,
padding masks, sharding, competing sparse attention policies, RhymeFlow, a
separate refiner, fused QKV and compiled execution are unsupported. Inference
requires a v2 adapter with a matching frozen-base fingerprint; v1 adapters do
not establish base identity and cannot use these explicit backends. Other model
families do not supply a VSQA layout and fail explicitly. The separate
`model.params.vsqa_training` path provides bounded LoRA adaptation. Quality
evaluation requires paired held-out video generation; synthetic timing does not
establish quality.

`nvfp4_vsqa_native_qk` is an experimental, inference-only SM120 option for the
same bounded sparse VSQA request, with nonzero sparsity. It quantizes Q/K with
the reference's original global scopes, uses PyTorch block-scaled NVFP4 matmul
for the selected QK products, and applies the Zen per-row and per-key scaling
and corrections in FP32. Routing, coarse attention, EFQ and PV remain eager.
EFQ probability blocks use power-of-two scales while NVFP4 V blocks use E4M3
scales; their reduction-axis block orientations also differ, so this path does
not use the QK matmul for PV. It is not fused or a full native VSQA kernel.
Packing scratch is separate from the score-workspace bound. The option rejects
packed dispatch, CUDA graph capture, gradient-requiring inputs and unsupported
CUDA or PyTorch builds. The CPU contracts are `python -m pytest
mirai/core/inference/contracts/nvfp4_sparse_attention.py
mirai/core/inference/contracts/lingbot_vsqa.py -q`; on an exclusive SM120
device the native QK and LingBot inference parity contract is `python -m pytest
mirai/core/inference/contracts/nvfp4_sparse_attention_gpu.py -q`. Hardware
parity and workload quality require evaluation on the target environment.

`nvfp4_vsqa_compiled_efq` is an experimental, explicit SM120 option for the
same nonzero-sparsity VSQA request and native NVFP4 QK products. It compiles
only the online EFQ block recurrence with fullgraph TorchInductor. The native
QK backend, `torch.compile`, CUDA Triton, and
`torch._dynamo.config.suppress_errors=false` are required; compile errors do
not fall back to eager execution. The original key-tile partition and EFQ
microscale groups are retained, and one decoded EFQ operand updates both the
numerator and denominator with online row-max rescaling. Routing, coarse
attention, Zen corrections, and NVFP4 value decode remain eager; the compiled
recurrence uses an FP32 matrix product with decoded channel-axis V, not FP4 PV.
It is not a full fused attention kernel. Packed dispatch, CUDA graph capture,
gradient-requiring inputs, unsupported devices, and unsupported PyTorch builds
fail closed. The CPU fake-compiler and mocked-capability contracts use
`python -m pytest mirai/core/inference/contracts/nvfp4_sparse_attention.py -k
'compiled_efq_block_update_fake_compiler_parity_and_no_fallback or
compiled_efq_status_is_deferred_and_strict_sm120' -q`. The deferred SM120
parity probe is `python -m pytest
mirai/core/inference/contracts/nvfp4_sparse_attention_gpu.py -k
compiled_efq_matches_native_qk_on_joint_global_tokens -q`; it asserts compiled
availability and compares synthetic joint-global attention with native QK.
The status-only SM120 probe is
`python -m pytest mirai/core/inference/contracts/nvfp4_sparse_attention_gpu.py
-k compiled_efq_sm120_status_probe_is_deferred -q` and performs no compilation
or attention execution. No latency or performance improvement is implied.

`nvfp4_vsqa_triton_efq` is an experimental, explicit SM120 option for the
same nonzero-sparsity VSQA request and native NVFP4 QK products. Triton fuses
the IEEE FP32 EFQ/PV update with online attention state while preserving the
original decoded EFQ probabilities and V values. Native NVFP4 is used for QK;
PV remains IEEE FP32 and does not use hardware FP4. Native LingBot inference
continues to bind the learned gate to its checkpoint and keep text tokens
globally visible. Packed dispatch, unsupported devices or builds, CUDA graph
capture, and gradient-requiring inputs fail closed. Its CPU status and
packed-dispatch contracts use
`python -m pytest mirai/core/inference/contracts/nvfp4_sparse_attention.py -q`;
the deferred SM120 parity probes are in
`mirai/core/inference/contracts/nvfp4_sparse_attention_gpu.py`. No latency or
performance improvement is implied.

`nvfp4_vsqa_cuda` and `qk4v8_mpfa_cuda` use the explicitly registered low-bit
kernel provider. The provider must advertise the exact mode, actual CUDA device
capability and all requested features; an SM100 declaration does not enable
SM120. A VSQA provider must also set `LowBitKernelCapabilities.vsqa_numerics`
to `VSQAKernelNumerics.ZEN_NVFP4_EFQ` and match the reference, including its
requested block partition, Zen correction and EFQ probability operands for
both numerator and denominator. A provider must also explicitly advertise
`vsqa_global_tokens` for LingBot's global text suffix and implement its dense
queries, globally visible keys and video-only gated coarse branch.
[Sparse SageAttention3](https://github.com/hao-ai-lab/FastVideo/blob/da7e57344e8f2edc9f112c7c74ea7c89a3f674ec/fastvideo-kernel/attn_qat_infer/blackwell/softmax_fused.h#L75-L98)
uses different FP4 quantization and an unrounded softmax denominator, so it
cannot advertise that contract. No such full attention kernel is bundled. The reference contract is
`python -m pytest mirai/core/inference/contracts/nvfp4_sparse_attention.py -q`. On an exclusive
CUDA device, `python scripts/agent/probe_lowbit_dit_attention.py --backend
nvfp4_vsqa --backend qk4v8_mpfa --backend flash4 --backend sage2 --vsqa-grid 1
16 32 --vsqa-cube 1 4 4 --vsqa-sparsity 0.9` measures synthetic error, latency,
and memory with a zero gate, not a trained VSQA gate. Add a provider factory and
the corresponding `_cuda` names to measure a registered native implementation.

`sage` and `sage2` are experimental, inference-only options for models using
the shared attention dispatch. Both require the optional upstream SageAttention
package and FP16 or BF16 Q/K/V. `sage` uses its Triton INT8/FP16 kernels on
SM80, SM86, SM89, and SM90. `sage2` uses upstream hardware dispatch on SM89,
SM90, SM120, and SM121 and evaluates packed documents separately. Its
SageAttention build must include the CUDA kernels for the requested device. These
backends require maskless attention and reject execution during CUDA graph capture.
For MAGI-2 Preview, `sage2` applies natural-log LSE sink correction after packed
document execution (`softcap <= 0` only, inference-only); `sage` remains rejected.

`flashinfer_nvfp4_sm120` is an experimental inference-only option for shared
attention dispatch. It requires FlashInfer 0.7.6 and SM120 (compute capability
12.0), BF16 Q/K/V, equal head counts and token boundaries, and head dimension
128. It performs approximate NVFP4 non-causal self-attention. Masks, sinks,
softcaps, cross-attention and GQA are unsupported and fail explicitly. MAGI-2
requires sinks and rejects this selection. The current packed validation runs
outside CUDA graph capture. Evaluate denoising quality and latency against the
default backend for each model and workload before use.
The CPU reference contract is `python -m pytest
mirai/core/models/contracts/flashinfer_dit_ops.py -q`. With an exclusive SM120
device, set `MIRAI_RUN_FLASHINFER_DIT_GPU=1` for the norm, RoPE, and attention
checks; `MIRAI_RUN_FLASHINFER_H3_MLP_GPU=1` additionally selects the full-size
MiniMax-H3 MLP packing and execution check.

### `hash_snapshot_contents`

- **Type:** bool
- **Default:** `false`

Controls model-root lineage fingerprinting. `false` hashes the relative path,
byte size, and nanosecond modification time of each file without reading model
payload bytes. `true` reads every file and records a full content SHA-256 tree.
A validated `registration.json` or `download_manifest.json` remains the
preferred constant-time identity in either mode. Dataset, cache, and config
lineage retain their existing content-hash behavior; this key affects only
`model.path` ([`lineage.py`](mirai/core/lineage.py),
[`session_context.py`](mirai/core/training/lifecycle/session_context.py)).

### `provider_module`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** no control chars

Import path for an out-of-tree model provider module ([`providers.py`](mirai/core/models/providers.py), [`loader.py`](mirai/config/loader.py)).

## `[model.params]` — ModelParams

These are sparse-MoE / DiT architecture fields. Keys in this table are
interpreted by the active model family provider; support varies by family and is
validated by capability gating. Consumer citations below name the agnostic core
seam that owns the contract (for example,
[`specs.py`](mirai/core/moe/runtime/specs.py)), not any one family module.

Out-of-tree providers may define typed options under
`[model.params.family_params]`. Core preserves this table and delegates its
validation to `ModelFamilyProvider.validate_family_params`; the base provider
rejects non-empty values so unsupported options cannot be silently ignored.

### `allow_distilled_training`

- **Type:** bool
- **Default:** `false`
- **Allowed / range:** `true`, `false`

Opt-in admission gate for training model families whose released checkpoints use
a distilled inference schedule. It is false by default, so those families remain
inference-only unless a configuration explicitly enables the supported training
path. For Vidu-S3 Editing-Pro this gate enables experimental QLoRA-W4A8 adapter
training.

### `vidu_s3_training_objective`

- **Type:** str
- **Default:** `"euler_2step"`
- **Allowed / range:** `euler_2step`, `grid_velocity_1step`, `causal_single_chunk`

Training objective used by the experimental Vidu-S3 Editing-Pro adapter path.
`euler_2step` trains the two-step distilled Euler prediction;
`grid_velocity_1step` trains the one-step velocity prediction on the distilled
timestep grid. `causal_single_chunk` samples one latent frame index per batch
(uniform during training, round-robin during evaluation). Earlier frames
populate the bounded inference KV cache at 0.75 without gradients. The selected
frame uses velocity loss at 1.0 or 0.75 with the corresponding loss mask.
Static caption and optional ordered reference projections retain gradients.
MaskDiT requires `grid_velocity_1step`. The key is inert unless
`allow_distilled_training` is true. This opt-in also gates raw-media caching
for [Editing-Pro](model_support/vidu_s3.md#prepare-the-dataset-and-cache).

### `family_params`

- **Type:** table
- **Default:** `{}`
- **Allowed / range:** provider-defined; rejected by the base provider

Provider-owned extension parameters. Values are preserved by the core config
loader and validated by the active model-family provider. The keys a shipped
family accepts under this table are listed on its page in
[`model_support/`](model_support/).

MAGI-2 Preview accepts `sampler_graph` (`"off"` by default, or `"required"`)
and `sampler_graph_pinned_gib` (finite GiB, `0` by default). The required mode
must set a positive pinned budget no larger than `memory.max_pinned_host_gib`.
It supports batched CFG, including the CFG reuse schedule, through fixed
two-branch and conditional-only layouts. It uses the paged-expert configuration
described under [`unified_paged_vram_pool`](#unified_paged_vram_pool) and the
additional constraints in the [MAGI-2 guide](model_support/magi2_preview.md).
When refinement is requested, capture remains limited to the preview denoise:
the graph owner and paged arena are released before the separate refiner
checkpoint is loaded, and the refiner executes eagerly outside CUDA graph
capture.

MAGI-2 `model.params.family_params.refiner_strict_parity` is a boolean
(default `false`). At refiner CFG scale 1, the conditional prediction is used
directly. Set this option to `true` for bitwise replay of the two-branch
subtraction and addition, including their floating-point rounding.

MAGI-2 `model.params.family_params.refiner_head_chunk_size` is an experimental
nonnegative integer (default `0`, disabled). When positive, refiner attention
evaluates disjoint GQA head groups of that width (must be a multiple of
`num_heads_q // num_heads_kv`) and reuses the query buffer under inference mode.
MAGI-2 `model.params.family_params.refiner_cpu_activations` is an experimental
boolean (default `false`). When enabled, refiner attention stages full-sequence
Q/K/V/gate buffers and inactive paired-CFG branch states in host CPU memory,
copying active chunks to the compute device on demand. Both options fail closed
when `refiner_cuda_graph != "off"`.

Vidu-S3 `model.params.family_params.gemm_backend` accepts `"w4a8"` (default),
`"bf16"`, or experimental `"nvfp4"` (frozen NVFP4 microscaling projections and
grouped MoE experts built on Mirai's native FP4 primitives; requires hidden and
FFN dimensions divisible by `16`, requires a separately converted NVFP4
checkpoint produced via `quantize_vidu_s3_backbone_nvfp4` and exported with
`save_vidu_s3_checkpoint` rather than the published W4A8 checkpoint whose tensor
keys are incompatible, and preserves fail-closed distilled training guards).
Vidu-S3 `model.params.family_params.kv_cache_quantization` is an
experimental inference-only option accepting `"disabled"` (default, bitwise
uncompressed KV storage), `"int8"`, or `"int4"` (symmetric per-token-per-head
KV cache compression across static context, source KV, and frame history; fails
closed during training).

The separate experimental MAGI-2 `refiner_cuda_graph` family parameter accepts
`"off"` (default), `"resident"`, or `"staged"`. Both graph modes require
CUDA and `refiner_weight_quantization = "none"`, and reject refiner block
swapping. The resident mode keeps weights on the device. The staged mode
keeps dense layer weights on the host and copies them into one fixed CUDA
slot. Before staging, the pinned snapshot must fit within
`memory.max_pinned_host_gib` and leave `memory.minimum_system_memory_gib`
available. Each used CFG branch has a batch-one layout. The graph covers transformer
compute, with the proxy, scheduler, and CFG blend outside capture.

`refiner_cuda_graph_memory_report()` reports logical and page-padded weight
staging bytes, pinned host bytes, fixed tensor sizes, and allocator deltas for
the current or most recent capture. The allocator deltas and workspace estimate
are diagnostics. Total VRAM use also depends on allocations outside the graph.

MAGI-2 Preview optionally accepts `audio_vae_path` under `[model.params.family_params]`.
Set it to a local Stable Audio directory containing `model_config.json` and
`model.safetensors` for experimental joint latent output and MP4 audio muxing
with ffmpeg. Omit it for video-only output. Explicit `load_audio_vae()` uses
`<model_path>/audio_vae` by default. Use `export_magi2_audio_wav(pipeline, audio_latents, path)`
from `mirai.core.models.magi2_preview.audio_ab` for standalone PCM16. Zero
audio tokens omit the track. Verify duration and synchronization on matched
clips before use.

### `variant`

- **Type:** str
- **Default:** `"lingbot-video-moe-30b-a3b"`
- **Allowed / range:** provider-defined

Released architecture identifier. LingBot topology is loaded from the snapshot
configuration. Shipped LingBot values are `lingbot-video-moe-30b-a3b` for the
teacher/training release and `lingbot-video-moe-dmd-30b-a3b` for the eight-step
DMD inference checkpoint. The DMD variant is inference-only and requires its
checkpoint-bound sampler recipe.

### `vsqa_training`

- **Type:** bool
- **Default:** `false`
- **Allowed / range:** LingBot LoRA with `model.attention_backend="auto"`

Enables an experimental eager attention curriculum. It retains native dense
attention before the quantization boundary, uses exact FP32 softmax and
straight-through fake NVFP4 Q/K/V and probability operands after it, and adds
video-cube top-k selection and a zero-initialized trainable elementwise coarse
gate at the sparsity boundary. The gate is a per-head, per-channel affine
function of the current query, applied to pooled video attention. Joint LingBot
text keys remain visible to video queries and text queries remain dense. This is
an adaptation for joint video/text attention. Packed samples are isolated.

This reference materializes dense scores and is not a native sparse kernel;
its score limit is an element bound, not a byte or peak-memory guarantee. It
does not implement JetDiffusion's layer-reconstruction, ODE or DMD objectives.
LoRA and gate weights, policy lineage, frozen-base identity, and the committed
stage step are saved in native adapters and the Mirai extension of Kohya
safetensors; other software may not consume that extension. A v2 restore requires
the same VSQA policy and the same loaded base. Materialized bases are fingerprinted
once before adapter injection, excluding mutable router correction biases. For
packed bases the identity covers the exact packed artifact, including its
residual tensors, and the transformer representation; the artifact must remain
unchanged during loading. Subsequent adapter, gate and router-state updates do
not change the captured identity. Base weights must remain frozen after loading.
VSQA packed artifacts require `packed_state_preload="ram"` or `"pinned"`;
disk streaming, on-load or runtime base quantization, router quantization, router
repair artifacts, base-replacing checkpoints and PiSSA/LoRA-GA initialization are
unsupported. Device placement and later dtype conversion do not re-fingerprint
the base. Legacy v1 checkpoints can resume training under their existing policy,
but remain v1 on export and cannot establish the base identity needed for
explicit VSQA inference. A new v2 training run is required for that route. EMA,
compilation, fused QKV, alternate sparse/backward policies, FlashInfer QK/RoPE,
RhymeFlow and the separate refiner are unsupported. The trained gate remains
available during ordinary inference and is applied at the saved sparse stage.

Correctness contracts: `python -m pytest
mirai/core/models/adapters/contracts/vsqa_training.py -q`. On a dedicated CUDA
GPU, run `python -m pytest
mirai/core/models/adapters/contracts/vsqa_training_gpu.py -q` for CUDA
autocast, output, loss, input and trainable gradient parity, and checkpoint
recompute. A representative evaluation compares matched held-out prompts and
seeds, with dataset/model/adapter fingerprints, against dense LoRA training;
record quality plus attention and whole-model latency, peak VRAM and host RAM.

### `vsqa_cube`

- **Type:** list[int]
- **Default:** `[1, 4, 4]`
- **Allowed / range:** three positive integers in temporal, height, width order

Video-token cube dimensions for coarse pooling and block selection. Explicit
VSQA inference backends require these dimensions to match the loaded adapter.

### `vsqa_sparsity`

- **Type:** float
- **Default:** `0.9`
- **Allowed / range:** finite value in `(0, 1)`

Fraction of video cubes excluded per video query cube, subject to rounding and
at least one retained cube. Text keys remain globally visible.

### `vsqa_quant_start_step`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `0 <= vsqa_quant_start_step <= vsqa_sparse_start_step`

Committed optimizer step at which fake quantization begins.

### `vsqa_sparse_start_step`

- **Type:** int
- **Default:** `100`
- **Allowed / range:** `>= vsqa_quant_start_step`

Committed optimizer step at which sparse video selection and the coarse gate
begin. Skipped optimizer updates do not advance either boundary.

### `vsqa_max_score_elements`

- **Type:** int
- **Default:** `1048576`
- **Allowed / range:** `>= 1`

Maximum sum of `heads * sequence_length ** 2` over packed samples, or
`batch * heads * sequence_length ** 2` for fixed input, checked before score
allocation. Actual memory includes multiple score, mask and gradient tensors.

### `flow_shift`

- **Type:** float
- **Default:** `3.0`
- **Allowed / range:** finite `> 0`

Constant flow-matching timestep shift, or the shift at `flow_shift_base_seq_len` when dynamic shifting is enabled.

### `flow_shift_mode`

- **Type:** str
- **Default:** `"constant"`
- **Allowed / range:** `constant`, `dynamic`

`constant` applies the configured scalar shift consistently to corruption, model conditioning, timestep-aware adapters, and preview/inference. `dynamic` derives one shift from each model-family-declared visual patch-token count and uses the same post-shift noise coordinate across those paths.

### `flow_shift_base_seq_len`

- **Type:** int
- **Default:** `256`
- **Allowed / range:** `> 0`

Visual patch-token count `n` at which dynamic shifting equals `flow_shift`. Ignored in constant mode.

### `flow_shift_max_seq_len`

- **Type:** int
- **Default:** `4096`
- **Allowed / range:** `>= flow_shift_base_seq_len`

Upper token-count clamp `m`; larger visual sequences reuse `flow_shift_max`. Ignored in constant mode.

### `flow_shift_max`

- **Type:** float
- **Default:** `12.0`
- **Allowed / range:** finite `> 0`; dynamic: `flow_shift * sqrt(flow_shift_max_seq_len / flow_shift_base_seq_len)`

Explicit upper anchor and validation guard for the square-root shift law from Equation 23 of arXiv:2403.03206.

### `vae_chunk_size`

- **Type:** int
- **Default:** `16`
- **Allowed / range:** —

VAE temporal chunk for encode/decode ([`preview.py`](mirai/core/training/preview/preview.py)).

### `lora_dropout`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** —

Dropout on the LoRA path (active model provider).

### `strict_native_assets`

- **Type:** bool
- **Default:** `True`
- **Allowed / range:** —

Require complete native model assets and strict checkpoint loading.

### `inference_routing_telemetry`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Capture detached top-k routing assignments during inference for an explicit routing-trace output. Disabled mode stores no trace.

### `inference_routing_telemetry_layer_stride`

- **Type:** int
- **Default:** `1`
- **Allowed / range:** `> 0`

Retain every Nth router layer in inference routing traces.

### `moe_expert_backend`

- **Type:** str
- **Default:** `"grouped_mm"`
- **Allowed / range:** `grouped_mm`, `loop`, `sglang_triton`

LingBot routed-expert execution backend. `sglang_triton` requires the optional SGLang MoE runtime and compatible CUDA hardware; explicit unavailability fails.

### `moe_pad_backend`

- **Type:** str
- **Default:** `"auto"`
- **Allowed / range:** `auto`, `loop`, `vectorized`

LingBot grouped-token padding implementation. `auto` uses the eager loop for training and the vectorized path for inference or compiler tracing.

### `moe_reorder_backend`

- **Type:** str
- **Default:** `"sort"`
- **Allowed / range:** `sort`, `triton_pack`

LingBot token-to-expert reorder implementation. `triton_pack` requires Triton and CUDA tensors.

### `moe_restore_backend`

- **Type:** str
- **Default:** `"chunked_scatter"`
- **Allowed / range:** `scatter`, `chunked_scatter`, `triton`

LingBot expert-output restore implementation. `triton` requires Triton; `chunked_scatter` bounds temporary restore storage.

### `moe_restore_chunk_size`

- **Type:** int
- **Default:** `128`
- **Allowed / range:** `> 0`

Route rows restored per chunk by `chunked_scatter`.

### `moe_fused_qkv_linear`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Enables the LingBot fused QKV projection when its tensor-layout contract is satisfied.

### `inference_bf16_fastmath`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Enables LingBot's optional BF16 inference fast-math path; training math is unchanged.

### `num_experts`

- **Type:** int
- **Default:** `4`
- **Allowed / range:** —

Expert count ([`specs.py`](mirai/core/moe/runtime/specs.py), models/*).

### `experts_per_token`

- **Type:** int
- **Default:** `2`
- **Allowed / range:** —

Top-k routing width (models/*).

### `shared_experts`

- **Type:** int
- **Default:** `1`
- **Allowed / range:** —

Always-on shared experts (models/*).

### `hidden_size`

- **Type:** int
- **Default:** `32`
- **Allowed / range:** —

Model width (models/*).

### `num_layers`

- **Type:** int
- **Default:** `2`
- **Allowed / range:** —

Depth (models/*).

### `attention_heads`

- **Type:** int
- **Default:** `4`
- **Allowed / range:** —

Head count (models/*).

### `latent_channels`

- **Type:** int
- **Default:** `1`
- **Allowed / range:** —

VAE latent channels (models/*, [`preview.py`](mirai/core/training/preview/preview.py)).

### `patch_size`

- **Type:** int
- **Default:** `1`
- **Allowed / range:** —

Patchify size (models/*).

### `moe_routing_mode`

- **Type:** str
- **Default:** `"token_choice"`
- **Allowed / range:** `token_choice`, `expert_choice`

Selects the native token-choice router or config-driven Expert-Choice routing. The default preserves released checkpoint routing. Expert-Choice uses the pretrained router projection but changes dispatch to a capacity-bounded expert→token assignment.

### `cache_aware_routing_mode`

- **Type:** str
- **Default:** `"off"`
- **Allowed / range:** `off`, `maskcoft`, `joint_aux`, `joint_spatiotemporal`

Experimental LingBot-Video MaskCoFT adaptation ([paper](https://arxiv.org/abs/2609.34077)). During training one sampled working-set mask is shared by the routed tokens in a forward, with a straight-through gradient to its learned logits. Evaluation uses the learned soft prior for expert selection and retains the native selected gate weights. This adaptation ranks the native gate scores without the provider's group restriction or correction bias. It does not read or modify the device cache, and does not implement joint cache retention or reuse-distance routing. Training requires `moe_balance_mode="off"`, `moe_routing_mode="token_choice"`, an `attn_router_routed_experts` LoRA preset with `adapter.train_router=true`, `training.gradient_checkpointing="off"` and `training.compile=false`. It rejects conflicting selectors, dataset affinity, expert subsets, lightweight experts and dynamic top-k. Native adapter checkpoints retain the mask; portable LoRA-only formats do not carry it. Validate held-out video quality and transfer traffic before use.

`joint_aux` adds a training-only soft cache-coverage objective ([paper](https://arxiv.org/abs/2609.04895)) to the native router and expert-adapter loss while preserving native Top-K selection. It scores pairs at the same spatial patch in consecutive video frames; packed samples, text tokens and padding do not form pairs. A separate scorer per router is initialized from its native weight and trained alongside the adapters. This objective does not inspect or control the physical cache. It uses the same adapter, checkpointing, compile and competing-selector restrictions as MaskCoFT, and also excludes Mixture-of-Depths, SharpMoE and progressive top-k schedules. Native adapter checkpoints preserve the scorer and require matching configuration on resume; portable LoRA exports carry the inference adapters but not the training scorer and cannot resume this objective. Validate held-out video quality and transfer traffic before use.

`joint_spatiotemporal` uses the same temporal pairs and restrictions, with separate temporal and spatial scorers. For each target MoE layer the spatial scorer reads the previous MoE layer's input for the target token; for the first MoE layer it reads the last MoE layer's input for the previous-frame token at the same patch. It initializes from the target layer's native router. The objective combines this prediction with the temporal scores and supervises the target token's native router distribution. It does not change native Top-K or operate a physical cache. Native checkpoints include both scorer sets; a temporal-only checkpoint remains resumable with `joint_aux` and is rejected with `joint_spatiotemporal`. Portable LoRA exports cannot resume either objective. Validate held-out video quality and transfer traffic before use.

A video with fewer than two temporal patches contributes zero to either objective.

### `cache_aware_working_set`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `0` with routing off; otherwise between each router's top-k and its expert count

Number of distinct logical experts sampled for each MaskCoFT training forward, or the soft coverage capacity for either joint objective. Aliased logical experts occupy separate positions.

### `cache_aware_aux_weight`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** positive for `joint_aux` or `joint_spatiotemporal`; `0` otherwise

Weight of the per-router mean cache-coverage auxiliary loss.

### `cache_aware_aux_temperature`

- **Type:** float
- **Default:** `0.1`
- **Allowed / range:** finite and positive

Temperature of the soft working-set membership used by either joint objective.

### `moe_chain_of_experts`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Enables the model-agnostic two-step Chain-of-Experts adaptation. The first token-choice pass is unchanged. The second pass routes the inner-residual state `x + E₁(x)` through the same shared and routed expert pool using the native router plus an independent trainable low-rank delta; its output is added through a zero-initialized learned continuation scale. The prediction therefore equals the pretrained single-pass result at construction, while both passes contribute routing auxiliary statistics during training. State and exact topology are stored with the LoRA adapter. This adaptation executes an additional expert pass and does not promise the paper's fixed-compute comparison. It cannot compose with Expert-Choice, lightweight experts, the single-pass spatiotemporal routing objective, or non-LoRA adapters.

### `moe_chain_router_rank`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `0` while disabled; enabled: `> 0` and no greater than the provider's native hidden size or expert count

Rank of the second pass's trainable router delta. Only the continuation router owns these factors; the pretrained first-pass router remains governed by the ordinary adapter/router controls. Mirai fixes the communication-step count at two because the source ablation supports that setting and does not expose unsupported deeper chains.

### `moe_layer_router_policy`

- **Type:** array of tables
- **Default:** `[]`
- **Allowed / range:** non-overlapping half-open layer bands

Optional depth-aware router settings. Every band requires `first_layer` and `end_layer` and at least one of `top_k`, `subset_fraction`, or `z_loss_weight`. Unspecified fields inherit their global `experts_per_token`, `expert_subset_fraction`, or `moe_router_z_loss_weight` value. `top_k` and `subset_fraction` are token-choice-only; the resolved subset must contain at least `top_k` physical experts. Per-layer `top_k` cannot compose with lightweight experts or the fixed-width cross-layer coupling objective. The empty default constructs no policy and preserves uniform checkpoint routing. This is a configurable video-MoE adaptation of the depth heterogeneity reported by LayerMoE, MoLA, and visual-DiT routing diagnostics, not a claim that those papers define one joint schedule.

### `moe_progressive_sparsification_transition_step`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `0` disables; enabled: `> 0` with a non-empty progressive policy

First training step that restores every routed layer to its target top-k. The target is resolved from `moe_layer_router_policy` or `experts_per_token`. The global step is authoritative, so resume crosses the same boundary without separate mutable scheduler state.

### `moe_progressive_sparsification_policy`

- **Type:** array of tables
- **Default:** `[]`
- **Allowed / range:** non-overlapping half-open routed-layer bands; enabled with a positive transition step

Early-training routing-width overrides. Every table requires `first_layer`, `end_layer`, and `top_k`; the early width must exceed the resolved target width and fit both the expert pool and any configured expert subset. At `transition_step` all overrides are removed atomically. The mechanism is token-choice-only and cannot compose with dynamic top-k, lightweight experts, or the fixed-width cross-layer coupling objective. It adapts the progressive lower-layer sparsification schedule from [arXiv:2512.16248](https://arxiv.org/abs/2512.16248); reproducing the paper's recipe means keeping upper layers at target width and setting the transition near 90% of training.

### `moe_expert_choice_capacity_factor`

- **Type:** float
- **Default:** `1.0`
- **Allowed / range:** `> 0`

Fallback Expert-Choice capacity factor. Each expert selects `ceil(tokens * factor / num_experts)` tokens per sample.

### `moe_expert_choice_capacity_schedule`

- **Type:** array of tables
- **Default:** `[]`
- **Allowed / range:** non-overlapping, monotone step/layer bands

Optional progressive Expert-Choice capacity overrides. Every table requires `start_step`, `first_layer`, `end_layer`, and `capacity_factor`; `end_step=-1` or omission means no step limit. Bands may not overlap in both their half-open step and layer ranges. For every covered layer the resolved capacity, including transitions to and from the fallback factor, must be non-increasing over training steps.

### `moe_expert_choice_timestep_capacity_schedule`

- **Type:** str
- **Default:** `"disabled"`
- **Allowed / range:** `disabled`, `linear_reverse`

Opt-in timestep-dependent Expert-Choice capacity. `linear_reverse` maps each post-`flow_shift` noise level through the CDF induced by the configured `training.timestep_sampling`, then gives low-noise samples positive and high-noise samples negative integer capacity offsets around the active fallback or step/layer capacity. This is a continuous-video adaptation of arXiv:2604.01622.

### `moe_expert_choice_timestep_capacity_span`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** `0` disables; enabled: finite `> 0`

Maximum capacity-factor deviation for timestep scheduling. It is converted to expert-token slots for the current sequence length and reduced symmetrically at the valid capacity boundaries. CDF quantiles make the rounded positive and negative offsets equiprobable, preserving the static selected-slot budget in expectation for uniform, logit-normal, and mode-shift timestep sampling.

### `moe_expert_choice_coverage_alarm_threshold`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** `0` disables; otherwise `(0, 1]`

Minimum acceptable per-layer Expert-Choice token coverage. A positive value requires `moe_routing_mode="expert_choice"` and emits detached mean coverage, worst-layer coverage, and an alarm bit; `0` performs no collection.

### `moe_zero_experts`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `0` disables; otherwise `> 0`

Number of logical zero-computation expert slots appended to every routed MoE layer. Added router rows are initialized deterministically from pretrained physical rows and trained with the adapter. Null selections perform no expert call; the AdaMoE null-aware balance term shares one averaged selection frequency across identical null slots. The feature is token-choice-only, requires LoRA and microbatch balance scope, and rejects routing policies/objectives whose physical-only semantics would be ambiguous.

### `moe_copy_experts`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `>= 0`

Number of logical identity/copy experts. A selected copy route returns its input without executing an expert MLP.

### `moe_constant_experts`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `>= 0`

Number of learned constant-mixture experts. Expert `j` returns `softmax(W_j x)[0] * x + softmax(W_j x)[1] * a_j`; both `W_j` and the expert-specific vector `a_j` are trained and persisted with the adapter.

### `moe_lightweight_top_k`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** disabled: `0`; enabled: `1..(physical experts + all lightweight experts)`

Fixed logical routing width when any zero, copy, or constant experts are enabled. Physical group limits remain active. Selected zero routes receive no output mass; physical, copy, and constant routes share one post-selection normalization. An all-zero selection bypasses the routed FFN exactly. The complete topology and learned lightweight state are persisted and must match on adapter load.

### `moe_adjugate_experts`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Enables Grove-style grouped adjugate experts. The native router and ordinary expert selection remain unchanged. Selected routes are mapped to disjoint contiguous groups; repeated group routes for one token are aggregated before the group's smaller parallel FFN is evaluated. Added output projections are zero-initialized, and the full topology and learned weights are persisted with the adapter.

### `moe_adjugate_expert_groups`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** enabled: positive divisor of the native expert count

Number of disjoint adjugate groups. It is explicit because a checkpoint's router group restriction and Grove's capacity-expansion grouping are different contracts and are not inferred from one another.

### `moe_adjugate_expert_intermediate_size`

- **Type:** int
- **Default:** `128`
- **Allowed / range:** `> 0`

Intermediate width of every provider-owned adjugate FFN.

### `moe_adjugate_expert_scale`

- **Type:** float
- **Default:** `0.05`
- **Allowed / range:** finite `> 0` and `<= groups / native experts`

Fixed multiplier applied after summing the selected ordinary-expert gate weights for a group. The upper bound is the upcycling stability restriction from Grove MoE.

### `moe_router_timestep_weight`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** `0` disables; otherwise `> 0` with `moe_routing_mode="expert_choice"`

Enables Nucleus-style decoupled routing. The pretrained router projects the unmodulated normalized token state; an independent zero-initialized trainable matrix projects the raw timestep embedding and is added with this fixed multiplier. Expert computation still consumes the fully AdaLN-modulated state. The added projection is persisted with the LoRA adapter, while `0` preserves the original modulated-input routing path exactly.

### `moe_aux_loss_type`

- **Type:** str
- **Default:** `"model_native"`
- **Allowed / range:** e.g. `sequence`

Load-balance aux-loss variant (active model provider).

### `moe_aux_loss_weight`

- **Type:** float
- **Default:** `0.01`
- **Allowed / range:** —

Aux-loss weight (active model provider).

### `moe_router_z_loss_weight`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** —

Router z-loss weight (active model provider).

### `moe_router_similarity_loss_weight`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** `>= 0`; `0` disables

Weight for the Expert Race router-similarity objective (arXiv:2503.16057, equations 9-11). It separately normalizes individual-expert and pairwise co-selection frequencies, then weights the differentiable router-probability correlation matrix. This prevents marginally balanced routing from hiding collapsed expert combinations.

### `moe_dynamic_topk_min`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `0` disables; otherwise `1..experts_per_token`

Minimum active routes per token for compute-budgeted dynamic top-k. The router retains its native fixed-width candidate tensor; inactive route scores are zeroed before dispatch.

### `moe_dynamic_topk_average`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** disabled: `0`; enabled: `moe_dynamic_topk_min..experts_per_token`

Exact average active-route budget per router batch, subject only to integer rounding. Additional routes are assigned to tokens with the least concentrated selected routing scores, and retained scores are renormalized to preserve gate mass.

### `moe_spatiotemporal_routing_weight`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** `>= 0`; `0` disables

Weight for routing-distribution consistency across adjacent video tokens in the provider-declared temporal/spatial patch grid. Text tokens are excluded. The model-agnostic objective consumes only router probabilities, grid geometry, and video-span offsets.

### `moe_spatiotemporal_routing_max_edges`

- **Type:** int
- **Default:** `4096`
- **Allowed / range:** `> 0`

Maximum deterministic adjacency edges sampled per video sample and router layer. The sampler does not materialize the complete token graph.

### `moe_bias_update_rate`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** —

Router bias EMA update rate (active model provider).

### `moe_bias_centering`

- **Type:** bool
- **Default:** `True`
- **Allowed / range:** —

Center router bias (active model provider).

### `moe_balance_mode`

- **Type:** str
- **Default:** `"aux_loss"`
- **Allowed / range:** `aux_loss`, `bias_only`, `off`; `bias_only` needs `moe_bias_update_rate>0`

Load-balance mode ([`expert_specs.py`](mirai/core/moe/runtime/specs.py) resolver; applied by the active model provider). `aux_loss` adds the auxiliary term to the loss and applies the online bias. `bias_only` applies only the online bias. `off` disables balance pressure. Router z-loss (`moe_router_z_loss_weight`) is independent.

### `moe_balance_loss_disable_step`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `0` disables; otherwise `> 0`, `moe_balance_mode="aux_loss"`, positive aux weight, enabled aux type, zero bias update rate

Global-step boundary for DMEP-inspired balance-pressure relaxation. The configured auxiliary load-balance weight is used before this step and becomes exactly zero at and after it. Router z-loss and all other objectives are unchanged; the schedule has no mutable checkpoint state.

### `moe_balance_scope`

- **Type:** str
- **Default:** `"microbatch"`
- **Allowed / range:** `microbatch`, `global_batch`

Load-balance scope ([`moe/adaptation/global_balance.py`](mirai/core/moe/adaptation/global_balance.py); applied by the active model provider). `microbatch` (default) preserves the selected auxiliary form's local estimate byte-for-byte. `global_batch` injects the expert-selection frequency accumulated across the gradient-accumulation window while retaining the current microbatch's differentiable mean-probability factor. This applies to both token-fraction and sequence-native auxiliary forms; for the latter it intentionally replaces per-sequence frequency with the wider window. The `bias_only` online update already sums window counts; `off` is inert.

### `moe_balance_grad_ratio_telemetry`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** provider capability; incompatible with `gradient_checkpointing="aggressive"`

Enables the LongCat Equation 9 diagnostic on graph-bearing router probabilities. For each balancing objective, Mirai sums token-level probability gradients into the derivative on the batch mean and reports the norm ratio of the weighted objective gradient to the task gradient. It uses `autograd.grad` without modifying `.grad`; the extra graph traversal is absent when disabled. Standard, selective, and disabled checkpointing expose the required intermediates; reentrant aggressive checkpointing does not.

### `moe_balance_grad_ratio_threshold`

- **Type:** float
- **Default:** `0.1`
- **Allowed / range:** finite `> 0`

Dominance-alarm threshold for balance/task gradient ratios. This is telemetry only: Mirai does not rescale the loss coefficient automatically. A ratio at or above the threshold emits an alarm value of `1`.

### `moe_phi_balance_weight`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** >=0; `0` disables

Population-level phi-balancing auxiliary-loss weight ([`moe/adaptation/phi_balance.py`](mirai/core/moe/adaptation/phi_balance.py)). Enabled mode tracks a detached per-layer EMA of pre-top-k soft routing probabilities and applies `<p, grad phi(m)>`. It cannot compose with a nonzero legacy balance-loss weight or online balance bias.

### `moe_phi_balance_ema_rate`

- **Type:** float
- **Default:** `0.01`
- **Allowed / range:** `(0, 1]` when enabled

EMA update rate in `m <- (1-eta)m + eta*p`. State is checkpointed exactly.

### `moe_phi_balance_potential`

- **Type:** str
- **Default:** `"negative_entropy"`
- **Allowed / range:** `negative_entropy`, `euclidean`

Convex population potential. Negative entropy is the paper-recommended default; Euclidean retains the reference identity mirror map.

### `moe_router_variance_loss_weight`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** >=0; `0` disables

Weight for the token-discriminative router-score variance objective ([`moe/adaptation/specialization_loss.py`](mirai/core/moe/adaptation/specialization_loss.py)). The loss is negative mean per-expert variance across deterministically sampled pre-top-k score rows, so minimizing it discourages identical routing decisions for every token.

### `moe_expert_orthogonality_loss_weight`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** >=0; `0` disables; requires `experts_per_token >= 2`

Weight for active-expert output orthogonality. A dispatch observer gathers only bounded complete token×top-k rows from already materialized expert outputs before weighted restore; it never repeats expert computation or builds a full unsorted output tensor. Native sorted dispatch and compressed-weight loop, vectorized/legacy batched dispatch with host or device preprocessing, Triton grouped dispatch, persistent dispatch, and framework grouped-mm are supported. Standard and aggressive checkpoint modes return the sampled term through the checkpoint boundary and clear recompute-only capture state.

### `moe_swiglu_specialization_loss_weight`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** >=0; `0` disables; requires `experts_per_token >= 2`

Weight for the Eq. 4 intra-layer specialization objective from arXiv:2602.14159. It penalizes squared cosine similarity between bounded, same-token SwiGLU intermediates of co-activated routed experts before the down projection. The observer reuses computed activations and never repeats expert execution. Native sorted and compressed-weight loop, vectorized/legacy batched dispatch with host or device preprocessing, Triton grouped dispatch, persistent dispatch, and framework grouped-mm are supported.

### `moe_cross_layer_coupling_loss_weight`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** >=0; `0` disables; requires at least 2 MoE layers

Weight for the adjacent-layer joint top-k probability objective from Eq. 7 of arXiv:2602.14159. Provider scores are normalized onto the expert simplex; identical bounded token rows are used across layers. This sharpens adjacent top-k pathway mass but does not require matching expert identifiers across layers.

### `moe_specialization_max_tokens`

- **Type:** int
- **Default:** `256`
- **Allowed / range:** >0

Per-layer token bound shared by expert-specialization objectives. Deterministic evenly spaced selection avoids RNG/checkpoint state and bounds retained work independently of video resolution.

### `router_fp32_master`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Opt-in FP32 master copy of trainable router parameters ([`router_fp32_master.py`](mirai/core/training/optim/router_fp32_master.py); applied by the active model provider). The master accumulates updates before re-materializing the BF16 working copy each step, preventing sub-ULP updates from being discarded. It allocates no state unless `adapter.train_router=true`; runtime validation warns otherwise. Its state is checkpointed and validated against the configured trainable routers on restore.

### `expert_subset_fraction`

- **Type:** float
- **Default:** `1.0`
- **Allowed / range:** `(0, 1]`

Stochastic per-step expert-subset routing adapted from EMoE (arXiv:2509.21892). Each MoE layer routes through a hot-biased sample of `ceil(fraction*num_experts)` experts, bounding the active expert working set. `1.0` disables masking and preserves full routing. Group-limited routing (`n_group>1`) is bypassed while a subset is active; the ordinary routing path is restored at anneal completion.

### `expert_subset_pool_factor`

- **Type:** float
- **Default:** `2.0`
- **Allowed / range:** `>= 1`

Candidate pool for subset sampling = top `ceil(pool_factor*size)` hottest experts by routing mass. `1.0` = deterministic hottest-`size`; larger = more warm-tail exploration.

### `expert_subset_anneal_steps`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `>= 0`

Anneal `expert_subset_fraction` → `1.0` over this many steps (`0` = constant). At/after anneal end the subset spans every expert → masking becomes a no-op.

### `expert_subset_router_kl_weight`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** `>= 0`

Reverse-KL router-consistency loss weight (EMoE hierarchical router loss). Only applied when the router is trainable (`adapter.train_router`); `0` (default) = off. `KL(subset‖full_detached)`, added as `moe_subset_router_kl`.

### `expert_pruning`

- **Type:** str
- **Default:** `"off"`
- **Allowed / range:** `off`, `prune`

Offline structured expert-pruning gate. `off` preserves the training path exactly. `prune` arms [`prune_experts.py`](scripts/tools/prune_experts.py): scalar calibrated criteria first use [`calibrate_expert_pruning.py`](scripts/tools/calibrate_expert_pruning.py), while `aimer` reads weights directly and forbids a calibration artifact. These criteria retain experts by keep fraction or score threshold with `keep >= experts_per_token`, slice grouped expert tensors and router rows, and write a new lineage-bound packed artifact without mutating the source. `diet` uses its paired-CFG calibration and preserves original router rows and groups as described below. Numeric controls are script arguments.

### `expert_pruning_criterion`

- **Type:** str
- **Default:** `"frequency"`
- **Allowed / range:** `frequency`, `reap`, `man`, `msan`, `aimer`, `diet`

Ranking criterion for opt-in expert pruning. `frequency` ranks selected-route counts. `reap` uses the conditional mean of router-weighted expert-output L2 norms; `man` removes the router weight; `msan` uses the conditional mean squared output norm. `aimer` is calibration-free: [`prune_experts.py`](scripts/tools/prune_experts.py) dequantizes bounded expert blocks from the selected packed artifact, computes `sum(abs(w)) / sqrt(numel(w) * sum(w²))` over combined `w1/w2/w3`, and prunes the largest scores. AIMER accepts `--max-block-elements` and `--metric-device cpu\|cuda`; CUDA obtains the GPU lease. The key is inert while `expert_pruning="off"`.

`diet` is experimental and requires `expert_pruning="prune"`. It uses paired
conditional/unconditional deletion responses and cosine-distance ODL survivor
selection rather than scalar ranking. Run `scripts/tools/calibrate_diet.py`
on the source packed base, then `scripts/tools/prune_diet.py` with
`--keep-fraction` or `--layer-counts`. Calibration must match the exact source
fingerprint. DIET preserves original router rows and group membership, masks
deleted logical experts, and compacts only expert storage. Loading its output
requires the same opt-in gate and `memory.expert_weight_access="active_dequant"`
for compressed experts. See [DIET usage](model_support/lingbot_video.md#diet-expert-pruning).

### `expert_consolidation`

- **Type:** str
- **Default:** `"off"`
- **Allowed / range:** `off`, `prototype`, `hierarchical_output`

Offline expert consolidation gate. `off` is inert. Both enabled modes require `memory.frozen_weight_packed_state_path`, use provider-owned calibration, schema-v3 tensor evidence with mandatory dataset/model/config snapshots plus the exact packed-source fingerprint, a reviewed schema-v2 JSON plan, and a schema-v3 packed output that preserves logical router rows through an explicit logical→physical map. The plan records its strategy and reduction ratio; application requires exact lineage and grouped-module inventory matches and writes the transform lineage into the output manifest. `prototype` combines routed contribution with bounded normalized-parameter distances and retains representative source tensors. `hierarchical_output` evaluates every expert on the same deterministic token sample bounded by `calibrate_expert_consolidation.py --max-output-tokens-per-observation`, clusters Euclidean mean-output distances with deterministic average linkage, physically averages every cluster by observed routing frequency, and re-encodes it through the source packed-format boundary. `--projection-block-mib` bounds the parameter-distance path. Calibration requires `memory.expert_weight_access="active_dequant"`, runs under the GPU lease, and restores RNG, sampling, and model mode. Runtime aliases activate only when the resulting artifact is selected through `memory.frozen_weight_packed_state_path`; unsupported lineage, topology, source aliases, and dispatch combinations fail explicitly.

### `expert_upcycling`

- **Type:** str
- **Default:** `"off"`
- **Allowed / range:** `off`, `drop`

Exact gate for the data-free physical expert-splitting transform in [`scripts/tools/upcycle_experts.py`](scripts/tools/upcycle_experts.py). `drop` requires a regular packed artifact, expert-targeted LoRA, and `adapter.train_router=true`. The source is never overwritten. Every source expert remains byte-identical while its copies reinitialize the same sampled intermediate indices across `w1/w3` rows and `w2` columns from each selected tensor's own mean and standard deviation. Router matrices receive the paper's reported uniform initialization with standard deviation 0.02; correction-bias copies start at zero. The output records exact source/model lineage and rejects a runtime config whose transform policy differs. This adapts Drop-Upcycling to existing sparse experts and does not claim dense-to-MoE conversion or the paper's LLM results for video.

### `expert_upcycling_copies`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `0` while off; `>= 1` with `expert_upcycling="drop"`

Uniform number of new physical copies created after every source expert. Uniform interleaving preserves contiguous expert-group topology. The expanded expert and router axes are restored through the normal packed-state loader.

### `expert_upcycling_reinit_ratio`

- **Type:** float
- **Default:** `0.5`
- **Allowed / range:** finite `(0, 1]`

Fraction of each copy's intermediate channels selected by `floor(r * intermediate_size)` for statistical reinitialization. The default is the strongest setting in the source paper's reported sweep; Mirai stores the exact ratio and a mask fingerprint in the output manifest.

### `expert_upcycling_seed`

- **Type:** int
- **Default:** `42`
- **Allowed / range:** `>= 0`

Root seed for stable per-module channel masks, replacement samples, and added router rows. It is part of the transform fingerprint, so a mismatch fails before training.

### `expert_weight_compression`

- **Type:** str
- **Default:** `"off"`
- **Allowed / range:** `off`, `flexmoe_nested`, `mixture_basis`, `shared_basis`, `expert_svd`, `shq_prism`, `stun_sparse24`, `paged_bitplane`

Exact gate for registered physical expert-weight providers in packed artifacts. `off` preserves schema-v1/v2/v3 packed behavior and rejects provider-bearing artifacts. `flexmoe_nested` permits a completed artifact from [`compress_experts_flexmoe.py`](scripts/tools/compress_experts_flexmoe.py): the shared `w1/w3` row and `w2` column permutation is applied, every rejected suffix is physically removed, and ragged rowwise-INT8 payloads execute in equal-width expert buckets. `shared_basis` permits schema-v4 per-module shared-basis SVD factors. `mixture_basis` permits an artifact created by [`factorize_experts_mixture_basis.py`](scripts/tools/factorize_experts_mixture_basis.py): Adam minimizes data-free reconstruction error over expert-specific transformations, softmax coefficients, and shared nonlinear (`silu`, `tanh`, or `gelu`) bases for `w1/w3`; scale normalization is folded into the transformations and the original packed `w2` tensors remain byte-preserved. The tool requires rank and basis count, defaults to 1000 steps at learning rate 0.07, and exposes expert-batch, row-chunk, checkpoint-interval, covariance-memory, optimizer-memory, storage-dtype, and maximum-error bounds. It records the exact source fingerprint and rejects a result that is not smaller than its source. `stun_sparse24` permits an artifact created by [`compress_experts_stun_sparse24.py`](scripts/tools/compress_experts_stun_sparse24.py): router-row agglomeration and centroid-nearest representative selection follow STUN's structured stage, while the published Wanda/OWL stage is deliberately replaced with compact quantized 2:4 storage and on-demand dense decode. The STUN transform additionally requires `expert_pruning="prune"`, preserves `experts_per_token` as a hard lower bound, rejects a payload that is not smaller than its source, and never overwrites its source artifact. `paged_bitplane` selects the prefix artifact described under [`packed_bitplane_streaming`](#packed_bitplane_streaming). Runtime activation remains separately opt-in through `memory.frozen_weight_packed_state_path`; unsupported providers and schema combinations fail explicitly.

`expert_svd` is an experimental schema-v4 artifact with an independent rank for
each expert and projection. [`factorize_experts_svd.py`](scripts/tools/factorize_experts_svd.py)
accepts an unaliased, unrotated schema-v1/v2/v3 INT8 packed source, a JSON rank
map of `{module_name: {"w1": [ranks], "w2": [ranks], "w3": [ranks]}}`, and
`--max-factor-bytes`. It performs CPU SVD on one matrix at a time; the complete
source and result coexist in host memory. The default rejects a module whose
factor payload is no smaller than its packed source. `--allow-noncompressing`
allows full-rank parity experiments. The artifact records its source fingerprint
and reports per-expert reconstruction errors. Runtime uses the exact factor
order `W = U @ Vt`, with two matmuls per projection and no rank padding.
Standard token-choice or sorted expert reference execution supports expert LoRA;
unsupported execution overrides fail explicitly. Backward requires preloaded
factors, rereads them for the input gradient, and rejects normal factor mutation
or provider rebinding. Compare reconstructed-weight output, loss, input and
adapter gradients and evaluate paired video quality, traffic, latency and peak
host/device memory for the intended ranks.

`shq_prism` selects an experimental schema-v4 physical expert artifact. The
offline [`compress_experts_shq.py`](scripts/tools/compress_experts_shq.py) tool
accepts an entirely INT8 schema-v1/v2/v3 packed source with ordinary unaliased experts, quantizes one
expert projection at a time with 2–6-bit SHq indices, and writes a separate
artifact with the source fingerprint. `--max-projection-elements` limits each
decoded expert matrix and `--max-artifact-bytes` limits the new packed expert
payload; the complete source and result coexist in host memory, so these bounds
do not cap total process RAM. The tool rejects a payload no smaller than its
source unless `--allow-noncompressing` is supplied for parity experiments.
The config used for conversion selects this mode, INT8 `compressed_weights`,
`active_dequant`, RAM or pinned preload, and a non-empty packed-state path; it
may point to the existing source. The tool refuses to overwrite an artifact.

`--prism-calibration` optionally supplies calibrated compact-WY rotations as a
single safetensors file. Its `mirai.prism_calibration.v1` metadata value is a
JSON object with `format="mirai.moe.prism_calibration"`, `schema_version=1`,
`source_fingerprint` equal to `packed_artifact_fingerprint(source)`, and
`rotations={module_name: {projection: {"w": tensor_name, "y": tensor_name,
"group_size": integer}}}` covering exactly `w1`, `w2`, and `w3` for every
grouped module. Tensor names are unique and the file contains only those factor
tensors. The CPU float32/float64 factors have matching `[input_width, rank]`
shapes, define an orthogonal rotation, and may be fitted to representative
activation samples with `prism_fit` in
[`shq_prism_int8mx.py`](mirai/core/models/compressed_weights/quantization/shq_prism_int8mx.py).
The group size must be a power of two dividing the input width. The tool checks
the source lineage, records the calibration-file SHA-256, and preserves both
fingerprints in the provider descriptor, including on packed-state re-export.

By default, the schema-v1 provider reconstructs SHq weights in the original
basis before the expert matmul, including when weight rotation is calibrated.
Adding `--prism-activation-int4` at conversion requires `--prism-calibration`
and creates a schema-v2 provider with `activation_quantization="affine_int4"`.
For each projection it decodes weights directly in the rotated basis, rotates
the input, and applies asymmetric per-row group INT4 quantization with a
straight-through derivative. This is a PyTorch reference path: activations are
dequantized before floating-point matmul. FP16 and BF16 matmuls accumulate in
FP32, then cast to the input dtype. LoRA uses the original, unquantized input
to each projection. Provider version, activation mode, bit width, source and
calibration lineage must agree across all grouped modules and remain attached
to providers after re-export. Existing schema-v1 artifacts retain their behavior.

Both modes require preloaded packed tensors, `active_dequant`, standard
reference expert execution, and no competing expert caches or execution
overrides. Backward reconstructs weights rather than retaining dense frozen
weights, and rejects tracked in-place packed tensor mutation or provider
rebinding. Compare output, loss, input and adapter gradients against the
reference, then evaluate paired video quality, latency, peak host RAM, and peak
device memory for the intended artifact before adoption.

### `flexmoe_calibration`

- **Type:** str
- **Default:** `"off"`
- **Allowed / range:** `off`, `nested`; `nested` requires `expert_weight_compression="off"` and `moe_routing_mode="token_choice"`

Offline FlexMoE calibration gate for a complete schema-v1/v2/v3 expert source. `calibrate_flexmoe.py --stage ranking` accumulates lineage-bound Taylor saliency from native video-task gradients. Its `actions` stage uses the same prepared corruption and conditioning for the full-width teacher and masked student, then optimizes straight-through Gumbel prefix actions with native task loss, teacher-prediction MSE, load-sensitive cost, and entropy. Retention ratios, thickest-action initialization margin, temperature schedule, regularization schedule, learning rate, teacher-loss weight, and seed are explicit CLI inputs because the paper does not publish a transferable video recipe. Calibration requires token-choice because exact Taylor reconstruction is attached to that dispatch seam; completed ragged artifacts can execute either token-choice or Expert-Choice through equal-width BMM buckets. `off` attaches no hooks or action state. The resulting ranking and action artifacts are consumed offline by [`compress_experts_flexmoe.py`](scripts/tools/compress_experts_flexmoe.py); runtime then selects `expert_weight_compression="flexmoe_nested"`.

### `post_compression_router_repair`

- **Type:** str
- **Default:** `"off"`
- **Allowed / range:** `off`, `router_kd`, `router_task`

Offline post-compression router-repair gate. Both modes arm [`scripts/tools/repair_router_kd.py`](scripts/tools/repair_router_kd.py): the original model supplies final diffusion predictions for exact replay inputs, the compressed student updates only FP32-master router weights, and a held-out prediction-MSE non-regression check plus complete non-router fingerprint must pass before output. `router_kd` minimizes final teacher/student prediction MSE, following the continuous-output video adaptation of Router KD (arXiv:2603.02217). Experimental `router_task` instead minimizes Mirai's native prepared video objective, following GEMQ's task-loss router adaptation (arXiv:2605.23078), while retaining the teacher-prediction guard. Neither mode matches router logits, so teacher and student expert counts may differ. The gate alone changes no runtime behavior.

### `router_repair_artifact_path`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** no control chars; requires `post_compression_router_repair="router_kd"` or `"router_task"`

Optional lineage-bound router-only safetensors patch emitted by [`repair_router_kd.py`](scripts/tools/repair_router_kd.py). Loading verifies the exact compressed packed-artifact fingerprint, initial router tensor fingerprint, complete target inventory, and shapes before copying repaired weights. Empty preserves the compressed base exactly. A non-empty path also requires `memory.frozen_weight_packed_state_path` at model construction.

### `expert_quantization_calibration`

- **Type:** str
- **Default:** `"off"`
- **Allowed / range:** `off`, `affinity`

Offline MoEQuant-style calibration gate. `affinity` lets [`scripts/tools/calibrate_moe_quantization.py`](scripts/tools/calibrate_moe_quantization.py) ask the registered model-family provider for router targets and collect lineage-bound per-expert selected counts, routed gate mass, squared affinity, and per-sample coverage. Evidence exposes deterministic expert-balanced sample selection and normalized affinity reconstruction weights. `scripts/tools/factorize_experts_shared_basis.py --quantization-calibration-evidence ...` consumes fully covered evidence to learn a population-weighted basis and rejects dataset/model lineage or module-topology mismatches. Runtime quantization remains unchanged. `off` allocates no hooks or evidence state.

### `expert_quantization_rotation`

- **Type:** str
- **Default:** `"off"`
- **Allowed / range:** `off`, `hadamard`, `learned`

Expert quantization rotation gate. `hadamard` selects a fixed groupwise transform for model families that implement one. For [`scripts/tools/export_compressed_weights_packed_state.py`](scripts/tools/export_compressed_weights_packed_state.py), `learned` requires `memory.frozen_weight_quantization="int8"`: each grouped-expert module learns one shared Cayley-parameterized orthogonal transform for `w1/w3` and one for `w2`, starting from the fixed-Hadamard basis and minimizing Mirai's exact rowwise symmetric-INT8 reconstruction error. Hard-error checkpoints retain the best non-regressing candidate. `--rotation-optimization-steps`, `--rotation-learning-rate`, `--rotation-row-chunk-size`, `--rotation-checkpoint-interval`, `--rotation-device`, and `--rotation-max-workspace-gib` control bounded offline optimization. Schema-v5 packed artifacts store all projection mappings, exact matrices, per-module source-weight fingerprints, and initial/optimized errors. MAGI-2 packed expert stores also support `learned` when restoring a rotation-bearing packed artifact matching the store's packed format and lineage. Runtime loading requires the same `learned` gate; reference dequantization and rotated execution consume identical matrices. `off` preserves default quantization without learned rotations and rejects rotation-bearing artifacts.

### `router_quantization_calibration`

- **Type:** str
- **Default:** `"off"`
- **Allowed / range:** `off`, `eaquant`

Offline EAQuant routing-consistency calibration gate. `eaquant` arms [`scripts/tools/calibrate_router_quantization.py`](scripts/tools/calibrate_router_quantization.py) on floating-point source routers. Provider-owned targets expose the exact linear input and any unquantized additive logit branch; bounded deterministic token sampling is split into repeated passes when `--max-input-gib` would be exceeded. Per-output symmetric INT8 scales are coordinate-searched over `--grid-size` clipping ratios in `[--minimum-clipping-ratio, 1]` against EAQuant's logit-MSE plus KL-Top objective. `--relaxation=0` aligns only the reference top-k, matching the paper's strongest ablation; higher values include `floor(relaxation*(experts-k))` additional experts. The safetensors artifact records objective components and binds dataset/model/config lineage, router topology, and an exact fingerprint of all source router tensors. The gate is collection-only and requires `memory.router_quantization="disabled"` with no runtime calibration path.

### `expert_factorization_calibration`

- **Type:** str
- **Default:** `"off"`
- **Allowed / range:** `off`, `whitened`; `whitened` requires `moe_routing_mode="token_choice"` and `expert_weight_compression` equal to `off` or `shared_basis`

Offline SVD-LLM-style activation-covariance gate. With the pre-factorization source selected by `expert_weight_compression="off"`, `whitened` arms [`scripts/tools/calibrate_expert_whitening.py`](scripts/tools/calibrate_expert_whitening.py), which streams the actual routed inputs of `w1/w3` and the post-SwiGLU input of `w2` into bounded `XᵀX` summaries without retaining activation samples. `--max-covariance-gib` bounds live covariance state by splitting targets into repeated calibration passes. A transform config selects `expert_weight_compression="shared_basis"`; `factorize_experts_shared_basis.py --whitening-evidence ...` then performs shared-basis SVD in the regularized whitened metric for either factor axis and rejects dataset/model, packed-artifact, module, or projection-shape mismatches while retaining the calibration-config fingerprint as provenance. The optional `--whitening-regularization` defaults to `1e-6`. `off` preserves the existing reference-expert or affinity-weighted factorization exactly.

### `expert_precision_calibration`

- **Type:** str
- **Default:** `"off"`
- **Allowed / range:** `off`, `imatrix`, `alphaq`, `contrast`; planning requires floating experts and empty packed-state/precision-plan paths

Offline per-tensor precision-planning gate. `imatrix` arms [`scripts/tools/calibrate_expert_precision.py`](scripts/tools/calibrate_expert_precision.py): provider-owned routed expert hosts accumulate `E[x²]` separately for every physical expert's w1/w3 input and post-SwiGLU w2 input, following llama.cpp's open importance-matrix statistic. `--max-accumulator-gib` splits layers into deterministic repeated passes. `alphaq` is an experimental, calibration-free alternative inspired by [AlphaQ](https://arxiv.org/abs/2606.04980): deterministic 256×256 fixed-aspect weight blocks estimate projection-wise PL_Alpha_Hill, and smaller exponents increase the cost of quantization error. Mirai measures its actual packed-format distortion and uses its existing benefit-per-byte allocator, rather than claiming parity with AlphaQ's GPTQ noise surrogate or MILP solver. Each `--formats` candidate is encoded and decoded by Mirai's real runtime representation; `--budget-gib` is a hard ceiling. The schema-v2 JSON plan binds dataset/model/config and an exact source-weight fingerprint. `off` installs no observers and changes no runtime behavior.

`contrast` is an experimental dataset-driven planner. It measures the joint gate/up/down output error on bounded routed inputs with a float32 CPU reference using the provider's expert activation. `--contrast-sensitivity reconstruction` (the default) weights candidates by reconstruction sensitivity. `--contrast-sensitivity task_gradient` instead weights them by the normalized second moment of the native task-loss gradient at each pre-mix expert output, following [NatScale](https://arxiv.org/abs/2610.20353); the gradient includes each route's mixer weight once. The summed native weighted per-sample task objective supplies the gradient, including configured loss masks and weights. Both options use a contrast-calibrated power transform. Each block's byte/distortion Pareto frontier supplies candidates to a [Q-Strata](https://arxiv.org/abs/2608.30564)-inspired bounded beam search, which replays full model predictions and scores their mean squared deviation from the uncompressed model under the global byte ceiling. Beam search is approximate. The report includes routing-frequency versus measured-sensitivity rank agreement; routing frequency alone is not assumed to measure quantization sensitivity ([study](https://arxiv.org/abs/2610.20826)).

`contrast` requires frozen, fully resident registered source experts, an observable host and complete routed-expert coverage. Expert-targeting adapter parametrizations are unsupported; use a preset that leaves expert tensors frozen. It rejects active router-norm floors, missing coverage, unsupported provider references and exhausted bounds. Task-gradient sensitivity additionally requires a host exposing differentiable routed outputs, positive gradient support, eager execution, inactive training policies and no saved-activation or gradient-checkpointing policies. It also requires `moe_fused_qkv_linear=false` and `inference_bf16_fastmath=false`. The CLI options `--contrast-rows-per-expert`, `--contrast-max-frontier-states`, `--contrast-beam-width`, and `--contrast-max-model-evaluations` bound its search. `--max-accumulator-gib` must cover source-weight snapshots, samples, candidate metadata, teacher outputs, per-expert reconstruction workspace and saved activations for a task-gradient fold. Replay temporarily substitutes decoded weights and restores them before writing the plan. The router joins the source-weight fingerprint. Representative held-out baseline/candidate output quality and resource measurements are required to evaluate this experimental mode.

### `expert_precision_alphaq_gamma`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** finite and non-negative

Curvature of the AlphaQ-inspired importance weight `(median(alpha) / alpha)^gamma`. `0.0` selects AlphaQ's data-free default `alpha_min * (alpha_max - alpha_min) / variance(alpha)`, with `1.0` used for a degenerate equal-alpha distribution. Positive values select an explicit curvature. It is ignored unless `expert_precision_calibration="alphaq"`; the CLI can override it with `--spectral-gamma`.

### `expert_precision_router_norm_fraction`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** `0.0` to `1.0`

Experimental expert-protection fraction from [Efficient Quantization of Mixture-of-Experts with Theoretical Generalization Guarantees](https://arxiv.org/abs/2604.06515). A positive value requires `expert_precision_calibration="imatrix"` and `expert_precision_router_norm_min_format`. Experts are ordered by ascending final router-row L2 norm, the paper's supported surrogate when initialization weights are unavailable. A lower-ranked expert is repeatedly promoted when its maximum w1 row variance is at least three times that of the immediately higher expert. The protected prefix receives the configured precision floor; measured imatrix error still allocates the remaining byte budget. Router weights join the source fingerprint. `0.0` preserves the existing allocator exactly.

### `expert_precision_router_norm_min_format`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** empty or a supported expert precision candidate

Minimum candidate format for the router-norm-protected expert prefix. It must be present in `calibrate_expert_precision.py --formats`; an infeasible byte budget fails rather than weakening the floor. Empty is valid only when `expert_precision_router_norm_fraction=0.0`.

### `moe_routing_health`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Routing-health diagnostics pack ([`routing_health.py`](mirai/core/moe/monitoring/health.py), [`router_drift.py`](mirai/core/moe/monitoring/drift.py), [`preemptive.py`](mirai/core/moe/monitoring/preemptive.py); applied by the active model provider). Also arms [`collapse.py`](mirai/core/moe/monitoring/collapse.py); for MAGI-2 Preview this gate is the only routing signal the family has and is what makes it report `emits_router_metrics = true`. Opt-in, detached telemetry only — never touches the loss/gradient path, defaults byte-identical. Adds expert-response homogenization, deadlock duration, raw-logit reference drift, router gradient/update ratios, numerical-underflow alarms, mechanism-driven full-softmax router and Q/K update-spectrum indicators, and the exact per-layer Fisher-Rao distance from the current token population's marginal routing distribution to uniform routing (`moe_fisher_specialization_*`). The normalized Fisher value divides by `2·acos(1/sqrt(num_experts))`. Mirai does not emit the FHS>1 alarm from arXiv:2604.14500 because the paper's printed FHS equation and proof define different statistics. Default-off because the response estimator, effective-weight summaries, and factor snapshots add per-step work.

### `moe_routing_canaries`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Experimental silent-failure routing and expert-health canaries ([`health.py`](mirai/core/moe/monitoring/health.py); applied by the active model provider). Strictly opt-in detached telemetry: it does not alter routing IDs, expert outputs, gradients, optimizer state, or RNG state, and providers do not perform telemetry synchronization while the gate is disabled. Depending on the router state exposed by the provider, the pack reports executed-expert output-norm ratios and coverage, realized combine-weight scale, dropless peak expert slots, positive-gate sharpness, sampled active-vs-fp32 top-k flips with explicit tie fraction, microbatch/global MaxVio, and read-only activation-outlier tail fraction. Scalar keys are registered in router-health reports; fixed timestep/sigma buckets may be summarized in compact report metadata rather than unbounded per-step keys. `False` creates no canary probe state and leaves default output byte-identical.


### `moe_selection_margin`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Optional detached selection-margin telemetry ([`moe/monitoring/agreement.py`](mirai/core/moe/monitoring/agreement.py); applied by the active model provider). Reports the layer-mean fifth percentile and minimum of the gap between the k-th and (k+1)-th router score, i.e. how close each token's route sits to the selection boundary. Telemetry only — never touches the loss/gradient path. `False` creates no probe state and adds no diagnostics.

### `moe_routing_agreement_evidence`

- **Type:** str
- **Default:** `"off"`
- **Allowed / range:** `off`, `report`

Offline train-versus-inference route-set evidence gate. `report` arms [`scripts/tools/calibrate_routing_agreement.py`](scripts/tools/calibrate_routing_agreement.py), which asks the active provider for typed router targets and runs paired forwards with the same batch, sampled noise, timestep, token positions, layers, weights, and initial RNG state. The versioned JSON artifact contains mandatory dataset/model/config lineage and aggregate exact-set churn, Jaccard, PR2 overlap/k for equal-cardinality tokens, and active-cardinality changes; raw token routes are not persisted. `off` creates no hooks or evidence state.

### `text_encoder_path`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** —

Separate text-encoder dir for families that split text assets ([`native_encode.py`](mirai/core/dataset/native_encode.py), active model provider).

### `denoiser_subfolder`

- **Type:** str
- **Default:** `"transformer"`
- **Allowed / range:** e.g. `refiner`

Subfolder owning the trainable denoiser when a root packs multiple DiT components ([`providers.py`](mirai/core/models/providers.py), [`base.py`](mirai/core/models/base.py)).

## `[strategy]` — StrategyConfig

### `type`

- **Type:** str
- **Default:** `"text_to_video"`

Training strategy selector (registry): `text_to_video`, `image_to_video`, `hybrid_conditioning`, `multi_task_video`. `multi_task_video` requires the progressive task-mix curriculum below.

### `params`

- **Type:** table
- **Default:** `{}`

Strategy-owned options; must be a table and unknown keys fail. `text_to_video` accepts `conditioning_dropout_p` and `empty_text_embed`; `image_to_video` accepts `first_frame_conditioning_p`; `hybrid_conditioning` accepts `text_weight` and `clip_weight`; `multi_task_video` accepts the union of the T2V/I2V options and delegates each homogeneous curriculum batch to the matching path (`strategies/*`).

## `[inference]` — InferenceConfig

### `flashinfer_dit_ops`

- **Type:** bool
- **Default:** `false`

Enables experimental FlashInfer 0.7.6 QK RMSNorm and 3D RoPE for LingBot's
complete single-sample video grids in inference. The attention backend is
selected independently. Eligible activations are BF16 on CUDA SM80+, with head
dimension 64, 128, or 256; the FlashInfer package is required for an eligible
call. Each head is normalized independently, text retains native RoPE, and the
video temporal offset is applied from the native position table. FP32 norm
weights are rounded to BF16, and the extra temporal rotation rounds once more
to BF16. CPU, training or enabled autograd, BF16 fast-math, packed or selected
tokens, context parallelism, unsupported geometries and CUDA graph capture keep
the native operation. Other model families reject this option. Batched CFG uses
the native path; sequential CFG can use the fused path.

The contract `python -m pytest mirai/core/models/contracts/flashinfer_dit_ops.py
-q` includes an opt-in SM120 check when `MIRAI_RUN_FLASHINFER_DIT_GPU=1` is set.
The synthetic GPU check compares Q/K against native FP32-weight math at
`atol=0.06, rtol=0.04` and downstream output at `atol=0.1, rtol=0.05`; this is
not a bound for arbitrary inputs or a quality claim. Compare held-out generated
videos and end-to-end latency and peak memory against `false` for the target
workload.

### `cecar_predictor_path`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** empty, or a trained CECAR predictor artifact path

Enables experimental CECAR reuse-distance routing for LingBot-Video. The predictor artifact binds the model tensors, adapter scaling, expert layout, cache capacity and exact sampling scope (`task`, `frames`, `height`, `width`, `steps`, `scheduler`, `cfg_scale`, and `dtype`); missing or incompatible artifacts fail. Each generation starts with an empty expert cache and keeps separate conditioned and unconditioned histories; cache priorities change only after expert access. Post-access predictions are reused at the next visit to the same layer and CFG branch when execution precision matches. The supported path uses eager sequential text-to-video inference, dense attention, materialized packed INT8 experts, the direct `torch_chunked` backend, and an enabled LRU expert device cache. MaskCoFT, temporal expert policies, expert deletion and competing routing selectors cannot be combined. This feature changes native routes and remains experimental; compare held-out video quality and physical transfers before use.

For native calibration, supply a JSON object with nonempty `train` and `held_out` arrays. Every entry has `prompt`, `negative_prompt`, `seed`, `steps`, `cfg_scale`, `frames`, `height`, `width`, and optional `scheduler` (`euler` or `unipc`). Sampling dimensions, scheduler, steps and CFG scale must match across entries, and prompt text after trimming must be disjoint across the two splits. Keep the manifest to reproduce the runs: the trace stores request and prompt hashes, not the text. Capture with the predictor disabled in the config, then fit on CPU:

```bash
python scripts/tools/calibrate_cecar.py capture --config baseline.toml --manifest prompts.json --trace reuse.jsonl --max-trajectories 64 --max-visits 1000000 --max-trace-mib 256
python scripts/tools/calibrate_cecar.py fit --trace reuse.jsonl --output predictor.json --seed 19 --capacity 16 --capacity-scale 32 --margin-index 2 --strength 0.1 --epochs 10 --batch-size 256
```

Choose `capacity`, `capacity-scale`, `margin-index`, and `strength` for the evaluation; they are predictor parameters, and capacity is an expert count, not a byte limit. Calibration requires the exclusive CUDA lease, host `vectorized` or `legacy` dispatch, the CECAR baseline scope above, a single denoiser and unscheduled sequential CFG. Trace and predictor outputs must not already exist. A failed or truncated capture has no valid footer and cannot be fitted. Each prompt begins with a cold cache; read-only hooks record pre-visit inverse recency, frequency and whether every physical projection is ready, then record the experts actually executed after successful native execution. Histories and labels are separate by prompt, layer and CFG branch. Distance 1 means an access later in the current visit; a larger distance counts subsequent visits to the same layer and branch. No observed later access is right-censored and excluded from regression. Hot and cold heads use only observed samples from their respective states; both must occur in the training split. Held-out observations are excluded from fitting and reported separately. Fitting uses the explicit seed without changing global CPU or CUDA RNG state. Capture synchronizes routing observations and is not a latency benchmark.

Trace-trained predictors also bind a versioned execution signature: per-layer active/chunked access and chunk size, dispatch and preprocessing mode, batched and paired dequantization, batched gather, and the forward GEMM backend. Inference rejects a mismatch. Existing predictors without this trace provenance keep their original lineage validation. Calibration may produce no hot samples when the configured access path bypasses the device cache; in that case fitting fails instead of inventing a hot target.

Capture reports per-split cache-load counters and the trace records their per-visit deltas. `cpu_to_cuda_cache_load_subset` is reported only when all materialized INT8 and FP32 scale sources are on CPU and the target is CUDA; `cache_loads_only` otherwise. Even in the former case, these counters are incomplete: singleton and per-expert dequantization and paired INT8 dequantization can bypass them. A ready physical expert is not a promise that its weights will stay resident until execution. Do not equate logical hit counts, these byte counters, or predicted reuse with total H2D traffic.

For independent parity checks, run `python -m pytest mirai/core/moe/contracts/cache_aware_router.py -q` on CPU, and on an SM80+ CUDA GPU run `MIRAI_REMOTE_GPU_TESTS=1 python -m pytest mirai/core/models/lingbot_video/contracts/cecar_trace_gpu.py -q`. The CUDA contract compares outputs, routes, LRU order, and accounted transfer deltas on matched cold-start synthetic runs.

For a separate paired CUDA trace, use two configs identical except that baseline has `cecar_predictor_path=""` and candidate has the fitted path; both retain the same positive LRU cache capacity and model/adapter. Run each held-out prompt and seed in a fresh process with identical negative prompt, geometry, CFG, scheduler and steps, for example:

```bash
nsys profile --trace=cuda --sample=none --output=baseline python scripts/infer.py --config baseline.toml --prompt 'HELD_OUT_PROMPT' --negative-prompt 'NEGATIVE_PROMPT' --task text_to_video --seed 42 --steps 20 --cfg-scale 5 --cfg-mode sequential --frames 17 --height 480 --width 832 --scheduler euler --out baseline.mp4
nsys profile --trace=cuda --sample=none --output=candidate python scripts/infer.py --config candidate.toml --prompt 'HELD_OUT_PROMPT' --negative-prompt 'NEGATIVE_PROMPT' --task text_to_video --seed 42 --steps 20 --cfg-scale 5 --cfg-mode sequential --frames 17 --height 480 --width 832 --scheduler euler --out candidate.mp4
nsys stats --report cuda_gpu_mem_size_sum baseline.nsys-rep
nsys stats --report cuda_gpu_mem_size_sum candidate.nsys-rep
```

Use the geometry and sampling parameters in the predictor lineage, repeating the pair across the held-out split. Compare H2D copy counts and bytes alongside output quality, unprofiled latency and peak memory. The Nsight summary covers the whole process, including model loading, text encoding and decoding; it is not an expert-only PCIe measurement. Attribute individual copies to expert execution using a separately instrumented timeline before claiming expert-only traffic. An optional cache-disabled control is a separate baseline, not a substitute for the matched positive-capacity LRU comparison. See the [Nsight Systems memory-operation report](https://docs.nvidia.com/nsight-systems/AnalysisGuide/#cuda-gpu-mem-size-sum-cuda-gpu-memops-summary-by-size).

### `esea_schedule_path`

- **Type:** str
- **Default:** `""`

An empty path leaves native routing unchanged. A path enables experimental
error-aware expert allocation for the LingBot base denoiser. The schedule
contains one expert width per denoising step and routed layer, local output
errors and sample counts, expert similarities, an exact integer total budget,
and a versioned integrity fingerprint. It binds to the loaded model tensors,
router topology, calibration-split fingerprint, sampler's exact sigma grid,
output geometry and CFG scale. A mismatch fails before denoising. Hashing the
loaded model reads its persistent tensor values in bounded host-memory chunks.

The supported path is eager, resident, text-to-video inference with dense
attention or a matching jointly calibrated ALLOT plan, one denoiser, sequential
unscheduled CFG, and the built-in Euler or UniPC sampler. Separate refiners, compiled execution, block swapping, expert
feature and diffusion caches, sparse-cache coupling, token chunking, and
alternate route-selection or expert-deletion policies are incompatible. The
provider checks these constraints and restores the native selector after each
run. A full-width cell preserves native selection order and gate weights.

The offline objective measures `1 - mean cosine` between the full native routed
expert output and each reduced-width output and weights it by
`1 + alpha * sigma`. Dynamic programming minimizes the sum at the specified
total budget. Mirai's similarity correction aggregates pairwise output cosine
only for co-routed experts over each layer and redistributes a dropped expert's
native gate weight to selected experts in proportion to similarities at least
the threshold (default `0.9`). This differs from ESEA's all-expert measurement
and step/layer rescale decision. The width is an exact count, not a fractional
average; multiply the desired average by the number of step/layer cells and
choose an integer within the feasible range.

For example, write a private JSON manifest with one object per calibration
request; all objects must share the same steps, scheduler, CFG scale and
geometry. The prompts and seeds below are illustrative:

```json
[{"prompt":"a red kite over a field","negative_prompt":"blurred",
  "seed":11,"steps":2,"cfg_scale":3.0,"frames":17,"height":480,
  "width":832,"scheduler":"euler"}]
```

For a denoiser with exactly 48 routed layers and native top-8, the following
probe uses two steps and an average of six experts (budget `2*48*6=576`):

```bash
python scripts/tools/calibrate_esea.py --config base.toml --manifest calibration.json --output schedule.json --budget 576 --tokens-per-call 1 --max-capture-bytes 67108864
```

The cumulative limit covers retained capture tensors, not model weights or
temporary expert-output and similarity calculations. For `P` requests, `S`
steps, `L` routed layers, `B` CFG branches, `R` rows per call, `E` experts,
native width `K`, hidden width `D`, and `b` bytes per native output element,
the captured tensors require approximately
`P*S*L*B*R*(4*E + 12*K + b*K*D)` bytes. The example's 64 MiB cap covers
`E<=256`, `K<=8`, `D<=8192`, `b<=4` for one two-branch request; larger runs
must choose their own cap and available host/GPU memory. Outputs are retained
in their native dtype, and individual records are widened for offline math.

To probe on a dedicated CUDA GPU, keep `base.toml` unchanged for baseline; copy it to
`candidate.toml` and set `esea_schedule_path = "schedule.json"` under
`[inference]`. With the same loaded checkpoint and a prompt and seed excluded
from calibration, run both commands with the same arguments:

```bash
python scripts/infer.py --config base.toml --prompt "a blue boat on a lake" --negative-prompt "blurred" --seed 29 --steps 2 --scheduler euler --cfg-scale 3 --frames 17 --height 480 --width 832 --out baseline.mp4 --timings-out baseline-timing.json
python scripts/infer.py --config candidate.toml --prompt "a blue boat on a lake" --negative-prompt "blurred" --seed 29 --steps 2 --scheduler euler --cfg-scale 3 --frames 17 --height 480 --width 832 --out candidate.mp4 --timings-out candidate-timing.json
```

Repeat paired runs after warmup and compare `denoise_s` and `peak_vram_mb`,
alongside the generated held-out outputs and their artifact fingerprints. This
small probe is a correctness/resource starting point, not paired quality
evidence or a performance claim. Promotion requires a separately recorded,
representative held-out quality evaluation.

### `sparse_attention_mode`

- **Type:** str
- **Default:** `"dense"`
- **Allowed:** `"dense"`, `"basa"`, `"ab_sparse"`, `"hva"`, `"spade"`

`basa` enables experimental shifted local windows in the LingBot, Agnes, and
MAGI-2 base denoisers. The implementation uses the shifted-window component of
[BASA](https://arxiv.org/abs/2610.08772); it does not add pooled global visual
memory or content-adaptive window retrieval. Every visual query sees its local
visual window and all valid text and other conditioning tokens in its sample;
conditioning queries see all valid tokens of that sample. No sample shares keys
with another. This changes attention and requires quality and resource evaluation
for the intended model and workload. `dense` leaves the original execution path
unchanged.

`ab_sparse`, `hva`, and `spade` select experimental PyTorch reference selectors
for resident LingBot, Agnes, and MAGI-2 preview text-to-video inference
with unscheduled CFG and `model.attention_backend = "auto"`. LingBot and Agnes
require sequential CFG; Agnes uses its native UniPC sampler, joint video/audio
denoising and per-head gating. MAGI-2 requires `cfg_mode = "batched"` and its
native UniPC sampler. MAGI-2 executes the conditional and unconditional
samples separately at each step, then combines their video and audio predictions
in the native CFG order. The eager reference accepts up to 1024 packed tokens per
branch, including video, text, audio and other conditioning tokens. The built-in
selectors also support larger admitted plans with the explicit Flex executor.
Agnes and
MAGI-2 retain grouped-query attention; MAGI-2 also retains per-head sink logits
and softcap. Separate refiners,
compiled execution, competing caches, MAGI-2 sampler graphs and ESEA are
unsupported. Agnes and MAGI-2 support the modular selectors. ALLOT remains LingBot-only and supports the built-in selectors
under the restrictions below. The default executor is eager; optional
FlexAttention and Triton CSR executors are described under
`bsa_execution_planner`.
`hva_triton` is not a valid mode; select Triton HVA anchor assignment with
`hva_anchor_backend`. HVA clip state is bounded,
branch-specific and discarded after generation, with at most 64 MiB of cached
assignment tensors. HVA keeps one K cluster state per native KV head and one Q
cluster state per query head; query heads sharing a KV head reuse its assignments,
groups and means. HVA uses local centroid search, periodic anchors and subset
updates with greedy tile-cost merging. SPADE uses per-head SICS, mean-pooled
block scores and a Top-K policy. AB sampling uses a generator derived from the
generation seed and CFG branch. Its inverse-probability weights estimate the
attention numerator and denominator separately; their normalized ratio is
generally biased. These references require a paired held-out video evaluation
against `dense`, measuring output quality, complete-generation latency and peak
host and device memory, before practical use.

For a synthetic BF16 dense-parity probe on a dedicated CUDA GPU, run:

```bash
MIRAI_RUN_BSA_GPU=1 python -m pytest mirai/core/inference/contracts/block_sparse_video_attention.py -k cuda_dense_reference -q
```

The exact MAGI-2 sink, softcap and GQA dense-parity probe is:

```bash
MIRAI_RUN_BSA_GPU=1 python -m pytest mirai/core/inference/contracts/block_sparse_video_attention.py -k magi2_cuda_dense_reference_with_lease -q
```

These modes require single-device inference and a complete row-major rectangular
visual grid per sample. MAGI-2 inputs with additional reference-image visual
grids, LingBot Mixture-of-Depths, separate refiners, and `--compile-mode` are
unsupported and fail explicitly. Layout validation reads sample metadata on the
host once per forward; window indices are cached by shift parity within that
forward. Window key/value packing can increase transient memory.

An optional synthetic CUDA latency and memory comparison, run from the project
root on a dedicated CUDA GPU, is:

```bash
python scripts/agent/probe_basa_attention.py --shape 2 32 32 --text 128 --window 0 8 8 --heads 8 --head-dim 64 --backend auto --warmup 3 --iterations 10
```

The probe reports per-iteration latency, median, peak allocated CUDA memory and
sampled peak process RSS for each mode; it is not a model-quality evaluation.

### `hva_anchor_backend`

- **Type:** str
- **Default:** `"torch"`
- **Allowed:** `"torch"`, `"triton"`

Selects the anchor-assignment implementation for HVA. `torch` preserves the
existing PyTorch path. `triton` enables the experimental CUDA path and requires
`sparse_attention_mode="hva"` with `sparse_attention_selector="none"`. It
assigns anchors over HVA's existing 3-D one-cell neighborhood of at most 27
centroid cells, using FP32 Euclidean distances and row-major center indices for
exact ties. It requires CUDA SM80+ and an available Triton runtime; unsupported
devices or environments fail explicitly. Anchor assignments are recomputed on
the existing HVA cadence. HVA clip and branch state remains transient and is
discarded after generation; the backend adds no persisted or replayed anchor
state. Different FP32 reduction order can change assignments from the
`torch.cdist` reference around close ties.

### `sparse_attention_density`

- **Type:** float
- **Default:** `0.5`
- **Allowed / range:** `(0, 1]`

Target fraction of visual blocks retained by `ab_sparse`, `hva`, or `spade` when
no additional selector is enabled. For modular selectors this controls their
retained-mass, block-budget, stripe, or calibrated-threshold policy.
Integer block budgets round up, and global conditioning keys remain visible.
HVA cluster merging can retain additional blocks beyond the selected budget.
This setting has no effect for `dense` or `basa`. At `1.0` the reference keeps
all sample-local visual and valid global keys.

### `spade_mass_target`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** `[0, 1]`

Experimental inference option for `spade` with selector `none`. Zero keeps
the standard picker. At density below one, each query block retains itself
and reserves up to half its rounded block budget (rounded up, including
itself) for face neighbors in time, height and width. Remaining blocks
are added by estimated attention mass until the target or the budget
is reached. The estimate uses scaled block-mean dot products weighted
by valid block size. It does not bound output error. Global keys stay
visible and density one still uses full attention.

### `sparse_attention_selector`

- **Type:** str
- **Default:** `"none"`
- **Allowed:** `"none"`, `"park"`, `"gsrs"`, `"icats"`, `"west"`, `"mc_sparse"`, `"psa"`, `"eg_sparse"`

Selects an experimental eager reference on top of a block-sparse mode. `none`
uses that mode's existing selector. Each non-`none` value replaces its selector
and uses the shared block-sparse executor with up to 1024 packed tokens, except
that PSA can use the built-in Flex executor above that limit when its plan passes
the Flex admission bounds. LingBot
supports all seven selectors. Agnes supports all seven selectors in sequential
text-to-video inference. Agnes configures each
clip's selector from its active UniPC sigma schedule and keeps state by CFG
branch and layer. WEST requires a matching family calibration artifact. MAGI-2
uses the same packed CFG restrictions for all seven selectors; it validates matching
video and audio Flow-UniPC FP32 sigma schedules and uses their nonterminal sigmas.
Valid conditioning keys remain visible to visual queries;
conditioning queries see all valid keys, and padding is excluded from key sets.

PARK uses per-query normalization before averaging and query-metric key
clustering. GSRS uses a decreasing retained-mass threshold and restricts later
searches to the first step's candidate blocks. iCATS alternates interaction-metric
clustering, uses the flow solver's sigma schedule for an SNR-dependent threshold,
and merges small query tails by mask union. MC-Sparse uses PDDP query groups,
exact token-level selection, and a dense-minus-sparse residual refreshed every
four steps. PSA uses fixed periodic temporal and spatial stripe parameters derived
from the grid and density. EG-Sparse splits heads by median entropy, uses a
value-aware shared pool for concentrated heads and per-row selection for diffuse
heads. These references use eager PyTorch, not optimized paper kernels; the GSRS
search occurs at every step and PSA does not include automatic parameter search.

The selector tensor state is bounded to 64 MiB and 8192 branch/layer entries per clip,
and cleared on completion or error. These methods change attention and require
held-out paired dense-reference video quality and full-generation latency, peak
VRAM, host RAM, and state-size evaluation before practical use. No selector
overhead or quality claim follows from the reference implementation.

### `sparse_attention_west_prior_path`

- **Type:** str
- **Default:** `""`

WEST requires a versioned offline threshold-map artifact and does no online
search. `scripts/tools/calibrate_west.py` captures post-projection,
post-position-encoding attention from complete native LingBot, Agnes or MAGI-2 preview denoising
trajectories. Use a dense native inference configuration and a disjoint JSON
calibration split; for example:

```json
[{"prompt":"a scene","negative_prompt":"blur","seed":42,"steps":20,
  "cfg_scale":3.0,"frames":17,"height":128,"width":128,"scheduler":"euler"}]
```

```bash
python scripts/tools/calibrate_west.py --config dense.toml --manifest calibration.json \
  --output west.json --block-size 16 --max-trajectories 64 --max-map-mib 256
```

Use the same `--checkpoint`, `--adapter`, `--lora-scale`, `--lora-format`, and
`--merge` settings as inference, when applicable. The native producer requires
resident eager inference, one denoiser and caches off. LingBot and Agnes use
sequential CFG; MAGI-2 uses batched CFG with separately evaluated packed branches.
LingBot uses the dense eager block-attention reference; Agnes and MAGI-2 retain
their native packed attention paths. Capture is limited to 1,024 packed tokens, including video,
audio and text. Agnes requires `scheduler="unipc"`, CFG scale at least 1, and
the same CFG branch inventory at every step; model options, audio geometry and
adapter scales must match calibration. MAGI-2 requires `scheduler="unipc"`, finite CFG
scale greater than 1, static guidance without reference media, matching native
sampling settings, native attention backend and adapter state, BF16 attention values,
and matching sinks, softcap and GQA topology.
Condenser and dynamic expert adapters are unsupported. It streams observations rather than retaining Q/K, and
checks a configurable budget for the estimated map-materialization working set
before capture. Its report gives retained CPU map tensor bytes and the estimate;
neither is a measurement of total process or GPU memory. File and map value
limits also apply. The artifact binds model tensors, adapter settings, the
calibration split, grid, layer and head topology, sampler, exact timestep
schedule, geometry, CFG scale, branch and block size. Version 1 artifacts with
shared branch maps remain readable by LingBot. Agnes and MAGI-2 require their own branch-specific
native artifacts. The lower-level `build_west_prior` accepts
an iterable of `BlockSparseRequest` observations and produces that shared-map
format. Runtime rejects lineage mismatches and rows with no block below the
configured density. The path must be empty unless
`sparse_attention_selector="west"`. Dynamic adapter gates are unsupported.

### `bsa_execution_planner`

- **Type:** str
- **Default:** `"off"`
- **Allowed:** `"off"`, `"wavealign"`, `"tessera"`, `"flex"`, `"triton_csr"`

Optional experimental scheduling for `ab_sparse`, `hva`, and `spade` with or
without a modular selector. `wavealign` groups each sample and head's rows using
a centered SVD of their selected K/V token IDs, then orders each bounded wave by
selected-key count. It retains the original order when the estimated within-wave
overlap does not improve or all rows have identical access. Query rows and their
selected-key lists move together; K/V IDs, external masks, sampling weights and
output positions do not change. The reference uses CPU planning and the eager
executor; it does not provide WaveAlign's GPU kernel or promise cache benefits.
It also keeps the original order when the plan exceeds 8192 rows or 1,048,576
query or key indices; groups above 512 rows are left in their original order.

`tessera` can execute a matching physical plan with PyTorch query/key tiles and
grouped tasks. Each query chunk uses an online softmax across all its key tiles,
including sampling corrections, masks and sink logits. Contiguous key tiles in a
task can share one score computation and K/V gather; their individual softmax
merges retain their original order. Coalescing is admitted only when an estimated
workspace for Q/K/V gathers and conversions, score operations and masks fits both
16 MiB and the estimate for an eager row chunk. An oversized group is split, and
an oversized single tile still executes individually. The estimate does not bound
total PyTorch allocator or autograd peak memory. A version 2 tiled profile
is required to select this path; the fastest matching tile configuration must be
strictly faster than its measured eager-row baseline. Otherwise execution falls
back to the original row order. Version 1 eager-row profiles retain their row
ordering selection behavior. The physical mapping is limited to 65,536 tiles;
larger plans fall back to rows. The clip-scoped row and physical caches each hold
at most 64 architecture-bound plans and are cleared after the clip. This is a
bounded PyTorch implementation and makes no performance guarantee.

`flex` executes the selected rows with PyTorch 2.8 FlexAttention compiled for
CUDA SM80+. It builds block-level unions and a compact per-row key lookup;
partial blocks still apply each query's exact key set and sampling correction.
With no causal or boolean mask, complete tiles selected by every query in the
tile can skip the membership mask while retaining the score modification.
Both block index tables must fit the same metadata budget for this optimization.
It supports grouped-query heads, causal and supplied boolean or additive masks,
softcap before correction, and multiple sink logits. Built-in `ab_sparse`, `hva`
and `spade` selectors, and the PSA modular selector, may exceed 1024 packed
tokens when admitted through the built-in Flex executor. Built-in `ab_sparse`,
`hva`, and `spade` can also exceed that limit through `triton_csr`. Other modular
selectors, eager execution, and custom executors retain the 1024-token limit.
PSA derives periodic support as a Cartesian product of temporal and spatial coordinates,
preserves video traversal order and global keys, and shares each query's selected
IDs across heads. It checks exact row and key-membership counts and the resulting
Flex metadata build work against the planner's existing bounds before building
rows. Execution
requires finite Q/K/V and sink logits,
FP16/BF16/FP32 inputs, head dimension 16, 32, 64, 128 or 256, and no active
gradient requirements. Additive masks may contain negative infinity, but not
NaN or positive infinity, and must use FP16/BF16/FP32. Plans are limited to
8192 rows, 1,048,576 query memberships and key memberships each, 1,048,576
head-token lookup entries, and 262,144 head-by-query-block-by-key-block metadata
entries. Metadata construction is limited to 16,777,216 block-union work units.
For plans above 1024 tokens, conservative estimates for built-in `ab_sparse`,
`hva` and `spade` also bound rows, key memberships and 16,777,216 selector work
units before plan construction; HVA additionally limits each token-by-center
matrix to 1,048,576 entries, counts Q clustering per query head and K clustering
per native KV head, and counts actual merge work against a separate
16,777,216-unit limit. These estimates can reject a plan that would fit after
selection.
Unsupported inputs or an unavailable backend raise an error instead of falling
back to eager execution. The planner copies selection metadata to the host;
no speed or memory reduction is implied without measuring the target workload.

`triton_csr` selects the native Triton CSR executor for built-in `ab_sparse`,
`hva`, and `spade` plans with `sparse_attention_selector="none"` in 3D. It supports
large plans within bounded selector work and CSR metadata, and does not accept
a profile. It requires CUDA SM80+, supported head dimensions (16, 32, 64, 128,
or 256), supported Q/K/V dtypes, and finite Q/K/V,
CSR weights, and sink logits. Physical metadata is bounded to 8,192 rows and
1,048,576 query and key memberships each. Packed-token count multiplied by
query-head count must be at most 1,048,576, with at most 65,535 query heads.
For plans above 1024 tokens, conservative preflight bounds the selector to
16,777,216 work units and the CSR metadata plus row-transfer temporary to
24 MiB before creating selector state. Additive masks may contain negative
infinity but not NaN or positive infinity. Fully masked rows produce zero even
when they have finite sink logits. Failed launches restore HVA clip
assignments and AB sampler generator state. Unsupported inputs raise instead
of falling back. This executor makes no speed or quality claim.

For subsequent parity and synthetic latency/L2 inspection on a dedicated CUDA GPU:

```bash
MIRAI_RUN_BSA_GPU=1 python -m pytest mirai/core/inference/contracts/bsa_execution_planner.py -k 'cuda_scheduler_parity_with_lease or cuda_tiled_attention_gradients_with_lease' -q
MIRAI_RUN_BSA_GPU=1 python -m pytest mirai/core/inference/contracts/bsa_execution_planner.py -k cuda_flex -q
MIRAI_RUN_BSA_GPU=1 python -m pytest mirai/core/inference/contracts/bsa_execution_planner.py -k cuda_flex_large_builtin_run_parity_with_lease -q
python scripts/agent/probe_bsa_execution_planner.py --planner off --selector ab_sparse --warmup 3 --iterations 10
python scripts/agent/probe_bsa_execution_planner.py --planner flex --selector ab_sparse --warmup 3 --iterations 10
python scripts/agent/probe_bsa_execution_planner.py --planner wavealign --selector ab_sparse --warmup 3 --iterations 10 --cold
python scripts/agent/probe_bsa_execution_planner.py --planner tessera --selector ab_sparse --capture-profile bsa-profile.json --tile 16,32,1,original --tile 16,32,2,wavealign --warmup 3 --iterations 10
python scripts/agent/probe_bsa_execution_planner.py --planner tessera --selector ab_sparse --profile bsa-profile.json --warmup 3 --iterations 10
ncu --metrics gpu__time_duration.sum,lts__t_sector_hit_rate.pct python scripts/agent/probe_bsa_execution_planner.py --planner tessera --selector ab_sparse --profile bsa-profile.json --warmup 3 --iterations 10
```

The probe reports total synchronized latency and peak device and host memory.
Measurements report the selected executor and tile specification. Capture compares each
candidate's output with the eager baseline before timing and writes a new file;
it does not overwrite an existing profile. `--selector` also supports `spade`
and `psa`. The fixed synthetic FP32 request is a minimal validation workload; its profile is
not a calibration of a native model request. `--cold` includes replanning each
call; omit it to measure cache reuse. Nsight Compute reports individual PyTorch
kernels; metric availability and access depend on the GPU and profiler
configuration. Compare identical cache conditions and workloads, and evaluate
complete generation before drawing performance conclusions.

### `bsa_execution_profile_path`

- **Type:** str
- **Default:** `""`

Optional JSON calibration input for `bsa_execution_planner="tessera"`, limited
to 64 KiB and 100 observations. Architecture must exactly match the runtime
device. A version `1` file uses `executor="eager_rows"` and paired original and
WaveAlign row measurements; matching uses aggregate row, query and key counts.
Those measurements use `query_tile=null`, `key_tile=null` and `tiles_per_task=1`.

```json
{"version": 1, "architecture": "cpu", "executor": "eager_rows", "measurements": [
  {"rows": 1, "queries": 2, "keys": 3, "latency_ms": 1.0,
   "spec": {"query_tile": null, "key_tile": null, "tiles_per_task": 1, "row_order": "original"}},
  {"rows": 1, "queries": 2, "keys": 3, "latency_ms": 1.0,
   "spec": {"query_tile": null, "key_tile": null, "tiles_per_task": 1, "row_order": "wavealign"}}
]}
```

The example shows the schema only; its numbers are not calibration evidence.

A version `2` file uses `executor="torch_tiles"`. Each measurement includes
positive finite `latency_ms` and `baseline_ms`, a `spec` with positive integer
`query_tile`, `key_tile` and `tiles_per_task`, `row_order` (`"original"` or
`"wavealign"`), aggregate counts, and a 64-character workload `signature`.
The signature binds the ordered sample/head/query/key connectivity, tensor
shapes, strides, dtypes and gradient flags, attention options, mask/sink tensor
metadata, grad/inference/autocast, thread and matmul settings, and PyTorch/CUDA
runtime versions, as well as the tiled executor revision. Existing profiles
captured with an earlier tiled executor do not match and must be recalibrated.
It does not hash Q/K/V, mask, sink or log-weight values.
Every candidate for a workload shares the same eager baseline, measured under
the same conditions. A different selected plan or execution signature falls back
to eager rows. A profile containing only slower candidates also falls back.

For native workloads, `capture_tiled_profile` accepts an already selected
`BlockSparseRequest`, value tensor and `BlockSparsePlan`, plus a timing callback.
The caller supplies the exact mask, causal, sink, softcap and query-chunk options,
uses a dedicated CUDA GPU, and synchronizes its measurements. It must call
capture under the same grad/autocast settings used by the target inference call.
Capture checks output parity before timing (including dtype-specific tolerances);
gradient parity requires separate verification. For example, with `request`,
`value` and `plan` from the target selector on a dedicated CUDA GPU:

```python
import statistics
import time
import torch
from mirai.core.models.bsa_execution_planner import PhysicalSpec, capture_tiled_profile

def median_cuda_ms(operation):
    for _ in range(3):
        operation()
    torch.cuda.synchronize()
    samples = []
    for _ in range(10):
        start = time.perf_counter()
        operation()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples)

with torch.inference_mode():
    profile = capture_tiled_profile(
        request, value, plan,
        (PhysicalSpec(16, 32, 1, "original"), PhysicalSpec(16, 32, 2, "wavealign")),
        median_cuda_ms,
    )
profile.save("native-plan.json")
```

`save` creates a new file and refuses to overwrite an existing one. The profile
path must be empty for other planner modes.

### `sparse_attention_layout`

- **Type:** str
- **Default:** `"3d"`
- **Allowed:** `"3d"`, `"1d"`

`3d` partitions the visual `(T,H,W)` grid into rectangular windows. `1d`
partitions its row-major token order into linear windows. Adjacent layers use an
alternating half-window cyclic shift and restore the original query order.

### `sparse_attention_window`

- **Type:** three-integer array
- **Default:** `[0, 8, 8]`

Window sizes `(T,H,W)` for `3d`; `T=0` selects the complete temporal axis.
Spatial sizes must be positive. Partial edge windows are supported.

### `sparse_attention_window_1d`

- **Type:** positive integer
- **Default:** `256`

Visual token count per window for the `1d` layout.

### `allot_plan_path`

- **Type:** path string
- **Default:** `""` (disabled)

Load an experimental [ALLOT](https://arxiv.org/abs/2610.29441) attention
allocation for LingBot's eager, resident, single-denoiser text-to-video path.
It requires sequential unscheduled CFG, caches, chunking, and refiner
disabled, and either 1-D BASA or a 3-D `ab_sparse`, `hva`, or `spade` reference
with `sparse_attention_selector="none"` and `bsa_execution_planner="off"`.
The plan contains one candidate density per step and attention layer and binds
the loaded model tensors, sampler and exact timesteps, requested and token-grid
shapes, layer order, CFG scale, backend, dtype, device profile, and strategy
mapping. Block-sparse lineage also fingerprints adapter settings. Mismatches
and unrepresentable BASA candidates fail. For BASA the candidate is the maximum
visual-window size divided by the visual token count; partial windows and
always-visible valid text mean it is not realized attention occupancy.
Text queries, valid text keys, shifted windows, and sample boundaries retain
the BASA semantics above. A plan calibrated with `esea_schedule_path` records a
fingerprint of the entire ESEA schedule and its effective expert widths,
layer order, threshold and selector. Inference requires that exact schedule and
policy; a standalone plan requires ESEA off. ESEA is calibrated with dense
attention; ALLOT then calibrates attention against that fixed schedule.
For block-sparse references, each candidate is passed unchanged to the built-in
selector for that layer and step in every CFG branch. AB and SPADE round up the
fraction of key blocks to retain; HVA rounds up the fraction of key clusters
before its query-cluster merges, which can retain additional keys. Block sizes,
cluster sizes and global text keys mean this fraction is not actual attention
occupancy or a bound on total keys after HVA merging. The 1024 packed-token
reference limit applies.

`scripts/tools/calibrate_allot.py` probes one `(step, layer)` at a time against
the decoded all-full-window or full-density video, solves a discrete latency-budget problem,
and measures/corrects complete allocations. It uses mean decoded-video MSE and
mean synchronized denoising milliseconds over a fixed-seed calibration split;
text encoding and VAE decoding are outside the latency. CUDA events measure
the complete attention module calls for all sequential CFG branches. The saved
budget is empirical for the calibration split and device, not a latency
guarantee for other prompts. `--budget-kind frame` multiplies the supplied
milliseconds by the requested frame count; `trajectory` uses milliseconds
per complete denoise. The optimizer fails rather than exceeding its exact
frontier and expansion limits. Calibration requires a dedicated CUDA GPU.

Use a config with the requirements above and `keep_vae_resident=false`. The
optional `esea_schedule_path` selects a fixed schedule for the all-full-density
reference, every cell probe, and every measured trajectory. Keep `allot_plan_path`
empty during calibration. The output cannot overwrite the ESEA schedule. The
manifest is a nonempty JSON array; for example:

```json
[{"prompt":"a red kite", "negative_prompt":"", "seed":7, "steps":2,
  "cfg_scale":3.0, "frames":17, "height":256, "width":256, "scheduler":"euler"}]
```

For a bounded calibration, choose `--max-evaluations` at least
`2 + steps * layers * (candidate_count - 1) + correction_rounds`, and
`--max-trajectory-runs` at least `max_evaluations * request_count + warmup_runs`:

```bash
python scripts/tools/calibrate_allot.py --config candidate.toml --manifest calibration.json --output allot.json --window-sizes 1 0 --budget-kind trajectory --budget-ms 10000 --max-evaluations 1000 --max-trajectory-runs 1001
```

Here `0` selects the complete visual grid. Larger useful window sizes can be
listed as integer token counts. For a block-sparse config, use
`--densities 0.25 0.5 1.0` instead of `--window-sizes`; candidates must be unique
and include `1.0`. Each evaluation starts a new clip-scoped selector run using
the request's seed. The reference-video storage limit is controlled
by `--max-reference-mib`; the decoded references stay in host memory only.
Set `allot_plan_path="allot.json"` in the candidate config to use the result.
Evaluate against the full-window BASA or full-density block-sparse baseline with the same ESEA schedule, if used, on separate held-out prompts,
with fixed seeds and the same sampler and shape. Record output-video quality,
`scripts/infer.py --timings-out` latency and peak VRAM, host peak RAM, plan size,
and workload fingerprints before considering a quality or performance claim.

For later contract verification, use the CPU command below. Run the second
command on a dedicated CUDA GPU; it exercises native timing, decoding and
calibration on a tiny model.

```bash
python -m pytest mirai/core/inference/contracts/allot_sparsity_plan.py -q
MIRAI_RUN_ALLOT_GPU=1 python -m pytest mirai/core/inference/contracts/allot_sparsity_plan.py -q -k 'native_denoising_steps and cuda'
python -m pytest mirai/core/inference/contracts/allot_esea.py -q -k 'not cuda'
MIRAI_RUN_ALLOT_GPU=1 python -m pytest mirai/core/inference/contracts/allot_esea.py -q -k cuda
```

### `sparse_cache_coupling`

- **Type:** str
- **Default:** `"off"`
- **Allowed:** `"off"`, `"losa"`, `"recap"`

Experimental LingBot base-denoiser inference with sequential CFG. `losa` uses
the first dense step to select and freeze legal key blocks independently for
each sample, attention head and query block. Blocks are ranked by their exact
dense softmax mass summed over the query block; the smallest prefix reaching
`sparse_cache_mass` is retained. `recap` additionally computes the difference
between dense and sparse branch predictions at each anchor and adds a decayed
residual to later sparse predictions. Per-layer sparse-output magnitude drift
or maximum age triggers a fresh anchor. The prediction cache stores the final
guided, corrected prediction; a scheduled dense refresh bypasses its old entry.

The feature requires `sparse_attention_mode="dense"`, sequential unscheduled
CFG, a single denoiser without previous-step routing guidance, expert-feature
caching off, and eager single-device inference. `recap` also requires a positive
`diffusion_cache_threshold`. MAGI-2, Agnes, compiled execution, BASA windows,
and separate refiners do not implement this combination and fail explicitly.
Masks, branch statistics and residuals are transient, never checkpointed, and
are reset after each clip or exception; concurrent inference on the same pipeline
is rejected. Selection materializes dense probabilities for each query block and
can require substantial time and memory. Evaluate quality, latency, peak VRAM
and host RAM on the intended model and workload before use.

```toml
[inference]
cfg_mode = "sequential"
sparse_cache_coupling = "recap"
diffusion_cache_threshold = 0.01
```

For a synthetic CUDA attention probe on a dedicated CUDA GPU, run
`python scripts/agent/probe_sparse_cache.py --tokens 2048 --heads 8 --head-dim 64 --block-size 128 --mass 0.99`.
This reports dense/anchor/sparse latency, peak CUDA and sampled host memory,
retained blocks, and numerical error. A model-level paired held-out video
evaluation is still needed to assess output quality and end-to-end costs.

### `sparse_cache_mass`

- **Type:** float in `(0, 1]`
- **Default:** `0.99`

Target fraction of each head/query block's total legal softmax mass. At `1.0`,
all legal blocks are retained and the original dense attention path is used.

### `sparse_cache_block_size`

- **Type:** positive integer
- **Default:** `128`

Maximum tokens per query or legal key block.

### `sparse_cache_max_age`

- **Type:** positive integer
- **Default:** `2`

In `recap`, refresh an anchor before this many denoising steps have elapsed,
including whole-prediction cache hits.

### `sparse_cache_drift_threshold`

- **Type:** nonnegative finite float
- **Default:** `0.1`

In `recap`, refresh when any layer's mean absolute sparse attention output
changes from its anchor by more than this relative amount.

### `sparse_cache_residual_decay`

- **Type:** float in `[0, 1]`
- **Default:** `1.0`

In `recap`, multiply the stored dense-minus-sparse branch residual by this
factor raised to the number of denoising steps since its anchor.

### `task`

- **Type:** str
- **Default:** `"text_to_video"`

`text_to_video`, `text_to_image`, `image_to_video`, `video_to_video`, `audio_to_video` (CLI aliases: `t2v`, `t2i`, `ti2v`/`i2v`, `v2v`, `a2v`). The selected model provider must declare the task. T2I forces one output frame; TI2V, V2V, and A2V require per-generation `--input-image`, `--input-video`, and `--input-audio` respectively. I2V and V2V may additionally carry explicit audio when the provider supports that modality ([`conditioning.py`](mirai/core/inference/conditioning.py), [`session.py`](mirai/core/inference/session.py)).

### `input_audio`

- **Type:** str
- **Default:** `""`

Optional audio source path used by `audio_to_video`, or as an additional source modality for `image_to_video` and `video_to_video`. The CLI `--input-audio` override takes precedence. Other tasks reject a configured audio source before model execution.

### `preserve_input_audio`

- **Type:** bool
- **Default:** `false`

Default-off audio passthrough for `video_to_video` output. When enabled and a
generation writes an MP4 while `input_video` is an existing local path, Mirai
probes that source video for an audio stream. If one is present, the decoded
video and source audio are copied into the output container without
re-encoding; if none is present, the output is left unchanged. Tensor inputs,
missing paths, non-V2V tasks, and latent-only partial results do not remux.
Enabling this option requires `ffmpeg`; probe or remux failures raise instead
of silently dropping the source audio. The CLI `--preserve-input-audio` flag
enables the same behavior, and the payload reports `audio_preserved` only when
the option is enabled and a video was written.

### `reference_images`

- **Type:** list[str]
- **Default:** `[]`

Ordered reference image paths for reference-conditioned generation. The empty default disables the input. Entries must be non-empty path strings and array order is preserved. `text_to_video`, `image_to_video`, and `video_to_video` carry the entries in the generic conditioning request; other tasks reject them before model execution. The selected provider's reference-image capability bounds how many entries may be supplied. Repeating the CLI `--reference-image` flag replaces this list while preserving CLI order.

### `denoising_strength`

- **Type:** float
- **Default:** `1.0`

`[0,1]`; only configurable below `1.0` for `video_to_video`. It retains `floor(steps * strength)` solver steps and mixes the source latent with noise at the first retained rectified-flow sigma. `0` decodes the deterministic source VAE mode without a DiT forward ([`conditioning.py`](mirai/core/inference/conditioning.py), [`preview.py`](mirai/core/training/preview/preview.py)).

### `prompt_rewriter`

- **Type:** str
- **Default:** `"none"`

`none`, or a rewriter explicitly supported by the selected model-family provider. `lingbot_json` resolves the LingBot prompt to the caption body the encoder consumes: a structured JSON object is unwrapped from its `caption` envelope and stripped of runtime-only keys (`duration`, `fps`, `height`, `width`, `num_frames`, `resolution`, `ratio`), plain language is wrapped into the minimal `comprehensive_description` body, and an empty prompt stays empty. The resolved caption is checked against the family caption schema: a declared field carrying the wrong type fails the call naming the field, and a caption missing declared fields warns and proceeds. The negative prompt is conditioning text, not a caption, and is forwarded byte-for-byte ([`prompt_rewriter.py`](mirai/core/inference/prompt_rewriter.py), provider-owned prompt-rewriter hook).

### `rhymeflow_keyframe_density`

- **Type:** float in `(0, 1]`
- **Default:** `1.0`

Experimental RhymeFlow-style asynchronous Euler scheduling. `1.0` uses the
ordinary native solver unchanged, including random-number consumption and
state. At a value below `1`, keyframes include the first and last latent
frames and are uniform unless `rhymeflow_similarity_threshold` is set; all
frames update during two warm-up steps and at rhythmic
points. Non-keyframes advance using their latest Euler velocity and are
projected in solver sigma; the projected endpoint is calculated from that
already observed velocity, without a future denoiser evaluation.

The native LingBot video-only evaluator retains all text queries on partial
visits. Its first attention layer uses current projected-frame K/V; deeper
layers retain non-key K/V from the last dense visit, while refreshing selected
frame and text K/V. Full-sequence RoPE positions and independent conditional
and unconditional histories are preserved. This causal stale-hidden-state
approximation differs mathematically from the paper's full-context computation.
It accepts B=1
`[B,C,T,H,W]` video latents with temporal patch size 1 and native-compatible
spatial geometry. LingBot requires text-to-video, the built-in Euler solver,
sequential unscheduled CFG, eager resident execution, token-choice routing,
dense `auto` attention, and other inference caches off.

Agnes supports joint audio/video with text, image, video, or audio conditioning.
It uses the native shifted sigma grid and native per-modality CFG scales,
including the integer source-timestep threshold, while advancing both media
with deterministic Euler. Choose `euler` explicitly for partial density;
Agnes' ordinary `unipc` and stochastic CFG=1 solvers are incompatible with
partial density. Supplied audio remains fixed when the native conditioning
requests a freeze; otherwise the entire audio timeline updates at every step.
Image-conditioned frames remain pinned. The first attention layer uses the
current projected full video, audio and text as K/V; deeper layers refresh all
audio and text and selected video K/V, retaining the most recent dense visit's
other video K/V. Original token coordinates and separate CFG branch histories
are preserved. This stale-hidden-state approximation does not equal a full
joint transformer evaluation at every step. Agnes requires batch size one,
sequential unscheduled CFG, dense `auto` attention and eager resident execution
without competing caches, block swapping or sampling policies. Unsupported
providers and stateful or stochastic solvers fail explicitly.

MAGI-2 Preview supports partial text-to-video with `euler` and `cfg_mode="batched"`.
Its native shifted sigma grid, integer source timesteps, per-frame video CFG
trick, dynamic CFG cutoff, separate video/audio scales and two packed CFG
documents are retained. All audio, text and reference-image tokens remain
queries on every visit. The first layer uses current full-context K/V; deeper
layers retain skipped video K/V from the most recent dense visit. Original
coordinates and document boundaries are preserved. Only selected video queries
enter attention and the MLP on partial visits. CFG rescale and skimming,
alternative attention backends, block swapping, token chunking, and competing
caches are unsupported. The evaluator preserves reference-image packing, while
the public MAGI-2 Preview request remains text-to-video. This path requires an
eager resident single-device model and nonempty audio.

The per-clip K/V state contains at most one pair per deeper layer and CFG
branch. Before the first visit, a conservative estimate includes both branches,
four bytes or more per element, and two full-layer K/V work pairs; it fails
if that estimate exceeds the fixed 24 GiB K/V budget. For a 48-layer,
2048-wide model, the 33-frame 480×832 geometry fits this estimate with up to
512 text tokens per branch. The bound does not include model weights, activations
or all attention workspace and does not guarantee available VRAM. Agnes also
enforces a conservative 24 GiB K/V reservation using its grouped-query width,
both possible CFG branches, all audio/text tokens and full video geometry.
MAGI-2 reserves up to 24 GiB for both packed branches and K/V workspace, using
the native per-layer head widths and full video, audio, text and reference tokens.
Cache pairs
are replaced one layer at a time and released after sampling. Quality, latency
and memory benefits are unmeasured. Evaluate
paired full/partial videos or joint audio/video, wall time, peak VRAM and host
RAM using identical prompts, seeds, geometry, model and adapter; evaluate audio
quality and synchronization separately. No A/V synchronization claim is
made. ([RhymeFlow](https://arxiv.org/abs/2606.06309),
[`rhymeflow_scheduler.py`](mirai/core/inference/rhymeflow_scheduler.py),
[`rhymeflow.py`](mirai/core/models/lingbot_video/rhymeflow.py),
[`Agnes evaluator`](mirai/core/models/agnes_video/rhymeflow.py),
[`MAGI-2 evaluator`](mirai/core/models/magi2_preview/rhymeflow.py)).

### `rhymeflow_similarity_threshold`

- **Type:** optional finite float in `[-1, 1]`
- **Default:** omitted (`None`)

Enables experimental content-aware keyframes for partial RhymeFlow on B=1
video latents. It requires `rhymeflow_keyframe_density < 1`. During the first
dense visit after warm-up, each clean frame is estimated from the current
latent and already computed Euler velocity as `x_sigma - sigma * velocity`.
Starting at the first frame, later frames are considered in order and selected
when their cosine similarity to the most recently selected frame is strictly
below the threshold. Two zero frames have similarity 1; exactly one zero
frame has similarity 0. The final frame is always included. The number of
uniform keyframes implied by the density is the maximum, including both
boundaries; once that budget is full, remaining frames are skipped. The
selection stays fixed for the rest of the trajectory. If warm-up consumes all
solver steps, no content-aware selection is needed. Selection uses bounded
per-frame scoring scratch and does not add a denoiser call or random draw.

```toml
[inference]
rhymeflow_keyframe_density = 0.6
rhymeflow_similarity_threshold = 0.85
```

### `rhymeflow_cache_budget_gib`

- **Type:** float
- **Default:** `24.0`
- **Allowed / range:** positive finite float (GiB)

Upper bound on the MAGI-2 Preview RhymeFlow attention K/V cache in GiB ([`rhymeflow.py`](mirai/core/models/magi2_preview/rhymeflow.py), [`session.py`](mirai/core/inference/session.py)). The default `24.0` GiB matches the established 24 GiB ceiling. Lowering this value tightens cache admission for smaller VRAM budgets; non-positive or non-finite values fail closed at config load.

### `cfg_mode`

- **Type:** str
- **Default:** `"sequential"`

`sequential`, `batched`. `batched` executes conditional and unconditional branches in one single-device B=2 forward, with explicit prefix masks for variable-length text; only providers declaring batch/mask parity may enable it ([`cfg_batching.py`](mirai/core/inference/cfg_batching.py), [`preview.py`](mirai/core/training/preview/preview.py)).

`paired` is an experimental MAGI-2 Preview mode. It packs each CFG branch
separately and runs both through each loaded transformer layer before advancing.
It requires the native inference runtime and `expert_feature_cache = "off"`.

### `cfg_interval`

- **Type:** two-number array
- **Default:** `[0.0, 1.0]`

Inclusive fraction of executed denoising steps where classifier-free guidance
applies. Zero is the first step and one is the last. A single-step run uses
zero. Outside the interval, the sampler uses only the conditional prediction.

### `uncond_reuse_stride`

- **Type:** positive integer
- **Default:** `1`

Within the CFG interval, refresh the unconditional prediction every N steps.
Intermediate steps evaluate the conditional branch and reuse the latest
unconditional prediction. Values above one approximate CFG. The cache is
local to the generation. Family-owned samplers may reject scheduling when
they do not implement it.

### `diffusion_cache_mode`

Experimental. Default `"auto"` preserves drift caching and the existing adaptive
and forecast switches. Explicit modes require a positive `diffusion_cache_threshold`.
Use `"drift"` for fixed anchor reuse or `"taylorseer"` to enable forecasting.
`"teacache"` applies a polynomial to the relative L1 change of consecutive
input and timestep tensors. `"magcache"` sums absolute deviations of magnitude
ratios from one. Both reuse whole predictions strictly below the threshold,
reset on full evaluations and respect `diffusion_cache_max_reuse`. They require
adaptive thresholds, forecasting, sparse coupling and block replay off.
Compare matched seeds against uncached inference for quality, latency and peak memory.

### `diffusion_cache_teacache_coefficients`

Finite polynomial coefficients in descending order, default `[1.0, 0.0]`
(identity). Calibrate on the actual input probes for the selected model and solver.

### `diffusion_cache_magcache_ratios`

Nonnegative finite array with one ratio per transition or per step (first
entry ignored for per-step arrays). Default `[]` estimates the ratio from
the two most recent full prediction L2 norms, requiring two initial evaluations.
Across skipped steps the estimate is the geometric mean per transition.
Video-to-video sampling indexes supplied ratios on the original schedule.

### `diffusion_cache_retention_steps`

Positive integer, default `1`. TeaCache and MagCache always compute this many
steps at each end of the effective trajectory after any video-to-video truncation.

### `diffusion_cache_threshold`

- **Type:** nonnegative float
- **Default:** `0.0`

Experimental prediction reuse for native inference. Zero disables it.
In default drift mode positive values bound relative mean absolute change in the latent inputs
against the last computed anchor. Scalar time is excluded from the drift maximum.
The final scheduled step always evaluates the denoiser. A hit skips the denoiser for that
step and reuses its prediction. Requires a compatible single-denoiser path,
default CFG scheduling, and expert-feature caching off.

For MAGI-2 Preview, optional `model.params.family_params.block_residual_cache = [2, 12, 512]`
switches fixed-threshold reuse to the residual of layers 2 through 11
with a 512 MiB persistent anchor and residual budget. Omit the key to
retain whole-prediction reuse. The prefix and suffix still run on hits.
The first and last steps always run all layers. Requires batched native
CFG, fixed top-k, sampler graph off and no adaptive threshold or forecast.
This changes sampling results. No cached state is shared across clips.

### `diffusion_cache_stable_threshold`

- **Type:** nonnegative float
- **Default:** `0.0`

Experimental. Set above a positive `diffusion_cache_threshold` to accumulate
relative latent changes between adjacent steps since the last full
evaluation. Stable steps use this higher limit, others use the base limit.
Zero keeps the original distance to the last computed input.

### `diffusion_cache_stability_delta`

- **Type:** nonnegative float
- **Default:** `0.0`

Maximum absolute difference between consecutive drift measurements for a
stable step. A positive value requires the stable threshold to be enabled.

### `diffusion_cache_linear_forecast`

- **Type:** bool
- **Default:** `false`

Experimental. Extrapolate from two full predictions by at most one previous
solver interval in the same direction. Requires positive base threshold and
holds one extra prediction. Both adaptive modes require scalar time, exclude
sparse cache coupling, respect the reuse limit and recompute the final step.
Compare fixed-seed video and audio, compute counts, latency and peak memory
against caching disabled. Both modes can change the output.

### `diffusion_cache_forecast_order`

- **Type:** int (`1`, `2`, or `3`)
- **Default:** `1`

Optional Lagrange extrapolation order for `AdaptivePredictionCache`. Values above `1` require `diffusion_cache_linear_forecast=true` and a positive `diffusion_cache_threshold`. Strictly monotonic solver times are required; non-monotonic grids or non-finite extrapolations fall back to full evaluation ([`diffusion_cache.py`](mirai/core/inference/diffusion_cache.py)).

### `resident_first_enabled`

- **Type:** bool
- **Default:** `false`

Enables deterministic, inference-only substitution of evicted low-weight routed expert slots with already-resident experts using `ResidentFirstRouterPolicy` ([`cache_aware_router.py`](mirai/core/moe/adaptation/cache_aware_router.py)). Disabled by default and never applied during training. Exposed as a standalone policy API (raises `NotImplementedError` if enabled in `InferenceSession`).

### `resident_first_max_dropped_mass`

- **Type:** float in `[0.0, 1.0]`
- **Default:** `0.0`

Per-token ceiling on routed probability mass that `ResidentFirstRouterPolicy` may redirect from evicted experts to resident candidates. A value of `0.0` leaves routes unchanged. This setting is for standalone use. `InferenceSession` rejects non-default values even when the policy is disabled.

### `resident_first_min_score_ratio`

- **Type:** float in `[0.0, 1.0]`
- **Default:** `0.0`

Minimum ratio of a resident candidate's router score to the evicted expert's score required before `ResidentFirstRouterPolicy` permits substitution. This setting is for standalone use. `InferenceSession` rejects non-default values even when the policy is disabled.

### `picard_k2_enabled`

- **Type:** bool
- **Default:** `false`

Enables fixed-point K=2 Picard step-batching for compatible single-step ODE/flow solvers ([`picard.py`](mirai/core/inference/policies/picard.py)). Mutually exclusive with `diffusion_cache_threshold > 0`, `multi_seed_layer_reuse`, and `hybrid_relay_enabled`. Exposed as a standalone policy API (raises `NotImplementedError` if enabled in `InferenceSession`).

### `picard_k2_tol`

- **Type:** positive float
- **Default:** `0.001`

Absolute `L_inf` convergence tolerance for K=2 Picard step-batching before falling back to sequential evaluation. This setting is for standalone use. `InferenceSession` rejects non-default values even when the policy is disabled.

### `picard_k2_max_iters`

- **Type:** positive integer
- **Default:** `8`

Maximum Picard iterations per batched step pair before falling back to sequential evaluation. This setting is for standalone use. `InferenceSession` rejects non-default values even when the policy is disabled.

### `multi_seed_layer_reuse`

- **Type:** bool
- **Default:** `false`

Enables unioned expert-layer execution planning across multiple inference seeds sharing layer topology ([`multi_seed_reuse.py`](mirai/core/inference/policies/multi_seed_reuse.py)). Mutually exclusive with other inference acceleration policies. Exposed as a standalone policy API (raises `NotImplementedError` if enabled in `InferenceSession`).

### `hybrid_relay_enabled`

- **Type:** bool
- **Default:** `false`

Enables sigma-switched draft-to-target provider handoff with compatibility fingerprint validation ([`hybrid_relay.py`](mirai/core/inference/policies/hybrid_relay.py)). Requires a non-empty `hybrid_relay_draft_provider` and is mutually exclusive with other inference acceleration policies. Exposed as a standalone policy API (raises `NotImplementedError` if enabled in `InferenceSession`).

### `hybrid_relay_sigma_switch`

- **Type:** float strictly in `(0.0, 1.0)`
- **Default:** `0.5`

Noise-level threshold at which `HybridRelayPolicy` switches execution from the draft provider to the target provider. This setting is for standalone use. `InferenceSession` rejects non-default values even when the policy is disabled.

### `hybrid_relay_draft_provider`

- **Type:** str
- **Default:** `""`

Draft provider identifier used when `hybrid_relay_enabled=true`. Must be non-empty when hybrid relay is enabled. This setting is for standalone use. `InferenceSession` rejects non-default values even when the policy is disabled.

### `lookahead_residual_mlp`

- **Type:** bool
- **Default:** `false`

Enables the opt-in residual MLP corrector for cross-layer expert lookahead ([`expert_lookahead.py`](mirai/core/models/magi2_preview/expert_lookahead.py)). Automatically suppressed whenever active expert ratio exceeds `lookahead_residual_max_active_ratio`. Exposed as a standalone API (raises `NotImplementedError` if enabled in `InferenceSession`).

### `lookahead_residual_max_active_ratio`

- **Type:** float in `(0.0, 1.0]`
- **Default:** `0.35`

Maximum fraction of active experts in a batch for which speculative residual lookahead is permitted. Dense batches exceeding this ratio skip lookahead to avoid amplifying storage traffic. This setting is for standalone use. `InferenceSession` rejects non-default values even when the policy is disabled.

### `lookahead_residual_refresh_interval`

- **Type:** positive integer
- **Default:** `8`

Step interval between eviction-scoring refreshes for the residual lookahead corrector. This setting is for standalone use. `InferenceSession` rejects non-default values even when the policy is disabled.

### `diffusion_cache_max_reuse`

- **Type:** positive integer
- **Default:** `1`

Maximum consecutive cache hits before recomputing the denoiser. A generation
with caching enabled reports compute, reuse, and invalidation counts.

### `keep_text_encoder_resident`

- **Type:** bool
- **Default:** `False`

For both residency flags, an explicit CLI override takes precedence over the
configuration. A per-call `generate()` override applies to that call only.
Staging conflicts are checked against the effective flags before generation.

Keeps native text-encoder weights on their compute device across repeated `InferenceSession.generate()` calls. Increases VRAM use; the CLI BooleanOptional override is `--keep-text-encoder-resident` ([`session.py`](mirai/core/inference/session.py)).

### `stage_text_encoder_before_denoiser`

- **Type:** bool
- **Default:** `False`

Encodes T2V prompts on the compute device before placing the denoiser. Providers
with staged media support, including MAGI-2 Preview I2V, also prepare input media
before loading the text encoder. The runtime offloads the text encoder and places
the denoiser once for the complete sampling loop. This bounds peak accelerator
residency when the components cannot co-reside. It requires a native pipeline, is incompatible with
`keep_text_encoder_resident=true` and `--compile-mode`, and does not alter the
encoded conditioning ([`session.py`](mirai/core/inference/session.py)).

### `stage_vae_after_denoiser`

- **Type:** bool
- **Default:** `False`

Releases the native denoiser from the compute device after the sampling loop and before loading the VAE for media decode. The denoiser remains off the device after the decode completes and is placed again before the next denoise, bounding accelerator residency when the denoiser and VAE cannot co-reside. This requires a native pipeline, is incompatible with `keep_vae_resident=true` and `--compile-mode`, and does not alter the latent or decoded media ([`session.py`](mirai/core/inference/session.py)).

### `text_encoder_weight_quantization`

- **Type:** str
- **Default:** `"none"`
- **Allowed:** `none`, `int8`, `nf4`

Optional weight-only INT8 or NF4 storage for a native text encoder whose
provider implements it. The encoder is released after producing FP32
conditioning, so the denoiser does not inherit its storage type. Both
quantized modes are explicit lossy policies, apply during inference and
native dataset cache encoding (`scripts/cache.py`), and require
`stage_text_encoder_before_denoiser=true`; the
unquantized encoder remains the reference path ([`native_video.py`](mirai/core/models/native_video.py),
provider-owned text encoder).

### `keep_vae_resident`

- **Type:** bool
- **Default:** `False`

Keeps native VAE weights on their compute device across repeated `InferenceSession.generate()` calls. Increases VRAM use; the CLI BooleanOptional override is `--keep-vae-resident` ([`session.py`](mirai/core/inference/session.py)).

### `vae_tiling`

- **Type:** bool
- **Default:** `False`

Enables provider-native spatial VAE tiling for supported inference operations.
MAGI-2 tiles video decode only. Sample-space size and stride must be multiples
of 16. Latent overlap is (size minus stride) divided by 16 and can be zero. This
bounds peak activation memory for high-resolution refinement at the cost of
additional overlapping tile work. The selected model-family provider must
implement the VAE-tiling hook; unsupported providers fail explicitly
([`session.py`](mirai/core/inference/session.py), provider-owned VAE runtime).

### `vae_tile_size`

- **Type:** int
- **Default:** `256`

Spatial sample-space height and width of each VAE tile. Must be greater than zero.
It is consumed only when `vae_tiling=true`.

### `vae_tile_stride`

- **Type:** int
- **Default:** `192`

Spatial sample-space height and width between adjacent VAE tiles. Must be greater
than zero and no greater than `vae_tile_size`; the difference controls overlap.
It is consumed only when `vae_tiling=true`.

### `expert_feature_cache`

- **Type:** str
- **Default:** `"off"`

`off`, `branch`. `branch` arms cross-timestep reuse of per-routed-slot expert features during sampling: each MoE layer keeps its pre-combine expert outputs, and on the next visit only the slots whose routed expert changed are recomputed while the rest are reused and re-weighted with the current routing probabilities. Requires `memory.moe_kernel_backend='grouped'`, because the per-expert reference loop and the fused kernel expose only a combined layer output. The cache never engages while autograd is enabled, so training is unaffected. It is lossy — the uncached execution is the reference path — and it holds `layers x slots x routed_slots x d_head` cached elements plus one layer input per entry, on the layer's device. Each cached layer visit reads one host-visible drift scalar, which synchronizes the compute device. Reuse counters appear as `expert_feature_cache` in the `InferenceSession.generate()` report ([`expert_feature_cache.py`](mirai/core/moe/runtime/expert_feature_cache.py), [`session.py`](mirai/core/inference/session.py), [arXiv:2606.15615](https://arxiv.org/abs/2606.15615)).

### `expert_feature_cache_drift_threshold`

- **Type:** float
- **Default:** `0.05`

`[0,1]`. Relative L2 drift of a layer's input against the cached anchor above which the whole cache entry is invalidated and every expert branch recomputed. `0` reuses only when the input is bit-identical. Inert while `expert_feature_cache="off"` ([`expert_feature_cache.py`](mirai/core/moe/runtime/expert_feature_cache.py)).

### `expert_feature_cache_max_reuse_span`

- **Type:** int
- **Default:** `2`

`>= 0`. Consecutive visits of one layer that may reuse cached branches before a full recompute is forced, bounding how far reuse error can accumulate. `0` keeps the cache armed but never reuses, which reproduces the uncached execution bit-for-bit. Inert while `expert_feature_cache="off"` ([`expert_feature_cache.py`](mirai/core/moe/runtime/expert_feature_cache.py)).

### `expert_feature_cache_slots`

- **Type:** int
- **Default:** `2`

`>= 1`. Cache entries held per MoE layer. Sequential classifier-free guidance visits each layer twice per timestep along two unrelated trajectories, so the default of `2` keeps them in separate entries; `1` halves cache residency and makes those visits evict each other ([`expert_feature_cache.py`](mirai/core/moe/runtime/expert_feature_cache.py)).

### `spec_prefetch_artifact_path`

- **Type:** str
- **Default:** `""`

A nonempty path enables experimental next-layer transfer prediction for native
LingBot text-to-video inference. It requires eager BF16 execution with
sequential unscheduled CFG, dense tokens and attention, materialized pinned CPU
INT8 experts, the direct `torch_chunked` backend and a positive
`oled_temporal` device cache. Learned prefetch, CECAR, feature reuse, recovery,
folding, expert aliases, token chunking and routing extensions are excluded.
The original router determines all executed experts and weights. Predictions are
separate for each branch and only the immediately following MoE layer is eligible.

Each pair uses a low-rank `down`/`up` predictor on the current router input and
sums per-token softmax probabilities in chunks of at most 1024 tokens. Ranking
copies the aggregate to the CPU and synchronizes before queuing pinned CPU to
CUDA copies on the existing expert-cache stream. Already resident and in-flight
projections are excluded. The predictor queues missing projections of ranked
experts within the recorded byte, expert-count, projection-count and estimated
overlap-time limits. Cache admission may reject individual transfers. The
previous-visit temporal demand table remains owned by the temporal scheduler;
speculative requests do not replace it. The shared cache remains bounded by its
configured capacity. Predictor weights and a bounded scoring workspace reserve
device residency separately. Estimates do not guarantee transfer completion
before use; demand loads wait for pending transfers as usual.

Capture a trace with the same model, adapter, cache, device and sampling scope
as the intended runtime, using a clean `oled_temporal` config with
`spec_prefetch_artifact_path` empty. The manifest is a JSON object with a
`requests` array; each request contains `prompt`, `negative_prompt`, `seed`,
`steps`, `cfg_scale`, `frames`, `height`, `width` and `scheduler` (`euler` or
`unipc`). Requests share geometry and sampling settings and must include prompts
from both deterministic splits. Use `split_for_prompt(identity_sha256({"prompt":
prompt, "negative_prompt": negative_prompt}))` from
`mirai.core.training.calibration.spec_prefetch` to inspect assignment.

```sh
python scripts/tools/capture_spec_prefetch.py --config config.toml --manifest requests.json --trace trace.pt --samples-per-branch 128
```

Capture uses the native denoising loop and stores sampled valid-token rows for
every adjacent pair in each sequential CFG branch and step. It enforces trajectory,
pair and tensor-byte bounds, validates the completed trace and does not overwrite
existing files. Profile the same requests, model, adapter, execution settings and
device before fitting, with the same rank for both commands:

```sh
python scripts/tools/profile_spec_prefetch.py --config config.toml --manifest requests.json --trace trace.pt --profile profile.json --measurements profile-measurements.json --rank 16
```

The profiler runs native denoising with a same-shape synthetic predictor and
records CUDA events after prediction and before the next router. By default it
copies one actual pinned-host expert's projection pairs on the OLED prefetch
stream in each observed interval. Set `--max-probe-experts` to a value from 1
to 64 to measure a larger batch of distinct experts, in expert and projection
order. The complete batch must fit the runtime projection limit and cache
capacity. Probe buffers retained across adjacent layers are bounded in total by
`--max-probe-mib` (at most 256 MiB). Each pair is also timed separately with
`--transfer-trials` repetitions; a pair consists of the weight and scale copy.
The profile includes the measured expert count only if every batch meets the
earlier router deadline and conservative transfer costs fit the shortest
recorded interval. A missed deadline produces no smaller unmeasured window.
The version 2 measurements file retains per-branch and per-step event timings,
batch counts and bytes, pair-specific transfer trials and failure reasons; an
insufficient timing measurement produces that file without a profile. These
estimates do not guarantee completion in other runs or include all runtime
cache-management costs. Observation counts are bounded, and output files are
exclusive. Deployable profiles retain version 1 compatibility.

Artifacts use `mirai.spec_prefetch` version 1. Fit them on CPU from the
weights-only trace and the measured transfer-window profile:

```sh
python scripts/tools/calibrate_spec_prefetch.py --trace trace.pt --profile profile.json --output spec-prefetch.pt --rank 16
```

The trace records matching valid-token inputs, normalized next-router scores and
the native selected expert IDs for each ordered adjacent pair, CFG branch and
denoising step. Its `mirai.spec_prefetch.trace` version 1 schema is defined by
`SpecPrefetchTraceRow` in `mirai/core/training/calibration/spec_prefetch.py`;
the helper `identity_sha256` hashes canonical request and prompt identities.
The held-out assignment is deterministic per prompt, so all seeds of one
prompt remain in the same split. Trace and profile must have the exact runtime
lineage and identical adjacent-pair order. Inputs are bounded to 256 MiB per
trace and 192 MiB of trace tensors; exported adapters contain at most 4,000,000
coefficients. The output must not already exist. The report includes held-out
probability errors and recalls. Recall at `max_experts` uses only the expert-count
cap and does not model cache residency, byte limits or timing.

Profile each adjacent pair on the same device, model, execution settings and
sampling scope. Measure the interval from completed prediction to the next
layer's expert execution, the sustained pinned-host-to-device throughput and
per-projection transfer overhead. Choose conservative values from the observed
distribution and retain the profile. `window_us`
is the available interval, `bytes_per_second` is throughput,
`transfer_overhead_us` is charged for each missing projection, and `max_bytes`
and `max_experts` are additional explicit caps. Total estimated time is
`missing_bytes * 1e6 / bytes_per_second + missing_projections * transfer_overhead_us`.
The measured values are estimates, not timing guarantees. The profile is a JSON
object with `format="mirai.spec_prefetch.profile"`, `version=1`, the same
`lineage` as the trace and `windows`, an ordered array of objects containing
`source`, `target` and `window`. Each `window` contains the five fields above.
Native profiles also contain `predictor_rank`, which must match the fit rank;
profiles without this optional field remain supported.
The artifact records the SHA-256 of the actual trace and profile bytes; retaining
those files is necessary to reproduce the fit.

The model tensors,
adapter scaling, cache topology and capacity, sampling scope, device and expert
execution settings must match when the artifact is loaded. Changes or malformed
artifacts fail closed. Verify with `python -m pytest
mirai/core/moe/contracts/spec_prefetch.py -q` and, on an SM80+ CUDA GPU,
`MIRAI_REMOTE_GPU_TESTS=1 python -m pytest
mirai/core/moe/contracts/spec_prefetch_gpu.py -q`. Compare separate cold-start
baseline and candidate runs with matching prompts, seeds and settings for
routes, scores, output tensors, transferred bytes, latency, peak VRAM and peak
host RAM. No performance benefit is assumed.

### `learned_expert_prefetch`

- **Type:** bool
- **Default:** `false`

Enables experimental learned prefetch for native LingBot text-to-video inference.
It requires a native adapter checkpoint containing the matching `joint_aux` or
`joint_spatiotemporal` scorer state, the same joint model settings used for that
checkpoint, and `memory.expert_device_cache_policy="oled_temporal"` with pinned
CPU INT8 expert tensors and a positive device-cache capacity. The checkpoint
loader validates scorer topology and tensors; it does not attest training or
the identity of the source model. Portable LoRA exports omit these scorers.
Sequential unscheduled CFG, eager BF16 execution and the original dense token
layout are required; feature reuse, pruning, token chunking and competing
schedules or caches are excluded.

For each branch and denoising forward, the previous MoE layer's input predicts
the next layer's same-sample video successor tokens before the previous layer's
experts run. After the target router runs and before its experts execute,
the target's previous-frame native logits and temporal scorer refine that
layer's request. The first layer uses temporal scores only; a last-to-first
spatial prediction is unavailable in the same forward. The final spatial scorer
is trained on adjacent frames of the same forward, not adjacent denoising steps.
Single-frame video, text and padding do not form prediction pairs. This is within-forward
prediction unless a separate cross-step predictor is supplied. It does
not alter native Top-K. Each scheduling call considers at most 64 projection
identities, subject to the existing byte-bounded cache; scoring processes at most
1024 token pairs per chunk. Ranking copies small score vectors to the CPU and
synchronizes before issuing pinned-host transfers on the cache's side stream.
Generation cleanup removes hooks, waits for in-flight transfers and clears the
cache even after a failed forward. Compare paired runs for output parity,
transferred bytes, latency, peak VRAM and peak host RAM; no benefit is claimed
([`learned_expert_prefetch.py`](mirai/core/models/lingbot_video/learned_expert_prefetch.py)).

### `learned_expert_prefetch_predictor_path`

- **Type:** str
- **Default:** `""`

An optional cross-step predictor artifact for `learned_expert_prefetch`. It
requires the same model, adapter, sampler, geometry, CFG scale, attention and
expert execution settings, device, and cache layout and capacity recorded during
calibration. A missing or mismatched artifact is rejected. Predictions remain
inside one generation and one CFG branch. The final MoE layer's mean hidden
state over predecessor video tokens predicts the mean native first-router
softmax distribution over successor video tokens in the next denoising step.
This pooled linear model approximates aggregate successor-video demand; it does
not predict text, padding, the first video frame or individual routes.

After the next branch's token count and pair offsets match exactly and the cache
generation remains unchanged, the first layer's predicted expert projections
are scheduled before its router executes. The first step, empty video-pair
layouts, changed layouts, and stale cache generations have no cross-step
prediction. The same 64-projection and byte-capacity bounds apply. Native
Top-K remains unchanged.

For calibration, use a config with `learned_expert_prefetch=true` and an empty
predictor path. Prepare a JSON manifest with nonempty `train` and `held_out`
arrays of objects containing `prompt`, `negative_prompt`, `seed`, `steps`,
`cfg_scale`, `frames`, `height`, `width` and `scheduler` (`euler` or `unipc`).
All requests must share sampling settings and geometry, have at least two
steps, and use disjoint prompt texts across splits. Use the same checkpoint,
adapter and LoRA options for capture and inference:

```bash
python scripts/tools/calibrate_learned_expert_prefetch.py capture --config config.toml --manifest requests.json --trace pairs.pt --adapter adapter.safetensors
python scripts/tools/calibrate_learned_expert_prefetch.py fit --trace pairs.pt --output predictor.pt
```

Capture runs on a dedicated CUDA GPU with explicit trajectory, pair and
memory bounds. Fitting is CPU-only and reports held-out cross-entropy alongside
the training-set empirical-prior baseline; a lower loss does not establish a
transfer or latency benefit. Set this key to the resulting artifact path and
evaluate paired native runs for output parity, physical transfers, latency and
peak memory. Traces and artifacts are created without replacing existing files.

### `temporal_expert_feature_cache`

- **Type:** bool
- **Default:** `false`

Enables experimental per-routed-slot temporal expert output reuse during native
inference. It requires eager execution with sequential CFG, BF16 activations and
the supported direct packed INT8 expert model. Each CFG branch has separate
clip-scoped cache state. Unsupported models, execution modes and runtime
combinations fail explicitly. The option requires
`temporal_expert_feature_cache_capacity_gib > 0`, `expert_feature_cache="off"`,
`moe_token_chunk_size=0`, `memory.frozen_weight_quantization="int8"`,
`memory.expert_weight_access="chunked_dequant"`,
`memory.expert_dequant_chunk_size >= 2`, `memory.moe_kernel_backend="auto"` or
`"torch"`, and an empty `memory.expert_precision_plan_path`. With
`memory.expert_device_cache_policy="lru"`, the device-cache capacity must be zero
and all packed expert tensors must be CUDA-resident. With `"oled_temporal"`,
the device-cache capacity must be positive and the expert tensors must be pinned
CPU tensors. The fixed-shape CUDA path stages every uncached expert in each
projection range, including experts with no missed rows; the device mask skips
their projection computations. Temporary staged and dequantized weights are
working memory outside the persistent device-cache capacity. This lossy feature
makes no performance or quality claim. Evaluate it
with paired native runs at the same seed and geometry, recording output quality,
cache hit rate, latency, peak VRAM and peak host RAM
([`expert_feature_cache.py`](mirai/core/moe/runtime/expert_feature_cache.py),
[`temporal_expert_cache.py`](mirai/core/moe/runtime/temporal_expert_cache.py)).

### `temporal_expert_lookahead_layers`

- **Type:** int
- **Default:** `1`
- **Allowed / range:** `1`, `2`

`1` keeps branch-wide previous-visit ranking at branch entry. Experimental
`2` requires `memory.expert_device_cache_policy="oled_temporal"`, sequential
text-to-video inference and disabled weight residency. It excludes learned,
speculative and CECAR predictors, expert miss recovery, sparse cache coupling
and MoE token chunking. It uses
the preceding step of the same CFG branch to stage the first two expert
layers at entry, then the next two in execution order. Nearer projections
take priority within the device-cache byte capacity. Each scheduling call
queues up to 64 new projection transfers. Resident rows use no transfer slots.
Read-ahead protects the current layer until the next visit or branch exit.
Only consumed rows lose speculative status. Unused rows retire after protection
ends and outstanding transfers and readers finish.
A packed ring transfers admitted rows to the cache at their predicted
distance. Dispatch requests only missing rows for each projection. Branch
exit cancels outstanding lookahead at both distances.
Compare both settings at fixed seed, geometry and capacity, checking output
parity, weight hits, latency and peak device and host memory.

### `temporal_expert_cpu_max_misses`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `0` to `10`

Opt-in synchronous CPU reference for temporal feature-cache misses, available
with pinned INT8 experts and `memory.expert_device_cache_policy="oled_temporal"`.
For each expert, one to this many missed routed slots execute with PyTorch on the
CPU; larger miss groups execute on CUDA. Device-side selection packs candidate
inputs and expert IDs into a fixed upper bound of the smaller of the routed slot
count and the expert count times the limit. A separate CUDA stream copies the
bounded payload to pinned host buffers while masked CUDA work is queued. CPU
execution waits for that transfer, and a second event wait protects the pinned
output until its bounded return copy completes. The CPU and CUDA masks are
disjoint; CUDA still stages projection weights for masked experts. A learned
rotation held on CUDA is also copied to the host for CPU dequantization and may
introduce additional synchronization. Pinned input,
output and metadata staging is limited to 64 MiB per layer; exceeding the limit
fails explicitly. CPU and CUDA arithmetic need not be bit-identical. `0` keeps
the device-masked CUDA path without these transfers or per-layer host waits.
Compare output quality, transfers, latency, peak VRAM and peak host RAM for the
intended workload before enabling this reference path
([`temporal.py`](mirai/core/models/compressed_weights/execution/temporal.py)).

### `expert_miss_surrogate_path`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** empty, or a recovery bundle in safetensors format.

Selects experimental native LingBot expert miss recovery. It requires the
`oled_temporal` pinned INT8 setup, eager BF16 text-to-video inference with
sequential CFG and dense attention. Feature caches, expert folding, learned
prefetch, token chunking, expert adapters and competing routing or sampling
policies are unsupported. The packed expert path requires direct unmodified
SwiGLU, Triton and CUDA SM80+. Unsupported configurations fail explicitly.
For example, set the following alongside the documented pinned INT8 temporal
weight-cache configuration:

```toml
[inference]
expert_miss_surrogate_path = "recovery.safetensors"
```

The routing counts synchronize to the host. An expert whose projection weights
are not all ready on the device and has at most ten
slots may enter a single CPU job, with at most 64 total slots and no queue.
Other rows use the normal exact CUDA path, as does a visit while the worker is
busy or staging exceeds the bound. CPU staging is bounded by 64 MiB and the
estimated dequantization workspace by 512 MiB. Cache leases and the existing
weight-cache capacity remain in force; temporary working memory and recovery
factors are outside that persistent capacity.

The returned features for a miss are either the request's ready CPU result or
the factor output. If CPU work is still pending when the output is chosen, the
factor output is returned and any later completion is discarded. Already
returned features are not corrected or stored in either feature cache. Worker
failure after return fails a subsequent visit or teardown. Which path is ready
depends on scheduling and can vary between otherwise identical runs. The
surrogate is lossy and has no parity or speed claim.

To prepare a bundle, collect paired per-expert CPU input and exact pre-combine
output rows on a calibration split. For each layer, `paired_rows[name]` below
contains two tuples, each with one `[samples, width]` CPU tensor per expert in
expert-ID order. Each input/output pair must describe the same rows. With this
option empty, prepare an artifact in a normal `oled_temporal` run:

```python
from mirai.core.models.lingbot_video.expert_miss_surrogate import recovery_layout, recovery_runtime_identity
from mirai.core.moe.runtime.expert_miss_surrogate import RecoveryBundle, fit_recovery_layer

with pipeline.temporal_expert_execution(inference, device) as run:
    runtime = lambda: recovery_runtime_identity(pipeline, run.device)
    layout = lambda: recovery_layout(pipeline, run.layers)
    lineage = run.recovery_lineage(module=pipeline.transformer, runtime=runtime, layout=layout)
    layers = {
        name: fit_recovery_layer(xs, ys, rank=8, ridge=0.001, max_samples=512)
        for name, (xs, ys) in paired_rows.items()
    }
    bundle = RecoveryBundle(lineage["baseline"], calibration_split_sha256, lineage["layout"], layers)
    bundle.save("recovery.safetensors")
```

`calibration_split_sha256` is the `sha256:` fingerprint of the calibration
split. The fit solves the bounded rank-constrained ridge objective with at most
512 samples per expert, rank at most 64, and a 512 MiB estimated workspace
ceiling. The schema validates shapes, finite BF16-representable factors, total
size, route layout and full model, packed-weight, runtime, device and thread
identity before use.

For controlled evaluation, use the same normal temporal run and call
`run.configure_recovery(path, module=pipeline.transformer, runtime=runtime,
layout=layout, require_evidence=False)` before the first branch. Supply that
run to `run_native_denoise_loop` as `temporal_expert_run`; compare with a run
without recovery. Configured inference always requires registered evidence at
`agent/evidence/expert_miss_surrogate.json`. Use the routing-topology evidence
schema with `feature="expert_miss_surrogate"`, the lineage baseline as
`baseline_artifact_fingerprint`, and `recovery_candidate_fingerprint(bundle)`
as `candidate_artifact_fingerprint`. The held-out split fingerprint must differ
from the calibration fingerprint and measured mean quality must not regress.
The candidate digest includes the exact factors and fixed scheduling policy.
Repeat paired baseline/candidate measurements for the same prompts, seeds and
geometry because CPU readiness is nondeterministic; report quality, frequency
of approximate and ready results, latency, peak VRAM, host RAM and artifact size.
`run.recovery_telemetry()` reports submitted and discarded jobs, approximate,
ready-CPU and CUDA expert-group counts, and immediate CPU failures. Read it
after the run closes to include completions discarded during teardown.

### `temporal_expert_feature_cache_cosine_threshold`

- **Type:** float
- **Default:** `0.99`
- **Allowed / range:** finite `[0, 1]`

Minimum cosine similarity between a routed slot's input and its cached anchor
for reuse. The routed expert identity and other cache lineage must also match.
Inert when `temporal_expert_feature_cache=false`.

### `temporal_expert_feature_cache_max_reuse_span`

- **Type:** int
- **Default:** `2`
- **Allowed / range:** `0` to `2147483647`

Maximum consecutive reuses of a cached slot before recomputation. Zero disables
reuse while leaving the cache armed. The upper bound fits the runtime age
counter. Inert when `temporal_expert_feature_cache=false`.

### `temporal_expert_feature_cache_capacity_gib`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** finite `>= 0`; positive when enabled

Explicit GiB bound for retained temporal feature cache storage. A zero value
keeps the default disabled configuration valid. Runtime residency checks also
enforce the shared device budget; this bound does not describe total VRAM use.

### `expert_folding_mode`

- **Type:** str
- **Default:** `"off"`
- **Allowed / range:** `"off"`, `"video_warmup_pruning"`, `"scalar_folding"`

`off` leaves the existing inference path unchanged.

`video_warmup_pruning` is an experimental, lossy video-specific adaptation of
request-dependent expert selection. It observes native top-k routes separately
for each layer and CFG branch for the first two denoising steps, then retains
the most frequently selected half of that layer's experts (rounded up; ties
use the lower expert index). Subsequent native top-k selections are unchanged,
but contributions from excluded experts are dropped without renormalization;
a token with no retained route receives zero routed-expert contribution. The
shared expert path is unchanged. The eager reference synchronizes for each
expert and makes no latency or quality claim.

This option requires paired held-out quality evidence at
`agent/evidence/dynamic_expert_folding_and_tier_cache.json` for the loaded
model state and this fixed policy. No such evidence is bundled, so the mode
fails closed until it is supplied. The reference functions
`model_state_fingerprint` and `warmup_candidate_fingerprint` define the two
evidence fingerprints; model hashing reads all loaded transformer tensors in
bounded chunks. Run paired baseline and reference-policy video samples with the
same seeds and geometry, then record quality, latency, peak VRAM and peak host
RAM before registering evidence.

The supported execution seam is native LingBot text-to-video, BF16, sequential
unscheduled CFG, eager direct packed INT8 SwiGLU experts with
`memory.expert_weight_access="chunked_dequant"` and chunk size at least 2;
model tensors must be materialized. Feature caches, token chunking, alternate
expert implementations and runtime overrides are incompatible. State is new
for every generation, and model tensor changes during a generation fail
explicitly.

`scalar_folding` is an experimental, lossy calibration-based reference. For
each original native Top-K slot it retains the source expert, or replaces an
excluded source with the retained target having minimum calibrated squared
error (ties use the lower target index). The original gate score is multiplied
by that source-to-target scalar; there is no reselection or renormalization.
Negative scalars are valid, and repeated targets remain distinct additive
slots. Retaining every expert preserves the original selected-expert path.
The shared expert path is unchanged. No quality or latency claim is made.

The mode requires `expert_folding_bundle_path` and registered paired held-out
evidence at `agent/evidence/scalar_expert_folding.json`. No evidence is bundled,
so normal inference fails closed until an exact match is registered. The
supported runtime is eager native LingBot text-to-video, BF16, resident model,
sequential unscheduled CFG, dense attention, materialized packed INT8 SwiGLU
experts with chunked dequantization (chunk size at least 2), contiguous
materialized model tensors, and direct
host-preprocessed vectorized BMM execution. Expert device or feature caches,
expert LoRA, expert aliases and pruning, token chunking, alternate routing,
scheduled/sparse inference, and paired or batched CFG are unsupported. Other
LoRA adapters are bound to their actual tensors and runtime scaling; dynamic
adapter gates are unsupported. Device and Sonic dispatch preprocessing are
rejected because their token-choice capacity bound does not cover duplicate
targets. Each generation checks for changes to model tensors, runtime options,
adapter state and expert layout. The reference synchronizes for route checks
and host dispatch and has no performance guarantee.

To prepare a bundle, load the exact evaluation model and obtain
`scalar_folding_lineage(pipeline)` from
[`scalar_expert_folding.py`](mirai/core/models/lingbot_video/scalar_expert_folding.py).
On calibration data, collect every expert's output on the same input samples
for each named layer as `[expert, sample, channel]`; do not use the held-out
evaluation split. Use `calibrate_scalar_projectors` with a `ProjectorLineage`
containing the returned baseline and adapter fingerprints, a `sha256:` digest
of the calibration manifest, and the layer name. Build a `ScalarFoldingLayer`
from each returned projector, its exact returned layout, and a sorted nonempty
tuple of retained expert IDs. Put every layer in a `ScalarFoldingBundle` with
those same three fingerprints and call `save(path)`. The loader checks layer
coverage, bounds and provenance before accepting the bundle.

For evaluation before evidence exists, use the explicit
`scalar_folding_evaluation(pipeline, path, device)` context and pass its run as
`temporal_expert_run` to `run_native_denoise_loop` with sequential CFG. Run
the corresponding baseline without that context using the same seeds, prompts,
geometry, model and adapter settings. This context is for controlled measurement;
normal configured inference always enforces the evidence gate. Record a held-out
split SHA-256 fingerprint distinct from the calibration manifest fingerprint,
metric direction, and paired baseline/candidate scores using
the routing-topology evidence schema. Set `feature` to `scalar_expert_folding`,
`baseline_artifact_fingerprint` to `scalar_folding_baseline_fingerprint(bundle)`,
and `candidate_artifact_fingerprint` to
`scalar_folding_candidate_fingerprint(bundle)` from
[`dynamic_expert_folding.py`](mirai/core/moe/runtime/dynamic_expert_folding.py).
The candidate digest includes the exact bundle and folding policy; a changed
mapping, scalar, calibration fingerprint or layout requires new evidence.
Measure paired quality, latency, peak VRAM and peak host RAM for a representative
video workload before use.

### `expert_folding_bundle_path`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** a scalar-folding JSON bundle path when
  `expert_folding_mode="scalar_folding"`; empty for all other modes.

The versioned bundle contains exact model, runtime adapter, calibration and
per-layer layout lineage, full scalar/error matrices, sample counts and retained
IDs. It is validated against the loaded runtime and the held-out evidence before
any expert route is changed.

### `moe_inference_topk`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** integer `>= 0`; booleans are rejected

Experimental inference-only routed-expert top-k `k1`. `0` disables the feature and preserves the checkpoint's training top-k. A positive value executes at most `k1` head-local experts per token on providers that declare the inference decoupled top-k capability (currently MAGI-2 Preview). It is rejected by training entrypoints, training-mode or grad-enabled forwards, normalized-route-disabled models, unknown router score functions, and fixed MAGI transformer graphs.

### `moe_inference_norm_topk`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** integer `>= 0`; booleans are rejected

Experimental inference-only normalization top-k `k2`. `0` defaults to `moe_inference_topk`. When both are positive, `k2` must be at least `k1`; `k2` may not be set alone unless `moe_inference_topk_schedule` supplies rules. Routing selects `k2` head-local experts for the normalization denominator and executes the top `k1`; selection-only expert bias is excluded from probabilities, and the shared expert path is unchanged. Runtime validation additionally requires `1 <= k1 <= training_topk` and `k1 <= k2 <= experts_per_head` for every affected layer.

### `moe_inference_topk_schedule`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** empty, inline JSON object, or path to a JSON object

Experimental inference-only per-layer and per-timestep schedule. The JSON object may contain `global`, `layers`, `timesteps` (or `timestep_buckets`), and `layer_timesteps`. `global` is one object `{"k1": int, "k2": int}`. Rule tables map an integer or inclusive `start-end` range to the same rule object; layer keys are transformer block indexes and timestep keys use the scalar timestep/sigma value supplied by the sampler. `layer_timesteps` nests timestep rule tables inside layer keys. Every rule requires integer `k1 >= 1` and integer `k2 >= k1`; booleans, malformed JSON, unknown sections, overlapping ranges, and missing rules are rejected. Layer/timestep rules take precedence over layer rules, then timestep rules, then the global rule.

### `moe_token_chunk_size`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `>= 0`

Maximum number of tokens whose routed expert branches are evaluated at once during inference. `0` preserves the unchunked path. A positive value computes routing once for the complete layer input, then executes and combines contiguous token ranges independently, bounding the large gate/up/hidden activation workspace without changing selected experts or weights. It requires a model family that implements the sparse-MoE token-chunk capability and is incompatible with `inference.expert_feature_cache` and `inference.temporal_expert_feature_cache`, whose caches own the complete routed-slot layout ([`token_chunking.py`](mirai/core/moe/runtime/token_chunking.py), family grouped-MoE backend).

### `blocks_to_swap`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `>= 0`

Denoiser blocks streamed from host RAM during sampling, clamped to the block count. `0` preserves the trainer residency policy unless `memory.stream_disk_keep_blocks_resident=true`, which clears block swapping at inference entry. Above `0` it is the inference-entrypoint opt-in to the same `BlockSwapManager` that serves training, armed in inference mode: the adapter and `training.gradient_checkpointing` preconditions of the training path do not apply, because a sampling forward builds no autograd graph that could read an evicted block. Requires `memory.weight_residency_strategy='block_swap'` or `'stream_disk'` for transport, and rejects `memory.block_residency_planner='phase_aware'`, whose forward-to-backward pins have no backward to serve. Unlike the training key, it works with uncompressed `memory.frozen_weight_quantization='none'` weights. `training.blocks_to_swap` governs the training entrypoint only and is ignored here. Placement never changes the compute graph, so a swapped run samples the same result as the resident one ([`device_placement.py`](mirai/core/training/residency/device_placement.py), [`block_swap.py`](mirai/core/training/residency/block_swap.py), [`session.py`](mirai/core/inference/session.py)).

### `block_swap_mode`

- **Type:** str
- **Default:** `"sync"`
- **Allowed / range:** `sync`, `async`

Transfer scheduling for `inference.blocks_to_swap`. `sync` copies each block in on the compute stream immediately before its forward; `async` issues `memory.block_swap_prefetch_depth` blocks ahead on a dedicated transfer stream so a copy overlaps the preceding block's compute, at the cost of holding the in-flight blocks on the device. Inert while `inference.blocks_to_swap = 0` ([`block_swap.py`](mirai/core/training/residency/block_swap.py)).

### `refiner_blocks_to_swap`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `>= 0`

Optional block residency for a provider-owned, separately loaded refiner DiT.
At `0`, the refiner inherits the denoiser residency request. Above `0`, only the
refiner is streamed; `inference.blocks_to_swap=0` may keep the base denoiser
resident. Requires `memory.weight_residency_strategy='block_swap'` or
`'stream_disk'` and a provider that implements separate refiner residency
([`device_placement.py`](mirai/core/training/residency/device_placement.py)).

### `refiner_block_swap_mode`

- **Type:** str
- **Default:** `sync`
- **Allowed / range:** `sync`, `async`

Transfer scheduling for `inference.refiner_blocks_to_swap`. It has the same
synchronous/asynchronous semantics as `inference.block_swap_mode` and is inert
while the refiner-specific block count is zero.

## `[training]` — TrainingSection

### `seed`

- **Type:** int
- **Default:** `42`
- **Allowed / range:** —

Global RNG seed ([`training_session.py`](mirai/core/training/lifecycle/training_session.py)).

### `batch_size`

- **Type:** int
- **Default:** `2`
- **Allowed / range:** >=1

Per-step batch (training_step*.py).

### `fp4_training_recipe`

- **Type / default:** str / `"off"`
- **Allowed:** `off`, `mxfp4_grad`, `nvfp4_grad`, `mxfp4_hybrid`, `nvfp4_hybrid`

The experimental `*_grad` modes approximate per-microbatch parameter gradients. After each
backward, gradients are quantized with stochastic E2M1 rounding in 32-element
MXFP4 or 16-element NVFP4 blocks and accumulated in a separate FP32 buffer.
Reconstruction and accumulation use bounded block-aligned chunks; the NVFP4
global scale covers the whole parameter gradient. Philox4x32-10 generates
uniforms from the step seed, parameter index, microbatch index and absolute
row-major element offset. Tile boundaries do not affect the draw. Each
microbatch updates the training window in place. The buffer is converted once
to the parameter dtype when handed to the optimizer. Non-finite inputs, FP32
accumulation overflow, or overflow at that final conversion discard the window
and follow `non_finite_grad_policy`.
Only whole optimizer-step checkpoints are supported; the configured seed,
completed step and skipped-step count determine the named per-parameter random
streams on resume without consuming the model's RNG stream. All FP4 recipes
require integer `rng_version = 2` in the checkpoint. Missing, version 1 and
unknown RNG versions require a new run.

For supported native LRMoE selected-expert projections, the accumulator
assembles row-major dW tiles into bounded, block-aligned chunks across tile
boundaries. The trusted production MXFP4 path computes each 32-value E8M0 scale
and quantizes its chunk in one pass. Each named draw advances only after
finite accumulation. Producer failures and overflow discard the training
window. Standalone retryable accumulators keep a rollback copy when updating
an existing buffer.
NVFP4 retains its first pass for the tensorwise global scale and a second pass
that recomputes and checks block maxima. Generic replayable producers keep the
two-pass replay-divergence contract. Both paths update the FP32 buffer without
materializing a raw full dW. Other parameters
use the usual materialized-gradient path. Both paths use eager operations.
The modes require deferred optimizer updates and device-resident gradients
and optimizer state. They exclude
`relay_per_expert` autograd. Sparse parameter gradients are rejected. Compare
against BF16 with paired seeds, including gradient accumulation and resume;
no model-quality or resource improvement is established. The CPU contract is
`python -m pytest mirai/core/training/objectives/contracts/fp4_training_recipe.py -q`.
On a dedicated CUDA GPU, run
`python -m pytest mirai/core/training/objectives/contracts/fp4_training_recipe_gpu.py -q`.
It compares each microbatch and final optimizer gradient to the materialized
`quantize_gradient` reference with matching stream counters across both formats,
partial blocks, noncontiguous inputs, overflow and selected-expert updates.
Measure warmed step latency, peak VRAM and peak host RAM for matched reference
and chunked runs using representative parameter sizes and accumulation counts.

The experimental `*_hybrid` modes run a materialized PyTorch FP4 reference in
resident LingBot routed-expert projections. Every routed physical expert uses
the hybrid forward and input-gradient approximation, including experts outside
the optimizer selection; only the configured expert IDs receive weight
gradients and updates. Shared experts and router projections are unchanged.
Weights and activations are quantized for the reference projection, and the
backward uses stochastic FP4 output gradients and a shared Hadamard rotation
for weight gradients. The usual parameter-gradient accumulation remains in use;
the `*_grad` FP32 buffer is not combined with this mode. Evaluation uses the
ordinary dense expert projections and requires autograd to be disabled.

Hybrid execution requires `adapter.type="selected_expert"`,
`adapter.expert_selection="all"` with explicit `optimizer.selected_expert_ids`,
`model.params.moe_routing_mode="token_choice"`,
`model.params.moe_expert_backend="loop"`, resident unquantized expert weights,
standard expert autograd, and disabled routed GEMM. It excludes ESFT selection,
token chunking, block swapping, CPU train-state or activation offload, activation
compression, compilation, backward compaction, expert deletion and competing
expert executors or intermediate observers. Activation checkpointing is
supported: a seed derived from the configured training seed, completed and
skipped optimizer steps, microbatch index, layer name, projection and expert ID
is held through backward recomputation. Whole-step resume also requires the same
configuration and selected-expert plan.

The reference materializes its operands; it has no fused FP4 producer, FP4 GEMM,
register-local accumulator, or measured resource advantage. Its CPU contracts
can be run with `python -m pytest mirai/core/training/objectives/contracts/fp4_training_recipe.py -k hybrid -q`.
For model evaluation, compare paired BF16 and hybrid runs using the same batches,
noise, routing configuration and optimizer plan; record route IDs and weights,
loss, input and selected-weight gradients, untouched expert rows, checkpoint
resume, step time, peak VRAM and host RAM, and held-out task quality. Exercise
both checkpoint modes and at least two accumulation microbatches. On the target
GPU, first compare a three-expert, top-2 routed fixture against the corresponding
materialized FP4 oracle with selected and frozen experts both active, then run
paired native model steps with identical saved inputs and RNG states. Measure
20 warmed-up steps and 100 timed steps per configuration, resetting peak memory
statistics before each timed run; save the hardware, software, dtype, token
shapes, expert counts and checkpoint settings alongside observations. Predeclare
acceptable numerical and held-out quality changes for the intended workload.
Such model and GPU evidence is not established by the CPU reference contracts.

The Python reference also exposes transpose-invariant FP4 weight tiles,
Hadamard/MS-EDEN, and teacher-forced Theseus QAD. The native Theseus policy is
described under [`policy_options`](#policy_options).

### `fp4_lrmoe_triton_epilogue`

- **Type / default:** bool / `false`
- **Allowed:** `false`, `true`

Enables the experimental Triton epilogue for the trusted canonical MXFP4
gradient tile path in native LRMoE selected-expert training. It performs
stochastic E2M1 rounding, value decoding and FP32 accumulator addition for
bounded tiles. For an eligible BF16 expert bank with 32-aligned input width,
Triton can compute dW and apply the epilogue in one launch per expert. The fused
path handles an outer product for a single retained token and a GEMM for up to
256 retained tokens per expert when the operands guarantee exact FP32 partial
sums. The bank must pass eligibility checks before the named random draw. The
fused path preserves the BF16 gradient cast and E8M0 scale encoding. Other
trusted banks use the staged epilogue. Generic dense and replay producers and
NVFP4 accumulation retain their existing paths.

Requires `training.backward_compaction_mode="lrmoe"` and
`training.fp4_training_recipe="mxfp4_grad"`. CUDA SM80+ and Triton are
required for the trusted tile path. An incompatible recipe or compaction mode
is rejected. If a trusted tile requests Triton without Triton installed or on
unsupported hardware, execution fails explicitly. Other untrusted or dense
contributions keep their existing path when the flag is enabled. No performance
or quality improvement is established. Evaluate matched MXFP4 LRMoE runs with
identical seeds and batches; compare gradients and measure step latency, peak
VRAM and host RAM on the target workload.

### `backward_compaction_mode`

- **Type / default:** str / `"off"`
- **Allowed:** `off`, `lrmoe`, `token_hypothesis`

Experimental single-device policies inspired by [LRMoE](https://arxiv.org/abs/2610.37720)
and [Token Hypothesis](https://arxiv.org/abs/2611.40111). Both leave the forward
and reported loss unchanged. `lrmoe` retains a per-expert fraction of rows for
each LoRA factor or selected dense expert projection's parameter gradient,
ordered by the norm of its actual activation/grad-output outer product. Equal
scores retain the earlier route slot. Retained outer products are summed without
rescaling; full input and router gradients are preserved. Each projection is
scored separately. Nonselected expert weight gradients remain dense, including
their contribution to gradient-norm telemetry and clipping. The LoRA path and
CPU native path use per-expert reference matrix products. The sub-full CUDA
native selected-expert path groups experts by the exact retained row count and
uses bounded `torch.bmm` tiles for selected parameter gradients. Each projection
is selected independently; native forward, input gradients, and nonselected
expert gradients use the original operations. Full budget retains the original
native backward. The replay uses the forward execution dtype for its saved
activations (float16, bfloat16, float32 or float64), then computes scores in
FP32 and dW in FP32 (FP64 for FP64 activations), with autocast disabled.
Reduction tiles can change FP32 summation order. The path does not establish a
speed or memory improvement.

The CUDA grouped path bounds explicit scoring, selected-index, packed-operand,
cast/gather and matrix-product staging to 64 MiB per projection. Scoring ranks
rows in bounded chunks when a full score sort does not fit, preserving stable
score order across chunks. Its limit does not include saved activations, the
parameter-gradient result, other
autograd tensors, the CUDA allocator, or PyTorch sort and GEMM workspace. A
single unsupported scoring geometry is rejected rather than exceeding the
staging limit. Grouped backward supports first-order gradients only. Saved
activations and dense gradients can still dominate peak memory.

For a single microbatch and one use per native bank, selected-expert AdamW
and Muon (including their low-bit or adaptive variants) store only
`[selected, out, in]` gradient rows. Clipping and norm telemetry include
unselected rows via a Gram trace for short FP32/FP64 routes and bounded
matrix tiles for longer routes or rounded low-precision products. Reduction
order can change the last bits of the norm. Reused projections, multiple
microbatches, active training policies and other optimizers retain dense
gradients. FP4 recipes use their own accumulator.

`lrmoe` requires `model.params.moe_expert_backend="loop"`,
`memory.moe_expert_autograd="standard"`, `memory.moe_routed_gemm="disabled"`,
`training.gradient_checkpointing="off"`, `training.moe_token_chunk_size=0`,
`training.compile=false`, and deferred optimizer updates. LoRA additionally
requires `adapter.expert_tensor_lora_backend="activation"`. Selected-expert
training is supported by the native LingBot dense expert bank and its
selected-expert optimizers except hidden-buffer `selected_expert_mesh`.
It requires token-choice routing, stable `sort`/`argsort` dispatch, resident
dense weights, and no competing kernel, offload, activation compression, or
expert parameter gradient hooks. The `mxfp4_grad` and `nvfp4_grad` accumulator
modes can consume tiled dW for supported native projections. For a registered,
single-use projection with both selected and nonselected routed experts, this
includes a full per-expert dW matrix for each nonselected expert, cast to the
parameter dtype before tiling. Saved casts, the full matrix, its dtype cast and
tile copies must fit a 64 MiB bound per projection; unsupported layouts, singleton matrix
dimensions and larger geometries use the dense gradient path. Reused parameters
also use dense gradients. The bound excludes the FP4 accumulator and backend
workspaces. The optimizer's selected rows must match each expert bank without
parameter-storage aliases. Each bank accepts
at most 1,048,576 routed rows total and 131,072 rows per expert. Full budget
uses the native arithmetic while the enabled path still validates the binding
and row limits. A training forward without a supported expert projection fails.

`token_hypothesis` selects evenly spaced velocity-output positions per sample
and drops the other direct loss gradients without rescaling. This is a biased,
deterministic loss-gradient estimator for video diffusion, not the paper's
language-model selection procedure. It retains the original loss reduction,
source weights and accumulation divisor. Input tokens outside the selection
can still receive gradients through attention and other token-mixing layers;
this reference does not skip their internal backward computation. Pipeline
auxiliary and regularization-prior losses remain full. This mode requires
`flow_matching` with MSE and zero contrastive and latent-wavelet weights.
Prediction tensors must be `[batch, channels, ...positions]`.

Both modes remain experimental: compare paired velocity loss and gradient error
on representative data before use. `python scripts/tools/evaluate_backward_compaction.py`
provides a deterministic paired synthetic reference; it does not establish model
quality, latency or memory savings. The selected-expert CPU contract is
`python -m pytest mirai/core/training/objectives/contracts/backward_compaction.py -q`;
its CUDA contract is `python -m pytest mirai/core/training/objectives/contracts/backward_compaction_gpu.py -q`
on a dedicated CUDA GPU. The following
commands run the same seeded native routed-expert workload in separate processes;
`loop` is the per-expert sub-full reference, `grouped` is the CUDA grouped path,
and `full` retains the enabled binding at budget one:

```bash
python scripts/agent/probe_native_expert_compaction.py --mode off --warmup 20 --iterations 100
python scripts/agent/probe_native_expert_compaction.py --mode full --warmup 20 --iterations 100
python scripts/agent/probe_native_expert_compaction.py --mode loop --fraction 0.5 --warmup 20 --iterations 100
python scripts/agent/probe_native_expert_compaction.py --mode grouped --fraction 0.5 --warmup 20 --iterations 100 --trace compaction-trace.json
```

The probe reports synchronized forward/backward median times, peak CUDA allocated
and reserved bytes, and process RSS sampled every 10 ms. Its trace records shapes
and memory; inspect sort, norm, gather/copy, batched dW and full dX operations.
The default routed counts include equal-size, unequal-size and empty experts;
set `--counts`, `--selected`, `--hidden` and `--intermediate` to the workload
being studied. Run the CPU and CUDA contracts above first. For model profiling,
compare `off`, `lrmoe` at fraction `1.0`, and a sub-full fraction on identical
resident weights, optimizer state, routed batches and seeds. Warm each case for
20 steps, then record at least 100 synchronized steps with forward and backward
time, CUDA peak allocated and reserved bytes, and peak process RSS. Attribute
row scoring, sorting, compacted dW GEMMs and full dX separately with a PyTorch
profiler trace; report the device, dtype, token and expert counts, selection
fraction and peak memory for every case. Compare selected-gradient relative L2
error and held-out velocity loss separately before drawing quality conclusions.

### `backward_compaction_fraction`

- **Type / default:** float / `1.0`
- **Allowed / range:** finite `[0, 1]`

Fraction retained per expert projection or per sample. Positive fractions round
up to at least one row in a non-empty group; `0` keeps none and `1` uses the
ordinary exact path.

### `backward_compaction_warmup_steps`

- **Type / default:** int / `0`
- **Allowed / range:** integer >= 0

Use the full budget for this many completed optimizer steps. Every microbatch in
one accumulation window uses the same budget. The restored global step and
checkpoint-bound configuration determine the budget after resume.

### `gradient_accumulation`

- **Type:** int
- **Default:** `1`
- **Allowed / range:** >=1

Grad-accum steps ([`runtime/execution.py`](mirai/core/training/runtime/execution.py)).

### `grad_accum_schedule`

- **Type / default:** str / `"sequential"`
- **Allowed:** `sequential`, `layerwise`

Selects how microbatch gradients are accumulated. `sequential` preserves the standard forward/backward order. `layerwise` is an experimental, default-off schedule supported only by providers that implement the layer-wise adapter contract: it records layer-boundary activations for a window of microbatches during a no-gradient forward pass, recomputes layers in reverse order with the recorded routing decisions, then replays any trainable prologue. The schedule requires deterministic provider replay and fails closed for unsupported model families or incompatible execution modes. It currently rejects `adapter.type="selected_expert"`, `optimizer.in_backward_expert_step=true`, `training.gradient_cpu_offload=true`, `training.prior_ratio>0` and regularization batches, `training.activation_compression=true`, `training.activation_cpu_offload=true`, `memory.activation_checkpointing_policy="tape_sac"`, non-`off` FP4 training recipes, non-`off` backward compaction, `memory.microbatch_weight_cache=true`, inference-only `memory.unified_paged_vram_pool=true` without `memory.unified_paged_vram_pool_training=true`, and GDS packed streaming. It is implemented by [`runtime/layerwise_microbatch.py`](mirai/core/training/runtime/layerwise_microbatch.py); no quality, latency, or memory advantage is claimed.

### `layerwise_microbatch_window`

- **Type / default:** int / `0`
- **Allowed / range:** integer `>= 0`; when layer-wise accumulation is enabled and the value is positive, `1 <= window <= gradient_accumulation`

Number of microbatches held in one layer-wise boundary window. `0` uses the full `training.gradient_accumulation` count as one window. Smaller positive values bound the number of stored boundary sets at the cost of additional windows. The key is inert when `training.grad_accum_schedule="sequential"`.

### `layerwise_boundary_codec`

- **Type / default:** str / `"bf16"`
- **Allowed:** `bf16`, `int8_block256`, `fp8_block256`, `int8_block256_outlier`, `fp8_block256_outlier`, `int4_block128`, `int4_block128_outlier`

Storage codec for host-resident layer-boundary activations. `bf16` stores the exact BF16 boundary values. `int8_block256` applies blockwise INT8 quantization with 256 values per block and FP32 scales; this is a lossy recompute boundary and must be evaluated for the intended workload. The key is inert when layer-wise accumulation is disabled.

Experimental `fp8_block256` stores scaled E4M3FN bytes. Both 256-value `_outlier`
variants preserve the largest absolute value per block separately and
scale the remaining values. Each padded 256-value block uses 260 bytes, or 268 bytes
with the FP32 peak and index. Experimental `int4_block128` applies an orthonormal
length-128 Walsh-Hadamard transform (`1/sqrt(128)`) followed by symmetric INT4
`[-7, 7]` packing (68 bytes per 128-value block, or 76 bytes for
`int4_block128_outlier` which preserves the peak absolute outlier in FP32) and
fails closed on NaN or Inf values. These lossy codecs also apply to retained
device boundaries. Use checkpoint interval 1 and evaluate replay error,
route changes and convergence before selecting a codec.

### `layerwise_spill_dir`

Default `""` disables SSD boundary storage. Set all four spill options together.
Use an existing, private directory dedicated to one run on a local SSD. Reuse
that directory on resume. Mirai keeps a cumulative reservation counter in
`mirai-boundary.sqlite3`, including aborted windows and retries. Changing the
directory or removing the ledger starts a new budget. Temporary activation
files contain unencrypted data and close after each window. Use fixed
layerwise windows, the bf16 boundary codec and no cost-based replay planner.
Spilled anchors use synchronous I/O and one reusable host buffer. The host
limit excludes filesystem cache. Prefer RAM when capacity allows.

### `layerwise_spill_layers`

Default `0`. Spill saved host anchors with zero-based layer index below
this exclusive cutoff. Device-resident layers keep their placement.

### `layerwise_spill_window_mib`

Default `0`. Positive integer MiB limit on temporary payload per window.
The reservation uses the largest boundary size for all microbatches.

### `layerwise_spill_run_mib`

Default `0`. Positive integer MiB limit on cumulative reserved payload writes.
This excludes metadata and physical write amplification. Diagnostics report
`layerwise_spill_written_bytes` per step and `layerwise_spill_reserved_run_bytes`
across runs sharing the directory. Exceeding either cap stops before payload I/O.

### `layerwise_boundary_budget_gib`

- **Type / default:** float / `0.0`
- **Allowed / range:** finite value `>= 0`

Host-memory budget in GiB for one layer-wise boundary window. `0` derives a conservative budget from the cgroup memory limit when available, otherwise from the built-in host-memory ceiling. Pre-capture planning estimates the window requirement before capture and fails closed when the estimate exceeds the budget. The key is inert when layer-wise accumulation is disabled.

### `layerwise_skip_frozen_prefix`

Default `false`. In layerwise mode, omit boundary storage and recomputation
before the first trainable block when the adapter verifies parameter ownership.
MAGI-2 Preview requires a frozen prologue and every trainable optimizer tensor
to be registered in the transformer blocks. Unknown ownership, a trainable
prologue or a missing provider hook keeps full replay. Frozen blocks between
trainable layers always participate in backward.

### `layerwise_auto_window`

Default `false`. In layerwise mode, cap each window after the first prologue
using the host boundary budget, codec, layer count and VRAM tail. The configured
window remains an upper bound. Later larger inputs still undergo the budget
check and can fail. Window changes can affect stochastic execution order.

### `layerwise_checkpoint_interval`

Positive integer, default `1`. Larger values require layerwise mode and
`bf16` boundaries. Keep every Nth host boundary starting at the first
backpropagated layer. The VRAM tail stays dense. The window budget counts
only retained host boundaries. Each omitted input is reconstructed from
the preceding checkpoint using recorded routes and RNG state. A full
segment adds N(N-1)/2 forward calls per microbatch and may reload weights.
Allow one extra window of hidden states on device during reconstruction.
Check `layerwise_reconstruction_calls` before increasing N.

### `layerwise_replay_costs_ms`

Default `[]` keeps uniform checkpoints. With an interval above one, supply
one finite non-negative cost per transformer layer in forward order, including
frozen layers and the VRAM tail. Estimate the time for one additional pass
over the window, including exposed weight reads. Dynamic programming places
the same number of host checkpoints to minimize the sum of repeated layer
costs. Individual gaps may exceed the interval. This assumes additive costs
and equal boundary sizes. Inspect `layerwise_host_checkpoints` for the chosen
zero-based layer indices.

### `layerwise_checkpoint_transfer_ms`

Default `[]` preserves the fixed VRAM tail. Supply `[offload, reload]` in
milliseconds per window for one boundary, using the same window size as
`layerwise_replay_costs_ms`. Both values must be finite and non-negative.
Requires per-layer costs and a checkpoint interval above one.

With these costs the planner can place the `layerwise_vram_tail_layers`
device slots anywhere in the backward span. Expert lookahead still follows
reverse layer order. The interval sets an upper bound on host slots over
the remaining layers. The planner also limits these slots to available
host boundary space after the prologue. It prices one offload per host
checkpoint and a reload for every layer reconstructed or replayed from it.
Automatic window sizing first fits the minimum required checkpoint count.
The model assumes equal boundary sizes and additive exposed transfer costs.
Inspect `layerwise_window_checkpoints` and `layerwise_window_device_checkpoints`
for host and device indices in each window.

### `layerwise_replay_read_ms_per_mib`

Default `0.0` keeps the supplied replay costs fixed. A positive finite
value requires `stream_disk` and populated `layerwise_replay_costs_ms`.
Use compute-only costs in that list when enabling this option. Set the
coefficient to the estimated exposed read time in milliseconds per MiB
of distinct packed expert rows consumed by one forward window.

The planner adds this cost using the previous window's demand for each
eligible host layer. It uses only base costs for the first window on a new
pipeline and carries the last successful step's byte counts into the next.
Cache hits count toward logical demand. Physical storage traffic, overlap
and compression depend on the backend, so calibrate the coefficient for
the chosen cache and window size. The number of checkpoints stays fixed.
Inspect `layerwise_window_checkpoints` for each window and
`layerwise_replay_packed_bytes` for the final estimate in layer order.

### `layerwise_replay_read_basis`

Default `"logical"` uses distinct forward rows as described above.
`"storage"` requires positive `layerwise_replay_read_ms_per_mib` and uses
the mean completed storage bytes per reconstruction of each layer in the
previous window. Layers without a reconstruction use that window's forward
reads. `layerwise_reconstruction_passes` reports the final window's count
per layer. The two modes keep separate histories.

Storage counts include page compression, alignment, repeated misses and
segment prefetch submitted during these passes and completed by the window
cutoff. Packed cache hits have no read cost. Independent host warm-up and
other traffic are excluded. This measures reader requests, not drive traffic
after OS caching. Calibrate the coefficient against the exposed I/O time.

### `layerwise_moe_reconstruction_mib`

Non-negative integer, default `0` (disabled). Requires
`layerwise_replay_read_basis = "storage"` and `layerwise_rng_mode = "strict_rng_free"`.
For packed MAGI-2 grouped experts, reserve up to this many MiB of tensor
payload on the execution device for exact reconstruction within one window.
The cache ranks forward results by observed read bytes times expected
reuses per retained byte. It stores copies of the activation, routing
probabilities, indices and output. Entries expire before their layer's
gradient replay. Layers with hits use forward reads for the next cost estimate.

Only no-grad reconstruction can reuse a result. Bitwise input comparison
can synchronize CUDA, so benchmark against the extra storage reads avoided.
Grad-enabled replay always recomputes the experts. Inspect
`layerwise_moe_reconstruction_hits`, `layerwise_moe_reconstruction_mismatches`
and `layerwise_moe_reconstruction_peak_bytes` before increasing the cap.

### `layerwise_backward_lookahead`

Positive integer, default `1`. Number of upcoming backward layers to offer
to the adapter in nearest-first order. Deeper queues require layerwise mode.
Ring admission and field size limits still apply. Scoped borrowing submits
the current layer only and requires the default value.

### `layerwise_window_prefetch_mib`

Non-negative integer MiB per speculative offer, default `0` (off). Requires
layerwise `stream_disk` with a positive host cache and no GDS. Use multiple
windows per accumulation step. During the last backward layer of a window,
offer immutable packed groups for the first routed layer of the next window.
Later offers run one layer ahead in forward. The previous window predicts
first use by microbatch and assignment count, with physical IDs breaking ties.
Each offer covers missing fields of complete groups within half the current
host cache and the configured payload cap. Alignment, page decompression
and merged gaps can increase physical I/O. Busy queues drop offers.

The predictor never changes routing and keeps no state across steps.
Compare storage traffic and step latency with the option disabled.
`window_prefetch_offered_groups`, `window_prefetch_matched_groups` and
`window_prefetch_first_microbatch_groups` count accepted predictions,
those subsequently selected, and those selected in the first microbatch.
Matches do not guarantee that the read completed before demand.

### `layerwise_window_prefetch_policy`

Default `"first_use"`. With a positive `layerwise_window_prefetch_mib`,
compare against `"mass"` (descending previous assignment count) or
`"physical"` (ascending file position of the first bundle field in the
primary shard, including reordered lossless pages). All policies consider
the previous window's active groups. Ranking controls admission under
the cap. The worker still groups adjacent rows for I/O.

The `"coactivation"` policy starts from groups active in the previous
window's last microbatch. Twice, split each group's score equally among
its active microbatches and distribute each microbatch's score equally
among its groups. This promotes groups connected through shared activity.
Ties, single-microbatch windows and fully dense activity use assignment
count. Compare with physical ordering on held-out windows.

The experimental `"page_prefix"` policy requires staged lossless pages.
Use previous-window first-use order to read only the first half of each
encoded primary page (rounded down), deduplicating shared pages. Prefix
payloads across active layers are limited to the smaller of the forecast
budget and half the host cache capacity, with at most 4096 pages per offer.
Joint host budgeting reserves the
forecast budget in addition to normal warm buffers. Demand cancels queued
prefixes or waits up to 10 ms for an in-flight prefix before reading the
whole page. A ready prefix is consumed once. The reader fetches the suffix,
decodes the complete page and verifies its checksum before exposing any
tensor. Layer exit discards unused prefixes. This can save bytes on missed
predictions but increases requests for successful ones. Check
`page_prefix_read_bytes`, `page_prefix_used_bytes`,
`page_prefix_discarded_bytes` and `page_prefix_reserved_bytes`.
Replica reads may bypass primary prefixes.

The experimental `"page_value"` policy requires lossless pages and the cost
profile below. Within each bundle, missing rows sharing any primary page
are admitted together. For each page, estimate reuse probability p as the
fraction of previous microbatches touching it. Score the page once as
`(2p - 1) * (read latency + transfer time + serial decompression time)`.
This credits reusable reads and charges false reads. Rank positive sets by
score per host byte and skip the offer for that bundle if the combined
score does not cover forecast overhead. Previously inactive rows stay cold.
This estimate excludes merged gaps, queue contention and replica differences.

### `layerwise_window_page_costs`

Default `[]`. Required only with `"page_value"`. Supply four calibrated
numbers in order, disk bytes/ms and decoded bytes/ms (both positive),
fixed ms per page read and forecast ms per field bundle (both non-negative).
Measure on the target machine. Raw pages incur no decompression cost.

### `layerwise_prefer_device_rows`

Default `false`. Requires layerwise packed reuse and a positive host cache
without GDS. Under host cache pressure, prefer evicting rows duplicated
in the current layer's owned CUDA batches. Reserved, pinned, tail-protected
and scheduled future rows keep their normal priority. A bounded history
exempts rows fetched again from preferential eviction. Compare
`cache_displaced_host_bytes` with `cache_displaced_reload_bytes` in the
reader snapshot. These count tensor storage and the first return observed
within that history. Measure total storage reads and step time separately.

### `layerwise_device_return_costs`

Default `[]` (disabled). Requires `layerwise_prefer_device_rows`. Supply
four numbers in order, disk bytes/ms, device-to-host bytes/ms, disk setup
ms and device-to-host setup ms. Rates must be positive and setup times
nonnegative. Calibrate for the active storage and pageable host destination.
Only favor displacing a device duplicate when returning a row costs less
than reading it. On a host miss, compare setup plus bytes divided by rate
again for the entire run. A single contiguous run can return synchronously
from an owned batch on the same idle CUDA stream within the layer. Ties,
partial coverage, busy streams and changed cache generations retain normal
storage reads. Monitor `cache_d2h_return_ops` and `cache_d2h_return_bytes`
when present. The displaced reload counter includes returns from either
source. No copy is scheduled solely because a layer is ending.

### `layerwise_device_reuse_calibrate`

- **Type:** bool
- **Default:** `false`
- **Allowed / range:** requires positive `layerwise_packed_reuse_mib`

Opt-in online calibration for layerwise packed-weight device reuse in MAGI-2 Preview ([`layerwise_adapter.py`](mirai/core/models/magi2_preview/layerwise_adapter.py)). When enabled alongside `layerwise_packed_reuse_mib > 0`, the runtime uses observed layerwise reuse demand to size device retention conservatively within the configured MiB cap without altering tensor values or default behavior when `false`.

### `layerwise_chunked_layer_union_experts`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** non-negative integer; positive values require `grad_accum_schedule="layerwise"`

Caps the number of experts prefetched per union chunk in layerwise MAGI-2 Preview execution ([`layerwise_adapter.py`](mirai/core/models/magi2_preview/layerwise_adapter.py)). `0` preserves unchunked union prefetching. Positive values partition large per-layer expert unions into bounded chunks to limit peak staging and VRAM spikes while preserving exact forward/backward math.

### `layerwise_packed_reuse_mib`

Integer MiB, default `0` (disabled). In layerwise `stream_disk` mode, keep
immutable packed field batches on the consumer device for the current layer,
including alongside layer union prefetches for fields not already covered by an
active union prefetch request. When coexisting with union prefetch, this cap
applies separately to uncovered retained fields in addition to the union
prefetch device footprint. Subsets and permutations reuse the
same storage on the same stream. When a batch spans several retained groups,
only missing rows are fetched and a gather restores request order, including
duplicate IDs. Frozen NF4 codebooks and shared or mixture basis matrices
can reuse converted copies within the same budget. Reuse requires the same
source tensor version, reader generation, target dtype and stream. The cap
covers retained payload only.
Segment prefetch skips retained rows and submits only the missing subset.
Grouped autograd workers may reuse the same stream's rows during the layer
scope. A retained graph executed after scope exit fetches weights again.
With a host slice cache, pinned staging and no prefetch ring, batches up to
32 MiB can share a single aligned device allocation. The cap then includes
padding. Allow extra headroom for staging, gathers and allocator rounding.

### `layerwise_joint_host_budget_gib`

- **Type / default:** float / `0.0`
- **Allowed / range:** zero or a finite positive GiB value representing at least one byte and less than 8 EiB. Positive values require `grad_accum_schedule="layerwise"` and one shared, positive-capacity host packed expert cache with `memory.weight_residency_strategy="stream_disk"` and `memory.packed_stream_cache_eviction` set to `"lru"`, `"scan_resistant"` or `"schedule_opt"`.

Experimental shared limit for fixed io_uring buffers, the pinned staging
pool, CPU input batches in the current window, live host boundary payloads, retained CPU
expert indices, saved RNG states and cached packed expert slices. MAGI-2
Preview reduces the cache ceiling before saving each host boundary and
when retaining replay tensors. It returns replay space after each layer's
backward pass. Each retained tensor is charged for its backing storage,
so shared views may be counted more than once. Diagnostics report
`layerwise_peak_replay_host_bytes` separately from the boundary peak.
Before capturing each MAGI-2 route, the cache also yields space for host
staging, masks, active IDs, replay encoding and window history scratch.
`layerwise_peak_route_capture_bytes` is the peak conservative reservation
across modules in a single layer call. It includes the encoded IDs that
subsequently move to the replay budget. Do not sum the two peaks.
`layerwise_reserved_host_io_bytes` includes the planned pool capacity
even before its first allocation. For CUDA it also reserves host read
buffers for one demand transfer and each concurrent prefetch worker,
including during asynchronous checkpoint writes. Large fields upload
in waves of up to 32 MiB or one indivisible row, whichever is larger.
The reader keeps this wave limit between steps so outstanding transfers
remain bounded. Repeated row IDs are restored on the GPU.
`layerwise_reserved_host_warm_bytes` reserves a wave of background host
reads when warm-up is enabled, including row copies, aligned read buffers
or simultaneous encoded and decoded page payloads on replica lanes.
The reserve applies during checkpoint snapshots too. It uses the original
cache ceiling so a shrinking cache can reclaim space without waiting for
an in-flight wave. It excludes allocator overhead and decoder internals.
`layerwise_peak_input_host_bytes` counts backing storage of dense CPU
tensors in nested batch mappings, lists, tuples and dataclasses after the
prologue. Views of the same storage count once per window. Automatic window
sizing uses the first batch and checks actual retained sizes as batches arrive.
For a fully loaded dataset, `layerwise_dataset_host_bytes` counts distinct
dense CPU storage in training and validation records at session setup.
Views into this storage are excluded from the input window charge.
Indexed safetensors records are left lazy. Their loaded batch tensors
count toward the window, while OS file cache pages remain outside the cap.
With asynchronous checkpointing, the saver reserves the actual snapshot
tensor bytes before copying and releases the reservation after serialization
or failure. A step starting during a write reports
`layerwise_pending_snapshot_bytes` and keeps that space reserved through
the step. The checkpoint writer's separate maximum still applies. Allow
additional space for serializer scratch and non-tensor objects.
The original `memory.packed_stream_cache_gib` ceiling and separate boundary
budget still apply. Reserved entries that prevent shrinking cause an
explicit failure. The original cache ceiling is restored on completion or
abort. Leave headroom for temporary routing allocations, driver
buffers, allocator reserves, external dataset caches, loader
queues and other process memory.
Zero leaves the budgets independent.

### `layerwise_pinned_boundary_layers`

Default `-1` pins all CUDA boundaries stored on the host. A non-negative
integer in layerwise mode pins only the last N host layers before the VRAM
tail. Earlier layers use synchronous pageable offload. Zero selects pageable
host storage throughout. Both kinds count against the same host budget.

### `layerwise_route_local_replay`

- **Type:** bool
- **Default:** `False`

Experimental layerwise replay ordering. Within each existing accumulation
window, compare captured expert sets in groups of at most 32 microbatches
per layer. Reorder recomputation only when adjacent expert overlap increases.
The first item stays fixed. Batch construction, noise, timesteps, forward
order and optimizer boundaries remain unchanged. Floating point gradient
accumulation order can change. Check `layerwise_reordered_layer_windows`
and actual packed reads before enabling for a workload.

### `layerwise_boundary_prefetch`

- **Type / default:** bool / `false`
- **Allowed / range:** `true` only with `grad_accum_schedule="layerwise"`

Experimental CUDA transfer overlap. Forward submits pinned saves on a
separate stream and waits for the previous save before submitting another.
During backward a side stream restores the next host boundary while the
current microbatch recomputes. When the next layer needs reconstruction,
the stream restores its starting checkpoint without releasing the host copy.
The consumer waits on its event. Allow space
for an outstanding source, one restored boundary and codec workspace.
Pageable copies may block the host. CPU and resident boundaries stay on
the ordinary path. The codec and optimizer update order are unchanged.

### `layerwise_boundary_async_compress`

- **Type / default:** bool / `false`
- **Allowed / range:** `true` only with `grad_accum_schedule="layerwise"`

Opt-in double-buffered asynchronous CUDA compression and D2H boundary transfer (`producer -> encode -> D2H -> H2D -> decode -> consumer`) inside `LayerwiseBoundaryStore`. Releases boundary host accounting strictly after restore completes and synchronizes in-flight ring events on cleanup. Inert when `false`.

### `layerwise_traffic_aware_checkpointing`

- **Type / default:** bool / `false`
- **Allowed / range:** `true` only with `grad_accum_schedule="layerwise"`

Opt-in traffic-aware checkpoint anchor placement driven by per-layer eviction churn penalties (with cold-start damping and hysteresis) from `EvictionChurnTracker`, combined with existing replay read costs and `max_segment_length=4` for compressed anchors. Inert when `false`.

### `layerwise_host_head_layers`

- **Type / default:** int / `0`
- **Allowed / range:** integer `>= 0`. Positive values require layerwise accumulation, `stream_disk` and a positive `scan_resistant` host cache.

Give routed expert slices in the first N transformer layers priority in the existing MAGI-2 Preview host cache from backward through their next forward use. Frozen layers skipped by backward are excluded. The next window or step uses the previous routes as hints only. Changed routes still fetch the exact requested weights. Cache pressure can evict preferred rows. No extra weight storage is reserved.

### `layerwise_vram_tail_layers`

- **Type / default:** int / `0`
- **Allowed / range:** integer `>= 0`

Number of trailing transformer layers whose boundary activations remain on the compute device instead of counting against host-boundary storage. With `layerwise_checkpoint_transfer_ms` set, this count becomes the number of device slots available across the backward span. Moving these slots earlier can keep device memory occupied longer during backward. Values larger than the layer count are clamped by the runtime to the layer count. The key is inert when layer-wise accumulation is disabled.

### `layerwise_rng_mode`

- **Type / default:** str / `"strict_rng_free"`
- **Allowed:** `strict_rng_free`, `per_microbatch_fork`

RNG contract for layer-wise execution. `strict_rng_free` requires every captured layer forward to leave the CPU/CUDA RNG state unchanged and raises if stochastic work is detected. `per_microbatch_fork` records the RNG state before each microbatch layer forward and restores it during recompute, then restores the caller state after that microbatch replay. Providers must still replay identical routing decisions. The key is inert when layer-wise accumulation is disabled.

### `layerwise_scoped_weight_borrow`

Grouped expert backward can consume the same union on a CUDA autograd
worker. Leaving the layer revokes access before releasing the union.

- **Type / default:** bool / `False`
- **Allowed / range:** `False` with `grad_accum_schedule="sequential"`; `True` only with `grad_accum_schedule="layerwise"`

Experimental scoped lease validation for packed expert weights during layer-wise recompute. Supported packed-weight readers borrow CUDA arena slots through generation-checked leases. Lease entry and exit are scoped to each recomputed layer, autograd use of a saved tensor whose slot was released or superseded fails closed, and layer exit fails if a lease remains active. The setting does not change routing decisions, loss, or trainable gradients. It is inert when layer-wise accumulation is disabled and requires the provider's packed-weight reader to implement the lease-aware borrow contract. No quality, latency, or memory advantage is claimed.

On MAGI-2 Preview this scope also permits reuse of accepted packed union reads across microbatches. Requests can select ordered subsets, including duplicate IDs. Oversize streamed fields use the demand path. When the active set fits the host slice cache, the reader reserves its keys for the layer. Reader counters `prefetch_layer_reads`, `prefetch_layer_reuses` and `prefetch_layer_gathers` count served requests, repeated consumers and noncontiguous gathers. The compact routing record stores head-local indices and reconstructs the original order for replay.

During forward, scoped MAGI-2 host slice caches protect current-layer
fields from speculative eviction until the last microbatch leaves.
Demand and joint budget reductions take precedence over this protection.

With scoped borrowing, CUDA route capture stages a per-head presence mask
and ordered IDs in the narrowest supported type. A sentinel column checks
the original indices for overflow before replay. These transfers share a
completion event. The mask is discarded after constructing the active set.

For example, the following training keys allocate a shared budget on a compatible MAGI-2 Preview host-backed packed stream with a positive LRU or scheduled cache. Size the window and both budgets for the actual clip shape.

```toml
[training]
gradient_accumulation = 4
grad_accum_schedule = "layerwise"
layerwise_microbatch_window = 2
layerwise_boundary_budget_gib = 24.0
layerwise_joint_host_budget_gib = 48.0
layerwise_auto_window = true
layerwise_skip_frozen_prefix = true
layerwise_backward_lookahead = 1
layerwise_packed_reuse_mib = 256
layerwise_boundary_prefetch = true
layerwise_pinned_boundary_layers = 4
layerwise_scoped_weight_borrow = true
```

### `max_steps`

- **Type:** int
- **Default:** `100`
- **Allowed / range:** >=1

Total optimizer steps ([`training_loop.py`](mirai/core/training/lifecycle/training_loop.py)).

### `loss_function`

- **Type:** str
- **Default:** `"mse"`
- **Allowed / range:** `mse`, `huber`, `pseudo_huber`

Loss function (registry) ([`flow_loss.py`](mirai/core/training/objectives/flow_loss.py), [`engine.py`](mirai/core/training/objectives/engine.py)).

### `objective`

- **Type:** str
- **Default:** `"flow_matching"`
- **Allowed / range:** registry: `flow_matching`, `regression`, `sharp_moe_trajectory`, `dpo_offline`, `offline_teacher_distill`, `videorepa`, `velocity_diff`

Training objective. `sharp_moe_trajectory` is selected only with the SharpMoE policy described below and owns a recursive multi-timestep rollout (`objectives/*`).

### `contrastive_flow_weight`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** `[0, 1)`; `0` disables; enabled requires `objective="flow_matching"`, `loss_function="mse"`, `loss_weighting="uniform"`, `loss_bucket_normalization="none"`, and `batch_size >= 2`

Contrastive Flow Matching (Δ-FM): subtracts this weight times the squared distance to a uniformly sampled non-self flow target from the same microbatch. It adds no model forward, uses the checkpointed torch RNG, and reports detached positive/negative terms ([`objectives/contrastive_flow.py`](mirai/core/training/objectives/contrastive_flow.py)).

### `latent_wavelet_loss_weight`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** `>= 0`; `0` disables; enabled requires `objective="flow_matching"`, `loss_function="mse"`, `strategy.type="text_to_video"`, disabled contrastive flow, and `masked_loss=false`

Weight for single-level spatial Haar supervision on the reconstructed clean latent. The four orthonormal sub-band MSE terms are evaluated in FP32 without a VAE decode; video frames are transformed independently. This is an experimental adaptation of the high-resolution objective from [Nucleus-Image](https://arxiv.org/abs/2604.12163) ([`objectives/latent_wavelet.py`](mirai/core/training/objectives/latent_wavelet.py)).

### `loss_weighting`

- **Type:** str
- **Default:** `"uniform"`
- **Allowed / range:** `uniform`, `min_snr_gamma`, `cosmap`, `adaptive_uncertainty`

Timestep loss weighting. `adaptive_uncertainty` adds an objective-owned 128-channel Fourier head over `logit(t) / 4` and minimizes `L / exp(u) + u`; it requires flow matching, MSE, no bucket normalization, and a general-purpose optimizer. Its parameters use the main learning rate without weight decay and are included in checkpoints ([`objectives/adaptive_weighting.py`](mirai/core/training/objectives/adaptive_weighting.py)).

### `min_snr_gamma`

- **Type:** float
- **Default:** `5.0`
- **Allowed / range:** >0

Min-SNR gamma ([`flow_loss.py`](mirai/core/training/objectives/flow_loss.py)).

### `timestep_eps`

- **Type:** float
- **Default:** `1e-5`
- **Allowed / range:** in (0, 0.5)

Timestep clamp eps (objectives/*).

### `timestep_sampling`

- **Type:** str
- **Default:** `"uniform"`
- **Allowed / range:** `uniform`, `logit_normal`, `mode`

Rectified-flow training-timestep distribution; `uniform` preserves the original default sequence ([`objectives/sampling.py`](mirai/core/training/objectives/sampling.py)).

### `timestep_sampling_mean`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** finite

Mean of the normal variate before the sigmoid in `logit_normal` mode.

### `timestep_sampling_std`

- **Type:** float
- **Default:** `1.0`
- **Allowed / range:** finite and > 0

Standard deviation of the normal variate before the sigmoid in `logit_normal` mode.

### `timestep_sampling_mode_scale`

- **Type:** float
- **Default:** `1.29`
- **Allowed / range:** `-1` to `2 / (pi - 2)`

Scale of the rectified-flow mode transform in `mode` sampling.

### `timestep_stratified`

- **Type:** bool
- **Default:** `false`
- **Allowed / range:** `true`, `false`

Enables low-variance stratified rectified-flow timestep sampling across equal strata in `(0, 1)` (with a checkpointable rotating stratum permutation when `batch_size=1`). See [`sampling.py`](mirai/core/training/objectives/sampling.py).

### `timestep_schedule`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** `""`, `off`, `high_to_low`, `low_to_high`, `adaptive`

Optional progress- or loss-conditioned timestep sampling schedule (`high_to_low`, `low_to_high`, or EMA loss-driven `adaptive` importance sampling). Empty string or `off` preserves the base sampler unchanged. See [`sampling.py`](mirai/core/training/objectives/sampling.py).

### `maskdit_mask_ratio`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** `0.0` to `0.75`

Opt-in provider-owned MaskDiT visual token masking fraction (`0.0` disables masking with bit-identical output). Supported only on families declaring `supports_token_masking()` (`magi2_preview`, `lingbot_video`, `agnes_video`, and trainable `vidu_s3` with `grid_velocity_1step`). Incompatible with `layerwise_microbatch_window > 0` or sparse attention. Conditioning tokens (text, audio, I2V prefix frames) remain 100% visible while excluded from supervised loss. See [`masking.py`](mirai/core/training/masking.py).

### `maskdit_unmasked_tail_fraction`

- **Type:** float
- **Default:** `0.15`
- **Allowed / range:** `0.0` to `1.0`

Fraction of final training progress (`progress >= 1.0 - maskdit_unmasked_tail_fraction`) during which MaskDiT automatically turns off (`effective_ratio = 0.0`) to finish training on unmasked full token grids. See [`masking.py`](mirai/core/training/masking.py).

### `offline_cache_path`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** path to a finalized sharded offline teacher/reference cache directory containing `manifest.json`

Used by `dpo_offline`, `offline_teacher_distill`, and `videorepa`. Run
`python -m scripts.dump_offline_cache --config train.toml --inputs samples --output-dir cache --consumer-kind teacher_velocity`
with kind `dpo_pi_ref`, `teacher_velocity`, or `videorepa`, respectively.
Each sample is a safetensors file named by sample ID with `latents` and `eps`
of shape [1,C,T,H,W], a floating `timestep` of shape [1] in [0.00001,0.99999],
`text_embeds` of shape [1,S,D], optional `text_mask` of shape [1,S], and
`rejected_latents` matching the chosen latents for DPO. Replay uses one fixed
realization per sample. Batches without IDs require unique latent digests.

### `offline_lineage_path`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** JSON file required for offline objectives

Supply independent `dataset_snapshot_id`, `conditioning_hash` (SHA-256),
`preprocessing_sig`, and `vae_signature` with `vae_weights_sha256`, `latent_channels`,
`spatial_stride`, `temporal_stride`, `channel_mean`, and `channel_std`. Use the same
base snapshot and constant flow shift for dumping and training. To use a frozen
teacher or DPO reference adapter, set `reference_adapter_sha256` and pass
`--adapter teacher.pt` to the offline cache command. Replay requires
unmasked text-to-video inputs. LingBot supports all four objectives.

For Velocity-Diff also supply `edit_sha256` for the source adapter. Run
`python -m scripts.dump_velocity_diff --config train.toml --inputs samples --adapter edit.pt --output-dir carriers`.
For precomputed references use the teacher velocity command above with
`--from-velocity-diff carriers` and the same inputs. Both commands accept
`--dry-run` to validate inputs without loading a model or writing shards.

### `dpo_beta`

- **Type:** float
- **Default:** `100.0`
- **Allowed / range:** `> 0`

Inverse temperature scaling factor for offline Diffusion-DPO (`training.objective = "dpo_offline"`). See [`dpo_offline.py`](mirai/core/training/objectives/dpo_offline.py).

### `videorepa_weight`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** `>= 0`

Scalar loss weight for offline VideoREPA cosine representation alignment (`repa_cosine`). Zero disables the auxiliary term. See [`videorepa.py`](mirai/core/training/objectives/videorepa.py).

### `videorepa_layer_index`

- **Type:** int
- **Default:** `-1`
- **Allowed / range:** `-1` (last block) or `>= 0`

Transformer block index tapped for VideoREPA alignment features. See [`videorepa.py`](mirai/core/training/objectives/videorepa.py).

### `videorepa_projector_dim`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `>= 0`

Hidden dimension of the trainable 2-layer MLP projector matching student hidden states to cached teacher features (`0` uses a single linear projection directly to the teacher dimension). See [`videorepa.py`](mirai/core/training/objectives/videorepa.py).

### `velocity_diff_manifest`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** path to a finalized Velocity-Diff artifact directory containing `manifest.json`

Directory path for the carrier artifact consumed by `training.objective = "velocity_diff"`. See [`velocity_diff_artifact.py`](mirai/core/training/objectives/velocity_diff_artifact.py).

### `velocity_diff_ref_mode`

- **Type:** str
- **Default:** `"precompute"`
- **Allowed / range:** `precompute`, `adapter_toggle`

Source for the immutable recipient base velocity `v_ref` during Velocity-Diff transfer (`precompute` loads from `velocity_diff_ref_cache_path`; `adapter_toggle` requires exact reversible adapter disabling). See [`velocity_diff.py`](mirai/core/training/objectives/velocity_diff.py).

### `velocity_diff_ref_cache_path`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** path to a finalized `teacher_velocity` offline cache linked by `source_realization_id`

Recipient `v_ref` cache directory used when `velocity_diff_ref_mode = "precompute"`. See [`velocity_diff.py`](mirai/core/training/objectives/velocity_diff.py).

### `velocity_diff_alpha`

- **Type:** float
- **Default:** `1.0`
- **Allowed / range:** finite float

Scalar transfer weight applied to aligned source velocity deltas `dv_source`. See [`velocity_diff.py`](mirai/core/training/objectives/velocity_diff.py).

### `velocity_diff_alpha_schedule`

- **Type:** str
- **Default:** `"constant"`
- **Allowed / range:** `constant`, `linear_t`, `cosine_high_t`, `bandpass`

Timestep schedule shaping `velocity_diff_alpha` over the denoising interval. See [`velocity_diff_alignment.py`](mirai/core/training/objectives/velocity_diff_alignment.py).

### `velocity_diff_delta_clip_norm`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** `>= 0` (`0.0` disables clipping)

Per-sample L2 norm ceiling applied to aligned velocity deltas before target construction. See [`velocity_diff_alignment.py`](mirai/core/training/objectives/velocity_diff_alignment.py).

### `velocity_diff_modality_mask`

- **Type:** str
- **Default:** `"all"`
- **Allowed / range:** `all`, `video_only`

Modality/component mask applied to aligned velocity deltas before adding to `v_ref`. See [`velocity_diff_alignment.py`](mirai/core/training/objectives/velocity_diff_alignment.py).

### `warmup_steps`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** >=0

LR warmup steps ([`scheduler.py`](mirai/core/training/optim/scheduler.py)).

### `non_finite_grad_policy`

- **Type:** str
- **Default:** `"abort"`
- **Allowed / range:** `abort`, `skip_step`

Non-finite-grad handling ([`optim/gradients.py`](mirai/core/training/optim/gradients.py), [`runtime/execution.py`](mirai/core/training/runtime/execution.py)).

### `max_consecutive_skipped_steps`

- **Type:** int
- **Default:** `5`
- **Allowed / range:** >=0

Abort after N consecutive skipped steps ([`runtime/execution.py`](mirai/core/training/runtime/execution.py)).

### `loss_spike_detection`

- **Type:** str
- **Default:** `"off"`
- **Allowed / range:** `off`, `warn_snapshot`, `rerun_once`

Experimental diffusion timestep/sigma-aware loss-spike detector and pre-optimizer recovery guard ([`runtime/loss_spike.py`](mirai/core/training/runtime/loss_spike.py), [`lifecycle/training_step_pre.py`](mirai/core/training/lifecycle/training_step_pre.py)). `off` creates no detector state and leaves default step behavior and RNG byte-identical. `warn_snapshot` evaluates finite step loss against a per-timestep-bucket EMA and global gradient-norm EMA before `optimizer.step()`, writes a compact JSON diagnostic snapshot under `<logging.output_dir>/spike_snapshots` on spikes without poisoning the EMA baseline, and continues training. `rerun_once` additionally captures pre-accumulation rollback state (Torch RNG, trainable gradients, cached microbatches for the `grad_accum` window, and reversible hooks) and replays the accumulated window once before applying `optimizer.step()` at most once; incompatible stateful or streaming paths fail closed into `warn_snapshot` with a `step.spike_rerun_unavailable` event.

### `loss_spike_zscore_threshold`

- **Type:** float
- **Default:** `6.0`
- **Allowed / range:** finite float `> 0`; booleans are rejected

Positive per-timestep-bucket loss z-score threshold above which `training.loss_spike_detection` flags a step as a loss spike after warmup ([`runtime/loss_spike.py`](mirai/core/training/runtime/loss_spike.py)).

### `loss_spike_grad_norm_multiplier`

- **Type:** float
- **Default:** `5.0`
- **Allowed / range:** finite float `> 0`; booleans are rejected

Positive multiplier over the accepted global gradient-norm EMA above which `training.loss_spike_detection` flags a gradient-norm spike after warmup ([`runtime/loss_spike.py`](mirai/core/training/runtime/loss_spike.py)).

### `loss_spike_warmup_steps`

- **Type:** int
- **Default:** `20`
- **Allowed / range:** integer `>= 1`; booleans are rejected

Minimum accepted observations per timestep bucket (for loss z-score) and globally (for gradient norm) before `training.loss_spike_detection` triggers finite spike alarms ([`runtime/loss_spike.py`](mirai/core/training/runtime/loss_spike.py)).

### `loss_spike_timestep_buckets`

- **Type:** int
- **Default:** `8`
- **Allowed / range:** integer `>= 1`; booleans are rejected

Number of fixed normalized diffusion timestep/sigma buckets tracked by `training.loss_spike_detection` so high-noise and low-noise steps maintain separate loss EMA baselines ([`runtime/loss_spike.py`](mirai/core/training/runtime/loss_spike.py)).

### `moe_expert_touch_guard`

- **Type:** str
- **Default:** `"off"`
- **Allowed / range:** `off`, `warn`, `error`

Post-forward guard over the most saturated MoE layer; `error` aborts before backward ([`touch_guard.py`](mirai/core/moe/runtime/touch_guard.py)).

### `moe_expert_touch_max_fraction`

- **Type:** float
- **Default:** `1.0`
- **Allowed / range:** in (0, 1]

Maximum permitted active-expert fraction when the guard is enabled ([`touch_guard.py`](mirai/core/moe/runtime/touch_guard.py)).

### `max_grad_norm`

- **Type:** float
- **Default:** `1.0`
- **Allowed / range:** >0

Grad-clip norm ([`gradients.py`](mirai/core/training/optim/gradients.py)).

### `val_every_n_steps`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** >=0

Validation interval; 0 = off ([`training_loop.py`](mirai/core/training/lifecycle/training_loop.py)).

### `early_stop_patience`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** >=0

Early-stop patience; 0 = off ([`early_stop.py`](mirai/core/training/evaluation/early_stop.py), [`training_loop.py`](mirai/core/training/lifecycle/training_loop.py)).

### `ema_enabled`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Weight EMA ([`ema.py`](mirai/core/training/optim/ema.py), [`training_step_post.py`](mirai/core/training/lifecycle/training_step_post.py)).

### `ema_decay`

- **Type:** float
- **Default:** `0.999`
- **Allowed / range:** in (0, 1] when `ema_enabled`

EMA decay ([`ema.py`](mirai/core/training/optim/ema.py)).

### `posthoc_ema_enabled`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Enables CPU-FP32 power-function EMA profiles over adapter-owned state. The profiles are required checkpoint state when enabled and are periodically saved for offline reconstruction of arbitrary EMA lengths.

### `posthoc_ema_profile_stds`

- **Type:** list[float]
- **Default:** `[0.05, 0.1]`
- **Allowed / range:** at least two distinct finite values in `(0, 0.289)` when enabled

Relative response standard deviations of the tracked power-function EMA basis profiles.

### `posthoc_ema_snapshot_every_n_steps`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `0` when disabled; `> 0` when enabled

Interval for atomic adapter-only snapshots under `checkpoints/posthoc_ema/`. The final committed step is always snapshotted. Reconstruct with [`scripts/tools/reconstruct_posthoc_ema.py`](scripts/tools/reconstruct_posthoc_ema.py).

### `prior_loss_weight`

- **Type:** float
- **Default:** `1.0`
- **Allowed / range:** >=0

Prior-preservation weight (prior loss path).

### `prior_ratio`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** in [0, 1]

Fraction of prior samples.

### `log_grad_breakdown_every_n_steps`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** >=0

Grad-breakdown log interval ([`gradients.py`](mirai/core/training/optim/gradients.py)).

### `gradient_checkpointing`

- **Type:** str/bool→str
- **Default:** `"standard"`
- **Allowed / range:** `off`, `standard`, `selective`, `moe_only`, `aggressive`

Experimental `moe_only` replays routed FFNs with preserved RNG on resident MAGI-2 Preview, LingBot and sparse test blocks. Compare step time and peak memory against `standard` on the same batch.

Activation checkpointing mode; `selective` caches expensive matrix/attention operators while recomputing elementwise work; TOML `true`/`false` coerce to `standard`/`off`.

### `expert_major_grad_accum`

- **Type:** bool
- **Default:** `false`

Group routed tokens across up to eight shape-compatible sequential microbatches. The staging limit is 512 MiB for input and prepared tensor buffers, excluding model workspace. Shape or source changes end a window. Requires sequential accumulation and `fp4_training_recipe="off"`. Execution-only on resume.

### `router_drift_control_weight`

- **Type:** float
- **Default:** `0.0`

Nonnegative logit MSE coefficient. Positive values require router training and enable routing entropy and effective rank every `log_grad_breakdown_every_n_steps` steps (every ten when unset or zero). Requires sequential accumulation.

### `router_drift_control_ema_decay`

- **Type:** float
- **Default:** `0.0`

Anchor decay in [0, 1). Zero freezes the first observation. Positive values update the detached anchor after each observation.

### `spatiotemporal_token_merge_mode`

- **Type:** str
- **Default:** `"off"`

Experimental. Use `static_patches` with a positive ratio to average adjacent video tokens within each sample before feed-forward computation. The output expands back to the original positions. Requires token-choice routing without Mixture of Depths, lightweight experts or Chain-of-Experts. Checkpoint replay preserves discrete expert choices and recomputes gate weights. This setting must match on resume.

### `spatiotemporal_token_merge_ratio`

- **Type:** float
- **Default:** `0.0`

Fraction of video tokens removed by pairing, from zero through 0.5. Zero requires `off`. Positive values require `static_patches`. The available adjacent pairs limit the actual reduction. This setting must match on resume.

### `training_stack_profile`

- **Type:** str
- **Default:** `"off"`

Choose `off`, `exact_fast`, `balanced`, `max_throughput` or `auto`. Explicit fields override profile defaults. `exact_fast` enables fusion, route elision, null skipping, eligible accumulation and compatible resident NF4 or INT8 transposes. It ignores the cache and leaves token merging and optimizer math unchanged. `balanced` adds eligible shared factors, FP8 backward, drift control, delayed CPU updates and static patch merging at 0.125. `max_throughput` uses 0.25 and also selects compatible SLA and NVFP4 backward. Set the merge mode to `off` to opt out. Both accept an explicit cache. Low-bit Muon requires a selected optimizer type or a cache override. Resume checks the resolved mathematical fields.

### `training_stack_profile_cache`

- **Type:** str
- **Default:** `""`

The Pareto autotuner writes a JSON cache for `auto`. Use `python scripts/tools/autotune_training_stack.py --config PATH --device cpu --save-profile profile.json --json-out measurements.json`. The CPU traffic column measures staged payload bytes. CUDA measures explicit transfers and allocator peak memory on the synthetic workload. The tuner compares input gradients and adapter gradients in a common tied basis, then tries up to ten combinations of compatible individual improvements. Use `--grad-cos-min` to set the cosine floor. The synthetic workload reuses weight slabs and up to 4,194,304 elements per adapter factor bank. The report lists the number of adapter slots. The tuner tests static merge ratios of 0.125 and 0.25, both low-bit Muon types, resident transposes, eligible GRouter prefetch and a 40 ms/GB reload cost with the first layer of a supplied TapeSAC trace. Gradient cosine compares the same initial weights before the optimizer update. Exact-Parity excludes lossy overrides and requires at least 0.9999. In `auto`, an absent default cache warns and selects exact_fast. Explicit missing or invalid files fail.

### `fused_dit_block`

- **Type:** bool
- **Default:** `false`

Experimental Triton normalization, modulation, rotary and gated activation fusion on compatible layers. Execution-only on resume. The table identifies the fused operations and the family-specific paths that retain their native implementations.

| Family | Normalization and modulation | Rotary layout | MLP |
|---|---|---|---|
| LingBot-Video | Fused RMSNorm including Q/K outside BF16 fast math | Fused interleaved complex pairs | Fused dense SwiGLU with separate projections |
| Magi-2 Preview | Fused per-pattern multimodal RMSNorm with unit-offset weights | Native half-split | Native clamped SwiGLU7 |
| Vidu S3 | Fused output RMSNorm and selected AdaLN scale | Native half-split within each axis | Native GELU |
| Agnes Video | Fused multimodal RMSNorm with unit-offset weights | Native half-split rotary prefix | Native GELU7 or clamped SwiGLU7 |

### `sparse_video_attention_train_mode`

- **Type:** str
- **Default:** `"none"`

Choose `none`, `radial`, `vsa_flex` or `sla` for LingBot-Video self-attention with automatic backend and explicit geometry. Unmasked FP16/BF16 CUDA layouts with head widths 32, 64 or 128 support partial final tiles. Masked inputs and other widths use the differentiable reference. Experimental `vsa_flex` ranks pooled 3D tiles by per-head Q/K score, keeps the diagonal and global text blocks, and uses compiled FlexAttention with 128-token blocks on supported unmasked CUDA inputs. Other inputs use tiled masked SDPA. Compare validation loss, step time and memory against dense attention. Radial video blocks attend to nearby blocks and the joint text suffix. Sparse modes exclude lazy sparse backward and positive MaskDiT ratios. Strict on resume.

### `sparse_video_attention_density`

- **Type:** float
- **Default:** `0.25`

Target fraction of neighboring blocks in (0, 1]. Symmetric distance ties and block rounding affect actual density. Strict on resume.

### `sla_linear_weight`

- **Type:** float
- **Default:** `0.05`

Linear attention fraction in [0, 1] for SLA. Strict on resume.

### `lazy_sparse_attention_backward`

- **Type:** bool
- **Default:** `false`
- **Allowed / range:** `false`, `true`

Experimental selected-query backward for LingBot fixed, non-packed attention. Dense forward is unchanged; a full energy fraction uses the original dense backward. Sub-full selection uses the CPU reference or compact CUDA replay through fused PyTorch SDPA; if no compatible fused kernel is available, backward fails explicitly. CUDA replay requires SM80+, matching float16, bfloat16 or float32 BSHD inputs, contiguous head dimensions with matching Q/K/V widths that are multiples of 8 and at most 256. CUDA autocast records the forward execution dtype and uses it explicitly in replay; inverse-probability weighting that overflows that dtype is rejected. The `auto` backend requires equal query and K/V head counts; maskless `flex` also supports grouped-query attention. Masks use the original `auto` boolean-conversion semantics. CUDA mask scratch is chunked to 64 MiB, excluding fused-kernel workspace; a single row that exceeds this limit is rejected. Per-head and per-chunk fused gradients are rounded to the replay dtype before K/V accumulation in float32.

Requires checkpointing, compile, MoE token chunking, activation offload/compression, TapeSAC and in-backward expert updates to be disabled. Sub-full selection supports `auto` and `flex`; explicit FlashAttention-3/4, packed attention, parallel attention, score capture, causal/softcap variants, CPU autocast and other providers are unsupported and fail explicitly. The sampled CPU RNG seed is included in the existing checkpointed Torch RNG sequence; higher-order gradients are unsupported. Compare a resident LingBot adapter run with dense attention for output, gradient, held-out quality, latency and peak memory before use.

For a synthetic A/B probe under the GPU lease, run `python scripts/agent/probe_lazy_sparse_backward_attention.py --length 4096 --key-length 4096 --heads 8 --head-dim 64 --dtype bfloat16 --energy 0.9 --tail 0.25 --block-size 128`; add `--mask padding` to measure the masked path. The probe reports selected-query fraction, forward and backward timing, peak allocated GPU memory, sampled process RSS and single-sample gradient error. Run the GPU contract on each target SM and evaluate a representative resident training workload separately.

### `lazy_sparse_attention_energy_fraction`

- **Type:** float
- **Default:** `0.9`
- **Allowed / range:** finite `[0.0, 1.0]`

Per-head deterministic heavy-block target for the sum of squared output-gradient magnitudes. `1.0` uses the original dense path and does not draw an additional seed.

### `lazy_sparse_attention_tail_probability`

- **Type:** float
- **Default:** `0.25`
- **Allowed / range:** finite `(0.0, 1.0]`

Independent inclusion probability for each remaining block, rounded up to the nearest multiple of `1/65536`; sampled output gradients are divided by that effective probability before replaying the block VJP.

### `lazy_sparse_attention_block_size`

- **Type:** int
- **Default:** `128`
- **Allowed / range:** positive integer

Number of query positions per selected block. The final block may be shorter.

### `noise_offset`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** —

Additive noise offset (objectives/*, [`flow_loss.py`](mirai/core/training/objectives/flow_loss.py)).

### `loss_bucket_normalization`

- **Type:** str
- **Default:** `"none"`
- **Allowed / range:** `none`, `per_bucket_mean`

`per_bucket_mean` divides each loss by its bucket's previous detached exponential
mean (initial scale 1, decay 0.95). Positive finite training batch means update
the checkpointed statistics. Evaluation leaves them unchanged.

### `blocks_to_swap`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** >=0

Transformer blocks to CPU-swap ([`block_swap.py`](mirai/core/training/residency/block_swap.py)).

### `block_swap_mode`

- **Type:** str
- **Default:** `"sync"`
- **Allowed / range:** `sync`, `async`

Block-swap sync mode ([`block_swap.py`](mirai/core/training/residency/block_swap.py)).

### `optimizer_cpu_offload`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Offload optimizer state to CPU ([`device_placement.py`](mirai/core/training/residency/device_placement.py)).

### `gradient_cpu_offload`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Offload gradients to CPU. CUDA gradients transfer on a dedicated stream after
each microbatch and accumulate in FP32 on the host. The optimizer receives the
completed accumulation after the final transfer drains
([`gradients.py`](mirai/core/training/optim/gradients.py)).

### `gradient_cpu_offload_bitpack`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** requires `gradient_cpu_offload=true`

Pack CUDA gradients of at least 64 KiB using a one-bit mask and the values
whose bit patterns are nonzero. The trainer uses this representation when it
reduces the transfer size and restores the FP32 gradient on the host.

### `routing_batch_profile`

- **Type:** str
- **Default:** `""`

Optional path to a JSON profile for text-to-video flow matching with
deterministic record selection. The profile contains `schema_version: 1`,
`cache_experts`, `timestep_bins`, and a `samples` map keyed by cache sample
ID. Each sample maps to a list of equally spaced normalized timestep bins,
each holding the predicted expert IDs or `null`. IDs must be unique across
layers and heads. The trainer can regroup compatible clip and timestep pairs
within one gradient-accumulation window to reduce predicted cold reads.

### `activation_cpu_offload`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** rejected with `compile=true`

Selectively offload saved CUDA activations to CPU ([`activation_offload.py`](mirai/core/training/residency/activation_offload.py)).

### `activation_cpu_offload_min_mib`

- **Type:** int
- **Default:** `8`
- **Allowed / range:** >= 0

Minimum saved-tensor size eligible for CPU offload.

### `activation_cpu_offload_max_gib`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** > 0 when offload is enabled

Maximum simultaneously reserved host bytes for saved activations.

### `activation_cpu_offload_pin_memory`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Use page-locked staging and non-blocking restores; counts against the host pinned-memory budget.

### `activation_cpu_offload_defer_layers`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** >= 0; nonzero requires activation CPU offload

Number of provider-declared layers completed after an activation is saved before its D2H transfer is launched. `0` preserves immediate saved-tensor offload. A positive value excludes the final `defer_layers` regions because their activations would be consumed before the delay can amortize a transfer; `1` is the source-recommended MoE setting.

### `activation_cpu_offload_prefetch_layers`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** >= 0; nonzero requires activation CPU offload and pinned memory

Start an offloaded layer's H2D reload this many provider-declared backward regions before its first use. `0` restores on demand. CUDA events order the transfer stream and consuming backward stream without a host synchronization.

### `activation_cpu_offload_view_replay`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** requires activation CPU offload

Offload a saved view's base storage once and reconstruct each logical view from its recorded size, stride, and storage offset after reload. `False` preserves independent per-tensor staging.

### `activation_compression`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** mutually exclusive with activation CPU offload

Compress eligible saved activations and reconstruct them during backward
([`activation_compression.py`](mirai/core/training/residency/activation_compression.py)).

### `activation_compression_codec`

- **Type:** str
- **Default:** `"low_rank"`
- **Allowed / range:** `low_rank`, `int8`, `int8_block`, `fp8_e4m3_block`

Choose randomized low-rank projection or a blockwise quantized activation
codec. `int8` is the original INT8 block codec alias; `int8_block` uses one
FP32 scale per block, and `fp8_e4m3_block` stores E4M3 codes with one FP32
scale per block. Blockwise codecs apply to eligible non-leaf tensors above the
size threshold and skip parameter views and frozen tensors. Backward uses
approximated activations.

### `activation_compression_rank`

- **Type:** int
- **Default:** `32`
- **Allowed / range:** > 0

Maximum saved-activation factorization rank.

### `activation_compression_min_mib`

- **Type:** int
- **Default:** `8`
- **Allowed / range:** >= 0

Minimum tensor size eligible for saved-activation compression.

### `activation_compression_block_size`

- **Type:** int
- **Default:** `256`
- **Allowed / range:** `64`, `128`, `256`

Number of flattened activation values sharing one FP32 scale in the
`int8_block` and `fp8_e4m3_block` codecs. The value is validated for every
configuration but is consulted only when `activation_compression=true` selects
a blockwise codec.

### `masked_loss`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Apply a mask to the loss ([`training_step_pre.py`](mirai/core/training/lifecycle/training_step_pre.py)).

### `compile`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** rejected with `activation_cpu_offload=true`

Enable opt-in graph compilation. The disabled path calls the original pipeline forward without installing regions or token markers. Runtime compilation failures restore the eager callables exactly ([`runtime/compilation.py`](mirai/core/training/runtime/compilation.py)).

### `compile_scope`

- **Type:** str
- **Default:** `"regional"`
- **Allowed / range:** `regional`, `full`

`regional` compiles the repeated blocks declared by the model provider and leaves orchestration eager; `full` compiles `pipeline.forward` as one top-level callable.

### `compile_mode`

- **Type:** str
- **Default:** `"default"`
- **Allowed / range:** `default`, `reduce-overhead`, `max-autotune`, `max-autotune-no-cudagraphs`

Mode forwarded to `torch.compile`; `default` omits the mode argument.

### `compile_dynamic`

- **Type:** bool or omitted
- **Default:** omitted (`None`)
- **Allowed / range:** `true`, `false`, or omit for Torch automatic dynamism

Dynamic-shape policy forwarded to `torch.compile`. Explicit token buckets require `true` or the omitted automatic policy.

### `compile_token_buckets`

- **Type:** list[int]
- **Default:** `[]`
- **Allowed / range:** strictly increasing positive upper bounds; regional scope only; incompatible with `compile_dynamic=false`

Optional validated token-shape ladder for repeated blocks. Each observed token count is assigned to the smallest containing bucket and the token axis receives a soft dynamic-shape hint; inputs are not padded or numerically changed, and the compiler may still specialize dimensions required by model semantics. Exceeding the final bound fails and restores eager execution. Dry-run diagnostics report bucket hits and compiler graph counters.

### `moe_token_chunk_size`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `>= 0`; `0` disables; incompatible with `adapter.lora_parameter_dropout > 0`

Maximum number of already-routed tokens processed by one local expert-compute chunk. Positive values checkpoint each chunk with non-reentrant recomputation during training, preserving the complete-batch routing decision and auxiliary losses while bounding routed-expert activation lifetime. This is the single-GPU adaptation of MemFine FCDA; it does not implement expert-parallel communication or claim the paper's distributed speedups.

### `block_swap_backward`

- **Type:** bool
- **Default:** `True`
- **Allowed / range:** —

Swap during backward ([`block_swap.py`](mirai/core/training/residency/block_swap.py)).

### `pinned_memory_budget_fraction`

- **Type:** float
- **Default:** `0.5`
- **Allowed / range:** in (0, 1]

Pinned-memory budget fraction ([`block_swap.py`](mirai/core/training/residency/block_swap.py), [`memory_safety.py`](mirai/core/training/residency/memory_safety.py)).

### `curriculum`

- **Type:** table
- **Default:** `{}`
- **Allowed / range:** must be a table; unknown nested keys fail

Progressive resolution/frame/task/data-pool schedule. `enabled=false` is inert. Supported keys are `enabled`, `resolution_schedule`, `frame_schedule`, `task_mix_schedule`, `pool_metadata_key`, and `pool_mix_schedule`; stage keys are optimizer-step integers. Resolution values use `HxW`, frame values are positive integers, and each task-mix value is a positive-weight table over `text_to_image`, `text_to_video`, and `image_to_video`. Task mixing requires `strategy.type="multi_task_video"` and dataset-registration metadata `training_task` on every sample.

The experimental data-pool mode uses `pool_metadata_key` to name a required non-empty dataset-registration field and `pool_mix_schedule` to assign positive weights to arbitrary pool names, for example `{ general = 3, physics = 1 }`. Cache construction preserves the field and records it in cache lineage. Pool selection is deterministic from the training seed and global microbatch index, and every positive-weight pool must remain non-empty after the active resolution/frame filters. Pool mixing requires `dataset.caption_format="raw"` and cannot be combined with `task_mix_schedule` or `strategy.type="multi_task_video"`. It is default-off and carries no quality or efficiency claim; compare held-out physical-consistency and general-prompt quality against an otherwise identical unmixed baseline before adopting it ([StrucPhysVideo](https://arxiv.org/abs/2609.18430), [`curriculum.py`](mirai/core/training/data/curriculum.py)).

When dynamic flow shift is enabled, its value is derived from the selected latent shape rather than stored in the schedule ([`multi_task_video.py`](mirai/core/training/strategies/multi_task_video.py)).

### `policy_modules`

- **Type:** list[str]
- **Default:** `[]`
- **Allowed / range:** dotted importable Python module names

Explicit out-of-tree training-policy plugins. Modules register factories through `register_training_policy`; an imported plugin remains inactive unless its factory returns a policy for the current config.

### `policy_options`

- **Type:** table of tables
- **Default:** `{}`
- **Allowed / range:** keys must name registered policies

Plugin-owned configuration namespaces. A plugin reads only `training.policy_options.<policy_name>` and validates its own values; unknown policy names fail before training.

Built-in `training.policy_options.sage_cfg_alignment` enables experimental
[SAGE](https://arxiv.org/abs/2609.34525) training with `enabled=true` and a
finite positive `weight`. It defaults off. `split_factor` is an integer at least
2 (default 4), and `epsilon` is finite and positive (default `1e-12`). LingBot
exposes complete named MoE writes; its unconditional text uses
`strategy.params.empty_text_embed` and the same mask as the training strategy.
MAGI-2 Preview uses its native zero-token null context and pairs video and audio
writes by sample, modality, and coordinates. Its two passes use the same noisy
video, timestep, audio noise and starting process RNG state. The conditional
forward determines the continuing RNG and proxy state. MAGI-2 checkpoints
include the independent audio and projection-sampling generator states.
For each layer, SAGE samples `min(N, hidden/split_factor)` conditional token
columns (`N=B*T` for LingBot and the total paired media tokens for MAGI-2),
detaches them, computes a thin QR, and adds `weight` times the sum of
normalized squared unconditional projection residuals. The unconditional
operand and its norm remain differentiable; rank-deficient sampled columns fail.
The conditional pass also supplies the normal flow-matching loss.

This reference requires `text_to_video`, `conditioning_dropout_p=0`, flow
matching, no compilation, resident weights and no checkpointing (with the MAGI-2 exceptions below),
microbatch routing balance, zero router bias update rate, backward compaction
off, no token chunking, routing-health monitor, dataset routing or custom policy,
and no LoRA activation, rank or parameter dropout. MAGI-2 additionally requires
complete media patches, nonempty conditional text, and ordinary activation and
backward execution. Attention-only and attention/router LoRA use resident dense
native experts. Routed-expert LoRA uses `adapter.target_preset="attn_router_routed_experts"`,
frozen FP8, NF4 or NVFP4 expert stores. MAGI-2 supports standard non-reentrant
gradient checkpointing. NF4 and NVFP4 also support host-backed `layer_pingpong`
with a packed artifact. Resident experts are
loaded before adapters via `memory.quantize_experts_on_load=true` or a resident
`memory.frozen_weight_packed_state_path`. Use
`memory.moe_kernel_backend="auto"` or `"grouped"`, and explicit BMM or torch_grouped for forward and
input gradients with torch or Triton activation (for example `memory.moe_gemm_backend="bmm"`). Expert access must
be `"auto"` or `"full_dequant"` with zero dequantization chunk size. All expert
LoRA factors must remain trainable, without expert selection, compact factors,
condenser, LoRA-FA, timestep masks, or rank scheduling. The runtime validates
the actual backend and store attached to every native MoE layer. Other expert
streaming, caches, packed companion weights, stochastic or changing routing,
and time-token layouts are unsupported. It does not run during inference or validation.
Compare adapter baseline and candidate on held-out prompts, guidance scales,
training cost, and peak device/host memory before adopting it.

The standalone MAGI-2 empty-Qwen artifact described in the
[MAGI-2 guide](model_support/magi2_preview.md#empty-prompt-qwen-artifact) is opt-in
and does not itself enable SAGE training.

Built-in `training.policy_options.representation_preservation` enables a
default-off frozen-reference cosine objective inspired by
[MoE-ViE](https://arxiv.org/abs/2608.17402). Set `enabled=true`, a finite
positive `weight`; Mirai derives the teacher fingerprint from `model.path` and
stores it in checkpoint metadata. The policy requires `adapter.type="lora"`,
`adapter.train_router=false`, `training.compile=false`, and an objective other
than `sharp_moe`. For each training input, Mirai first evaluates the same native
pipeline under `no_grad` with LoRA scale zero, restores the random-number state,
then evaluates the trainable adapter path. It computes
`weight * (1 - cosine(student, teacher))` after flattening each sample. The
teacher is detached and both sides enter the loss in FP32. The original LoRA
scale is restored even when teacher evaluation fails. This adds one frozen-base
forward per training prediction but no second copy of the model weights.
Prior-preservation regularization batches retain their existing MSE path and do
not receive this additional objective. `epsilon` is finite, positive, and
defaults to `1e-8`.

Built-in `training.policy_options.momentum_anchor` enables Momentum-Anchored
Orthogonal Projection (MAOP) from [Rosetta](https://arxiv.org/abs/2607.00293).
It is default-off; set `enabled=true` with `optimizer.type="adamw"`,
`optimizer.stochastic_rounding=false`, and
`training.optimizer_cpu_offload=false`. At each optimizer boundary, after
gradient accumulation and before global norm clipping, a negative global dot
product between the mixed gradient and the existing FP32 AdamW `exp_avg` is
removed over the complete trainable parameter vector. Parameters without an
initialized moment are unchanged. `start_after_steps` delays intervention by a
non-negative number of successful updates (default `0`); `epsilon` and
`min_anchor_norm_sq` default to `1e-12`; `chunk_size` bounds temporary FP32
work to positive element chunks (default `1048576`). Applied-step and
projection counters are checkpointed. Quantized, paged, stochastic-rounding,
CPU-offloaded, sparse-gradient, and multi-device optimizer states are rejected
rather than approximating the momentum anchor.

Built-in `training.policy_options.theseus_qad` is experimental and default-off.
Select the original model as the teacher explicitly and provide a teacher
memory limit:

```toml
[training.policy_options.theseus_qad]
enabled = true
teacher = "base"
warmup_steps = 100
gamma = 1.0
max_teacher_mib = 65536
```

`warmup_steps` must be positive and smaller than `training.max_steps`; `gamma`
is finite and non-negative. The binary-merge schedule distributes exactly that
many successful optimizer updates among widths 1, 2, 4, and so on through the
full native transformer depth. Each segment starts at its corresponding frozen
teacher activation and minimizes the sum of segment L1 losses. A skipped update
does not advance the schedule. The remaining updates use the configured task
objective. Gradient accumulation is supported, with physical `batch_size=1`.

This provider covers resident LingBot token-choice native loop experts with
`adapter.type="selected_expert"`, `adapter.expert_selection="all"`, explicit
`optimizer.selected_expert_ids`, and a deferred selected-expert optimizer. All
routed expert projections use a symmetric signed INT4 weight and activation
reference with per-row groups of 32 and straight-through gradients; only selected
expert rows are updated. Attention, router and shared-expert projections retain
their ordinary precision. The materialized reference decodes its operands and
does not provide an INT4 GEMM or a resource-improvement claim. Exported expert
rows do not install this training-time execution policy in inference.

The teacher is a separate, frozen copy of the complete base transformer before
adapter setup or checkpoint restore. `max_teacher_mib` must cover all its
parameters and buffers, counting at least four bytes per floating element; it
does not cover the student, activation tensors, quantization scratch or transient
allocation overhead. The teacher occupies host RAM, and also the compute device
during warm-up. It returns to host RAM when warm-up ends. Checkpoints bind a
SHA-256 fingerprint of the original teacher tensors, model block layout,
schedule, configuration and selected-expert state. A changed teacher, schedule,
or completed-step count is rejected on resume.

The policy requires unmasked, unweighted text-to-video flow matching and excludes
regularization records, non-unit source weights, other active training policies,
mutable routing, auxiliary expert objectives, low-bit recipes, compression,
block swapping, train-state or activation offload, activation checkpointing,
automatic hardware tiers, compilation and token chunking. Set `model.params.moe_balance_mode="off"` or
`model.params.moe_aux_loss_weight=0`. Standard expert autograd and disabled
routed GEMM are required. No other family or runtime is implied.

CPU and CUDA contract sources are `mirai/core/training/policies/contracts/theseus_qad.py`
and `mirai/core/training/policies/contracts/theseus_qad_gpu.py`. For evaluation,
compare paired runs with and without warm-up on identical batches, noise and
selected-expert plans. Measure output and gradient agreement against the INT4
reference, held-out video quality, step latency, peak VRAM and host RAM; no
Mirai-specific quality or resource improvement is established.

Built-in `training.policy_options.alto_deoscillation` is experimental and
default-off. Set `enabled=true` with `training.fp4_training_recipe` set to
`mxfp4_hybrid` or `nvfp4_hybrid`; all restrictions of the corresponding hybrid
recipe apply. The selected-expert optimizer must contain only named rank-3 expert
parameters. Mixed backbone or router optimizer roles are unsupported. ALTO
compares cumulative full-precision and quantized weight travel and snaps
oscillating values to the hybrid recipe's per-expert FP4 tile representation
after a successful optimizer step. Non-selected rows and optimizer moments are
not written by the policy. Skipped updates do not advance its schedule or
retain newly allocated snapshots.

`warmup_steps` is a non-negative integer (default `2000`), `period` is a
positive integer (default `200`), and `threshold` is finite and positive
(default `4.0`). `max_state_mib` is a positive integer (default `256`): before
training, the policy rejects a selected plan whose four FP32 snapshots exceed
this budget. Persistent snapshot storage is `16 * selected_weight_elements`
bytes, excluding index tensors, quantization scratch space and temporary
checkpoint copies. Checkpoints bind the format, optimizer, schedule, budget,
parameter names, shapes, dtypes and selected expert IDs; incompatible resumes
fail. If the post-update operation fails, further steps and checkpoints are
rejected for that policy instance.

Run the CPU contract with `python -m pytest mirai/core/training/policies/contracts/alto_deoscillation.py -q`
and the CUDA contract with `python -m pytest mirai/core/training/policies/contracts/alto_deoscillation_gpu.py -q`
on a CUDA GPU. For evaluation, compare paired hybrid runs
with and without ALTO using the same seeds, batches and selected plan; record
loss, selected and untouched rows, held-out quality, step time, peak VRAM and
host RAM. No quality or resource improvement is established.

Built-in `training.policy_options.diversity_routing` is default-off. Set
`enabled=true`, `warmup_steps` to a positive integer (default `100`), and
`ridge` to a positive covariance regularizer (default `1e-4`).
`token_chunk_size` bounds replay scratch memory (default `2048`; reduce it on
memory-constrained GPUs). During warm-up
the native top-k is returned unchanged while exact per-layer co-selection
moments are accumulated. Later training forwards replay the frozen covariance
through deterministic Mahalanobis greedy top-k. The policy is single-GPU,
checkpointed, and incompatible with stochastic expert-subset or dataset-affinity
routing.

Built-in `training.policy_options.dispersive_loss` is default-off and requires
`training.batch_size >= 2`; gradient accumulation does not enlarge the physical
pair matrix. Set `enabled=true` to add the parameter-free Dispersive InfoNCE-L2
objective to one provider-exposed video representation. `weight` and
`temperature` must be finite and positive (paper defaults: `0.5` and `0.5`).
`layer_fraction` selects the first block at or beyond that fraction of model
depth and lies in `(0, 1]` (default `0.25`; `1.0` selects the final block).
`chunk_features` is a positive upper bound on flattened features converted to
FP32 at once (default `1048576`); chunking is exact and does not change the
full ordered-pair objective. The model provider excludes variable-length text
tokens and supplies one equal-size video representation per physical sample.
The policy has no trainable or resumable state; checkpoint metadata binds its
coefficient, temperature, resolved layer, and memory bound.

Built-in `training.policy_options.simbal` is default-off. Set `enabled=true`
to regularize every sparse-MoE router with the SIMBAL objective
`||W W^T - I||_1`, where rows of effective `W` correspond to experts. `weight`
is finite and positive (paper default used by Mirai: `0.1`). The per-router
entrywise-L1 terms are evaluated in FP32 and averaged over layers before the
coefficient is applied. The objective is independent of data and batch size.
It requires `hidden_size >= num_experts`, a router adapter on every MoE layer,
and cannot be enabled with `adapter.train_router=false`. The pretrained router
base is not reinitialized or made trainable: gradients flow through the
effective router-LoRA weight, and a staged router policy suppresses the term
outside its trainable window. The policy has no resumable state; checkpoint
metadata records the coefficient and fixed norm.

Built-in `training.policy_options.selective_sinkhorn` is default-off and
training-only. Set `enabled=true` to replace each sparse token-choice layer's
native route with Selective Sinkhorn Routing on a deterministic fraction of
microbatches. `probability` is in `(0, 1]` (default `0.001`). `cost_mode` is
`softmax` (SSR-S, default) or `linear` (SSR-L). `entropy_regularization` is the
positive Sinkhorn ξ (default `0.05`); `max_iterations` is positive (default
`100`); and `tolerance` is the positive L2 marginal-residual threshold (default
`1e-4`). `noise_scale` is the non-negative multiplier for optional standard
Gaussian cost noise (default `0`, disabled). `seed` is a non-negative integer
(default: `training.seed`). A BLAKE2b-derived stream keyed by seed, absolute
microbatch index, and layer name makes branch selection and noise identical
under resume and activation-checkpoint recomputation without consuming the
global Torch RNG. The solver uses FP32 log-domain scaling with row sums `1` and
column sums `tokens / experts`; padded tokens are excluded. On an active SSR
branch, both expert ids and normalized route weights come from the transport
plan and the task loss does not backpropagate through that detached plan. All
inference and non-SSR training branches use the model's native router exactly.
The policy requires `model.params.moe_routing_mode="token_choice"`,
`model.params.moe_balance_mode="off"`, and
`model.params.moe_router_z_loss_weight=0`; it rejects population phi balancing,
expert-subset routing, dynamic top-k, lightweight experts, dataset affinity,
and the `diversity_routing`, `expert_dropout`, and `simbal` policies.

Built-in `training.policy_options.prototypical_routing` is default-off. Set
`enabled=true` to attach one FP32 learnable prototype to every physical expert
in each sparse router. For provider-selected visual tokens, Mirai adds
`beta * prototype_scale * cosine(token, prototype)` to both the native expert
selection score and the bias-free gate score. The learned FP32 scalar `beta` is
always initialized to zero; therefore enabling the policy preserves native
expert ids and route weights at construction, including native group-limited
candidate selection. The learned route remains active during inference.

`prototype_scale` is finite and positive (default `1`).
`contrastive_weight` is finite and non-negative (default `1`) and multiplies the
training-only routing contrastive loss. `contrastive_temperature` is finite and
positive (default `0.07`). The loss follows ProMoE Equation 6: each active
expert prototype is classified against the mean embeddings of all tokens that
selected that expert; with top-k routing, a token belongs to every selected
expert set. Fewer than two active experts produce a graph-connected zero.
`seed` is a non-negative integer (default: `training.seed`) used by independent
per-layer generators, so initialization does not consume the global Torch RNG.
Prototype matrices, learned beta values, layer topology, and schema version are
stored with every supported adapter artifact and must match exactly on load.

This is a checkpoint-preserving adaptation of ProMoE's prototypical routing and
routing contrastive loss, not its from-scratch prototype-only router or its
conditional/unconditional partitioning stage. It requires token-choice routing,
balance mode `off`, zero router z-loss, zero population phi balancing, and
emergent dataset routing. It cannot compose with expert subsets, dynamic top-k,
lightweight or Chain-of-Experts routing, or the `diversity_routing`,
`expert_dropout`, `router_temperature`, `selective_sinkhorn`, and `simbal`
policies. See [the paper](https://arxiv.org/abs/2510.24711) and
[official implementation](https://github.com/ali-vilab/ProMoE).

Built-in `training.policy_options.sharp_moe` is default-off. Set `enabled=true`
and `training.objective="sharp_moe_trajectory"` to attach a two-layer SiLU
saliency router to every physical sparse router and train it with recursive
full-trajectory flow matching. `trajectory_steps` is the number of descending
uniform rollout points (default `10`, minimum `2`); the first point is fixed to
`0.999`. Each later router call receives the detached clean prediction
`x_t - t·v` from the preceding point. `router_hidden_dim` bounds the intermediate
width of the saliency MLP (default `128`), and `seed` defaults to
`training.seed`. The final projection is zero-initialized, preserving pretrained
routes at construction while allowing a gradient on the first update; the input
projection uses a policy-local deterministic generator. Policy state and the
objective's rollout RNG round-trip exactly in checkpoints and adapter exports.
Inference carries the previous clean prediction through sequential and batched
CFG. This fixed-top-k adaptation implements the paper's dual-router and
recursive-trajectory components; it does not apply the trajectory-allocation KL
loss, which the paper excludes for fixed-width token-choice DiTs. The policy
requires token-choice routing, MSE, uniform weighting, no bucket normalization
or prior batches, and rejects other route-selection owners. See
[the paper](https://arxiv.org/abs/2606.26938).

### Mixture-of-Depths policy options

Built-in `training.policy_options.mixture_of_depths` is default-off and enables
the bidirectional attention-routed Mixture-of-Depths path in providers that
declare support for it. The previous dense block computes each token's mean
received attention across query positions and heads. On configured later
blocks, the provider retains the exact top-capacity visual-token subset per
sample, keeps every valid conditioning token, runs the complete attention and
MoE block on that gathered sequence, and scatters its result over an identity
residual path. The same deterministic routing is active during training and
native inference; packed batches receive independent per-sample capacities.

#### `enabled`

- **Type:** bool
- **Default:** `false`
- **Constraint:** —

Enable attention-routed block skipping.

#### `capacity_fraction`

- **Type:** float
- **Default:** `0.5`
- **Constraint:** `0 < value < 1`

Fraction of valid visual tokens processed by each routed block. Capacity is `max(1, floor(valid_visual_tokens * value))` independently per sample.

#### `first_layer`

- **Type:** int
- **Default:** `1`
- **Constraint:** `>= 1`

Zero-based first routed block. Block zero stays dense so it can supply attention evidence.

#### `layer_stride`

- **Type:** int
- **Default:** `2`
- **Constraint:** `>= 2`

Distance between routed blocks; intervening dense blocks refresh the received-attention scores.

For MAGI-2, `MIRAI_MAGI2_REFINER_FIXED_ATTENTION=1` enables experimental
preparation of fixed refiner attention layouts. The refiner prepares packed
branch metadata and masks outside capture and reuses them for matching
layouts. The setting defaults to off and applies to attention preparation
only. It requires native inference attention without hooks or other attention
extensions. Full refiner CUDA Graph capture and graph-aware weight offload
are separate.

#### `attention_query_chunk_size`

- **Type:** int
- **Default:** `128`
- **Constraint:** `>= 1`

Query stripe size used to accumulate exact attention output and received-attention scores without retaining an additional full attention matrix.

This adaptation follows A-MoD's parameter-free received-attention router: it
does not multiply the block output by a routing score and does not train or
serialize an auxiliary predictor. Configuration must match when reproducing an
inference run because the policy has no learned state of its own. Providers
reject execution modes that cannot preserve the per-sample gathered-token
contract. See the original [Mixture-of-Depths
paper](https://arxiv.org/abs/2404.02258) and the [A-MoD
paper](https://arxiv.org/abs/2412.20875).

Built-in `training.policy_options.expert_dropout` is default-off. Set
`enabled=true` and `probability` in `(0, 1)` (default `0.4`). `start_step`
defaults to `0`; `end_step=0` keeps the policy active indefinitely, otherwise
the end is exclusive and must exceed the start. During an active training
forward, selected route slots are independently masked, an all-dropped token
retains its highest-weight route, and retained weights are renormalized to the
token's original gate mass. Evaluation and out-of-window steps return the
original score tensor unchanged. The policy requires top-k routing and is
incompatible with active expert-output orthogonality because that objective
requires all selected expert outputs.

Built-in `training.policy_options.router_temperature` is default-off. Set
`enabled=true`, positive `temperature` (default `1.0`), and
`minimum_temperature` (default: `temperature`, no annealing). `schedule` is
`constant`, `linear`, or `sigmoid`; annealed schedules require non-negative
`start_step` and a larger exclusive `end_step`. `sigmoid_sharpness` defaults to
`7.0`. The provider applies the resolved temperature to router logits before
the native score function, so both gate weights and any bias-sensitive
selection may change. `entropy_floor` defaults to `0`; when positive, annealing
freezes at the current temperature after detached assignment entropy falls
below that value. `jitter_epsilon` defaults to `0` and, when positive, multiplies
training logits by uniform noise in `[1-epsilon, 1+epsilon]`; evaluation never
uses jitter. Controller state and global torch RNG state are checkpointed.
Jitter remains explicitly opt-in because ST-MoE reported a stability/quality
trade-off rather than a universal quality improvement.

Built-in `training.policy_options.router_stage_schedule` is default-off. Set
`enabled=true`, `train_start_step` (default `0`), and optional exclusive
`freeze_step` (`0` means no final freeze). The policy keeps router-LoRA
parameters in optimizer groups, disables their gradients before the adaptation
window, enables them inside it, and disables them afterward; unrelated expert
and attention adapters continue training. It requires a router-inclusive target
preset and conflicts with `adapter.train_router=false`. Evaluation does not
change parameter trainability. The step and schedule round-trip in checkpoints.

Built-in `training.policy_options.router_distillation` is default-off. Set
`enabled=true`, positive `weight` (default `0.01`) and `temperature` (default
`1.0`); optional `start_step`/exclusive `end_step` bound the active window.
`weight_schedule="constant"` preserves the fixed coefficient. The opt-in
`"linear_decay"` schedule requires `end_step` and scales the coefficient from
one at `start_step` toward zero at `end_step`, adapting the DES-MoE Eq. 4
distillation schedule while leaving Mirai's primary video objective unchanged.
Each router-LoRA student is regularized against the immutable pretrained router
projection on the same tokens using temperature-scaled forward KL. The original
router weights are not duplicated, receive no gradients, and are protected by
an exact SHA-256 topology/content fingerprint in policy checkpoints. The policy
requires a router-inclusive target preset and conflicts with
`adapter.train_router=false`. When composed with `router_stage_schedule`, its
active interval must lie entirely inside the router-adaptation interval.

Built-in `training.policy_options.domain_expert_specialization` is default-off.
Set `enabled=true`, a non-empty `domain_metadata_key`, positive `warmup_steps`
and `min_experts`, `affinity_threshold` in `(0,1]`, `momentum` in `[0,1)`, and
positive `update_interval`. Mixed-domain microbatches are supported after
warmup when every domain has learned affinity: native expert tensors require
`adapter.expert_tensor_lora_backend="activation"`, while compressed experts
require the sorted `persistent` or `torch_grouped` dispatch backend.
Homogeneous batches retain the existing backend-independent path, and different
domains may also share a gradient-accumulation window. Nonzero weight decay is
supported exactly with `optimizer.type="adamw"`; other optimizer types must use
zero decay while this policy is enabled.

## `[optimizer]` — OptimizerConfig

### `type`

- **Type:** str
- **Default:** `"adamw"`
- **Allowed / range:** registry-driven: `adamw`, `foam`, `async_cpu_adamw`, `async_cpu_flash_adamw`, `adamw_foreach`, `adamw_fused`, `adamw_bf16_sr`, `flash_adamw`, `flash_adamw_fused`, `adamw_8bit`, `paged_adamw_8bit`, `prodigy`, `adafactor`, `lion`, `came`, `selected_expert_adamw`, `selected_expert_adamw_4_2bit`, `selected_expert_adam_mini`, `selected_expert_muon`, `selected_expert_adamuon`, `selected_expert_skew_adam`, `selected_expert_mesh_full`, `selected_expert_mesh`, `lora_pro_adamw`, `lora_muon`, `lora_muon_hybrid`, `muon_8bit`, `muon_q4`

Experimental `foam` stores the first moment in parameter dtype and an FP32 mean square per last-axis row (elementwise below rank two). `optimizer.stochastic_rounding` enables stochastic BF16 weight writes. Resume with matching optimizer and shapes. Compare against AdamW on the same adapter run using validation loss, step time and peak memory.

`async_cpu_adamw` and `async_cpu_flash_adamw` are experimental adapter
optimizers with one update of lag. Gradient copies to CPU finish before
dispatch. A single worker updates private weights while the next batch
uses the last published parameters. The first two gradients see the same
weights. A successful subsequent optimizer step publishes the previous
update. Skipped steps leave the pending version intact. Validation,
previews and EMA-free intermediate model snapshots use visible weights.
Resume checkpoints include both versions. Standalone final adapters
include the last update.

The first variant uses FP32 CPU masters and AdamW moments. The second
requires BF16 trainables and uses the FlashAdamW reference with 8-bit
moments and weight correction. Both require stable parameter names.
Disable `training.optimizer_cpu_offload`, EMA, post-hoc EMA, in-backward
updates, separate FP32 router masters, stochastic rounding and policies
with optimizer hooks. Compare
host memory, checkpoint size, time to target loss and held-out quality
with the corresponding synchronous optimizer. Lag can affect convergence.

Experimental `adamw_foreach` and `adamw_fused` explicitly select the native
PyTorch multi-tensor or fused implementation within each learning-rate and
decay group. Both use the existing clipping and accumulation schedule and
require stochastic rounding disabled. Resume with the same optimizer type.
Compare step time, peak memory and the resumed trajectory against `adamw`
on the same adapter selection. Automatic AdamW dispatch may already use
foreach. Fused updates can round differently. Unsupported kernels raise
an error without a fallback.

Optimizer registry ([`optimizer.py`](mirai/core/training/optim/optimizer.py)). All `selected_expert_*` optimizers bind the exact per-parameter expert plan and store state only for selected expert-axis rows. `selected_expert_adamw_4_2bit` implements [SOLO](https://arxiv.org/abs/2505.00347) for adapter fine-tuning: signed DE4 first moments, unsigned logarithmic QEMA2 second moments, 128-value blocks, quantile 0.1, and `betas=(0.8,0.999)`. Packed codes and FP32 block metadata are persistent; each EMA and parameter update uses temporary FP32 tensors. `selected_expert_adam_mini` adapts the official [Adam-mini v1.1.1 MLP partition](https://github.com/zyushun/Adam-mini) to rank-3 grouped experts: the first moment has shape `[selected_experts,out,in]`, while the second moment has shape `[selected_experts,out,1]`, giving one adaptive rate per expert/output neuron. The exact selection, partition, and stochastic-write policy are checkpoint-bound. `selected_expert_muon` applies the RMS-aligned polar update from [Moonlight](https://arxiv.org/abs/2502.16982) independently to every selected `[out,in]` expert matrix. `selected_expert_adamuon` implements [AdaMuon](https://arxiv.org/abs/2507.11005): `sign` stabilization before the polar operator, an uncorrected element-wise second moment of the orthogonal direction, and per-matrix RMS alignment. Both require rank-3 dense grouped-expert tensors and retain FP32 compact state; they never flatten the expert axis into the matrix geometry. `lora_pro_adamw` applies [LoRA-Pro](https://arxiv.org/abs/2407.18242) Equations 33–34 and Algorithm 2 to dense and grouped-expert LoRA factors. It requires `adapter.type="lora"`, zero weight decay, equal A/B learning rates, optimizer CPU offload disabled, and fixed unmasked factor pairs; DoRA, LoRA-FA, LoRA dropout, scalar/timestep rank schedules, sparse expert selection, condenser factors, and any other unpaired trainable parameters are rejected. Its FP32 first and second moments each have the shape of the equivalent full target weight, including the expert axis, so state memory is `2 × number_of_equivalent_weight_elements × 4` bytes rather than LoRA-sized. `lora_muon` implements [LoRA-Muon](https://arxiv.org/abs/2606.12921) Algorithm 1 for the actual scaled low-rank weight. Polar-Express matrix-sign and inverse-root Newton–Schulz passes update dense and grouped-expert pairs with one FP32 first moment per factor. Standard zero-B LoRA uses the finite one-sided boundary update until both factors are full rank. LoRA-Muon accepts the same fixed, complete, unmasked standard-LoRA surface as LoRA-Pro and rejects unpaired trainables, DoRA, LoRA-FA, factor/rank masks, sparse expert selection, condenser factors, and optimizer CPU offload. Post-hoc sparse export remains supported by both optimizers.

`selected_expert_skew_adam` and `selected_expert_mesh_full` are experimental, default-off alternatives for direct selected-expert training. [SkewAdam](https://arxiv.org/abs/2607.19058) keeps FP32 factored second moments per expert; scalar and vector experts use exact second moments. Matrix factors use the last two axes, with earlier axes treated as independent matrix batches. With `adapter.selected_expert_mixed_roles=true`, backbone uses a full FP32 first moment and a factored second moment, and router parameters use an exact second moment without decay. `selected_expert_mesh_full` implements the expert update from the [MESH-Full diagnostic](https://arxiv.org/abs/2608.04407) with a checkpointed FP32 momentum tensor, five Sinkhorn rounds and scale 10; its other roles use the SkewAdam policy. MESH-Full does not implement hidden-buffer momentum. Both optimizers associate state and step counts with physical expert rows. A zero gradient row is treated as inactive because a dense gradient does not distinguish an unrouted expert from an exactly zero routed gradient. Exact selected-expert plans, parameter names and roles are checkpoint-bound. Gradient CPU offload and in-backward updates are unsupported. Compare a representative video-training run against `selected_expert_adamw`, including latency, peak VRAM, host RAM and optimizer-state bytes, before use.

`selected_expert_mesh` is the experimental hidden-buffer version of [MESH](https://arxiv.org/abs/2608.04407), using `H = beta1 * H + G` before Sinkhorn and the same non-expert roles as SkewAdam. The native trainer prepares the previous selected-row buffer immediately before backward and stashes the resulting active rows after a successful update. An absent tensor or exactly-zero raw selected row does not advance, matching Mirai's MESH-Full row policy; this differs from applying the recurrence to all expert rows. The gradient-buffer dtype matches the parameter: BF16 rounds the decayed buffer and accumulation in BF16, whereas MESH-Full stores FP32 momentum. Checkpoints bind the hidden rows, dtype and selection separately from optimizer tensor state. Run summaries report `hidden_gradient_buffer_tensor_bytes` separately from `optimizer_state_tensor_bytes`; transient dense gradient slots and total peak memory also need measurement. Global and per-parameter norm telemetry uses raw gradients including unselected rows.

A bounded synthetic mixed-role fit exercises hidden MESH, SkewAdam, and a
selected-expert AdamW baseline with ordinary AdamW for backbone and router.
Run the CPU contract with `python -m pytest mirai/core/training/optim/contracts/selected_expert_mesh.py -k synthetic_mixed_role_fit -q -s`.
On a dedicated CUDA GPU, set `MIRAI_RUN_MESH_MIXED_GPU=1` and run the
corresponding `selected_expert_mesh_gpu.py` contract on exact SM80, SM90 or
SM120. The probe prints loss, optimizer state, hidden momentum, ordinary
gradient tensor bytes, and CUDA peak allocated bytes; its seeded workload is
shared. Its learning rates are 0.0005 for MESH and 0.003 for SkewAdam and
the AdamW baseline, matching the existing MESH-Full and SkewAdam fit settings.
CUDA peak includes the workload and checkpoint save. Representative video
training quality and memory require a separate measurement.

Hidden MESH requires `training.gradient_accumulation=1`, `training.max_grad_norm=inf`, resident weights and gradients, and no optimizer/gradient/trainable-parameter offload, activation offload/compression, checkpointing, token chunking, compilation, router FP32 master, FP4 recipe, in-backward updates, enabled training policies or distributed execution. The native loop does not apply loss scaling. Compare FP32 updates and checkpoint replay with MESH-Full, then evaluate the same selected-expert plan against `selected_expert_adamw` on representative video training, measuring latency, peak VRAM, host RAM and both state byte counts; no quality or memory saving is established.

```toml
[adapter]
type = "selected_expert"

[optimizer]
type = "selected_expert_mesh"
selected_expert_ids = [0]
weight_decay_filter = "none"

[training]
gradient_accumulation = 1
gradient_checkpointing = "off"
max_grad_norm = inf
```

`adamw_bf16_sr`, `flash_adamw`, and `flash_adamw_fused` are experimental, explicit alternatives for contiguous BF16 trainables; they require optimizer CPU offload disabled and reject FP32 or non-contiguous trainables. `adamw_bf16_sr` uses BF16 moments, nearest-even first-moment writes, and Philox stochastic writes for the second moment and weights. Its counters derive from the stable parameter name, element offset, and logical step, and its checkpoint binds parameter names. No RNG state is needed. CUDA uses grouped Triton updates for up to 256 tensors per launch; `defer_grad_scale` and `skip_next_step_if` accept device scalars consumed by the next step. A skipped CUDA launch conservatively increments parameter version counters to protect caches without synchronizing the device.

`flash_adamw` is the PyTorch reference for grouped 8-bit moments and a BF16 weight with one signed correction byte. It uses 32-element groups, with FP16 scales in addition to the approximately five bytes per parameter for the weight, correction, and moments. `flash_adamw_fused` uses the optional `flashoptim==0.1.4` backend (`pip install flashoptim==0.1.4`) on Linux CUDA and does not fall back silently. Both use LR-scaled decoupled weight decay and the compressed BF16 FlashOptim 0.1.4 checkpoint tensor format; the reference does not import uncompressed or ordinary AdamW optimizer states. Device skip and deferred scaling are unsupported. Selection and backend are part of optimizer resume identity. Evaluate these modes with the optimizer contracts and a representative BF16 adapter-training A/B run before relying on them.

Run the CUDA optimizer probes on a dedicated CUDA GPU: `MIRAI_RUN_OPTIMIZER_GPU=1 python -m pytest mirai/core/training/optim/contracts/flash_adamw_gpu.py -q`. The FlashOptim probe requires the optional backend to be installed.

### `lr`

- **Type:** float
- **Default:** `1e-3`
- **Allowed / range:** >0

Learning rate ([`optimizer.py`](mirai/core/training/optim/optimizer.py), [`scheduler.py`](mirai/core/training/optim/scheduler.py)).

### `weight_decay`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** >=0

Weight decay ([`optimizer.py`](mirai/core/training/optim/optimizer.py)).

### `moe_weight_decay`

Optional finite nonnegative float. Overrides `weight_decay` for MoE parameter
groups. When omitted, routed experts using `adamw_8bit_sr` use
`weight_decay * model.params.experts_per_token / model.params.num_experts`.
Other optimizers inherit the global weight decay. Decay exemptions still apply.

### `weight_decay_filter`

- **Type:** str
- **Default:** `"lora_b_bias"`
- **Allowed / range:** `none`, `lora_b_bias`, `router_aware` ([`optimizer.py`](mirai/core/training/optim/optimizer.py))

Which params skip weight decay ([`optimizer.py`](mirai/core/training/optim/optimizer.py)). `router_aware` extends `lora_b_bias` by also exempting sparse-MoE router parameters, whose decay flattens the routing distribution carried by the frozen checkpoint.

### `loraplus_lr_ratio`

- **Type:** float
- **Default:** `1.0`
- **Allowed / range:** >0; 1.0 = off

LoRA+ B/A LR ratio ([`optimizer.py`](mirai/core/training/optim/optimizer.py)).

### `prodigy_beta3`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** `0` or `(0, 1)`

Prodigy distance-estimator EMA coefficient; `0` selects `sqrt(beta2)`.

### `prodigy_decouple`

- **Type:** bool
- **Default:** `True`
- **Allowed / range:** —

Use decoupled AdamW-style weight decay in Prodigy.

### `prodigy_use_bias_correction`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Apply Adam bias correction to the Prodigy step scale.

### `prodigy_safeguard_warmup`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Exclude external learning-rate warmup from the denominator of the Prodigy distance estimate.

### `prodigy_d0`

- **Type:** float
- **Default:** `1e-6`
- **Allowed / range:** finite `> 0`

Initial Prodigy distance estimate.

### `prodigy_d_coef`

- **Type:** float
- **Default:** `1.0`
- **Allowed / range:** finite `> 0`

Multiplier applied to the estimated distance.

### `prodigy_growth_rate`

- **Type:** float
- **Default:** `inf`
- **Allowed / range:** `>= 1`

Per-step upper bound on multiplicative growth of the distance estimate; `inf` is unbounded.

### `prodigy_slice_p`

- **Type:** int
- **Default:** `1`
- **Allowed / range:** `>= 1`

Compute distance statistics from every Nth flattened parameter element; `1` is exact.

### `lora_pro_damping`

- **Type:** float
- **Default:** `1e-8`
- **Allowed / range:** finite and >0; used only by `lora_pro_adamw`

Positive FP32 stabilization added to LoRA-Pro Gram inverses and used as the Sylvester denominator floor ([`lora_pro.py`](mirai/core/training/optim/lora_pro.py)). It does not enable LoRA-Pro by itself.

### `muon_state_quantization`

- **Type:** string
- **Default:** `"none"`
- **Allowed / range:** `"none"`, `"int8"`, `"int4"`

Momentum storage for `muon_8bit` and `muon_q4`. The default selects the optimizer’s native precision, int8 and packed int4 respectively. Explicit precision must match. Other optimizers require `"none"`. Each 128-element block has one FP32 scale. Scalars and vectors use FP32 momentum.

### `muon_momentum`

- **Type:** float
- **Default:** `0.95`
- **Allowed / range:** finite, `[0,1)`; used by Muon-family optimizers

Momentum coefficient. `lora_muon` applies an EMA independently to the two factor gradients. Selected-expert Muon/AdaMuon use the published `M ← βM + G` recurrence for every selected expert matrix.

### `muon_nesterov`

- **Type:** bool
- **Default:** `True`
- **Allowed / range:** selected-expert Muon/AdaMuon

Use the source implementations' Nesterov direction `G + βM` after updating momentum. `False` follows AdaMuon Algorithm 1 directly.

### `muon_ns_steps`

- **Type:** int
- **Default:** `5`
- **Allowed / range:** `>=1`; selected-expert Muon/AdaMuon

Number of quintic Newton–Schulz polar iterations. The optimized path runs each selected expert matrix independently.

### `muon_eps`

- **Type:** float
- **Default:** `1e-8`
- **Allowed / range:** finite, `>0`; selected-expert Muon/AdaMuon

AdaMuon denominator and RMS-normalization floor. It is retained as optimizer policy for both selected-expert variants.

### `muon_rms_target`

- **Type:** float
- **Default:** `0.2`
- **Allowed / range:** finite, `>0`; selected-expert Muon/AdaMuon

Target element-wise RMS of each matrix update. `0.2` is the Moonlight/AdaMuon alignment used to share Adam-style learning-rate schedules.

### `lora_muon_gauge_rebalance_interval`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `>=0`; `0` disables

Apply LoRA-Muon Appendix B.1 scalar gauge rebalancing every N optimizer steps. Rebalancing preserves the composed low-rank weight and transports both first moments by the reciprocal gauge action.

### `lora_muon_gauge_rebalance_alpha`

- **Type:** float
- **Default:** `1.0`
- **Allowed / range:** finite, `(0,1]`

Damping exponent for optional scalar gauge rebalancing. It is checkpoint-bound even when the interval is zero so resume cannot silently change the optimizer policy.

### `router_lr_scale`

- **Type:** float
- **Default:** `1.0`
- **Allowed / range:** finite, `> 0`

Learning-rate multiplier applied to MoE router parameters (including `PerftEAdapter.router_weight` and sparse-MoE gate/router weights). Used by `lora_muon_hybrid` and standard parameter-group builders to keep router updates slower than adapter updates without altering non-router learning rates.

### `stochastic_rounding`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** `adamw`, `foam`, paired-LoRA optimizers, or any `selected_expert_*` optimizer; incompatible with `training.optimizer_cpu_offload=true`

Stochastically round BF16 parameter updates without persistent FP32 master weights. Standard AdamW, native-state selected-expert AdamW, and selected-expert Adam-mini retain BF16 moments and stochastically round their bounded FP32 EMA updates back to BF16 so sub-ULP moment changes do not deterministically stall. The SOLO 4/2-bit variant retains packed low-bit moments and uses this switch only for the final BF16 parameter write. LoRA-Pro, LoRA-Muon, selected-expert Muon, and selected-expert AdaMuon retain geometric moments in FP32 and apply stochastic rounding only when writing updated parameters. The global torch RNG is required checkpoint state so stochastic writes continue deterministically after restore.

### `allow_fallback`

- **Type:** bool
- **Default:** `True`
- **Allowed / range:** —

Allow fallback to adamw when the requested impl is unavailable ([`optimizer.py`](mirai/core/training/optim/optimizer.py)).

### `scheduler`

- **Type:** str
- **Default:** `"constant"`
- **Allowed / range:** registry-driven: `constant`, `linear`, `cosine`, `cosine_with_restarts`, `polynomial`, `rex`

LR scheduler ([`scheduler.py`](mirai/core/training/optim/scheduler.py)).

### `scheduler_num_cycles`

- **Type:** float
- **Default:** `1.0`
- **Allowed / range:** —

Cosine-restart cycles ([`scheduler.py`](mirai/core/training/optim/scheduler.py)).

### `scheduler_power`

- **Type:** float
- **Default:** `1.0`
- **Allowed / range:** —

Polynomial power ([`scheduler.py`](mirai/core/training/optim/scheduler.py)).

### `min_lr_ratio`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** in [0, 1)

Floor LR ratio ([`scheduler.py`](mirai/core/training/optim/scheduler.py)).

### `zenflow_async_offload`

- **Type:** bool
- **Default:** `false`

Enable gradient-priority AdamW with asynchronous cold updates. Incompatible with other asynchronous optimizers and in-backward updates. Strict on resume.

### `zenflow_hot_expert_fraction`

- **Type:** float
- **Default:** `0.2`

Fraction of expert groups updated synchronously in (0, 1].

### `zenflow_cold_update_interval`

- **Type:** int
- **Default:** `2`

Positive number of optimizer steps between cold AdamW updates. Pending gradients persist across checkpoints.

### `in_backward_expert_step`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** `True` only with a selected-expert optimizer and the constraints below

Experimental Sonar-MoE whole-tensor post-accumulation updates release each expert gradient during backward while retaining the optimizer's selected-row mapping, state and outer learning-rate scheduler ([Sonar-MoE](https://arxiv.org/abs/2611.03577)). Set `training.gradient_accumulation = 1`, `training.max_grad_norm = inf` (TOML), `training.gradient_checkpointing = "off"`, `training.moe_token_chunk_size = 0`, and `training.compile = false`. Weights must be resident with block swapping, CPU optimizer/gradient/trainable-parameter offload, activation offload/compression, stochastic rounding, and active training policies disabled. The option rejects global clipping because expert gradients are released before its global norm is known. Reentrant or Python custom autograd nodes, CUDA graph capture, shared model storage, and saved expert-storage aliases without an expert-gradient dependency are rejected. A non-finite loss is handled before backward as usual; if a non-finite gradient or another failure occurs after any update, the step is poisoned and cannot be skipped or checkpointed; resume from a prior checkpoint in a new session.

Example additions to a resident LingBot training config:

```toml
[model]
attention_backend = "auto"

[model.params]
moe_expert_backend = "loop"

[training]
gradient_accumulation = 1
gradient_checkpointing = "off"
max_grad_norm = inf

[adapter]
type = "selected_expert"

[optimizer]
type = "selected_expert_adamw"
selected_expert_ids = [0]
in_backward_expert_step = true

[memory]
moe_routed_gemm = "disabled"
weight_residency_strategy = "disabled"
```

One candidate provider configuration uses `model.attention_backend = "auto"` (SDPA), `model.params.moe_expert_backend = "loop"`, `memory.moe_routed_gemm = "disabled"`, and dense resident expert weights; other graph operations are checked at runtime. CPU contract tests cover parity and state. On a dedicated CUDA GPU, run `MIRAI_RUN_SONAR_GPU_PEAK=1 python -m pytest mirai/core/training/optim/contracts/in_backward_experts.py -k cuda_peak -q` to compare steady-state incremental peak allocation against the deferred optimizer path. This feature is experimental and disabled by default.

### `selected_expert_ids`

- **Type:** list[int]
- **Default:** `[]`
- **Allowed / range:** unique non-negative integers below `model.params.num_experts`

Manual expert set applied to every MoE layer by the selected-expert optimizer. Required when `adapter.type="selected_expert"` and `adapter.expert_selection="all"`; must remain empty for automatic ESFT selection.

## `[adapter]` — AdapterConfig

### `type`

- **Type:** str
- **Default:** `"lora"`
- **Allowed / range:** `lora`, `sparse_delta`, `selected_expert`

Training mode. `sparse_delta` trains a fixed-support high-rank delta; `selected_expert` directly updates dense grouped-expert rows and requires a `selected_expert_*` optimizer.

### `target_preset`

- **Type:** str
- **Default:** `"attn_only"`
- **Allowed / range:** e.g. `attn_router_routed_experts`

Which module groups get adapters ([`adapters.py`](mirai/core/training/adapters.py), [`lora.py`](mirai/core/models/adapters/lora.py)).

### `rank`

- **Type:** int
- **Default:** `16`
- **Allowed / range:** >=1

LoRA rank ([`lora.py`](mirai/core/models/adapters/lora.py)).

### `alpha`

- **Type:** float
- **Default:** `16.0`
- **Allowed / range:** >0

LoRA alpha ([`lora.py`](mirai/core/models/adapters/lora.py)).

### `rank_pattern`

- **Type:** table{str:int}
- **Default:** `{}`
- **Allowed / range:** non-empty glob keys, values >0; every pattern must match exactly and targets may not match multiple patterns

Static target-level rank overrides, resolved against provider-declared concrete linear and expert-tensor targets before injection ([`lora_allocation.py`](mirai/core/models/adapters/lora_allocation.py)).

### `alpha_pattern`

- **Type:** table{str:float}
- **Default:** `{}`
- **Allowed / range:** non-empty glob keys, finite values >0; every pattern must match exactly and targets may not match multiple patterns

Static target-level alpha overrides ([`lora_allocation.py`](mirai/core/models/adapters/lora_allocation.py)).

### `rank_budget`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** >=0; `0` disables; otherwise sum of resolved target ranks must not exceed it

Hard allocation ceiling. It rejects over-budget plans; it does not silently renormalize ranks ([`lora_allocation.py`](mirai/core/models/adapters/lora_allocation.py)).

### `adaptive_rank_plan_path`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** empty disables; otherwise a schema-v1 JSON plan

Loads a lineage-bound, content-addressed fixed-budget rank plan before LoRA injection. The plan must cover the provider's exact target topology; dataset/model/config lineage is verified before optimizer construction. It cannot be combined with `rank_pattern`. Build the artifact with [`scripts/tools/calibrate_adaptive_lora_ranks.py`](scripts/tools/calibrate_adaptive_lora_ranks.py); the configured path must already equal the requested output so config-file lineage remains stable.

### `use_rslora`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Opt-in rank-stabilized LoRA scaling `alpha/sqrt(rank)` instead of `alpha/rank`. The rule is recorded in Mirai adapter state and export metadata; mismatched checkpoint loads fail ([`lora_allocation.py`](mirai/core/models/adapters/lora_allocation.py), [`lora.py`](mirai/core/models/adapters/lora.py)).

### `use_dora`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** requires `type="lora"`, an approving model provider, unpacked weights, and `expert_tensor_lora_backend="weight_space"`

Enables [DoRA](https://arxiv.org/abs/2402.09353): LoRA represents the direction `W + sBA`, while a trainable output-channel vector represents its magnitude. Mirai evaluates the normalization in FP32 and applies runtime adapter scaling to the complete decomposed update, so scale zero restores the frozen base exactly. Dense linear and grouped expert weight-space targets are supported. Packed/compressed bases, activation-space expert execution, LoRA-FA, rank/timestep masks, sparse expert selection, condenser adapters, LoftQ, LoRA-GA, and GoRA are rejected explicitly. Native state uses `*.dora_magnitude`; Kohya `*.dora_scale` and Diffusers/PEFT `*.lora_magnitude_vector.weight` round-trip through the adapter loader ([`dora.py`](mirai/core/models/adapters/dora.py), [`lora.py`](mirai/core/models/adapters/lora.py)).

### `pact_nvfp4_dataflow`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** resident, aligned NVFP4 `compressed_weights` experts with LoRA and direct token-choice SiLU/SwiGLU7 execution

Enables the experimental [PACT](https://arxiv.org/abs/2610.25048) expert reference: each frozen projection uses packed NVFP4 inputs and forward weights; the BF16 adapter branch consumes the reconstructed input. Gate/up forward nonlinearities consume their original BF16 values, while backward stores NVFP4 copies and bit-packed clamp-branch masks. Input gradients use a separately requantized transposed layout and quantized output gradients, so they approximate the adjoint of the forward weights. The route requires both projection dimensions to be divisible by 16, resident expert weights, deterministic adapters and default expert dispatch/GEMM settings. It rejects competing expert modes, dropout, masks, condenser, DoRA, LoRA-FA, activation hooks and `training.compile`. MAGI-2 and Agnes do not currently bind this route. SM120 native matmul requires a compatible PyTorch block-scaled CUDA operator; other CUDA hardware fails closed. CPU execution is a portable numerical reference.

The forward activation cache is limited to 64 MiB per invocation. Cached transposed weights are limited to 256 MiB **per expert owner/layer**, not globally; across `N` active owners the aggregate cache capacity is `N × 256 MiB`, excluding packed forward weights and tensors retained by in-flight autograd. `pact_cache_residency(model)` reports aggregate resident and capacity bytes. Cached layouts are invalidated on source changes, device moves, or the next direct forward after disabling this option. RMSNorm reuse is available as an explicit operator but is not connected across attention and MLP providers; it requires finite nonzero frozen affine weights. In LingBot, `LingBotVideoBlock.forward` applies `norm1` to the attention input, adds the attention residual, then applies `norm2` to the distinct router/MLP input before the sparse MoE; the PACT expert route receives those already-normalized and modulated rows. This route supports LoRA on selected routed experts, not `adapter.type="selected_expert"`.

Offline `calibrate_pact_gptq` fits E2M1 codes and E4M3 scales using Hessian statistics from reconstructed NVFP4 activations; `PactCalibrationArtifact` validates source and calibration fingerprints, and `install_pact_gptq_experts` loads a complete per-expert set into the packed owner. Calibration data and Hessians are not stored. Quantized-reference FP32 checks use `rtol=1e-5, atol=1e-5`; the SM120 BF16 probe uses `rtol=0.03, atol=0.125`. A seeded linear fixture checks normalized L2 error below `0.65` for output and gradients versus dense weights and activations; that fixture bound is not a general accuracy guarantee. Compare loss, trainable gradients, peak VRAM, step time, and held-out task quality on the intended model before relying on this experimental path.

For offline calibration, prepare a local safetensors file with one frozen
projection `[out_features, in_features]` and its matching captured activation
rows `[samples, in_features]`. Both tensors must be nonempty, finite floating
point; both weight dimensions must be multiples of 16, `in_features` must be at
most 4096, and the number of rows must be at most 16384. The captured rows must
have nonzero input energy. The tool runs on CPU using the standard PACT recipe;
its Hessian has `in_features × in_features` elements.

For a resident `CompressedGroupedExperts` owner, capture actual inputs for one
expert and projection with the explicit Python context below. Provide the
original dense matrix for the selected expert and projection used to create
the target packed weights; the collector checks its shape and finiteness, but
cannot verify that provenance from lossy packed weights. The matrix is copied
without changing dtype so the resulting source fingerprint refers to that
provided matrix. Keep the owner weights and adapters fixed throughout capture.

```python
import torch
from mirai.core.models.compressed_weights.quantization.pact_capture import PactExpertActivationCapture

capture = PactExpertActivationCapture(
    owner, expert=0, projection="w1", source_weight=original_dense_w1_expert_0,
    max_rows=4096,
)
with torch.no_grad(), capture:
    for tokens, scores, indices in routed_calibration_batches:
        owner.run_direct_routed(tokens, scores, indices)
capture.export("expert-0.safetensors")
```

The supported capture route is resident, unaliased direct token-choice
execution with `active_dequant` or a one-expert dequantization chunk, standard
expert autograd, and the automatic reference GEMM. Provider-backed, streamed,
rotated, masked, fused, batched and other routes are rejected while capturing.
Each assignment contributes a row, including duplicate assignments of a token
to the same expert; the first `max_rows` are retained across calls. Gate and up
capture their actual routed token inputs; down captures the post-activation
intermediate, including any active expert adapter effects. The context detaches
even on failure; an exception leaving the context, rejected route, detected
versioned owner-tensor change, zero-energy or empty sample prevents export.
Other expert owners or computation that never calls the selected owner are
outside this context's observation. Export persists the dense source weight and
activation rows under `weight` and `activations`, refuses an existing output,
and requires a filesystem supporting hard links. Select the direct route in the
model's runtime before collecting representative calibration batches.

For example, calibrate the saved file with the default keys:

```bash
python scripts/tools/calibrate_pact_gptq.py --input expert-0.safetensors \
  --output expert-0-w1.pt
```

Files with custom tensor names are also accepted:

```bash
python scripts/tools/calibrate_pact_gptq.py --input expert-0.safetensors \
  --weight-key block.2.experts.0.w1 --activations-key block.2.experts.0.rows \
  --output expert-0-w1.pt
```

The keys default to `weight` and `activations`; `--damping-fraction` defaults to
`0.01` and must be positive and finite. Each invocation saves one projection as
the versioned `PactCalibrationArtifact.to_state()` dictionary. The output must
not already exist. Publication uses a hard link to a completed temporary file in
the output directory, so the filesystem must support hard links. Input tensors
and Hessians are not included in the output.

Load the saved state with `weights_only=True` and compute the expected
fingerprints from the independently retained source weight and calibration
rows. Collect one artifact per expert in the target owner's expert order before
installation; all must match the target projection shape and scale recipe. For
example, given an existing NVFP4 `CompressedGroupedExperts` instance `owner`
and its target `device`:

```python
import torch
from safetensors import safe_open
from mirai.core.models.compressed_weights.quantization.pact_gptq import (
    PactCalibrationArtifact, install_pact_gptq_experts, pact_calibration_fingerprint,
)

# Include one entry for every expert in owner, in expert order.
inputs = [("expert-0.safetensors", "expert-0-w1.pt",
           "block.2.experts.0.w1", "block.2.experts.0.rows")]
artifacts, source_digests, calibration_digests = [], [], []
for capture, result, weight_key, rows_key in inputs:
    with safe_open(capture, framework="pt", device="cpu") as tensors:
        source = pact_calibration_fingerprint(tensors.get_tensor(weight_key))
        calibration = pact_calibration_fingerprint(tensors.get_tensor(rows_key))
    state = torch.load(result, map_location="cpu", weights_only=True)
    artifacts.append(PactCalibrationArtifact.from_state(
        state, expected_source_digest=source, expected_calibration_digest=calibration,
    ))
    source_digests.append(source)
    calibration_digests.append(calibration)
install_pact_gptq_experts(
    owner, "w1", tuple(artifacts), source_digests=tuple(source_digests),
    calibration_digests=tuple(calibration_digests), device=device,
)
```

Installation is an explicit Python operation on the packed owner; enabling the
PACT config does not automatically load these files. The CLI persistence and
lineage contract is `python -m pytest mirai/core/models/adapters/contracts/pact_gptq_cli.py -q`.

### `pact_nvfp4_compiled_backward`

- **Type / default:** bool / `false`
- **Allowed / range:** `false`, `true`; requires `adapter.pact_nvfp4_dataflow=true`

Experimental opt-in TorchInductor graph for NVFP4 gate/up decode, original clamp-mask reconstruction, and the FP32 nonlinear derivative. It accepts nonempty, contiguous 2-D FP32 or BF16 gate/up tensors on SM120 CUDA with `torch.compile` and Triton available. It retains the PACT packed state and casts output gradients to the input dtype. This local compilation is separate from `training.compile`, which remains unsupported with PACT. Compilation failures, unsupported inputs, and a process configured with `torch._dynamo.config.suppress_errors=true` raise rather than falling back to eager execution. The compiled callable is cached per activation and requests dynamic shapes; PyTorch may still specialize or recompile for routed row counts, strides, dtypes, devices, and widths, and cache limits can cause failure. Compilation and workspace costs are workload-dependent. Compare the reference and candidate on the target model; no performance improvement is assumed.

For an otherwise compatible PACT training configuration:

```toml
[adapter]
pact_nvfp4_dataflow = true
pact_nvfp4_compiled_backward = true
```

The CPU oracle and gradient contracts are `python -m pytest mirai/core/models/adapters/contracts/pact_nvfp4.py -q`. On an exclusive SM120 GPU with the supported PyTorch NVFP4 operator, run `python -m pytest mirai/core/models/adapters/contracts/pact_nvfp4_gpu.py -k compiled_nonlinear -q -s` to compare output, loss, input/adapter gradients, warmed step latency and peak CUDA allocation. Also compare held-out task quality and host-memory cost for the intended workload.

### `init_from`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** —

Initialize adapter from a checkpoint ([`session_components.py`](mirai/core/training/lifecycle/session_components.py)).

### `rank_dropout`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** in [0, 1]

Existing stochastic adapter dropout. Dense and active-expert hosts apply it to adapter inputs; the weight-space expert-tensor host applies elementwise dropout to A. It is not structured rank-channel dropout ([`lora.py`](mirai/core/models/adapters/lora.py)).

### `lora_parameter_dropout`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** finite, in [0, 1); incompatible with `use_lora_fa=true`

Structured LoRA parameter dropout from Equation 2 of [LoRA Dropout](https://arxiv.org/abs/2404.09610): independently masks input-feature columns of A and output-feature rows of B during training, without inverted-dropout rescaling or rank-axis masking. Evaluation and `0.0` preserve the original factors and consume no RNG. Applies to dense, weight-space expert-tensor, activation-space expert-tensor, and compressed active-expert LoRA hosts; shared condenser factors are intentionally unchanged ([`lora_parameter_dropout.py`](mirai/core/models/adapters/lora_parameter_dropout.py)).

### `posthoc_rank_compression`

- **Type:** str
- **Default:** `"off"`
- **Allowed / range:** `off`, `para`; `para` requires `type="lora"`

Arms the offline [PARA](https://arxiv.org/abs/2604.27796) adapter transform in [`scripts/tools/compress_adapter_para.py`](scripts/tools/compress_adapter_para.py); it never changes training by itself. PARA computes each trained `B @ A` spectrum in the rank-width QR subspace, applies one global rank-budget or retained-energy threshold across every dense and per-expert LoRA matrix, and writes a lineage-bound ragged safetensors artifact. Loading that artifact reconstructs zero-padded runtime factors at each grouped tensor's maximum retained expert rank while preserving the original effective LoRA/rsLoRA scale; zero-rank units remain exact zero updates ([`para.py`](mirai/core/models/adapters/para.py)).

### `rank_schedule_start`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** >=0

Rank-schedule start step ([`training_step_pre.py`](mirai/core/training/lifecycle/training_step_pre.py)).

### `rank_schedule_end`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** >=0 and >= start

Rank-schedule end step ([`training_step_pre.py`](mirai/core/training/lifecycle/training_step_pre.py)).

### `rank_schedule_min_scale`

- **Type:** float
- **Default:** `1.0`
- **Allowed / range:** in (0, 1]; 1.0 = off

Min rank scale ([`training_step_pre.py`](mirai/core/training/lifecycle/training_step_pre.py)).

### `lr_multipliers`

- **Type:** table{str:float}
- **Default:** `{}`
- **Allowed / range:** must be a table

Per-group LR multipliers ([`optimizer.py`](mirai/core/training/optim/optimizer.py)). Recognized groups: `cross_attn`, `self_attn`, `router`, `ffn`, `temporal`, `other`; the first match on the parameter path wins. Router parameters are nested under the ffn path, so `router` is matched before `ffn` and falls back to the `ffn` value when unset.

### `expert_selection`

- **Type:** str
- **Default:** `"all"`
- **Allowed / range:** `all`, `routing_topk`, `moe_sieve`, `esft_gate`, `esft_token`

Selection policy. `routing_topk` is MoE-Sieve masking for routed-expert LoRA and requires a supported quantized expert format. `esft_gate` and `esft_token` build a per-layer expert-update plan from downstream routing affinity before optimizer construction. They require either direct `type="selected_expert"` tuning or a model-family provider that explicitly supports ESFT with `type="lora"` and the configured target preset.

Experimental `moe_sieve` uses forward-only calibration before the first optimizer step on packed MAGI-2 Preview LoRA with `target_preset="attn_router_routed_experts"`. It enables sparse expert export and compacts factors to the hottest rows per layer, breaking ties by lower ID. Cold experts still run their base projections. Resume restores selected IDs before optimizer binding. Compare held-out loss, optimizer bytes and step latency with `all`.

### `sieve_warmup_steps`

- **Type:** int
- **Default:** `8`
- **Allowed / range:** positive integer

Number of calibration batches for `moe_sieve`. Counts remain on device until selection.

### `expert_topk_fraction`

- **Type:** float
- **Default:** `0.25`
- **Allowed / range:** in (0, 1] when `routing_topk` or `moe_sieve`

Fraction of experts kept after routing calibration.

### `expert_calibration_steps`

- **Type:** int
- **Default:** `8`
- **Allowed / range:** >=1 when `routing_topk`

Routing-calibration steps.

### `esft_selection_mass`

- **Type:** float
- **Default:** `0.2`
- **Allowed / range:** finite, in `(0, 1]`

ESFT Equation 8 threshold `p`. Each layer selects the smallest stable top-score prefix whose normalized cumulative relevance reaches this mass.

### `esft_calibration_samples`

- **Type:** int
- **Default:** `32`
- **Allowed / range:** `>= 1`

Minimum number of deterministic downstream samples used by the pre-optimizer ESFT pass. The final batch may make the observed count slightly larger.

### `perft_e_enabled`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** requires `type="lora"`

Attach the opt-in parallel low-rank expert adapter path where a model-family
provider implements it. `False` leaves the adapter absent and preserves the
reference forward exactly.

### `perft_e_experts`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `>= 0`; `>= 1` when `perft_e_enabled=true`

Number of adapter-owned parallel experts.

### `perft_e_top_k`

- **Type:** int
- **Default:** `1`
- **Allowed / range:** `>= 1`; `<= perft_e_experts` when enabled

Number of parallel experts selected per token by the adapter-owned router.

### `perft_e_rank`

- **Type:** int
- **Default:** `16`
- **Allowed / range:** `>= 1`

Rank of every parallel expert's low-rank projection.

### `ladder_side_enabled`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** `true` / `false`

Attach the opt-in Ladder-Side Tuning (LST) side network on MAGI-2, LingBot, Agnes, or trainable Vidu-S3 operations. In `standalone` mode gradients flow strictly through the side branch without backpropagating through the frozen transformer trunk; `combined` mode retains base adapter gradients. See [`ladder_side.py`](mirai/core/moe/adaptation/ladder_side.py).

### `ladder_side_mode`

- **Type:** str
- **Default:** `"standalone"`
- **Allowed / range:** `standalone`, `combined`

Execution mode for the attached ladder side network (`standalone` trains only the side network under `no_grad` trunk; `combined` runs it alongside base adapters). See [`ladder_side.py`](mirai/core/moe/adaptation/ladder_side.py).

### `ladder_side_dim`

- **Type:** int
- **Default:** `256`
- **Allowed / range:** `>= 1`

Hidden width of the ladder side network projection blocks. See [`ladder_side.py`](mirai/core/moe/adaptation/ladder_side.py).

### `ladder_side_stride`

- **Type:** int
- **Default:** `1`
- **Allowed / range:** `>= 1`

Layer sampling stride determining which frozen transformer blocks feed taps into the side network. See [`ladder_side.py`](mirai/core/moe/adaptation/ladder_side.py).

### `ladder_side_dropout`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** `0.0` to `< 1.0`

Dropout probability inside the ladder side network blocks. See [`ladder_side.py`](mirai/core/moe/adaptation/ladder_side.py).

### `sparse_expert_export`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Compact sparse-expert adapter export (Mirai-native; not kohya/ComfyUI-portable without expansion) ([`adapters.py`](mirai/core/training/adapters.py), [`lora.py`](mirai/core/models/adapters/lora.py)).

### `sparse_delta_density`

- **Type:** float
- **Default:** `0.01`
- **Allowed / range:** in (0, 1]

Fraction of each matched dense projection exposed as trainable fixed-support high-rank delta values.

### `sparse_delta_selection`

- **Type:** str
- **Default:** `"magnitude"`
- **Allowed / range:** `magnitude`, `random`

Immutable support selection stored with the sparse-delta artifact.

### `timestep_rank_schedule`

- **Type:** str
- **Default:** `"none"`
- **Allowed / range:** `none`, `tlora`, `tc_gate` ([`schema.py`](mirai/config/schema.py), rc)

Rank-axis timestep modulation. `tlora` = T-LoRA timestep-dependent rank masking (arXiv 2507.05964): at high post-shift noise only a low-rank prefix is active, growing linearly to full rank at sigma 0; masked ranks give exactly-zero output+grads. `tc_gate` = TC-LoRA (arXiv 2510.09561) learned gate: a hypernetwork emits a per-rank gate g(sigma) multiplied into the low-rank intermediate, init-to-identity so it is bit-identical to static LoRA at step 0 ([`timestep_axis.py`](mirai/core/models/adapters/timestep_axis.py), [`tc_lora.py`](mirai/core/models/adapters/tc_lora.py), [`lora.py`](mirai/core/models/adapters/lora.py)).

### `timestep_rank_min_fraction`

- **Type:** float
- **Default:** `0.25`
- **Allowed / range:** in (0, 1] ([`schema.py`](mirai/config/schema.py), rc)

Fraction of rank active at sigma == 1.0 under `tlora` ([`timestep_axis.py`](mirai/core/models/adapters/timestep_axis.py)).

### `lora_init`

- **Type:** str
- **Default:** `"kaiming"`
- **Allowed / range:** registered initializer; built-ins: `kaiming`, `orthogonal`, `loftq`, `eva`, `pissa`, `lora_ga`, `gora`

LoRA initializer registry. `orthogonal` is the T-LoRA rank-prefix pairing. `loftq` is the one-iteration, fixed-quantized-base variant: after live int8/NF4/GGUF quantization, each target initializes from the top-r SVD of `W_bf16 - dequant(Q)`. `eva` is the paper's fixed-rank (`rho=1`) mode: downstream activation PCs initialize A and B stays zero. `pissa` moves the principal rank-r SVD component into trainable factors and freezes the exact residual base; already-packed expert artifacts fail because their residual cannot be rewritten. `lora_ga` accumulates bounded full-weight gradients for dense attention targets, applies A2rBr gradient-SVD initialization, subtracts the initial adapter from the frozen base, and then releases calibration gradients. `gora` performs pre-optimizer sensitivity allocation and pseudo-inverse gradient initialization without changing the frozen base. EVA supports dense and explicit compressed routed-expert hosts, runs before the first optimizer step, rejects compiled calibration and weight-parametrization experts, and does not claim shape-changing rank redistribution ([`lora_initialization.py`](mirai/core/models/adapters/lora_initialization.py), [`lora_eva.py`](mirai/core/models/adapters/lora_eva.py), [`lora_ga.py`](mirai/core/training/calibration/lora_ga.py), [`gora.py`](mirai/core/training/calibration/gora.py)).

### `lora_ga_calibration_steps`

- **Type:** int
- **Default:** `4`
- **Allowed / range:** > 0

Number of gradient-estimation batches before LoRA-GA initialization.

### `lora_ga_stable_gamma`

- **Type:** float
- **Default:** `16.0`
- **Allowed / range:** > 0

Stable LoRA-GA factor scaling constant.

### `gora_calibration_steps`

- **Type:** int
- **Default:** `64`
- **Allowed / range:** `>= 1`

Number of deterministic downstream batches whose full target-weight gradients are averaged on CPU before optimizer construction. Used only by `lora_init = "gora"`.

### `gora_min_rank`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `>= 0`

GoRA rank floor. `0` resolves to `max(1, rank // 2)`, matching the paper's default rule.

### `gora_max_rank`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `0` or `>= gora_min_rank`

GoRA rank ceiling. `0` resolves to `4 * rank`, matching the paper's default rule; each target is additionally bounded by its matrix dimensions.

### `gora_stable_gamma`

- **Type:** float
- **Default:** `0.05`
- **Allowed / range:** finite, `> 0`

Initial negative-gradient step magnitude in GoRA Equation 10. GoRA requires `use_rslora = true`, unquantized calibration weights, no compiled calibration, and no competing rank allocator.

### `eva_calibration_steps`

- **Type:** int
- **Default:** `32`
- **Allowed / range:** `>= 2`

Maximum downstream-data forwards for EVA principal-vector convergence; a non-converged target fails explicitly.

### `eva_samples_per_target`

- **Type:** int
- **Default:** `256`
- **Allowed / range:** `>= 1`

Deterministic per-update activation-row cap for each dense target or physical expert. Incremental state stays on CPU and each SVD is bounded to the retained rank plus this sample cap ([`lora_eva.py`](mirai/core/models/adapters/lora_eva.py)).

### `eva_convergence_threshold`

- **Type:** float
- **Default:** `0.99`
- **Allowed / range:** in `(0, 1]`

Absolute cosine-similarity threshold applied independently to every retained right-singular vector ([`lora_eva.py`](mirai/core/models/adapters/lora_eva.py)).

### `use_lora_fa`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

LoRA-FA (arXiv:2308.03303): freeze every adapter A factor and apply the paper's corrected B gradient `grad_B @ pinv(A A^T) / scale^2`. Explicit low-rank dense and compressed-expert paths retain only the rank-width projected activation for adapter gradients. Incompatible with rank dropout and timestep rank masks because those make A step-dependent. Default `false` preserves trainable parameters, gradients, state, and metadata ([`lora_fa.py`](mirai/core/models/adapters/lora_fa.py)).

### `expert_tensor_lora_backend`

- **Type:** str
- **Default:** `"weight_space"`
- **Allowed / range:** `weight_space`, `activation`

Execution policy for provider-declared native rank-3 expert tensors. `weight_space` is the established reference and materializes `B @ A` as `[experts,out,in]`. Opt-in `activation` uses the host extension contract to evaluate `(x @ A.T) @ B.T` in grouped/loop dispatch without materializing that delta; it requires a complete w1/w2/w3 target set and fails explicitly otherwise ([`expert_tensor_lora.py`](mirai/core/models/adapters/expert_tensor_lora.py)). Compressed-weight experts already use their dedicated activation-space adapter path and are unaffected.

### `tc_gate_hidden_dim`

- **Type:** int
- **Default:** `8`
- **Allowed / range:** `>= 1` ([`schema.py`](mirai/config/schema.py), rc)

TC-LoRA (arXiv 2510.09561) gate hypernetwork hidden width; only consulted when `timestep_rank_schedule = "tc_gate"`. The gate is init-to-identity (zero-init output projection) so this value never perturbs step-0 defaults ([`tc_lora.py`](mirai/core/models/adapters/tc_lora.py), provider adapter host).

### `timestep_band_min`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** 0 <= min < max ([`schema.py`](mirai/config/schema.py), rc)

Adapter trains only on samples with post-shift sigma in [min, max): out-of-band samples get exactly-zero adapter output AND grads; frozen forward + loss unaffected ([`timestep_axis.py`](mirai/core/models/adapters/timestep_axis.py), provider adapter host).

### `timestep_band_max`

- **Type:** float
- **Default:** `1.0`
- **Allowed / range:** min < max <= 1 ([`schema.py`](mirai/config/schema.py), rc)

Upper band edge, inclusive at 1.0 so pure-noise samples are kept. Complementary ranges can train separate high-noise and low-noise adapters.

### `condenser_rank`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `>= 0`

Condenser LoRA guardrail (ExpertCondenser, arXiv 2604.23036): a SHARED always-on low-rank term (rank ~2-4) per routed-expert tensor key (w1/w2/w3), added uniformly to every token and NEVER masked by `expert_selection`/expert-subset — protects fragmented long-tail knowledge when the subset starves cold experts. `0` (default) = off, byte-identical. Quantized (int8/nf4) `ActiveExpertLoRA` path only; exported under `*.condenser_a`/`*.condenser_b` ([`experts.py`](mirai/core/models/compressed_weights/execution/experts.py), [`lora.py`](mirai/core/models/adapters/lora.py)).

### `condenser_alpha`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** `>= 0`

Condenser scale alpha; `<= 0` falls back to `condenser_rank` (scale 1.0).

### `selected_expert_mixed_roles`

- **Type:** bool
- **Default:** `false`
- **Allowed / range:** `true`/`false`

Experimental LingBot-Video joint training of the resident native Transformer backbone, its routers and selected physical expert rows. Text encoder, VAE and Transformer buffers are outside the optimizer. `false` retains expert-only training. The provider binds every parameter by native module ownership and rejects changed or aliased ownership. The mode requires `adapter.type="selected_expert"`, `optimizer.type="selected_expert_skew_adam"`, `"selected_expert_mesh"`, or `"selected_expert_mesh_full"`, `optimizer.weight_decay_filter="none"`, `optimizer.loraplus_lr_ratio=1`, no `adapter.lr_multipliers`, and `adapter.train_router` unset or `true`.

Weights must be dense, floating point, materialized and resident. Frozen-weight, router or expert compression, packed weights, structured expert sparsity, FP4 recipes, block swapping, streaming, compilation, parameter/gradient/optimizer CPU offload, router FP32 masters, in-backward updates, EMA and posthoc EMA are unsupported. Selected rows and complete backbone/router tensors are retained in the native `adapter.pt`; the training checkpoint also retains optimizer and scheduler state. This mode does not produce a portable `adapter.safetensors` file. Changing the role topology, dtype, names, selection or optimizer groups rejects resume. Run summaries include `optimizer_state_tensor_bytes` and `optimizer_state_tensor_bytes_by_role` alongside peak resource telemetry. The bytes count persistent optimizer tensors, excluding parameters, gradients, temporaries and allocator overhead.

```toml
[adapter]
type = "selected_expert"
selected_expert_mixed_roles = true

[optimizer]
type = "selected_expert_skew_adam"
weight_decay_filter = "none"
selected_expert_ids = [0]
```

Validate the native update and checkpoint contract with `python -m pytest mirai/core/training/optim/contracts/selected_expert_mixed_roles.py -q` and compare the same selected-expert plan and workload against `selected_expert_adamw` in a representative video-training run. CPU contracts do not establish GPU performance or convergence.

### `moe_adapter_basis_mode`

- **Type:** str
- **Default:** `"per_expert"`

Choose `per_expert` or `shared_a` for expert tensor LoRA. The latter shares one input projection across experts. Incompatible with selected-expert and paired optimization, LoftQ, PiSSA, EVA, GoRA, LoRA-GA, LoRA-FA and DoRA.

### `train_router`

- **Type:** bool/None
- **Default:** `None`
- **Allowed / range:** `true`/`false`/unset

Router policy under PEFT. `None` (default) preserves the preset's behavior (router adapted only under a router-inclusive preset e.g. `attn_router_routed_experts`) and warns when adapted. `false` force-freezes router adapters and avoids the dense all-expert forward required for exact router gradients. `true` is an explicit opt-in ([`adapters.py`](mirai/core/training/adapters.py), provider adapter host).

### ESFT direct expert selection

`adapter.type = "selected_expert"` with `expert_selection = "esft_gate"` or
`"esft_token"` runs a deterministic, forward-only calibration before optimizer
construction:

- `esft_gate` implements Equation 6 by accumulating the selected gate weights.
- `esft_token` implements Equation 7 by assigning each selected route `1 / K`.
- Both normalize relevance per layer and implement Equation 8 by choosing the
  minimum deterministic expert prefix reaching `esft_selection_mass`.
- The resulting plan may differ by layer. Every `selected_expert_*` optimizer
  stores state only for each parameter's selected rows, and the checkpoint
  stores the exact per-layer plan plus only those rows.
- Calibration uses evaluation routing and restores sampler, torch, and session
  RNG state. It does not limit runtime routing: unselected experts still serve
  tokens but remain unchanged by the optimizer.

ESFT requires fixed-cardinality token-choice routing, `training.compile =
false`, no lightweight expert topology, and an empty
`optimizer.selected_expert_ids`. Direct selected-expert tuning additionally
retains its dense unquantized expert and optimizer-placement constraints.
Provider-supported LoRA ESFT instead follows the provider's adapter-host
contract; MAGI-2 Preview supports it only with
`target_preset="attn_router_routed_experts"`. Mirai does not claim the
source's language-model speed or quality deltas for video training; the
implemented resource guarantee is compact optimizer/checkpoint state where the
selected adapter host supports compaction.

### Routing-stability metrics (`metrics.jsonl` / `step.completed`)

Emitted per step (detached; loss graph untouched), riding the same telemetry lift as `moe_balance_loss`/`moe_z_loss`. Present whenever routers produced a selection:

- `moe_routing_entropy` — mean Shannon entropy of the per-expert assignment distribution (over experts, per layer). Higher = more balanced routing.
- `moe_utilization_cv` — mean coefficient of variation of per-expert load; higher = more imbalanced.
- `moe_top1_monopoly` — mean max per-expert assignment fraction; ≈1 signals monopoly/collapse.
- `moe_routing_kl_vs_step0` — mean KL of the current per-expert assignment distribution vs a step-0 snapshot (drift from the pretrained router). Absent on the first forward (snapshot captured then).
- `moe_step_unique_experts` — mean unique experts actually touched per layer per step; this is the expert-transfer working-set count.

### Expert-Choice coverage guard (`model.params.moe_expert_choice_coverage_alarm_threshold > 0`; default off)

Detached per-step coverage telemetry from the already-materialized Expert-Choice routing decision. The guard performs no collection at the default threshold `0`.

- `moe_expert_choice_coverage_fraction` — mean fraction of tokens selected by at least one expert across observed MoE layers.
- `moe_expert_choice_min_coverage_fraction` — worst observed per-layer coverage; this prevents a healthy layer average from hiding one starved layer.
- `moe_expert_choice_coverage_alarm` — `1` when the worst-layer fraction is below the configured threshold, otherwise `0`.

### Balance/task gradient ratio (`model.params.moe_balance_grad_ratio_telemetry = true`; default off)

LongCat Equation 9 telemetry uses the task loss before auxiliary objectives are added. It compares gradients on the same graph-bearing router-probability tensors used by expert weighting; it does not substitute router-parameter gradients. Token-axis gradient sums form the derivative with respect to each layer's batch-mean expert-probability vector, and layer vectors are concatenated for the global norm. Metrics are absent when the task has no gradient path to router probabilities.

- `moe_balance_grad_ratio` — weighted native load-balance gradient norm divided by task gradient norm.
- `moe_balance_grad_ratio_max_layer` — largest defined per-layer ratio.
- `moe_balance_grad_ratio_task_norm` / `moe_balance_grad_ratio_objective_norm` — denominator and numerator norms used by the global ratio.
- `moe_balance_grad_ratio_alarm` — `1` when the ratio reaches `moe_balance_grad_ratio_threshold`.
- `moe_phi_balance_grad_ratio*` — the same per-objective breakdown when phi-balancing is active.

### Routing canaries (`model.params.moe_routing_canaries = true`; default off)

Additional detached silent-failure telemetry. Keys are absent when the gate or provider support is absent.

- `moe_expert_output_norm_max_over_median` / `moe_expert_output_norm_min_over_median` — layer-mean extrema of executed expert output-norm means divided by their observed-expert median. Zero medians use a finite smallest-normal denominator; empty coverage reports finite neutral zeros.
- `moe_expert_output_norm_coverage` — fraction of experts with at least one observed execution.
- `moe_combine_weight_l2_norm` / `moe_combine_weight_sum` — token-wise mean `sqrt(sum(w^2))` and `sum(w)` over realized combine weights.
- `moe_max_tokens_per_expert` — maximum dropless assigned slots in any expert, counted in int64.
- `moe_gate_max1_over_max2` — mean ratio of the largest to second-largest positive gate weight. Rows with no positive gate use the neutral finite ratio `1.0`; zero or near-zero positive denominators are capped at finite fp32 range rather than producing infinity.
- `moe_fp32_routing_flip_rate` — fraction of deterministic sampled, non-tied tokens whose top-k expert set changes between active-precision and fp32 logits on the same input and optional bias.
- `moe_fp32_routing_tie_fraction` — fraction of sampled tokens tied at the top-k boundary in either precision; tied tokens are excluded from the flip denominator.
- `moe_max_vio_microbatch` / `moe_max_vio_global` — `max(count)/mean(count)-1` for the current microbatch and gradient-accumulation window, using int64/fp32/fp64 count accumulation only.
- `moe_activation_outlier_tail_fraction` — read-only fraction of finite activation elements with magnitude above the configured diagnostic threshold. The tensor is never mutated.


### Routing-health pack (`model.params.moe_routing_health = true`; default off)

Detached per-step alarms from visual-DiT routing diagnosis and router-adaptation guardrails. Absent unless the opt-in gate is set. Owners: [`mirai/core/moe/monitoring/health.py`](mirai/core/moe/monitoring/health.py) and [`mirai/core/moe/monitoring/drift.py`](mirai/core/moe/monitoring/drift.py).

- `moe_expert_output_cossim` — expert-output homogenization proxy for the paper's "global soft saturation." Exact all-pairs per-token expert-output cosine is unavailable because sparse top-k dispatch materializes only each token's selected expert outputs. The estimator samples 256 token slots per step and, for each MoE layer, averages pairwise mean-centered cosine between per-expert router-response columns before averaging over layers. Mean-centering removes the shared positive softmax offset; values near one indicate similar router-response columns. This is a router-response-space proxy observed one step upstream of output space.
- `moe_max_deadlock_duration` — longest run (in steps) of any MoE layer whose top-1 expert claimed ≥ 0.90 of routed tokens (the paper's "selective deadlock"). Cross-step per-layer streak counters; advances on training-mode forwards only.
- `moe_deadlocked_layer_count` — number of layers currently in a single-expert deadlock this step.
- `moe_deadlocked_layer_count_depth_q1` … `moe_deadlocked_layer_count_depth_q4` — the same current-step count split into shallow-to-deep quartiles over the provider's complete ordered router list. Empty quartiles report zero.
- `moe_max_deadlock_duration_depth_q1` … `moe_max_deadlock_duration_depth_q4` — longest current deadlock streak within each depth quartile. These make shallow/deep concentration observable without assuming a model-specific layer count.
- `moe_router_underflow_fraction` — fraction of router weights whose intended bf16 update `|lr*grad|` is below half a bf16 ULP at that weight's magnitude and is therefore truncated to zero. Rides `grad_breakdown`. **Telemetry only**; FP32 router master parameters are controlled independently. With `adapter.train_router=False` (recommended default) router grads are zero → reports `0.0`; when no router params exist the metric is absent.
- `moe_router_logit_drift` — layer-mean normalized RMS drift of the current per-expert raw-logit mean from the first observed training forward. The bounded reference is checkpointed with the adapter; layer topology or expert-width changes fail explicitly.
- `moe_router_logit_drift_context` — structured per-step drill-down for the same observation: timestep min/max/mean, latent video resolution, and per-layer normalized RMS plus the index and relative magnitude of the most-drifted expert. It stores summaries only, never token logits.
- `moe_router_grad_param_ratio` — global router gradient RMS divided by router parameter RMS, including CPU-offloaded gradients.
- `moe_router_update_param_ratio` — estimated optimizer-step scale `|lr| × grad_RMS / parameter_RMS`; telemetry does not mutate parameters or optimizer state.
- `moe_router_weight_similarity` — Equation 7 of arXiv:2606.28116: the exact mean cosine over ordered distinct effective router-weight rows, reduced to linear complexity in expert count. Its operating point is architecture-dependent; high similarity is not itself a collapse certificate.
- `moe_router_conditioning_ratio` — `max_i ||w_i-w̄|| / ||w̄||`, emitted only when every expert row and the common mean are nonzero. Small values identify a common-mode-dominated parameterization; softmax removes that common mode exactly.
- `moe_router_per_token_entropy` / `moe_router_per_token_entropy_fraction` — Equation 8 mean entropy of every token's complete effective routing distribution and the same value divided by `log(num_experts)`. This is distinct from `moe_routing_entropy`, which summarizes the batch's discrete top-k assignment counts.
- `moe_attention_qk_delta2_spectral_entropy` / `moe_attention_qk_delta2_effective_rank` — alpha-2 spectral shape of the exact first-order QK-product increment `Δ2=ΔWq·Wkᵀ+Wq·ΔWkᵀ`, averaged over eligible heads. Nonzero singular values are computed from QR cores without materializing the hidden-width-square operator. Min/max, head count, and changed-layer count accompany the mean.
- `moe_minority_expert_share` / `moe_normalized_minority_share` — mean share of routed slots held by each router's least-used expert, raw and divided by the uniform share `1/num_experts` (`1.0` is balanced). This is the minority side of arXiv:2605.19378's per-layer statistic; the dominant-side `moe_top1_monopoly` cannot express it for wide routers, where the top-1 share is bounded near `top_k/num_experts` while most experts are dead.
- `moe_dead_expert_fraction` / `moe_underused_expert_fraction` — mean fraction of experts that received no routed slot, and the fraction below the health baseline (one fifth of the uniform share, the paper's 10%-of-tokens line against a 50% uniform share).
- `moe_collapsed_router_fraction` / `moe_collapsed_router_count` / `moe_worst_normalized_minority_share` — routers under that baseline this step, and the worst one.
- `moe_max_collapse_duration` — longest consecutive collapsed run in steps, on the minority criterion (`moe_max_deadlock_duration` is the same idea on the ≥0.90 monopoly criterion).
- `moe_collapse_rebound_count` — routers that crossed back above the baseline after a sustained collapse; the paper's only observed self-recovery.
- `moe_collapse_plateau_fraction` — collapsed routers whose normalized minority share stopped moving over the window, the signature of a deadlock no balance pressure moves.

The Q/K monitor applies when both projections expose a static additive LoRA weight over a dense frozen linear base. Input-dependent timestep rank masks, TC-LoRA gates, DoRA normalization, and projection variants without the paper's explicit MHA `Wq/Wk` algebra are omitted rather than approximated. Its checkpointed factor snapshots define a window spanning one actually changed effective weight state. The source does not specify a numeric sampling interval or a universal healthy threshold, so Mirai emits no automatic preemptive alarm; a trajectory must be compared with a workload-specific healthy baseline.

## `[dataset]` — DatasetConfig

### `path`

- **Type:** str
- **Default:** `"./data"`
- **Allowed / range:** no control chars

Dataset root ([`loader.py`](mirai/core/training/data/loader.py),
[`cache.py`](mirai/core/dataset/cache.py)).

### `cache_path`

- **Type:** str
- **Default:** `"./cache/dataset_cache.pt"`
- **Allowed / range:** no control chars

Cache file ([`cache.py`](mirai/core/dataset/cache.py)).

### `auto_preprocess_cache`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Auto-build the cache (preprocessing/cache.py).

### `preprocess_raw_media_to_pt`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Preprocess raw media into `.pt` ([`media_preprocessor.py`](mirai/core/dataset/media/media_preprocessor.py), [`native_encode.py`](mirai/core/dataset/native_encode.py)).
Applies while `auto_preprocess_cache` builds a missing cache. Model families
that declare native cache encoding encode raw media with their own provider
encoder, so this generic step is skipped for them; a family that declares
neither native cache encoding nor asset-free projection rejects raw video here
rather than writing a pixel projection that is not a diffusion latent.

### `max_cache_skip_ratio`

- **Type:** float
- **Default:** `0.2`
- **Allowed / range:** in [0, 1]

Max fraction of skippable cache misses ([`cache.py`](mirai/core/dataset/cache.py)).

### `split_seed`

- **Type:** int
- **Default:** `42`
- **Allowed / range:** —

Train/val/test split seed ([`split.py`](mirai/core/dataset/split.py)).

### `train_ratio`

- **Type:** float
- **Default:** `0.8`
- **Allowed / range:** —

Train split fraction ([`loader.py`](mirai/core/training/data/loader.py)).

### `val_ratio`

- **Type:** float
- **Default:** `0.1`
- **Allowed / range:** —

Val split fraction ([`loader.py`](mirai/core/training/data/loader.py)).

### `test_ratio`

- **Type:** float
- **Default:** `0.1`
- **Allowed / range:** —

Test split fraction ([`loader.py`](mirai/core/training/data/loader.py)).

### `usage_mode`

- **Type:** str
- **Default:** `"internal"`
- **Allowed / range:** —

Dataset usage/licensing mode ([`registration.py`](mirai/core/dataset/registration.py)).

### `num_workers`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** >=0

DataLoader workers ([`loader.py`](mirai/core/training/data/loader.py)).

### `prefetch_factor`

- **Type:** int
- **Default:** `2`
- **Allowed / range:** >=1

DataLoader prefetch factor ([`loader.py`](mirai/core/training/data/loader.py)).

### `persistent_workers`

- **Type:** bool
- **Default:** `True`
- **Allowed / range:** —

Persistent DataLoader workers ([`loader.py`](mirai/core/training/data/loader.py)).

### `cache_mode`

- **Type:** str
- **Default:** `"disk"`
- **Allowed / range:** —

Cache residency mode ([`cache.py`](mirai/core/dataset/cache.py)).

### `cache_compression`

- **Type:** str
- **Default:** `"none"`
- **Allowed / range:** —

Cache compression ([`cache.py`](mirai/core/dataset/cache.py)).

### `fp8_text_encoder`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

FP8 text encoder for caching (native cache encoding via the model provider).

### `clips_per_video`

- **Type:** int
- **Default:** `1`
- **Allowed / range:** —

Clips sampled per source video ([`cache.py`](mirai/core/dataset/cache.py)).

### `tag_shuffle_variants`

- **Type:** int
- **Default:** `1`
- **Allowed / range:** —

Precomputed tag-shuffle variants ([`tags.py`](mirai/core/training/data/tags.py)).

### `online_tag_shuffle`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Online tag shuffle ([`online.py`](mirai/core/training/data/online.py), [`tags.py`](mirai/core/training/data/tags.py)).

### `online_tag_shuffle_dropout`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** in [0, 1]

Online tag dropout ([`online.py`](mirai/core/training/data/online.py)).

### `online_tag_shuffle_keep_first_n_tags`

- **Type:** int
- **Default:** `1`
- **Allowed / range:** >=0

Keep first N tags when shuffling ([`online.py`](mirai/core/training/data/online.py)).

### `online_temporal_resampling`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Online temporal resampling ([`batches.py`](mirai/core/training/data/batches.py)).

### `partial_recovery`

- **Type:** bool
- **Default:** `True`
- **Allowed / range:** —

When rebuilding a disk cache, reuse deterministic embeddings from a
checksum-verified cache. MAGI-2 and LingBot hash text and VAE assets
separately. Latent identity includes media contents, resize and crop
policy, resolution and frame buckets. Agnes restores video, audio and
timeline together for the same clip selection. Providers without a
deterministic recovery contract run their encoders again. Changes to
caption text also replace its token mask. Training noise and conditioning
dropout are applied after caching.

`recovered_records` counts prior sample IDs. `reused_latents` and
`reused_text_embeddings` count skipped encoder calls, including reuse of
identical prompts within a build. Set `partial_recovery = false` for a
fresh encode. Run the cache builder after changing media or encoder assets.

### `mask_extension`

- **Type:** str
- **Default:** `".mask.pt"`
- **Allowed / range:** —

Mask-file suffix ([`cache.py`](mirai/core/dataset/cache.py), preprocessing).

### `caption_format`

- **Type:** str
- **Default:** `"raw"`
- **Allowed / range:** `raw`, `lingbot_json` ([`schema.py`](mirai/config/schema.py))

Training caption resolution at cache-encode time. `raw` = byte-identical passthrough; `lingbot_json` applies the same resolution the inference prompt rewriter applies — structured JSON captions are unwrapped and stripped of runtime-only keys, plain captions are wrapped into the minimal `comprehensive_description` body — so LingBot-Video training conditioning matches the inference prompt contract, including the caption-schema check, which stops the cache build on a caption whose declared fields carry the wrong type ([`cache.py`](mirai/core/dataset/cache.py), [`prompt_rewriter.py`](mirai/core/inference/prompt_rewriter.py), provider-owned prompt-rewriter hook).

### `enable_bucketing`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Aspect-ratio bucketing ([`bucket_resolve.py`](mirai/core/dataset/bucketing/bucket_resolve.py)).

### `bucket_resolutions`

- **Type:** list[str]
- **Default:** `[]`
- **Allowed / range:** —

Explicit bucket resolutions ([`bucket_resolve.py`](mirai/core/dataset/bucketing/bucket_resolve.py)).

### `bucket_base_resolution`

- **Type:** int
- **Default:** `512`
- **Allowed / range:** —

Base bucket resolution ([`bucket_resolve.py`](mirai/core/dataset/bucketing/bucket_resolve.py)).

### `frame_buckets`

- **Type:** list[int]
- **Default:** `[33]`
- **Allowed / range:** —

Frame-count buckets ([`bucket_resolve.py`](mirai/core/dataset/bucketing/bucket_resolve.py), [`batches.py`](mirai/core/training/data/batches.py)).

### `bucket_resize_mode`

- **Type:** str
- **Default:** `"resize_crop"`
- **Allowed / range:** —

Bucket resize policy ([`media_resize.py`](mirai/core/dataset/media/media_resize.py)).

### `bucket_round_to`

- **Type:** int
- **Default:** `16`
- **Allowed / range:** —

Round bucket dims to a multiple ([`bucket_resolve.py`](mirai/core/dataset/bucketing/bucket_resolve.py)).

## `[dataset.moe_routing]` — MoEDatasetRoutingConfig

The block is an executable opt-in training policy. `emergent` creates no active
policy object and preserves the established sampler, batch, routing, gradients,
and artifacts. `domain_balanced` is model-agnostic; affinity modes require a
provider that declares dataset-routing support. LingBot-Video is the first such
provider. Affinity affects training forwards only; validation/inference use the
model's ordinary routing without external domain context.

### `specialization_mode`

- **Type:** str
- **Default:** `"emergent"`
- **Allowed / range:** `emergent`, `domain_balanced`, `soft_affinity`, `hard_affinity`

`domain_balanced` selects domains uniformly and samples within each domain; soft affinity adds a domain prior to router logits; hard affinity masks routing to the configured expert set.

### `domain_metadata_key`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** required when not emergent

Metadata may be a direct cache-record field or a key in the record's `metadata` table. Raw cache builds preserve this key from `registration.json`. Missing values fail before training.

### `expert_affinity`

- **Type:** table{str:list[int]}
- **Default:** `{}`
- **Allowed / range:** required for affinity modes; rejected in emergent/domain-balanced

Every training domain must have an entry. Expert ids must exist in the model; hard-affinity sets must contain at least the model's `top_k` experts.

### `routing_prior_weight`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** >=0; >0 for soft affinity

Additive soft-affinity logit prior at full strength.

### `router_warmup_steps`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** >=0

Soft affinity scales linearly from zero to full strength. Hard affinity keeps emergent routing until this step, then activates the mask.

`domain_balanced` and `dataset.online_temporal_resampling` are mutually exclusive
because both own record selection. Affinity modes and stochastic expert-subset
routing are mutually exclusive because intersecting their masks can leave fewer
than `top_k` experts.

## `[logging]` — LoggingConfig

### `output_dir`

- **Type:** str
- **Default:** `"./outputs"`
- **Allowed / range:** no control chars

Run output dir ([`artifacts.py`](mirai/core/training/lifecycle/artifacts.py)).

### `save_every_n_steps`

- **Type:** int
- **Default:** `50`
- **Allowed / range:** >=1

Checkpoint interval ([`callbacks.py`](mirai/core/training/observability/callbacks.py), [`artifacts.py`](mirai/core/training/lifecycle/artifacts.py)).

### `async_checkpoint`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Serialize periodic checkpoints on one background worker from an immutable CPU snapshot; the next save and shutdown surface failures.

Experimental `MIRAI_CHECKPOINT_YIELD_MS` (0 by default, integer 0–5000)
sets the total voluntary wait budget per asynchronous save. Set it before
opening packed readers and creating the writer. When an urgent packed
read on the same filesystem is active, the writer yields for up to 50 ms
at a time before serialization, between tensor shards and at 16 MiB
checksum intervals. An ongoing write is never interrupted. Cache warming
does not request priority. GDS coverage ends when the read API returns.
Matching uses the filesystem device number in this process, so separate
mounts sharing a controller may still contend. Compare the writer's
`io_pauses` and `io_wait_seconds` with save latency and storage read tails.

### `async_checkpoint_pinned`

Default `false`. Requires `async_checkpoint` and a snapshot budget of at least
one byte. Queue dense CUDA tensor copies to pinned CPU memory on the current
stream. The writer waits for the copy events before serialization. Later
mutations must be ordered on that stream. CPU tensors are cloned immediately.
Reserve host capacity for the snapshot in addition to streaming buffers.
This can overlap host work and checkpoint I/O with the next step. It does
not overlap copies with computation on the same stream.

### `async_checkpoint_max_gib`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** > 0 when async checkpointing is enabled

Maximum tensor bytes admitted to one asynchronous checkpoint snapshot.

### `tensorboard`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** requires `torch.utils.tensorboard`

TensorBoard logging ([`callbacks.py`](mirai/core/training/observability/callbacks.py)).

### `sample_every_n_steps`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** >=0; >0 needs `av` or `PIL`

Preview interval ([`preview_samples.py`](mirai/core/training/preview/preview_samples.py)).

### `sample_prompt`

- **Type:** str
- **Default:** `"a cat walking"`
- **Allowed / range:** —

Single preview prompt ([`preview.py`](mirai/core/training/preview/preview.py)).

### `sample_seed`

- **Type:** int
- **Default:** `42`
- **Allowed / range:** —

Preview seed ([`preview_samples.py`](mirai/core/training/preview/preview_samples.py)).

### `sample_prompts`

- **Type:** list[str]
- **Default:** `[]`
- **Allowed / range:** must be an array

Multi-prompt previews ([`preview_samples.py`](mirai/core/training/preview/preview_samples.py)).

### `sample_seeds`

- **Type:** list[int]
- **Default:** `[]`
- **Allowed / range:** must be an array

Per-prompt preview seeds ([`preview_samples.py`](mirai/core/training/preview/preview_samples.py)).

### `sample_blocks_to_swap`

- **Type:** int
- **Default:** `-1`
- **Allowed / range:** >=-1; -1 = inherit

Block-swap during sampling ([`preview_runtime.py`](mirai/core/training/preview/preview_runtime.py)).

### `sample_cfg_scale`

- **Type:** float
- **Default:** `7.5`
- **Allowed / range:** >=0

CFG scale for previews ([`preview.py`](mirai/core/training/preview/preview.py)).

### `sample_negative_prompt`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** —

Negative prompt for previews ([`preview.py`](mirai/core/training/preview/preview.py)).

### `sample_solver`

- **Type:** str
- **Default:** `"euler"`
- **Allowed / range:** registry names: `euler`, `unipc`, `dpmpp_2m`; default `euler`

Preview flow-matching solver, registry-selected ([`preview_solvers.py`](mirai/core/training/preview/preview_solvers.py)). `unipc` is Wan-style Flow-UniPC multistep (bh2, order 2). `dpmpp_2m` implements the DPM-Solver++ second-order midpoint update using flow data prediction. Both share the Euler sigma grid and remain explicit opt-ins.

### `sample_resolution`

- **Type:** str
- **Default:** `"smallest_bucket"`
- **Allowed / range:** —

Preview resolution policy ([`preview.py`](mirai/core/training/preview/preview.py)).

### `sample_frame_count`

- **Type:** int
- **Default:** `16`
- **Allowed / range:** >=1

Preview frame count ([`preview.py`](mirai/core/training/preview/preview.py)).

### `wandb`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** requires `wandb`

Weights & Biases logging ([`callbacks.py`](mirai/core/training/observability/callbacks.py)).

### `wandb_project`

- **Type:** str
- **Default:** `"mirai"`
- **Allowed / range:** —

W&B project ([`callbacks.py`](mirai/core/training/observability/callbacks.py)).

### `wandb_run_name`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** —

W&B run name ([`callbacks.py`](mirai/core/training/observability/callbacks.py)).

## `[compliance]` — ComplianceConfig

### `enabled`

- **Type:** bool
- **Default:** `False`

Compliance gate for dataset registration ([`registration.py`](mirai/core/dataset/registration.py)).

### `require_provenance`

- **Type:** bool
- **Default:** `True`

Require provenance metadata ([`registration.py`](mirai/core/dataset/registration.py)).

### `require_rights_attestation`

- **Type:** bool
- **Default:** `True`

Require rights attestation ([`registration.py`](mirai/core/dataset/registration.py)).

## `[memory]` — MemoryConfig

### `activation_checkpointing_policy`

- **Type:** str
- **Default:** `"none"`
- **Allowed / range:** `none`, `tape_sac`

The experimental eager TapeSAC policy profiles dispatcher producers on the first
forward in each input shape, dtype, and device bucket and reuses a bounded plan
for later forwards. Saved tensors whose producer is opaque, mutable, or not
replay-safe remain saved. It requires `training.gradient_checkpointing = "off"`,
`training.compile = false`, resident weights and trainable parameters, no MoE
token chunking or in-backward expert updates, and no activation offload or
compression. Saved-tensor hooks may not be nested. A changed graph within an
existing bucket fails explicitly.

### `tape_sac_budget_gib`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** finite and nonnegative; positive for `tape_sac` and within the signed 64-bit byte range

The planner bounds its modeled mandatory input/saved storage, selected retained
storage, and replay memory. Shared producers count together with the largest
private replay closure. If sharing would exceed the budget, replay uses
independent closures. Tensor views count their full backing storage.
The profiling forward limits saved storage online, dropping replayable saves
as needed. Mandatory storage exceeding the budget fails explicitly.
The estimate does not include unrelated model allocations, operator
workspaces, or concurrently live backward tensors. It is not a full-step VRAM
limit. Plans and their configured budget are checkpointed; incompatible
checkpoints fail. GPU peak and gradient behavior can be checked with the
`tape_sac_gpu` residency contract on an exclusively leased CUDA device.
Enabling or disabling TapeSAC when resuming an existing training checkpoint is
a policy mismatch and is rejected before loading model state.

### `tape_sac_reload_cost_ms_per_gb`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** finite, nonnegative

Simulated transfer time in milliseconds per decimal GB for resident TapeSAC planning. Positive values require `activation_checkpointing_policy="tape_sac"`. With no profile the planner has no reload bytes to charge. Changing the cost invalidates cached plans.

### `tape_sac_layer_profile_path`

- **Type:** string
- **Default:** `""`
- **Allowed / range:** local JSON path or empty

Version 1 layer profile for resident TapeSAC. Capture one step with `python scripts/tools/capture_tape_sac_trace.py --factory module:factory --architecture MODEL_TYPE --output layers.json`. The callable returns the pipeline and a zero-argument step. Layer parameter bytes are distributed across replayable producers by output size. The tape measures actual operator times. A nonempty path requires TapeSAC.

### `tape_sac_dependency_search`

- **Type:** bool
- **Default:** `false`
- **Allowed / range:** boolean, requires `memory.activation_checkpointing_policy = "tape_sac"`

Experimental. Score all subsets of up to ten optional storage groups by
replay cost under the existing budget. For larger sets, also score individual
shared producers alongside the normal frontier. Match this setting on resume.
Compare plan construction time, peak memory, backward time and adapter
gradients at the same budget.

### `tape_sac_recompute_moe_act`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** boolean; requires `memory.activation_checkpointing_policy = "tape_sac"`

Experimental opt-in extension of the TapeSAC replay-safe operator allowlist to include verified pure normalization and gated-MLP activation primitives (`native_layer_norm`, `layer_norm`, `rms_norm`, `rsqrt`, `mean`, `var_mean`, `sum`, `sqrt`, `clamp`) without async host offloading ([`residency/tape_sac.py`](mirai/core/training/residency/tape_sac.py)). `False` preserves the default TapeSAC allowlist and checkpoint payload unchanged. Changing this setting across checkpoint resume fails closed.

MoE / quantization memory features. Each is capability-gated per family in
[`runtime/trainer.py`](mirai/core/training/runtime/trainer.py) and rejected (not silently ignored) for families that do not
implement it.

### `hardware_policy`

- **Type:** str
- **Default:** `"disabled"`
- **Allowed / range:** `disabled`, `tiered`

Opt-in resolution from `config/defaults/hardware_tiers.toml`. `tiered` matches compute capability and total VRAM, then fills only unset expert chunk, shared device-residency budget, and compatible INT8 expert-cache budget. Explicit positive values win; unknown or unavailable CUDA hardware fails explicitly. The shipped table covers compute capability 8.0-10.9; a device outside that range matches no tier and `tiered` fails closed, so a named hardware profile states its memory keys explicitly.

### `non_expert_quantization`

- **Type:** str
- **Default:** `"none"`
- **Allowed / range:** `none`, `fp8`, `nf4`

MAGI-2 Preview packs frozen grouped attention, dense MLP and shared/modality
projections before LoRA injection. Router gates, embeddings, norms, output heads
and adapters retain their own precision. NF4 requires bitsandbytes. This setting
works with `stream_disk` and `layer_pingpong`. If the family option
`companion_weight_quantization` is enabled, both enabled formats must agree.

### `dual_orientation_packed_backward`

- **Type:** bool
- **Default:** `false`

Experimental. Cache contiguous transposes of frozen forward compute values on the weight device for input gradients. Requires resident weights and standard materialized projections without FP8 non-expert quantization or an expert precision plan. Supports NF4, INT8 and frozen BF16 expert slabs. The cache uses the compute dtype without requantization and can exceed packed weight size. Changes are allowed on resume.

### `dual_orientation_host_budget_gib`

- **Type:** float
- **Default:** `0.0`

Nonnegative host allocation limit in GiB. Zero uses available RAM above `minimum_system_memory_gib`. A positive limit requires `dual_orientation_packed_backward` and cannot override that floor. The CUDA cache independently uses the same initial byte ceiling and consumes VRAM. The pinned host limit applies independently. Changes are allowed on resume.

### `frozen_weight_quantization`

- **Type:** str
- **Default:** `"none"`
- **Allowed / range:** `none`, `fp8`, `int8`, `int4`, `nf4`, `w4a8`, `gguf_iq4`, `gguf_iq3`, `gguf_iq2`, `gguf_iq1`, `mxfp8_e4m3`, `mxfp4`, `nvfp4`. Check the model's supported formats before selecting a scheme.

Frozen-weight quant scheme ([`quantization.py`](mirai/core/models/quantization.py), compressed_weights). `fp8` is DeepSeek-style E4M3 W8A8 reference execution: 128×128 FP32 weight scales, online per-token-per-128-channel activation scales, FP32 K=128 accumulation, and high-precision input gradients; packed dense and routed-expert artifacts use separate `*_fp8`/`*_fp8_scale` roles. `nf4` requires bitsandbytes. GGUF expert formats include `gguf_iq4`, `gguf_iq3`, `gguf_iq2`, and `gguf_iq1`. IQ1_M uses 56-byte blocks (1.75 bits/weight). IQ2_XS uses canonical 74-byte blocks (2.3125 bits/weight), uniform code assignment, and imatrix-weighted calibration for per-projection format selection. It does not claim to reproduce llama.cpp's imatrix encoder. `mxfp8_e4m3` is the distinct OCP microscaling format with 32-value E4M3 blocks and round-up UE8M0 scales (`ceil(log2(amax / 448))`). `mxfp4` implements OCP E2M1 with 32-value E8M0-scaled blocks; `nvfp4` implements E2M1 with 16-value E4M3 block scales and a tensor FP32 scale. The portable paths are default-off and make no native-kernel speed claim.

`w4a8` is experimental frozen routed-expert storage. It uses Mirai's fixed
Hadamard basis rather than Comfy Kitchen's ConvRot basis and is not a
ComfyUI checkpoint format. Packed nibbles and E4M3 group-scale bytes use
4.5 bits per weight, plus FP32 row scales and a shared codebook. Canonical
`w1`/`w3`/`w2` SwiGLU experts require
`expert_weight_access="chunked_dequant"` and a positive chunk size. Dense
weights, selected-expert updates, learned rotations, mixed-precision plans,
and disk-backed packed loading are unsupported. The `auto`/`torch` path
dequantizes weights for the reference GEMM; `w4a8_int8` explicitly enables
A8 arithmetic. Validation: `tests/test_w4a8_quantization.py`,
`tests/test_w4a8_runtime.py`, and `tests/test_w4a8_policy.py`; model-quality
and efficiency evaluation requires paired native LingBot generations and
latency, peak VRAM, host RAM, and artifact-size measurements.

### `expert_fused_iq1`

- **Type:** bool
- **Default:** `false`

Experimental default-off gate allowing MAGI-2 `gguf_iq1` packed experts to use
the fused grouped GGUF projection. When false, IQ1_M payloads keep the dense
materialization reference path even when other GGUF formats are fused.
Validation: `tests/test_spinquant_and_fused_iq1.py`.

### `nvfp4_scale_rule`

- **Type:** str
- **Default:** `"standard"`
- **Allowed / range:** `standard`, `4over6_mse`, `4over6_mae`, `tile16`

Experimental NVFP4 block-scale selection for frozen weight packing and native
FP4 activation quantization. The two 4over6 modes compare the E2M1 reconstructions
using block maxima divided by 6 and 4, choosing per block by squared or absolute
error at a common tensor scale. They retain the existing payload layout; their
error is no greater than the divide-by-6 candidate at that same scale, which is
not necessarily the error of the standard encoder. Existing packed artifacts
without a rule are standard; adaptive artifacts must match the configured rule.

`tile16` repeats one E4M3 scale across each 16×16 tile. It requires a final
dimension divisible by 16 and allows a partial last row tile for activations.
PACT can transpose aligned frozen weights by rearranging codes and scales
without requantization. Scale storage is unchanged. Wider scale sharing can
increase forward error. Activations and upstream gradients remain lossy.
Requires NVFP4 weights or an expert precision plan containing them. MAGI-2
adaptive scaling requires uniform expert packing without precision plans,
pruning, consolidation, or basis transforms. With `scaled_mm_fp4`, grouped
paths that cannot quantize activations using the selected rule reject execution.
Validation uses `tests/test_compressed_weights_quantization.py` and
`tests/test_magi2_nf4_experts.py`; evaluate quality and cost with paired native
generations plus latency, peak VRAM, host RAM, and artifact-size measurements.

### `refiner_frozen_weight_quantization`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** empty, `none`, `fp8`, `int8`, `nf4`, `gguf_iq4`, `gguf_iq3`, `gguf_iq2`, `gguf_iq1`, `mxfp8_e4m3`, `mxfp4`, `nvfp4`

Frozen-weight format for a separately loaded refiner DiT. Empty inherits
`memory.frozen_weight_quantization`, except expert-only `w4a8`, which leaves
the separate refiner unquantized; an explicit value lets the base and refiner
use different storage formats. The provider must support compressed on-load
construction for its refiner. Packed integer codes and FP32 scale metadata retain
their storage dtypes when the model compute dtype is applied
([`pipeline.py`](mirai/core/models/lingbot_video/pipeline.py),
[`refiner.py`](mirai/core/models/lingbot_video/refiner.py)).

### `frozen_weight_quantization_strategy`

- **Type:** str
- **Default:** `"disabled"`
- **Allowed / range:** `disabled`, `auto`, `compressed_weights`

Quantization implementation strategy. `compressed_weights` supports every format listed above, including block-scaled FP8.

### `frozen_weight_packed_state_path`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** no control chars

Prebuilt packed compressed-weight state path; requires the matching `frozen_weight_quantization` value and the `packed_frozen_weight_state` capability. Generic compressed experts use `mirai.compressed_weights.packed_state`; providers whose native expert layout cannot implement that tensor contract may declare their own versioned, lineage-checked artifact through the same capability. MAGI-2 Preview uses a manifest plus one packed safetensors shard per routed-expert layer (`nf4`, `nvfp4`, or mixed precision) so each input mapping can be released before the next layer is restored.

### `expert_precision_plan_path`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** schema-v1 or schema-v2 JSON; requires frozen expert quantization

Optional mixed-precision expert plan. Schema v1 preserves one format per physical expert across w1/w2/w3. Schema v2 assigns each `(module, expert, projection)` independently from measured imatrix-weighted reconstruction error and exact packed byte cost; it verifies complete topology and the exact floating source-weight fingerprint before quantization. Heterogeneous projections retain native packed buffers, BF16 candidates use frozen buffers, and backward re-materializes frozen weights instead of retaining a dense copy in autograd ([`precision.py`](mirai/core/models/compressed_weights/execution/mixed_precision.py), [`mixed_precision.py`](mirai/core/models/compressed_weights/execution/mixed_precision.py)).

For MAGI-2 Preview, schema-v2 calibration also accepts experimental
`int2_peak` and `int3_peak` candidates via `--formats`. These are mixed-plan
formats only. Each 256-weight block stores packed affine codes plus FP32
scale, minimum and an exact peak with a one-byte index. A padded block
occupies 77 or 109 bytes respectively. The calibration budget includes
padding and metadata. The decoder reconstructs selected expert groups in
the requested compute dtype. Compare convergence and routing against the
original weights before using these lossy candidates.

### `expert_ptq_rare_audit`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Experimental report-only rare-expert PTQ degradation audit for `imatrix`, `alphaq`, and `contrast` expert-precision calibration. The audit correlates the selected plan's realized per-expert quantization error with routed calibration token counts, uses optional independent clip/sample counts when supplied, and explicitly marks zero-coverage experts as `unobserved` rather than treating missing evidence as zero error. Reports include observed/unobserved/rare counts, rare-to-common error ratio when defined, tie-aware Kendall agreement, deterministic bounded per-expert entries, and any fallback promotions. `False` preserves the existing report schema exactly unless `expert_ptq_min_calibration_tokens` is positive.

### `expert_ptq_min_calibration_tokens`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** integer `>= 0`; booleans are rejected

Minimum routed-calibration coverage fallback for expert PTQ planning. `0` is report-only: no assignment is forced by coverage. A positive value promotes every expert with strictly fewer observed calibration tokens (including zero-coverage experts) to the deterministic highest-precision candidate format before allocation. Candidate ordering uses bit width, then measured stored bytes when available, then the explicit candidate order. Promotions are recorded in the audit report and an infeasible byte budget fails explicitly rather than silently weakening the floor.


### `expert_input_scale_path`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** versioned expert-input-scale JSON; requires a schema-v2 precision plan containing at least one sub-4-bit projection

Experimental LingBot routed-expert correction. Empty disables the feature. The
artifact supplies one positive channel scale per MoE block; it acts on the
post-AdaLN tokens only after the router selects experts. Router, shared-expert,
and adjugate-expert inputs retain their original values. The configured plan,
expert and router source tensors, and router/module topology must match the
artifact fingerprints. It requires floating source loading, standard NVFP4
scaling, an unquantized router, and plan-driven mixed packed projections;
prepacked-state loading, on-load quantization, parametrized expert sources, and packed-state export are not
supported. The scale is loaded from this sidecar on each construction and is
not embedded in adapter checkpoints; retain the exact plan and scale files for
resume and inference. Checkpoint config lineage records their paths, not a
digest of their file contents.

Fit an artifact with a resident, floating-source training config that leaves
both `expert_precision_plan_path` and `expert_input_scale_path` empty. Use an
adapter target preset that does not parametrize the expert tensors, such as
`attn_only`. The `imatrix`, `alphaq`, and `contrast` expert precision CLI modes
and input-scale calibration preserve native source dtypes during placement so
plan fingerprints match the runtime source. Input-scale fitting requires no
active training policies because it replays captured forward inputs:

```bash
python scripts/tools/calibrate_expert_input_scale.py --config <floating-config.toml> \
  --plan <tensor-precision-plan.json> --output <input-scale.json> \
  --train-examples 8 --holdout-examples 4 --iterations 16 \
  --max-evaluations 36 --max-workspace-gib 8
```

The graph-free fit preflights encoder workspace and bounds retained example and packed-expert bytes; it scores
selected packed expert projections against paired floating-model predictions.
Its held-out MSE retains floating non-expert layers; it does not measure the
additional error of runtime dense-layer quantization. A proposed correction
that increases held-out MSE reverts to identity. For deployment evaluation,
run paired inference with and without the artifact using the same inputs,
precision plan and complete quantization configuration; report output quality,
latency, peak VRAM and peak host RAM. This end-to-end GPU evaluation is separate
from the calibration MSE.

```toml
[memory]
frozen_weight_quantization = "int8"
expert_precision_plan_path = "./tensor-precision-plan.json"
expert_input_scale_path = "./input-scale.json"
quantize_experts_on_load = false
```

### `expert_structured_sparsity`

- **Type:** str
- **Default:** `"disabled"`
- **Allowed / range:** `disabled`, `2:4`; no frozen quantization

Magnitude-prune frozen expert projections to exact NVIDIA 2:4 structure and dispatch through semi-structured CUDA linear when supported, with a dense mathematical fallback.

### `quantization_block_size`

- **Type:** int
- **Default:** `64`
- **Allowed / range:** —

Quant block size (nf4) (compressed_weights, [`specs.py`](mirai/core/moe/runtime/specs.py)).

### `weight_residency_strategy`

- **Type:** str
- **Default:** `"disabled"`
- **Allowed / range:** `disabled`, `block_swap`, `stream_disk`, `layer_pingpong`

For MAGI-2, `layer_pingpong` keeps the first `packed_vram_resident_layers` expert layers resident and streams NF4, NVFP4 or mixed buckets through two device slots. Mixed artifacts use their declared base format and retain their rotation lineage. Budget pinned RAM separately from block staging. Requires zero block swaps and sequential execution without compilation or graph capture. Training supports a single backward per forward. Standalone Ladder Side-Tuning
streams the frozen backbone only during forward. Layerwise accumulation holds
each layer across the microbatch window in each sweep. Checkpoint segment
reconstruction may require additional reads. Disk-tail reads rotate across
the primary shard and matching copies listed in the manifest's local layout
`shard_replicas` mapping. Telemetry counts replica submissions by path.

Frozen transformer-block residency policy ([`device_placement.py`](mirai/core/training/residency/device_placement.py), [`block_swap.py`](mirai/core/training/residency/block_swap.py)). `block_swap` retains immutable staging tensors in RAM. `stream_disk` atomically writes each non-resident block to a safetensors-backed mapping under the run output directory, defaults to streaming every block when `training.blocks_to_swap=0`, and uses the same bounded forward/backward residency schedule. It requires `block_swap_transfer_strategy="per_tensor"`; trainable adapter tensors are never written into the immutable backing files. On Linux, `python scripts/tools/probe_hw.py --path <model-dir>` can measure storage and PCIe H2D throughput and emit a calibrated residency configuration snippet.

### `stream_disk_keep_blocks_resident`

- **Type:** bool
- **Default:** `false`
- **Allowed / range:** strict boolean, `true` requires `weight_residency_strategy="stream_disk"` and pipeline support.

Experimental MAGI-2 Preview option. At zero training or inference swaps, keep
transformer blocks on device and stream packed experts from
`frozen_weight_packed_state_path`. No block offload directory is needed.
A positive swap count still requests block swapping. With the default, zero
training swaps streams every block and zero inference swaps leaves that policy intact.

### `packed_vram_resident_layers`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `0` through the packed layer count. Mutually exclusive with a positive `packed_vram_budget_gib`.

MAGI-2 Preview prefix for `layer_pingpong` or a packed `stream_disk` artifact with
a range reader. With `layer_pingpong`, K must leave at least one dynamic layer.
With `stream_disk`, the first K expert layers load as resident buffers. Remaining
layers use the configured stream and host cache. K equal to the layer count
creates no reader. For a partial prefix with block swapping, use
`block_residency_priority="index"`, disable adaptive swapping and leave at
least K blocks resident. Block swapping can still move fully loaded stores.

### `packed_pinned_host_layers`

- **Type:** optional int
- **Default:** unset
- **Allowed / range:** nonnegative, only with `layer_pingpong`

Keep H expert layers in pinned RAM immediately after the K resident layers.
Omit H or cover the full suffix for static host residency. Smaller values
enable experimental asynchronous shard reads for the remaining layers.
Zero streams the entire suffix from disk. The staged reader uses positional
reads with page-cache eviction where supported. Aligned artifacts can use
`packed_stream_backend` set to `direct_io` or `io_uring` with the corresponding
platform support. Compare step time and peak RSS
against static residency with identical packed weights and prompts.

### `packed_host_ring_slots`

- **Type:** int
- **Default:** `2`
- **Allowed / range:** positive, only with `layer_pingpong`

Each disk staging slot reserves one largest dynamic layer in pinned RAM.
No slots are allocated without a disk tail. Two slots allow reads to overlap
host-to-device copies. The pinned layer budget is at most H plus the slot
count times the largest layer size, separate from runtime and model overhead.

MAGI-2 packed export accepts `model.params.family_params.nf4_fuse_gate_up=true`
for NF4 and NVFP4. NVFP4 retains each projection's independent scales and
native orientation. Loading selects the paired projection from the manifest.

### `packed_vram_budget_gib`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** finite and nonnegative. Positive values require `packed_vram_resident_layers=0`.

Select the largest consecutive prefix fitting the budget using packed tensor
bytes, excluding shard headers. The same requirements as the layer count apply.
This budget excludes activations, other weights, allocator overhead and stream
staging. To keep all blocks and stream the suffix, for example, set
`stream_disk_keep_blocks_resident=true` and `packed_vram_budget_gib=8.0` under
`[memory]` with zero swaps. Evaluate parity with `tests/test_magi2_packed_stream.py`.

### `stream_disk_direct_shards`

- **Type:** bool
- **Default:** `false`
- **Allowed / range:** strict boolean; `true` requires `weight_residency_strategy="stream_disk"`

Default-off direct shard residency for explicit disk streaming. `false`
preserves the standard `stream_disk` behavior of writing immutable per-block
backing files under the run output directory. `true` requests that a provider
bind supported published safetensors shards directly as immutable backing
storage instead of writing those per-block copies. Providers or checkpoint
layouts that do not support direct shard binding fail explicitly; trainable
adapter tensors are never treated as immutable backing storage.

### `expert_weight_access`

- **Type:** str
- **Default:** `"auto"`
- **Allowed / range:** `auto`, `disabled`, `full_dequant`, `active_dequant`, `chunked_dequant`, `active_group_dequant`, `fused_kernel` ([`specs.py`](mirai/core/moe/runtime/specs.py))

Expert weight access pattern. With `fused_kernel`, activation rotation is shared by gate/up and the stored INT8 tensors are converted to FP32 GEMM operands at the operation boundary; SwiGLU and activation-space LoRA remain in the same chunk operation. This is compact INT8 storage with reference execution, not a packed-INT8 throughput claim. It requires INT8, chunk size > 1, and kernel backend `auto` or `rotated_int8` ([`experts.py`](mirai/core/models/compressed_weights/execution/experts.py), [`rotated_int8.py`](mirai/core/models/compressed_weights/quantization/rotated_int8.py)). MAGI-2 Preview NF4 supports `full_dequant`, `chunked_dequant`, and experimental `active_group_dequant`. Active-group execution compacts the flattened (head, expert) axis to groups with routed rows and dequantizes only those groups. It preserves sorted row order in training and inference. A positive `expert_dequant_chunk_size` bounds each materialization, and zero uses the full active group set subject to backend limits. MAGI-2 Preview rejects `active_dequant` and `fused_kernel`.

### `expert_dequant_chunk_size`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** —

Experts dequantized per chunk (for MAGI-2 Preview, groups of the flattened `head * num_experts + expert` axis); `0` resolves from device capabilities when `expert_weight_access="chunked_dequant"` (`compressed_weights`, [`expert_specs.py`](mirai/core/moe/runtime/specs.py)). In explicit disk mode, chunking converts singleton reads into bounded multi-expert range requests. Larger chunks reduce read operations but increase H2D traffic and transient dequantization storage; select the value from deployment measurements.

### `expert_device_cache_gib`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** >=0

Global byte-bounded cache of immutable INT8 expert operands on the compute device. Zero creates no resident entries and preserves demand transfer. Positive values are shared across every compressed MoE layer, cache only routed physical experts and their scales, evict before crossing the exact ceiling, and never retain BF16 weights. Other quantization formats fail explicitly. MAGI-2 Preview rejects any positive value: its packed experts are layer-resident state moved by the block-residency subsystem, so device residency for them is chosen with `training.blocks_to_swap`.

### `microbatch_weight_cache`

Default `false`. Experimental step-scoped reuse of frozen expert representations
during gradient accumulation. Requires LoRA, accumulation greater than one,
resident compressed grouped experts, `expert_weight_access="chunked_dequant"`,
`expert_dequant_chunk_size > 1`, vectorized torch/BMM execution, and a provider
with a shared device residency planner. INT8, NF4, FP8, MXFP4 and NVFP4 are
supported; MXFP4/NVFP4 require `moe_batched_dequant=false`. FP8 retains W8A8
forward math and caches FP32 weights used for input gradients. Specialized
kernels, compiled training, mixed-precision pools, direct selected-expert updates, disk-backed or
physical providers, and block swapping are rejected. The cache is cleared on
every accumulation exit, before the optimizer update, including skipped and
exceptional steps. In-place versioned writes and buffer rebinding invalidate
entries; source changes between forward and backward raise an error. Mutating a
buffer through `.data` without rebinding bypasses PyTorch version tracking and
is unsupported; explicitly invalidate the active cache before such a mutation.
The cache is ephemeral and does not enter checkpoints.

### `microbatch_weight_cache_gib`

Default `0.0`. Positive capacity in GiB is required when the cache is enabled;
the accepted range is 0–1024 GiB. The capacity is reserved in the provider's
device residency planner. Accounting includes the complete underlying storage
of retained source buffers and materialized representations, deduplicated across
entries. Oversize entries use the uncached path. This limit covers the cache's
retained storage, not transient operations or total device memory.
For a CUDA parity and peak-allocation probe, run
`python -m pytest tests/test_microbatch_weight_cache.py::MicrobatchWeightCacheTests::test_gpu_formats_and_peak_memory_probe -q -s`
on a CUDA GPU with bitsandbytes available.
That synthetic probe reports whole-fixture elapsed time, not a performance
claim. For evaluation, compare paired native training runs using
`scripts/train.py` with the same model, dataset snapshot, seed, accumulation,
and routing settings, toggling only this cache and its capacity. Record
steady-step latency, peak VRAM and host RAM together with loss and adapter
gradient agreement.

### `expert_device_cache_policy`

- **Type:** string
- **Default:** `"lru"`
- **Allowed / range:** `lru`, `routing_frequency`, `oled_temporal`, `mira_hot_stage`

Admission and eviction policy for the global expert-device cache. `lru`
preserves recency eviction. `routing_frequency` tracks a bounded recent set of
expert identities, rejects a cold candidate when it would displace a more
frequently routed resident, and admits a recurrent candidate once its observed
frequency exceeds the least-frequent resident. Frequency metadata is capped at
4096 identities and is cleared with the cache. Inert when
`expert_device_cache_gib=0`. The experimental `oled_temporal` policy uses bounded
previous-visit route history for optional asynchronous weight prefetch from
pinned CPU sources into the shared expert-cache reservation. It requires a
positive device-cache capacity, INT8 frozen weights, direct `chunked_dequant`
with chunk size at least 2, backend `auto` or `torch`, and an empty expert
precision plan. It is supported only in eager native inference with sequential
CFG and a compatible BF16/direct packed INT8 expert model; strict runtime guards
reject unsupported combinations. It may be combined with temporal feature
reuse, subject to that option's source and capacity requirements. Compare paired
runs at the same seed and geometry, including a
40%-capacity expert cache, and record output quality, hit rate, latency, peak
VRAM and host RAM. No performance claim is made
([`expert_device_cache.py`](mirai/core/models/compressed_weights/execution/expert_device_cache.py),
[`temporal_expert_cache.py`](mirai/core/moe/runtime/temporal_expert_cache.py)).

`mira_hot_stage` is an experimental two-tier admission policy inspired by Mira.
It uses a HOT demand partition and a STAGE
prefetch partition inside the existing expert-cache reservation. Measured H2D
time, previous-visit demand and physical row size determine savings per byte;
ties use the physical key. A demand hit promotes a staged pair without copying
or reserving it twice; pending transfers and leased readers cannot be evicted.
It requires the pinned temporal-weight path described above, a matching cost
profile, and sequential native LingBot inference. It supports ordinary INT8
rows and the `expert_svd` physical pair provider; factor pairs are stored and
accounted at their actual per-expert rank. Feature reuse, learned prefetch, CPU
miss execution, LoRA expert adapters, other physical weight providers, and
ragged intermediate-width layouts are unsupported.
Compare identical seeds and geometry with `lru` and `oled_temporal`, recording
output parity, transferred bytes, hit rate, latency, peak VRAM and host RAM.

### `expert_device_cache_hysteresis_ratio`

- **Type:** float
- **Default:** `1.0`
- **Allowed / range:** finite, at least `1.0`

Experimental multiplier on each victim's score. A positive cache and
`routing_frequency`, `oled_temporal` or `mira_hot_stage` are required for
nondefault thresholds. Both defaults preserve the policy's native tie rules.

### `expert_device_cache_hysteresis_margin`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** finite, nonnegative

Additive threshold in policy units (observations, predicted tokens or savings
per byte). With either threshold enabled, admission requires a score strictly
above `ratio * victim_score + margin` for every displaced row, including
across lookahead layers. L+2 cannot displace L+1. With default thresholds,
L+1 takes precedence over L+2 regardless of token counts. With hysteresis,
L+1 must also clear the threshold using predicted tokens for both rows.
Scoring covers predicted rows independently of the transfer limit. The cache
reserves metadata for predicted residents first, then for the highest-ranked
remaining candidates, up to 4,096 rows by default. Scheduling fails explicitly
if predicted residents alone exceed this metadata capacity.
The current layer remains protected during budget lending. For example,
compare ratio `1.25` and margin `4` against defaults on identical route traces,
checking output parity, evictions, transferred bytes, latency and peak memory.

The explicit `cache.lend_vram_budget(owner, lend_bytes, planner=planner,
cache_reservation="expert_device_cache")` context temporarily reduces effective
capacity. Route overlapping loans through the same cache, planner and
reservation. The base `capacity_bytes` stays fixed. Exit restores budget
without refilling evicted rows. Cache snapshots always include
`effective_capacity_bytes`, `lent_bytes`, `active_lends`, `lend_count`,
`hysteresis_ratio`, `hysteresis_margin` and `hysteresis_rejections`, including
when thresholds are at their defaults and no loans are active.

### `expert_device_cache_hot_fraction`

- **Type:** float
- **Default:** `0.5`
- **Allowed / range:** finite and strictly between `0` and `1`

Fraction of the expert-cache byte capacity reserved for HOT when
`expert_device_cache_policy="mira_hot_stage"`. The remainder is STAGE. Both
partitions must hold at least one byte. Other policies require the default.

### `expert_device_cache_cost_profile_path`

- **Type:** string
- **Default:** `""`
- **Allowed / range:** empty or a `mirai.expert_tier_cost.v1` / `mirai.expert_tier_cost.v2` JSON file

Required with `mira_hot_stage` and empty for other policies. The profile must
come from measurements on the target device and exactly cover the current
physical expert rows. The top-level object contains `schema`, `device_name`,
`capability` (two integers), and `entries`. Each entry contains `namespace`
(the bound module name followed by `:` and the projection), zero-based
`expert`, `tensors` (INT8 and scale, in that order), `resident_seconds`, and
`transfer_seconds`. Each tensor descriptor contains `shape`, `stride`, `dtype`
(for example `torch.int8`), and `bytes` for one contiguous expert row. Timings
are nonnegative finite seconds per access; transfer time measures the pinned
host-to-device pair. The runtime validates device identity, every row layout,
and complete coverage before loading any tier entry. Profiles are at most
16 MiB and 65,536 entries. Cache state is ephemeral and revalidated for each
generation; a changed layout or device requires a new profile.
During a generation, normal in-place changes or rebinding of the pinned source
tensors are rejected. Mutations through `.data` can bypass PyTorch version
tracking and are unsupported.

For `expert_svd`, v2 entries additionally contain `representation` equal to
`"svd_u_vt.v1"`; the two tensor descriptors describe contiguous `U[out,rank]`
and `Vt[rank,in]` factors. The `measurement` object contains
`activation_dtype="torch.bfloat16"`, `rows`, `warmup`, and `repeats`.
After loading the pipeline with pinned factors and binding its expert cache,
capture measurements on a dedicated target GPU
(here `pipeline` is the loaded LingBot pipeline):

```python
import json
from mirai.core.models.lingbot_video.pipeline import LingBotVideoSparseMoeBlock
from mirai.core.moe.runtime.expert_tier_cache import measure_svd_tier_profile
from mirai.core.moe.runtime.temporal_expert_cache import TemporalExpertLayer

layers = tuple(
    TemporalExpertLayer(f"blocks.{i}.ffn.experts", block.ffn.experts)
    for i, block in enumerate(pipeline.transformer.blocks)
    if isinstance(block.ffn, LingBotVideoSparseMoeBlock)
)
profile = measure_svd_tier_profile(layers, device="cuda:0", rows=128,
                                   warmup=3, repeats=10, max_sample_bytes=1 << 30)
with open("expert-tier-profile.json", "w", encoding="utf-8") as handle:
    json.dump(profile, handle)
```

The helper measures pinned-pair transfer and resident factor multiplication
separately with CUDA events. `max_sample_bytes` bounds its estimated live tensor
payload per projection, including casts and activations; framework workspaces and
allocator overhead are additional. Demand is a previous-visit forecast, while
the measured transfer time divided by physical bytes determines the per-access
saving. The cache exposes demand and prefetch transfer bytes separately.

### `expert_transfer_profile_path`

- **Type:** string path
- **Default:** `""`
- **Allowed / range:** empty or a `mirai.expert_transfer_profile.v1` or `mirai.expert_transfer_profile.v2` JSON artifact

Loads hardware calibration recommendations for `expert_device_cache_gib` and
`packed_stream_prefetch_depth` only when their explicit values remain zero.
Only `int8` profiles may recommend a device-cache allocation; other formats
recommend transfer lookahead while leaving the INT8-only cache disabled.
Malformed, unknown-version, and incomplete artifacts fail during runtime-policy
construction. Before model placement, the provider compares the recorded GPU
name, compute capability, and normalized expert format with the resolved runtime
and fails on any mismatch. Empty performs no file access. Regenerate a profile
when the GPU or expert storage format changes
with `scripts/agent/probe_moe_runtime.py --expert-transfer-profile-out <path>`
on an explicitly leased GPU
([`expert_transfer_profile.py`](mirai/core/moe/runtime/expert_transfer_profile.py)).

For MAGI-2 Preview and LingBot Video, add `--expert-minimum-probe-ratio`
with a value in (0, 1] when generating a profile to opt into v2. For example,
`0.75` requires at least 75% of the calibration probe's pinned H2D rate at
device placement. Both probes use one warmup and the median of five 4 MiB
copies. A busy bus can trigger rejection. Retry on an idle machine before
recalibrating. This check covers H2D only and does not measure storage speed.
The profile binds the GPU UUID, NVIDIA driver (requires `nvidia-smi`), PyTorch
and CUDA build to a digest. Optionally add `--expert-packed-path <path>` with
the MAGI-2 packed directory or LingBot index or safetensors file. Placement
checks the configured artifact's filesystem device and filesystem ID where
available, plus the exact manifest, index or header and its enclosing file
size. Metadata is limited to 100 MB. Changes to tensor contents alone are
not detected. Use the same artifact representation at placement.
Remounting can change these identifiers. They do not identify individual
physical drives behind a shared volume. Omit both flags to retain v1 behavior.

### `expert_cpu_offload_policy`

- **Type:** str
- **Default:** `"static_tokens"`
- **Allowed / range:** `static_tokens`, `roofline`

`static_tokens` preserves the family's existing CPU token threshold. The
experimental `roofline` policy uses a recorded hardware profile and live,
host-visible group counts to choose a CPU/GPU partition. MAGI-2 supports it
for host-backed packed streams with `moe_expert_autograd="segmented_recompute"`,
`moe_routed_gemm="disabled"`, BF16 inputs, the `bmm` forward backend, and
family parameter `expert_cpu_max_tokens=0`.
It uses the hybrid dispatcher's existing counts synchronization. MAGI-2's
stream cache is a host cache, so its groups are treated as uncached on GPU.
The newer device-mask temporal cache remains on its existing device-only path.
Other families reject `roofline`. Expert outputs are combined in canonical
slot order with an FP32 accumulator. CPU and CUDA expert arithmetic can still
differ; this is not a bitwise placement-invariance guarantee.

### `expert_cpu_roofline_profile_path`

- **Type:** string path
- **Default:** `""`
- **Allowed / range:** empty with `static_tokens`, a `mirai.hetero_expert_profile.v1` or `mirai.hetero_expert_profile.v2` JSON file with `roofline`

For training, add `--training-lora-rank N` to the calibration command below.
Use the configured adapter rank (1 to 256) or 0 without an adapter. This
produces v2 and adds `training_lora_rank` and `training_seconds`. Each
`[rows, CPU seconds, GPU seconds]` entry compares synchronized wall-clock
medians on identical BF16 inputs with host FP8 weights. The two placements
alternate order. Both include activation and weight transfers as needed,
an upstream low-rank projection when enabled, a single routed slot, FP32
combination, loss, input, score and adapter gradients. The probe uses one
expert in RAM. It excludes SSD misses and optimizer work.

With v2, CPU execution requires a strictly faster measured CPU time at
the exact group row count and all six FP8 fields in the host cache at
placement. Other groups stay on GPU. The ordinary roofline search can
further restrict CPU placement. Use unrotated FP8, torch activation and
`bmm` for both forward and input gradients. Routed expert LoRA and the
native inference-only CPU library are unsupported. Confirm end-to-end
step time and quality on the intended dataset before enabling this policy.

Loads one bounded, fixed-shape profile per policy configuration. Fields are
`schema`, `gpu_name`, `cpu_name`, `expert_format`, `cpu_backend`, `cpu_threads`,
`projection_shapes` (three `[K,N]` matrices), `expert_bytes`, `h2d_bytes_per_second`,
`cpu_read_bytes_per_second`, `cpu_curve`, `gpu_curve`,
`cpu_overhead_seconds`, `gpu_overhead_seconds`, `transfer_cpu_fraction`, and
`protocol`. Curves are `[routed_rows, seconds]` pairs beginning with `[0,0]`,
with at most 32 increasing row counts and nondecreasing times. The CPU curve
models fused compute by aggregate rows, while the GPU curve models one expert;
the scheduler takes the maximum of CPU compute and weight-read time and models
GPU transfer and execution overlap. Values outside measured points are linearly
extrapolated. Rates are bytes per second and times are seconds. Record the
measurement method, thread count, synchronization, weight format, shapes, and
sample counts in `protocol`. GPU name, `platform.processor() or
platform.machine()`, format, CPU backend, thread count, and shapes must match
the runtime. For example, on an exclusively leased GPU, create a bounded FP8
profile for a `128 x 256` expert with:

```bash
python scripts/agent/calibrate_hetero_experts.py --device cuda:0 --input-width 128 --hidden-width 256 --rows 1,4,16,64 --holdout-rows 2,8,32 --warmup 2 --samples 5 --output hetero_fp8_128x256.json
```

Substitute the actual expert dimensions before using a synthetic profile. To
measure a physical expert from a uniform FP8 MAGI-2 packed artifact, instead
select a layer name from its manifest and a zero-based physical group:

```bash
python scripts/agent/calibrate_hetero_experts.py --device cuda:0 --packed-state <packed-directory> --layer <layer-name> --group 0 --rows 1,4,16,64 --holdout-rows 2,8,32 --output hetero_fp8_group.json
```

The probe reads only the selected group's FP8 code and scale slices, derives
dimensions from the artifact, and records the manifest and selected payload
SHA-256 digests in `protocol`. Before binding a checkpoint-backed profile,
MAGI-2 verifies the manifest used by the bound host stream and hashes the six
code and scale slices of the selected physical group through that same stream.
Manifest or payload mismatches, malformed source declarations, and ambiguous
checkpoint claims fail explicitly. The manifest is limited to 4 MiB and the
selected group to the calibration shape bounds; verification occurs once per
profile binding, without per-layer payload reads. Legacy free-text and synthetic
profiles remain supported without checkpoint verification. Hardware, format,
backend, threads and shapes must also match at execution. Use a representative
group and regenerate the profile when relevant hardware, software, shape or
workload conditions change.
Mixed, fused and non-FP8 packed artifacts are not supported by this producer.
The probe measures a single-expert MLP on both devices, a host copy, and a
pinned H2D tensor copy, recording the transfer bytes and median seconds. The
GPU curve uses resident weights; it does not measure the packed-stream transfer
or its device buffer path. It rejects the profile when held-out single-expert
curve errors exceed its configured bound. CPU fused-call behavior and actual
transfer/compute overlap are approximations, not measured by this probe; run a
representative static-threshold A/B before making performance decisions. The
CPU contract also contains a synthetic fixture whose values are not hardware
measurements. When using the optional native CPU library, add
`--cpu-fp8-library <library>` to calibrate that lane. Match the runtime's
PyTorch CPU thread count to the profile's `cpu_threads`.

### `expert_cpu_fp8_library_path`

- **Type:** string path
- **Default:** `""`
- **Allowed / range:** empty, or a compiled FP8 CPU library with `roofline`

An explicitly loaded, inference-only FP8/BF16 CPU lane for uniformly packed
FP8 MAGI-2 experts. Build the provided
[`fp8_cpu_avx512.cpp`](mirai/core/models/compressed_weights/execution/fp8_cpu_avx512.cpp)
on Linux x86-64 with a C++17 compiler, for example:

```bash
c++ -O3 -std=c++17 -fPIC -shared mirai/core/models/compressed_weights/execution/fp8_cpu_avx512.cpp -o libmirai_fp8_cpu.so
```

Set the path to the resulting library. Unsupported CPUs and non-BF16 inputs use
the PyTorch CPU reference; malformed payloads and an invalid library fail
explicitly. The native lane rounds scaled FP8 weights to BF16 and accumulates
FP32 products with BF16 activations, matching the reference operand preparation.
Accumulation orders can differ. Compare outputs with tolerance on the target
workload. No native library is loaded when the path is empty.

### `device_residency_budget_gib`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** >=0

Optional shared VRAM-residency ceiling across the routed-expert device cache, always-resident transformer blocks, and the block-transfer window. Zero disables enforcement without changing placement. Positive values fail before training when independent reservations exceed the common byte budget.

### `unified_paged_vram_pool`

For the MAGI-2 Preview packed inference graph, experimental
`MIRAI_CUDA_VMM_POOL=1` allocates CUDA driver pages outside the PyTorch
allocator. The pool budget still includes all physical pages. Fragmented
free pages can back one contiguous graph input workspace without evicting
weights. Requires CUDA VMM and a page size divisible by the device allocation
granularity. Disabled by default. Mapping costs depend on the driver.

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** `False`; `True` only with a positive `unified_paged_vram_pool_gib` for compatible MAGI-2 Preview inference, or for training when `unified_paged_vram_pool_training=true`

Experimental MAGI-2 Preview inference mode. For inference, packed routed
experts remain in host RAM while the rest of the transformer is placed on CUDA. One shared
arena stages each layer's fields, page table, and gather workspace for persistent
packed CUDA Graph execution. Inference use requires a uniform fully loaded INT4, NVFP4,
MXFP4, IQ2_XS, IQ3_XXS or IQ4_XS artifact or on-load packed weights, the matching
`expert_fused_*` family setting, `expert_persistent_packed=true`, and
`expert_weight_access="full_dequant"` (`auto` resolves to that mode). Packed
projection dtypes must be FP16 or BF16. Expert LoRA, expert aliases, graph-cache
entries, base block swapping, disk streaming, expert device and feature caches,
RhymeFlow and compilation are unsupported. Other model families reject this
setting for inference. Training rejects it unless
`unified_paged_vram_pool_training=true`; that training mode is governed by the
separate key below and does not itself enable the inference graph behavior
above. A separately loaded refiner may still use
`inference.refiner_blocks_to_swap` after the base transformer and arena have
been released. Except for explicitly pooled graph buffers described below, the
arena excludes graph allocations, activations, temporary pinned host copies,
and all other model tensors. Transfers and page
reuse are ordered on the execution stream, with at most two invocations in
flight before host backpressure. Changing the graph input bucket and teardown
also wait for completion. Group boundaries are checked on the device; invalid
boundaries report an asynchronous CUDA assertion. By default the graph covers
each packed expert computation. The separate `sampler_graph="required"` mode
captures the full native transformer for fixed two-branch and conditional-only
CFG layouts while the sampler, scheduler, CFG cache and CFG blend remain outside
the graph. Nested CUDA capture is unsupported. Compare output
parity, latency, peak VRAM and host RAM with resident packed inference on a
representative generation before using this experimental mode.

### `unified_paged_vram_pool_training`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** `True` only with `unified_paged_vram_pool=true`, a positive `unified_paged_vram_pool_gib`, and `unified_paged_vram_direct_fp4=false`

Experimental training-mode lifetime contract for the shared paged pool. The
trainer constructs a generation-checked `TrainingPagedPoolManager`, exposes it
to pipeline integrations that explicitly bind it, and executes every gradient
accumulation step inside one non-nested step scope. Ready unpinned entries are
dropped at step exit; active reader or writer leases, pending transfers, and
retired pages fail closed. Handles superseded by eviction, slot reuse, or
workspace resize raise `PageGenerationMismatchError`. Both sequential and
layer-wise accumulation may use this mode subject to their other constraints.
The key does not itself enable inference graph capture or direct FP4 paging,
and no quality, latency, or memory advantage is claimed.

### `unified_paged_vram_direct_fp4`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** `True` with `unified_paged_vram_pool=true`, compatible NVFP4 or MXFP4 packed experts, and `sampler_graph="off"`

Enables direct device page-table reads of packed expert fields during per-layer
CUDA Graph replay. The arena omits the contiguous gather workspace. The packed
fields, page table, and any configured graph input workspace still count toward
the arena budget. The setting fails when the direct FP4 backend is unavailable.

### `unified_paged_vram_pool_gib`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** finite and >=0; >0 with `unified_paged_vram_pool=true`

Maximum bytes for the shared paged arena, expressed in GiB. If
`device_residency_budget_gib` is positive, it also bounds the arena reservation.
The required fixed-size pages must fit both limits before device placement.

For inference use with the paged arena enabled, MAGI-2
`family_params.paged_graph_input_workspace_pages`
can reserve additional 64 KiB pages inside these limits. The default `0` keeps
routed input rows, group ends and packed MLP intermediates in separate tensors.
A positive integer places fixed graph rows, group ends, gate, up, hidden,
output and persistent-kernel tile metadata in one contiguous workspace sharing
pages with cached expert weights. Larger input buckets can evict idle weights
before new graph capture. Placement minimizes the number of weight pages evicted.
When two spans have equal eviction cost, placement prefers the span whose
first evicted weight is needed later in the upcoming packed layer. Weights
outside that layer have lowest retention priority in this tie-break. The
configured pages must cover every listed buffer. Insufficient space raises an error.

For bucket size `B`, input width `D`, intermediate width `H`, output width `O`,
group count `G`, input element size `R`, hidden/output element size `W` and
group-end element size `I`, the successive buffer sizes are `B*D*R`, `G*I`,
`B*H*R`, `B*H*R`, `B*H*W`, `B*O*W`, `G*I` and `G*4` bytes. Each buffer
starts at the next address aligned to its own element size. The `torch`
activation backend adds two FP32 buffers of `min(B, 4096)*H*4` bytes each to
that same workspace. Round the total up to 64 KiB pages. The returned result
is cloned outside this workspace. Other CUDA allocator memory, including
possible cumulative-sum scratch and contiguous copies, remains separate.

### `quantize_experts_on_load`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** requires a supported frozen-weight quantization format

Quantize routed experts while checkpoint tensors are loaded, avoiding a persistent dense copy (compressed_weights, runtime provider). For MAGI-2 Preview this removes the dense expert parameters before any shard is opened and packs each routed tensor as it is read, so the released BF16 expert stack never exists in host memory as one copy; without it the same packing runs only after the full checkpoint has loaded.

### `router_quantization`

- **Type:** str
- **Default:** `"disabled"`
- **Allowed / range:** `disabled`, `int8_per_channel`

Frozen-router storage policy. `int8_per_channel` replaces the frozen router matrix with symmetric per-output-channel INT8 values and FP32 scales. The model provider defines compatibility with router adapters and calibration artifacts.

### `router_quantization_calibration_path`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** no control characters; requires `router_quantization="int8_per_channel"`

Optional EAQuant calibration artifact consumed while frozen router INT8 storage is created. Loading verifies the complete router inventory, dimensions, top-k topology, and exact fingerprint of the still-floating source weights before installing calibrated scales. Empty preserves the established absmax per-output-channel quantizer exactly.

### `moe_kernel_backend`

- **Type:** str
- **Default:** `"auto"`
- **Allowed / range:** `auto`, `torch`, `rotated_int8`, `w4a8_int8`, `compiled_packed`, `megablocks`, `grouped`, `flashinfer`, `flashinfer_nvfp4`, `flashinfer_nvfp4_w4a16`, `flashinfer_nvfp4_sm12x_pdl`, `flashinfer_nvfp4_lora`, `flashinfer_grouped` ([`kernels.py`](mirai/core/moe/runtime/kernels.py))

MoE execution backend. `rotated_int8` requires INT8 frozen weights with chunked access and moves the stored-weight rotation onto activations before batched multiplication. `compiled_packed` uses shape-specialized TorchInductor decode kernels for GGUF IQ4/IQ3 or microscaling storage (`mxfp8_e4m3`, MXFP4, NVFP4) before grouped GEMM and fails if compilation is unavailable. `megablocks` requires `megablocks.ops` and `grouped_gemm`. `grouped` selects a model-family-owned grouped-GEMM expert seam and has no generic implementation; MAGI-2 Preview implements it for training with frozen experts ([`grouped_moe.py`](mirai/core/models/magi2_preview/grouped_moe.py)) and other families reject it. With MAGI-2 NF4 experts, `auto` resolves to that seam and `torch` is rejected, because the vendored per-expert reference loop reads the dense expert tensors packed storage replaces.

`w4a8_int8` requires `frozen_weight_quantization="w4a8"`, canonical
frozen SwiGLU experts, chunked access, CUDA SM80+, and Triton. Packed
four-bit weights expand to transient INT8 operands; rotated activations
are quantized per row before INT32 accumulation and scale epilogues.
Backward uses high-precision decoded weights with a straight-through
activation-quantization gradient. A8 forward arithmetic is approximate
relative to the weight-only reference. Explicit backend selection never
falls back when the integer kernel is unavailable.

`flashinfer` is experimental and requires MXFP4 frozen experts,
`active_dequant` or `chunked_dequant` access, and SiLU gated MLPs. Training and
gradient-bearing calls use the differentiable per-expert reference. Inference
requires FlashInfer 0.7.6, resident weights with unit global scales, and BF16
input. The option requires standard expert autograd, host dispatch without
counting sort, disabled routed GEMM fusion, and no explicit grouped GEMM backend.
Inference rejects SwiGLU7, streamed weights, expert remapping, channel masks,
routed adapter gates and active observers. External CUDA graph capture is unsupported.
The default `auto` path does not import FlashInfer.

Inference without expert LoRA requires SM120 or SM121, CuTe DSL and CUDA 13,
hidden width divisible by 128, and intermediate width divisible by 32. It
reorders existing weight codes and converts their scales to FlashInfer's layout
without requantizing the weights. FlashInfer also quantizes activations, so the
result is approximate relative to the weight-only reference. Each layer owns a
device- and stream-bound workspace and returns an independent output.

Inference with expert LoRA uses portable FlashInfer BGMV on SM90, SM100, SM103
or SM107 with dequantized base projections. Each adapter rank must be 8, 16, 32
or 64; input and output widths must be 384, 736, 768, 1024, 1344, 1472, 1536,
1856, 2048, 2112, 2688, 2816, 2880, 2944, 3072, 4096, 5120, 5888, 7168,
8192, 10240, 14336, 16384 or 28672. Width 512 is zero-padded to 736 for BGMV.
Expert selection masks and LoRA scaling are supported; timestep and TC-LoRA
gates, condenser adapters, adapter observers and active dropout are rejected.
The per-route LoRA deltas enter the gate and up projections before the gated
product, and the down projection before routing weights are applied. Route
expansion is processed in chunks of at most 2048 slots; the chunk size is also
limited by a 64 MiB estimate for expanded activations. Output storage, LoRA
factors, and one dequantized expert are additional. BGMV may round differently
from the per-expert reference. SM120/SM121 with expert LoRA, grouped FP8 and
grouped MXFP8 are not supported by this option. On an exclusive supported GPU,
run `MIRAI_REMOTE_GPU_TESTS=1 python -m pytest mirai/core/models/compressed_weights/contracts/flashinfer_moe.py -k real_bgmv_lora -q`
for the BGMV/reference parity probe.

`flashinfer_nvfp4_sm12x_pdl` selects the modular FlashInfer 0.7.6 NVFP4 expert
backend with programmatic dependent launch enabled. It requires SM120 or SM121,
CUDA 13 or later, CuTe DSL, resident NVFP4 experts with canonical SiLU gating,
and hidden and intermediate widths divisible by 128. Gate and up weights must
share the same global scale within each expert. The provider quantizes the
BF16 input and gated intermediate to NVFP4. Training and gradient-bearing
calls use the differentiable reference. Mirai CUDA Graph replay and fused expert
LoRA are unsupported in this mode.

`flashinfer_nvfp4` and `flashinfer_nvfp4_w4a16` explicitly select experimental
B12x NVFP4 weight inference with FP4 and BF16 activations respectively. Both
require `frozen_weight_quantization="nvfp4"`, resident uniform-format experts,
`active_dequant` or `chunked_dequant` access, canonical SiLU gated MLPs, BF16
inputs, SM120/SM121, CUDA 13, FlashInfer 0.7.6 and its CuTe DSL dependencies.
Hidden width must be divisible by 128; intermediate width must be divisible by
16, or by 32 for W4A16. The same execution-policy restrictions as `flashinfer`
apply. Expert LoRA, remapping, masks, observers, streaming and external CUDA graph capture
are unsupported for inference. Training and gradient-bearing calls use the
differentiable reference.

```toml
[memory]
frozen_weight_quantization = "nvfp4"
frozen_weight_quantization_strategy = "compressed_weights"
expert_weight_access = "active_dequant"
moe_kernel_backend = "flashinfer_nvfp4" # or "flashinfer_nvfp4_w4a16"
```

The two first projections must have exactly equal positive finite FP32 global
scales for each expert. Stored E2M1 bytes and nonnegative finite UE4M3 block
scale bytes are reordered and swizzled without requantization; the down
projection keeps its own global scale. Independently quantized gate and up
projections generally do not satisfy the shared-scale requirement and are
rejected. W4A16 also rejects nonzero UE4M3 subnormal block scales and global
scales outside its FP32 repacking range. W4A4 uses a unit global activation
scale at both projections, with per-block quantization; its results are
approximate relative to the weight-only reference. W4A16 retains BF16
activations and may differ because of arithmetic and rounding order. W4A4's
unit activation scale is not calibrated and may lose small activations.

To prepare compatible gate/up weights from the original dense source, quantize
each expert's `[up, gate]` rows together, split at `I * H / 16` blocks, and
install both halves with the same global scale. For a `CompressedGroupedExperts`
module with NVFP4 format, and dense tensors `up` and `gate` shaped `[E, I, H]`:

```python
import torch
from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
    MicroscalingMeta, quantize_microscaling,
)

E, I, H = up.shape
assert gate.shape == up.shape and H % 16 == 0
parts = {"up": ([], []), "gate": ([], [])}
globals_ = []
for expert in range(E):
    codes, scales, global_scale, _ = quantize_microscaling(
        "nvfp4", torch.cat((up[expert], gate[expert]), dim=0),
        nvfp4_scale_rule="standard",  # must match the module's configured rule
    )
    split = I * H // 16
    for role, start in (("up", 0), ("gate", split)):
        parts[role][0].append(codes[start:start + split])
        parts[role][1].append(scales[start:start + split])
    globals_.append(global_scale)
meta = MicroscalingMeta("nvfp4", 16, (I, H), 0)
for role in ("up", "gate"):
    codes, scales = parts[role]
    experts.load_microscaling_packed_weight(
        experts.projection_for_role(role), packed=torch.stack(codes),
        scales=torch.stack(scales), global_scales=torch.stack(globals_),
        shape=(E, I, H), meta=meta,
    )
```

This procedure quantizes the dense source again; it is not a lossless conversion
of independently quantized artifacts. The down projection is prepared normally.
To persist a complete model, use `save_compressed_weights_packed_state` on the
model root and select the resulting artifact with
`frozen_weight_packed_state_path`.

Mirai estimates weight packing and route-related temporaries before allocation
and rejects an estimate above 4 GiB. Resident source weights, FlashInfer's own
workspace and allocator overhead are additional. Each layer owns a device- and
stream-bound workspace and returns an independent output. CPU contracts are
`python -m pytest mirai/core/models/compressed_weights/contracts/flashinfer_moe.py -q`;
on an exclusive SM120/SM121 GPU set `MIRAI_REMOTE_GPU_TESTS=1` and run the same
file with `-k real_b12x_nvfp4`. Compare a representative video inference against
the weight-only reference for output quality, latency and peak device memory
before relying on either mode.

`flashinfer_nvfp4_lora` selects experimental per-expert NVFP4 projection
inference using [FlashInfer 0.7.6 `mm_nvfp4_lora`](https://docs.flashinfer.ai/generated/flashinfer.gemm.mm_nvfp4_lora.html)
on SM100 or SM103. It requires resident uniform NVFP4 experts, standard NVFP4
scaling, BF16 inputs, SiLU gated MLPs, and hidden and intermediate widths divisible
by 256. The same execution-policy restrictions as `flashinfer` apply. Optional
standard gate, up and down expert LoRA factors require rank 32, 64 or 128;
composite adapters, expert-selection masks, routed gates, active dropout,
observers, expert caches, remapping, streaming, compilation and CUDA graph
capture are unsupported. Activations must be finite; the effective base scale
must be a positive normal FP32 value and the adapter scale must be finite and
normal or zero. Training and gradient-bearing calls use the differentiable
reference.

Each expert projection retains its own stored weight scale. Activations are
quantized per routed expert and chunk, and LoRA A consumes the BF16 projection
input before quantization. Gate and up LoRA corrections precede the gated
product; down LoRA precedes the single application of the routing weight. The
base GEMM and LoRA use independent scales, so the result is approximate relative
to the weight-only reference. Packing one projection is limited to a 1 GiB
estimate, and route chunks to 2048 slots and a 64 MiB activation estimate;
resident inputs, output and FlashInfer workspace are additional. Evaluate
representative per-expert projections and routed video inference against the
weight-only reference, including output quality, latency and peak device memory,
before relying on this experimental backend. The CPU contracts run with
`python -m pytest mirai/core/models/compressed_weights/contracts/flashinfer_nvfp4_lora.py -q`;
on an exclusive SM100/SM103 GPU set `MIRAI_REMOTE_GPU_TESTS=1` and run the same
file with `-k real_sm100` to compare against a two-stage W4A4 reference.

`flashinfer_grouped` is an experimental, explicit option for native routed
SiLU-gated experts stored as `fp8` or `mxfp8_e4m3`. It requires
`active_dequant` or `chunked_dequant` access, standard expert autograd,
host dispatch without counting sort, disabled routed GEMM fusion, no explicit
grouped GEMM backend, resident uniform-format weights, and no precision plan.
Training and gradient-bearing calls use the differentiable reference. Inference
requires FlashInfer 0.7.6, CuTe DSL, CUDA 12.8 or newer, SM120, BF16 inputs,
and hidden and intermediate widths divisible by 128. It rejects expert LoRA,
expert remapping, channel masks, routed adapter gates, observers, streaming, and
CUDA graph capture. The default `auto` path does not import FlashInfer.

The grouped path preserves stored FP8 codes and 128×128 FP32 weight scales or
MXFP8 codes and rowwise 32-value UE8M0 scales. It packs the first projection as
`[up, gate]`, quantizes activations at both projections, and retains signed route
scores and masked slots. Results are approximate relative to a weight-only
reference. Each call rebuilds temporary weight layouts; a conservative estimate
of PyTorch weight-packing and route-expanded activation preparation is capped at
4 GiB before allocation. Stored weights, final outputs, allocator overhead, and
FlashInfer's own workspace are additional.

CPU layout and gradient contracts: `python -m pytest
mirai/core/models/compressed_weights/contracts/flashinfer_grouped_moe.py -q`.
On an exclusive SM120 device with FlashInfer 0.7.6, set
`MIRAI_REMOTE_GPU_TESTS=1` for the two-stage FP8 and MXFP8 reference probes.

### `flashinfer_graph_max_tokens`

- **Type / default:** integer / `0` (disabled)
- **Allowed / range:** `0`–`8192`

An experimental LingBot inference option for `flashinfer`, `flashinfer_nvfp4`,
or `flashinfer_nvfp4_w4a16`. A positive value sets the fixed token capacity for
one internally captured B12x graph. Set `training.compile = false`. Expert
LoRA and external graph capture are unsupported. Training and calls requiring
gradients continue to use the reference path.

The first eligible layer retains the single graph slot for the lifetime of the
shared backend; other layers use their ordinary B12x eager workspaces. No graph
workspace is shared between layers. Inputs up to capacity are padded with zero
activations, `-1` route IDs and zero route scores. Larger calls and source
tensors without version counters use eager execution. The graph is rebuilt when
its source tensors or versions, device, caller stream, expert geometry, top-k,
or quantization mode change. It is drained on model device conversion or backend
reconfiguration, and returned outputs are independent copies.

The graph stages BF16 inputs, int32 route IDs, FP32 scores, and the BF16 wrapper
output within a 64 MiB combined limit. A conservative preparation estimate must
also remain at most 4 GiB. One graph and its workspace are retained; FlashInfer's
workspace and CUDA graph allocator overhead have no guaranteed byte limit in
this option and are additional to the stated limits. Measure peak device memory
for the chosen capacity and model. Compare a representative video against eager
B12x for output, latency and peak device memory; replay has no speed claim.

### `cuda_memory_fraction`

- **Type:** float
- **Default:** `1.0`
- **Allowed / range:** in (0, 1]

CUDA memory fraction cap ([`memory_safety.py`](mirai/core/training/residency/memory_safety.py)).

### `minimum_system_memory_gib`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** >=0

Floor on **available (free)** host RAM, not a statement of total RAM required. Residency and packed-state paths abort when the free reading falls below this, and the block-swap pinned budget is `min(free_ram - this, max_pinned_host_gib)`. A value near a machine's total RAM aborts on contact. Requires `psutil` when non-zero ([`memory_safety.py`](mirai/core/training/residency/memory_safety.py)).

### `block_swap_memory_check_interval_seconds`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** finite and >=0

Minimum elapsed time between successful block-swap host-memory checks. Zero
checks at each swap hook. A positive interval checks immediately at binding
and when the process memory policy changes. The next eligible swap hook checks
again after the interval. Packed-state checks and pinned-memory budgets are
independent of this interval.

### `max_pinned_host_gib`

- **Type:** float
- **Default:** `12.0`
- **Allowed / range:** >0

Per-subsystem ceiling in GiB for page-locked host memory. Block-swap residency uses `min(free_ram - minimum_system_memory_gib, max_pinned_host_gib)` and packed-state preload applies the same ceiling independently. Over-budget tensors use pageable storage. This changes transfer behavior, not tensor values. If free RAM cannot be queried, the configured ceiling remains the absolute limit.

### `trainable_parameter_offload`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** requires `paged_adamw_8bit` or `optimizer_cpu_offload=true`

Offload trainable params ([`runtime/trainer.py`](mirai/core/training/runtime/trainer.py)).

### `packed_state_preload`

- **Type:** str
- **Default:** `"pinned"`
- **Allowed / range:** `pinned`, `ram`, `off` ([`specs.py`](mirai/core/moe/runtime/specs.py))

Packed-state residency mode. RAM-primary: `pinned` (page-locked, async H2D) degrades only to `ram` (pageable). `off` is explicit disk streaming for packed int8 and NF4 grouped experts: safetensors layout metadata, tiny NF4 codebooks, and read-only shard handles stay resident while requested expert ranges are read through a bounded worker pool into host staging, then batched onto a CUDA side stream. Linux suppresses access-time metadata writes with `O_NOATIME` when permitted and requests random-access read-ahead behavior; both degrade safely when unsupported. Page-locked staging is bounded by `max_pinned_host_gib`; allocation failure degrades that request to pageable staging. The reader exposes read/H2D byte, operation, latency, peak-pin, requested/unique-slice, and reordered-batch telemetry. Use `chunked_dequant` with a deployment-measured chunk size to reduce storage IOPS; `active_dequant` minimizes H2D bytes at the cost of singleton reads. Disk mode never becomes an automatic fallback.

### `packed_stream_cache_gib`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** `>= 0`; positive requires `packed_state_preload="off"`

Byte-bounded host LRU for expert-slice and canonical active-expert-set requests in explicit disk mode ([`packed_stream_cache.py`](mirai/core/models/compressed_weights/packed/packed_stream_cache.py)). `0` preserves direct streaming with no cache allocation or cache lookup telemetry. Positive values retain immutable host ranges across repeated forward/backward requests, evict least-recent entries before crossing the ceiling, reject individually oversized requests, and expose hit/miss/byte/eviction/residency telemetry. Slice and batch namespaces are distinct; batch permutations share one sorted-set entry and caller order is restored after transfer. The cache does not change tensor values or H2D ordering and remains subject to `minimum_system_memory_gib` runtime safety checks.

### `packed_stream_share_host_runs`

- **Type:** bool
- **Default:** `false`
- **Allowed / range:** requires `weight_residency_strategy="stream_disk"`, a positive `packed_stream_cache_gib` and a host-backed packed stream.

Experimental MAGI-2 Preview expert cache option. Retain complete contiguous reads
as immutable row views when the full allocation fits. Partial eviction copies
survivors into independent allocations before releasing the parent. Allow
temporary space for these copies. Merged sparse overreads can also be retained as
one shared slab (including unrequested gap rows until evicted) when the entire
read fits and does not conflict with explicit schedules, scan-resistant mode,
existing/in-flight entries, or exclusive-VRAM rows; runs that cannot be admitted
together discard gap rows and use independent rows. Compare cumulative `cache_shared_run_bytes`
with `cache_compacted_bytes` and monitor the live count `cache_shared_rows`.

### `packed_stream_backend`

- **Type:** str
- **Default:** `"staged"`
- **Allowed / range:** `staged`, `direct_io`, `io_uring`, `gds`. GDS requires `packed_state_preload="off"` and `packed_stream_cache_gib=0`.

`direct_io` opens 4 KiB-aligned exports with Linux `O_DIRECT` and `preadv`
or Windows `FILE_FLAG_NO_BUFFERING` and positional `ReadFile` on a synchronous
read-only handle. Packed workers perform the reads into aligned host memory.

Experimental `MIRAI_MAGI_OVERLAP_DEQUANT=1` runs the MAGI-2 segmented up
or fused gate/up projection on a separate CUDA stream while unpacking down
weights on the caller stream, including during backward recomputation.
Disabled by default. Allow space for one additional decoded down segment
in forward. Fixed weight slots, CUDA capture and grad-tracked projections
keep serial execution. Disable if concurrent kernels compete for SM capacity.

Experimental `MIRAI_PACKED_SHARED_MMAP=1` (default `0`) maps plain staged
shards read-only. Point independent adapter jobs at the same immutable
local files. Never truncate, replace or modify shards while mapped.
The OS can share file pages across readers. Private staging, host caches,
CUDA allocations, optimizer state and RNG remain independent. Choose
separate output directories and seeds. GPU lease rules still apply.
Mapped pages count toward OS memory pressure outside the host cache cap.
Snapshot `shared_mmap` identifies this mode. Read counters describe bytes
copied from the mapping, including cache hits, not physical device traffic.

Use `python -m scripts.agent.probe_packed_storage --lora-runs runs.json`
with a JSON array of records like
`{"run":"a","checkpoint":"base","start_ns":0,"end_ns":1000000000,"examples":4}`.
Supply at least two distinct run IDs on one checkpoint, completed examples
and timestamps from the same clock. Aggregate throughput covers the earliest
start through the latest finish. `common_ns` reports simultaneous overlap.

On Windows, experimental `MIRAI_PACKED_IOCP_DEPTH` (0 by default, 1–64
to enable) selects overlapped ReadFile with a private completion port per
shard. Each wave drains before returning its buffers, including on failure.
Overlapping destinations and waves needing more than 32 MiB of scratch
use sequential reads. Compare direct read bytes, CPU, peak pinned memory,
queue latency and step time against depth zero on the same aligned export.
Alternatively set experimental `MIRAI_PACKED_IORING_DEPTH` (0 by default,
1–64 to enable) with IOCP depth zero on Win64 with I/O ring support.
Each bounded wave registers its destination buffers, submits positional
reads and waits for completion before releasing the ring. Include ring
creation and registration overhead in comparisons. Unsupported systems
fail explicitly when this mode is requested.
Unsupported platforms, unaligned artifacts,
and failed direct reads raise an error.
The reader reports aligned bytes as `direct_io_read_bytes` and bytes read
beyond the requested tensor range as `direct_io_overread_bytes`.

Optional worker placement uses `MIRAI_PACKED_IO_CPUS` for dedicated read,
stripe, cache warming and rolling submission threads. Set
`MIRAI_PACKED_STAGING_CPUS` separately for packed prefetch, host staging and
the MAGI-2 cold expert worker. Both are unset by default. Use logical CPU
lists such as `0-3,6` within the process mask (current processor group on
Windows). On Linux either accepts `pci:0000:01:00.0` with the actual PCI
address. Linux `MIRAI_PACKED_IO_CPUS=local` uses CPUs common to the block
devices served by each pool. It leaves placement unchanged on single-node
systems or when locality is ambiguous. These options leave the process
mask and the training thread unchanged. Compare queue wait, CPU utilization
and transfer time with automatic OS placement before adopting a mask.

`io_uring` submits the same aligned Linux host reads through liburing. With
the Linux liburing development headers installed, build the optional bridge
from the repository root and set the library path before loading the model.

```sh
cc -shared -fPIC mirai/core/models/compressed_weights/packed/packed_io_uring.c -luring -o libmirai_uring.so
export MIRAI_PACKED_IO_URING_LIBRARY="$PWD/libmirai_uring.so"
```

In `rolling` and `rolling_sqpoll` modes the worker drains a bounded ring of
registered slots. Experimental `MIRAI_PACKED_IO_URING_DISPATCH=native`
selects the rebuilt bridge's batch dispatcher. It checks slot generations,
filters stale and duplicate completions and queues results in completion
order outside the Python GIL. Payload copies, callbacks, cancellation and
lease release stay on the existing worker. The default is `python`.
Compare CPU profiles, queue stalls, `rolling_dispatch_batches`,
`rolling_dispatch_peak` and `rolling_stale_cqes` with the same depth.
An older rolling bridge without the dispatch symbol rejects native mode.

Run `python -m scripts.agent.probe_packed_storage shard.safetensors plan.json`
for a read-only sweep. The plan selects a single file and can include
absolute `trace` pairs of byte offset and length. To compare expert groups
add `fields` (tensor names with an expert axis first), `expert_ids` and
`spans` (default 4, 8, 16). For example, on an aligned shard use

```json
{"modes":["staged","direct_io"],"depths":[1,2,4,8],"blocks_kib":[64,1024,4096],"sample_mib":128,"rounds":3}
```

Linux also supports `sequential` and `willneed` buffered advice and
`io_uring` with the bridge settings above. Requested depth is the maximum
number of requests per wave. Actual native concurrency depends on the
reader. The default destination limit is 256 MiB per wave. Set
`max_wave_mib` up to 1024 for larger cases. Reader scratch and registered
slots are separate. The report distinguishes requested payload, aligned
reader bytes and bytes through registered slots. It verifies an extra
pass after timing. Cache state is uncontrolled. Use independent device
counters for physical SSD traffic and compare p95/p99 per wave.


`MIRAI_PACKED_IO_URING_MODE` is `legacy` by default. `fixed`, `fixed_sqpoll`, and `fixed_sqpoll_hugepages` retain the existing single registered window. `batch`, `batch_sqpoll`, and `batch_sqpoll_hugepages` use bounded split submit/finish read waves with one registered fixed slot per queue entry. `MIRAI_PACKED_IO_URING_DEPTH` selects the clamped queue depth in `2..256` and defaults to `64`. Batch reads label demand traffic as best-effort priority level 0 and cache warm-up as best-effort priority level 7 through unprivileged Linux `IOPRIO_CLASS_BE` bits; neither mode changes file offsets, payload trimming, or tensor values. These environment variables only select the optional Linux transport implementation and are not training configuration keys.

Storage transport for explicit packed disk mode. `staged` uses the bounded POSIX→host→CUDA path. `gds` requires KvikIO's asynchronous `raw_read_async` cuFile API. Compatibility must be disabled, cuFile must report true GDS, every shard mount must support direct I/O, and every shard must have Mirai's validated 4 KiB layout. The export script pads safetensors header whitespace for `gds`. Artifacts without the aligned layout require re-export. Reads expand to aligned file/device ranges and trim to the exact tensor payload. Telemetry separates logical `gds_requested_bytes` from physical `gds_read_bytes` and reports overread/trim counts. Runtime is read-only. Alignment adds at most one sequential export rewrite per shard.

### `packed_stream_gds_batch_depth`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `0`, or an integer in `[2, 128]`; nonzero values require `packed_stream_backend="gds"`. Boolean and non-integer values are rejected.

Experimental batched cuFile submission for explicit GDS packed streaming. `0` is fully disabled and preserves one cuFile request per read. Positive values submit bounded waves of aligned reads through the optional batch shim and drain completions before destination storage is reused. Error, timeout, invalid, canceled, and short-read completions cancel and drain the wave fail-closed. Tensor values, payload trimming, artifact layout, and read-only behavior are unchanged.

On Linux with the CUDA cuFile library installed, build the shim from the repository root and set its path before loading the model:

```sh
cc -shared -fPIC mirai/core/models/compressed_weights/packed/packed_gds_batch.c -ldl -o libmirai_gds_batch.so
export MIRAI_PACKED_GDS_BATCH_LIBRARY="$PWD/libmirai_gds_batch.so"
```

Without a valid library, or on a host whose cuFile driver cannot open the required mode, construction fails closed. The CPU/mock validation path is `tests/test_packed_gds_batch_and_lookahead.py`; it does not assert a latency or memory advantage.

### `packed_stream_gds_vram_lookahead_slots`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `0`, or an integer in `[1, 64]`; nonzero values require `packed_stream_backend="gds"`. Boolean and non-integer values are rejected.

Experimental cross-block device-memory lookahead for explicit GDS packed streaming. `0` is fully disabled, allocates no lookahead slots, and makes cache warm-up offers inert. Positive values bound speculative device transfers in generation-checked slots. Demand reads take priority, stale leases fail explicitly, pending speculative work is cancellable, and shutdown drains the cache without transferring ownership to callers. Lookahead is advisory: misses use the ordinary demand read and tensor values are unchanged.

With lookahead enabled, demand reuses overlapping expert rows from ready
slots for the same field and reads only missing rows. Each reused slot counts
as a hit. With no ready match, demand can wait up to 10 ms for one overlapping
pending transfer to publish its readiness event.
Unrelated misses bypass this wait. A failed or late prediction falls back to the
ordinary demand path. The snapshot reports successful joins and timeouts in
`gds_vram_lookahead_joins` and `gds_vram_lookahead_timeouts`.

### `packed_stream_gds_allow_compat`

- **Type:** bool
- **Default:** `false`
- **Allowed / range:** strict boolean; `true` requires `packed_stream_backend="gds"`

Experimental permission to open cuFile compatibility mode for debug validation. `false` fails closed when native GDS is unavailable, when the driver enables or permits compatibility fallback, or when the host cannot prove direct-I/O support. `true` permits that compatibility path but does not relabel it as native GDS: snapshots report `gds_compatibility_mode=1` for compatibility mode and `0` when native GDS is active. The setting does not change artifact bytes, request alignment, payload trimming, or tensor values.

### `packed_stream_overlap_telemetry`

- **Type:** bool
- **Default:** `false`
- **Allowed / range:** experimental opt-in

Enables additional host/device overlap timing and transfer-boundary counters for explicit packed expert streaming. `false` preserves the standard telemetry set. The switch changes observability only; it does not change routing, tensor values, cache admission, or transfer ordering.

### `packed_stream_persistent_wave_arena`

- **Type:** bool
- **Default:** `false`
- **Allowed / range:** requires `packed_stream_backend="direct_io"` or `"io_uring"`

Experimental reuse of one bounded aligned host arena across read waves for direct packed transports. `false` preserves the ordinary per-wave scratch allocation path. Artifact layout, payload trimming, and tensor values are unchanged.

### `packed_stream_zero_copy_reads`

- **Type:** bool
- **Default:** `false`
- **Allowed / range:** requires `packed_stream_backend="direct_io"` or `"io_uring"`

Experimental direct-transport read mode that submits aligned destination buffers without an intermediate copy when the aligned file window exactly matches the payload. Unaligned or partial windows use the ordinary staged copy path and are counted as fallbacks. Tensor values and payload trimming are unchanged.

With `direct_io` and no active host cache, contiguous aligned CUDA requests can read directly into the bounded pinned staging ring. The reader fences each slot before reuse and reports these bytes as `direct_pinned_bytes`. Requests that cannot use a pinned slot retain the ordinary direct transport path.

### `packed_stream_io_uring_flags`

- **Type:** list[str]
- **Default:** `[]`
- **Allowed / range:** subset of `iopoll`, `single_issuer`, `coop_taskrun` (also accepts a comma-separated string normalized to lowercase)

Opt-in Linux `io_uring` setup optimization flags forwarded to [`packed_stream_io.py`](mirai/core/models/compressed_weights/packed/packed_stream_io.py) and [`packed_io_uring.c`](mirai/core/models/compressed_weights/packed/packed_io_uring.c). When empty (`[]`), the ring initializes with default flags. Unsupported kernel flags fall back cleanly during ring setup without altering read semantics; unrecognized flag names fail closed at config load.

### `packed_stream_write_combined_staging`

- **Type:** bool
- **Default:** `false`

Opt-in CUDA write-combined host memory allocation for the bounded H2D pinned staging pool used by packed expert streaming ([`packed_stream.py`](mirai/core/models/compressed_weights/packed/packed_stream.py), [`tensor_residency.py`](mirai/core/training/residency/tensor_residency.py)). Applies only to write-only upload staging buffers; CPU-readable caches and D2H buffers retain standard host allocations. `false` preserves standard pinned staging.

### `packed_stream_cuda_batch_copy`

- **Type:** bool
- **Default:** `false`

Opt-in batched H2D submission via CUDA `cuMemcpyBatchAsync` when available on the driver for independent non-overlapping chunks in packed-stream pinned staging ([`packed_stream.py`](mirai/core/models/compressed_weights/packed/packed_stream.py), [`tensor_residency.py`](mirai/core/training/residency/tensor_residency.py)). Falls back to ordinary per-chunk asynchronous copies when driver support is absent, on captured streams, or for single-chunk/overlapping transfers. `false` preserves standard copy dispatch.

### `packed_stream_cache_eviction`

- **Type:** str
- **Default:** `"lru"`
- **Allowed / range:** `lru`, `pinned_fraction`, `schedule_opt`, `scan_resistant`, `hot_scales`, `s3_fifo`, `static_pin`; case-insensitive and normalized to lowercase. Values other than `lru` require `packed_stream_cache_gib > 0` and a host-backed `packed_stream_backend` (`staged`, `direct_io`, or `io_uring`)

Experimental `static_pin` keeps admitted host entries until the cache is cleared,
including when a copy reaches VRAM. It accepts runs in arrival order while they
fit. With `packed_stream_share_host_runs = true`, exact contiguous runs share
storage and overflow reads bypass the cache without copying rows. Keep
`packed_stream_cache_pinned_fraction = 0.0` and joint host budgeting disabled.
Compare `cache_hits`, `cache_static_skips` and `cache_shared_run_bytes` across
repeated scans with the same cache capacity.

`s3_fifo` partitions the host cache into small and main FIFO queues with a
bounded ghost queue to resist one-hit scans without global LRU lock contention.
Offline Belady OPT comparison and per-layer miss-curve optimization live in
[`eviction_simulator.py`](mirai/core/models/compressed_weights/packed/eviction_simulator.py).

`hot_scales` protects frequently used MAGI-2 Preview quantization metadata
against scans of larger weight tensors. It requires separately stored scale
fields. A second demand for a resident scale or NF4 offset row promotes it.
A warm-up alone does not count. The protected queue uses LRU within
`packed_stream_cache_pinned_fraction` of the current cache budget. Required
reads and budget reductions can reclaim protected entries. Monitor
`cache_hot_scale_rows`, `cache_scale_promotions` and `cache_scale_demotions`.

`scan_resistant` uses LRU with a bounded history of skipped or evicted keys.
Under pressure, a new key needs a repeated demand before admission.
Speculative misses cannot promote a cold key. In layerwise MAGI-2 Preview,
active rows from `layerwise_vram_tail_layers` bypass this admission filter
until their backward layer completes. Host budget reductions can still evict them.
For the reverse transition, `layerwise_host_head_layers` optionally extends
this priority to leading layers until the next forward traversal.

Admission and eviction policy for the positive-capacity host packed-stream cache. `lru` evicts least-recent entries. `pinned_fraction` reserves a bounded fraction of capacity for pinned entries. `schedule_opt` uses next-use distance when an access schedule is available. The policy does not change tensor values or transfer ordering.

For layer-wise MAGI-2 Preview with `schedule_opt`, the backward schedule ranks cached slices by the reverse traversal and the active IDs recorded during forward. Speculative reads do not advance the layer clock. A completed layer loses its priority, and leaving the window removes the schedule. Outside a known schedule, eviction uses LRU.

Concurrent requests to the same host expert slice cache share outstanding
demand reads. `cache_joined_rows` counts rows served through another
request's in-flight result, including rows too large for cache admission.
Read errors propagate to waiting consumers. Invalidating the cache rejects
outstanding results from the previous generation.

### `bitplane_routed_cuda`

- **Type:** bool
- **Default:** `false`

Enables the opt-in CUDA routed bit-plane prefix linear path ([`bitplane_gemm_triton.py`](mirai/core/models/compressed_weights/execution/bitplane_gemm_triton.py)). `false` preserves the existing CPU/reference dispatch. Exposed as a standalone API (raises `NotImplementedError` if enabled in `InferenceSession`).

### `bitplane_lut_dtype`

- **Type:** str (`"fp32"`, `"fp16"`, or `"bf16"`)
- **Default:** `"fp32"`

Lookup-table precision used for bit-plane prefix decoding and separated quantization-error diagnostics ([`bitplane_cuda_triton.py`](mirai/core/models/compressed_weights/execution/bitplane_cuda_triton.py)). Non-default values raise `NotImplementedError` if enabled in `InferenceSession`.

### `require_disk_streaming_budget`

- **Type:** bool
- **Default:** `false`

Requires an explicit disk-streaming memory budget during streaming mixed-precision calibration and execution validation ([`precision.py`](mirai/core/moe/calibration/precision.py)). Exposed as a standalone API (raises `NotImplementedError` if enabled in `InferenceSession`).

### `packed_stream_per_layer_slot_quotas_path`

- **Type:** str
- **Default:** `""`

Optional path to a JSON manifest specifying per-layer `(floor, cap)` slot quotas for the host packed-stream cache ([`eviction_simulator.py`](mirai/core/models/compressed_weights/packed/eviction_simulator.py)). An empty string leaves slot allocation unconstrained across layers. Exposed as a standalone API (raises `NotImplementedError` if set in `InferenceSession`).

### `packed_stream_readv_slot_bank`

- **Type:** bool
- **Default:** `false`

Enables scatter-gather reads (`io_uring READV` with a `preadv` fallback). Scratch slots use aligned pageable memory when the pinned host budget or allocation is insufficient. Requires `packed_stream_backend="io_uring"` and a pipeline that forwards the option (MAGI-2 Preview).

### `packed_stream_native_victim_select`

- **Type:** bool
- **Default:** `false`

Enables the optional C ring-index victim selector in `packed_io_uring.c` for low-overhead eviction decisions without Python allocations. Requires `packed_stream_backend="io_uring"` and a pipeline that forwards the option (MAGI-2 Preview).

### `packed_stream_caller_worker`

- **Type:** bool
- **Default:** `false`

Allows the caller thread to participate as worker `#0` during scatter-gather slot bank submissions when supported by the backend.

### `packed_stream_lossless_pages`

Experimental boolean, default `false`. Set `packed_stream_lossless_pages = true`
under `[memory]` for MAGI-2 Preview with `weight_residency_strategy = "stream_disk"`
and `packed_stream_backend = "staged"`. Requires a matching versioned
`.mpages` file next to every safetensors shard and replica. Preserve the
originals. Opening verifies source bytes, which adds a full tensor payload
read to startup. Concurrent requests for different rows of the same page
share one in-flight decode across replica readers when the logical offset,
raw length and checksum match. With matching logical page boundaries,
striped reads assign each page to one lane and keep pages with predicted
prefixes on the primary. Only the initiating request
records storage bytes. The reader verifies each decoded page before use. Missing,
incompatible or damaged pages raise an error. See the [preparation procedure](model_support/magi2_preview.md).

### `packed_stream_cache_pin_layers`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** Nonnegative. Positive values require `static_pin`.

Zero allows every streamed module. A positive value limits admission to the
first N streamed modules in model order, excluding resident layers. The byte
limit still applies within those modules.

### `packed_stream_cache_pinned_fraction`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** finite value in `[0, 1]`; boolean values are rejected. Set a positive value for `pinned_fraction` or `hot_scales` eviction and zero for other policies.

Fraction of the packed-stream host cache capacity available to pinned entries. `0.0` disables pinned reservation. The limit is cache-internal accounting, not an additional host-memory reservation.

### `packed_stream_prefetch_depth`

In MAGI-2 layerwise training, speculative backward lookahead leaves one active
slot and one queue entry for current-layer reads. At depth one only current
work runs in the ring. A matching current submission promotes a queued future
read. Unstarted requests are cancelled together when the layer exits. Scoped
weight borrowing submits the current layer directly and can use the full depth.

MAGI-2 Preview also supports independent host-cache scheduling with
`family_params.expert_ready_window` (default 0, or 2–32 nonempty segments).
This can run with depth zero. See the MAGI-2 model guide for scope.

MAGI-2 Preview experimental `family_params.inference_ready_surrogate = [0.1, 0.95]`
allows up to 10% of each token's absolute routing mass per head to move
to a host-cached expert with gate cosine at least 0.95. Omit for exact dispatch.
The first value is in (0,1], the second in [0,1]. At grouped dispatch, only
complete host slice hits are candidates. A cold expert stays unchanged if any
of its assignments would exceed the budget. The nearest eligible gate in the
same head receives the original coefficients, including repeated destinations.
Cache readiness can vary across runs. Similar gates do not guarantee similar
expert outputs. Requires a cached host-backed packed stream, active_group_dequant,
unmodified gates, batched CFG, no prediction or feature caching and no graphs.
Training never applies substitutions. `get_ready_surrogate_report()` returns
assignment, replacement and avoided group counts per layer for the last clip.
These counts do not measure physical reads, since prefetch can race dispatch.

For MAGI-2 Preview, `family_params.shared_expert_overlap = true` (default
false) queues the exact first routed fields and computes the shared and
modality-specific projections before waiting for them. Requires positive
prefetch depth and grouped disk-streamed experts. Supports standard and
segmented recompute autograd. Excludes CPU expert execution, relay, INT8
expert checkpoints, graph modes and inference expert feature caching.
Check peak VRAM because the shared result stays live during routed work.

For MAGI-2 Preview with routed expert LoRA, a positive depth also permits
`family_params.expert_lora_overlap = true` (default false). This overlaps
independent adapter work with frozen projection reads in the grouped path.
Use standard or segmented recompute autograd without relay, packed backward,
activation quantization, paged graphs or a captured compute island.

MAGI-2 Preview `model.params.family_params.triton_rope` (boolean, default `false`) enables experimental differentiable split-half 3D RoPE. Shared phases use Triton on supported CUDA devices, preserving any unrotated suffix. CPU and batched phases use PyTorch. Compare packed Q/K gradients, peak memory and step time against the disabled path.

MAGI-2 Preview `family_params.attention_tile_size` (integer 0–1024, default 0)
selects tiled attention for the base transformer when positive. Requires
`model.attention_backend = "auto"`, sampler graph off and dense attention.
Both query and key blocks use this many tokens. The implementation uses
FP32 online softmax, document boundaries, grouped queries, softcap and
trainable sinks. First-order backward recomputes probabilities from saved
outputs and log normalizers. Smaller blocks reduce score storage and increase
K/V reads and kernel launches. CUDA offsets are copied to the host. Compare
loss and gradients as reduction order can change rounding.

With tiled attention, experimental MAGI-2 Preview `family_params.training_attention_window`
changes the base transformer in training mode only. Omit for dense attention.
Use three positive integers `[T,H,W]` for cyclically shifted local windows on
alternate layers. Append density and mass target in (0,1], for example
`[2,8,8,0.25,0.9]`, for adaptive unshifted blocks. This variant shares the
selection across heads using mean grouped-query logits and the SPADE mass
rule. Density one restores full visibility. Each sample must have one
rectangular row-major video grid. Nonvisual queries and conditioning keys
retain full sample-local visibility. Backward treats selection as fixed
and saves selected indices instead of expanded K/V. Small windows can
increase index storage and launch overhead. Evaluate convergence separately.

MAGI-2 Preview with `adapter.target_preset = "attn_router_routed_experts"`
accepts two experimental options under `model.params.family_params`.
`expert_lora_basis` defaults to `"independent"` (train A and B per expert).
`"shared"` uses one A per layer and projection across all its routed heads
and experts. `"frozen"` freezes independent A matrices. `"shared_frozen"`
freezes a shared A. B remains per expert. A shared checkpoint stores a
single A row even with sparse export. Use the same basis when restoring.

`expert_lora_update_interval` defaults to 1. A positive integer N enables
expert adapter gradients on optimizer steps 0, N, 2N and so on. Between
updates the adapter still contributes to predictions and input gradients.
No expert factor gradients accumulate on those steps. The schedule uses
the restored global step. Keep N fixed on resume. Compare time to the same
validation loss and held-out video quality before selecting a setting.

For routed MAGI-2 Preview LoRA, experimental `family_params.expert_lora_group_size`
accepts `0` (default, disabled) or an integer from `2` to `32`. The limit
counts nonempty experts. Consecutive experts with equal token counts and
matching projection masks share batched low-rank projections. The second
projection uses `baddbmm` with the frozen result, which may change rounding.
With grouping enabled, `family_params.expert_lora_padding_percent` (integer
0–100, default 0) allows unequal token counts. Each run may add up to this
percentage of its actual rows for adapter computation only. For example,
5 and 4 tokens need one extra row out of 9, so 12 permits batching and 11
does not. Frozen projections keep their original offsets. Packing and
gathering require extra activation memory and can outweigh the savings.
Compare loss and gradients before enabling this in long training runs.
Requires `attn_router_routed_experts` and ordinary grouped device execution
with standard or segmented recompute autograd. Excludes INT8 activation
checkpoints, relay, packed backward, activation quantization, native FP4,
routed GEMM, hybrid CPU execution, paged graphs and captured compute islands.
Dropout, calibration observers, condensers, LoRA-FA, time-conditioned gates,
module hooks and active backward compaction use individual projections.

Experimental `family_params.expert_segment_window_mib` (integer, 0 to 65536,
default 0) budgets extra retained activations, routing layouts and partial
outputs across microbatches in one layerwise no-grad forward. This excludes
normal layer workspace, weight leases and allocator overhead. With strict
RNG-free replay, streamed unrotated FP8/NF4, explicit BMM, Torch activation
and no token chunking, each physical expert serves the queued microbatches
before eviction. Reduction remains per microbatch. Backward uses ordinary
replay. Unsupported combinations (including expert adapters, shared overlap,
reconstruction caching and traffic tracing) keep ordinary execution.
Compare `segment_window_reused_groups`, `segment_window_peak_reserved_bytes`,
storage reads, peak VRAM, loss and gradients against zero on identical batches.

Experimental `family_params.expert_lora_fused_add` (boolean, default
`false`) requires grouping and one of `expert_fused_fp8`, `expert_fused_int4`,
`expert_fused_fp4` or `expert_fused_gguf` with standard autograd. The grouped
A projection runs once per input row. The packed Triton kernel applies B
and adds the scaled update after rounding the frozen tile, before writing
the result to device memory. Unequal groups use padded low-rank rows only.
Singletons and ranks above 256 retain their ordinary paths. Compare output,
loss and both factor gradients against the grouped baseline. Accumulation
order can differ. The extra registers can outweigh the saved memory traffic.

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `0..16`

Bounded asynchronous request slots for canonical packed expert weights. `0` preserves the established disk or RAM demand path without allocating a ring or emitting prefetch telemetry. A positive depth submits the exact `w1`/`w3`/`w2` fields for the current routed expert chunk, keeps at most `depth` transfers active, queues at most `4 × depth` identities without allocating their payloads, deduplicates identical requests, and consumes them through the established device-transfer result. Packed export and import reject provider layouts that do not use this canonical SwiGLU tensor schema. Disk mode composes with staged or GDS transport. Pageable `ram` preload gathers fields into `depth` reusable contiguous host slots and issues one side-stream H2D per field; slots are reused only after their copy event completes and page locking stays inside the residual `max_pinned_host_gib` budget. `pinned` preload directly coalesces contiguous expert runs; fully fragmented requests bypass prefetch and preserve the per-expert transfer path. Preloaded H2D is enqueued inline to avoid worker-thread overhead. With two-layer temporal lookahead, the ring also serves predictions admitted by the device cache. Demand fetches only missing rows. Neither path writes artifacts or creates an SSD cache.

### `packed_stream_backward_oracle_depth`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `0..4`; positive values require `weight_residency_strategy = "stream_disk"`, `packed_stream_cache_gib > 0`, and a host-backed `packed_stream_backend` (`staged`, `direct_io`, or `io_uring`)

Experimental exact backward oracle warmup for packed expert slices, derived from the split-phase prefetch scheduling in MiniMax-AI/MFlashKV. `0` is fully disabled. Positive values record only host-side expert-ID tuples during MAGI-2 training forward passes and, when backward reaches layer `l`, offer the exact IDs recorded for layers `l-1` through `l-depth` to the packed host cache. No autograd tensors are retained for routing metadata. The offers are bounded best-effort cache warm-up work; routes, tensor values, forward outputs, and gradients remain the demand-path values.

MAGI-2 Preview prioritizes the nearest backward layer and shares its bounded warm-up across active physical heads. The warm-up cap applies only to speculation. All routed experts remain available on demand. In layer-wise mode, recorded unions drive a separate host warm-up over upcoming layers. It selects complete field bundles in storage order, with a logical payload ceiling of half the current host cache capacity per offer. A matching demand may wait up to 10 ms for a running read wave before checking the cache and retrying missing rows. `speculative_warm_joins` and `speculative_warm_timeouts` report waits completed and expired, independent of successful cache admission.

### `packed_stream_backward_budget_mib`

Non-negative integer MiB, default `0`. Requires positive
`packed_stream_backward_oracle_depth` when enabled. On MAGI-2 Preview a
positive value replaces the ordinary 64-ID limit with a logical byte cap
per backward warm-up offer. Both sequential and layerwise paths also limit
each budgeted offer to half the current host cache. The nearest layers
consume the budget first. Layerwise replay prioritizes the first microbatch
using each group, breaking ties in storage order. Only missing fields count
toward the cap, and all missing fields of a group must fit together. Reads
within the accepted set can still be coalesced in storage order. Read alignment
and merged gaps can increase physical bytes. For example, set
`packed_stream_backward_budget_mib = 64` with
`packed_stream_backward_oracle_depth = 2` under `[memory]`.

### `packed_stream_adaptive_backward`

Experimental boolean, default `false`. Set `packed_stream_adaptive_backward = true`
under `[memory]` with a positive `packed_stream_backward_budget_mib` and
`packed_stream_backward_oracle_depth` on a host-backed MAGI-2 stream.
The host reader starts with one bundle, increases lookahead on late demand,
and reduces it when unused evictions dominate. Completed payload throughput
and time to the first expert projection bound the next byte allowance. One full group
can be probed within the configured maximum and half-cache limit.

The backward hook timestamps the offer for the nearest layer. The first
matching grouped expert GEMM dispatch closes the sample. CUDA uses timing
events on the consumer streams, while CPU uses a monotonic clock. The
smoothed lead time is capped at twice the interval between offers. Each
additional layer adds one interval. Until a sample completes, the reader
uses the offer interval for the nearest layer too. This measures dispatch
after weight preparation, including any stalls, so it cannot establish
whether the transfer arrived on time.

With CUDA segment prefetch, the reader samples the first active ring claim
per field from the nearest bundle of the last two offers. It compares the
producer ready event with a timestamp on the consumer stream before joining
the worker. This measures readiness at the dependency, which can precede
the GEMM launch. Completed samples take precedence over host lateness.
If more sampled bytes are late than timely, the next offer grows by one
layer unless eviction pressure calls for a reduction. Without completed
samples, host demand drives the decision. There is no wait for timing data.

Reader counters `backward_warm_useful_bytes`, `backward_warm_late_bytes`
and `backward_warm_evicted_bytes` count first demand after admission,
first demand during active warm-up and eviction before use. The current
limits are `backward_warm_depth` and `backward_warm_budget_bytes`.
`backward_gpu_timely_bytes` and `backward_gpu_late_bytes` count sampled
device tensor bytes. `backward_gpu_lag_ms` sums positive time differences
across fields, which may overlap. `backward_gpu_pending` counts outstanding
samples and `backward_gpu_dropped` counts samples skipped at the 64-pair
limit. `backward_first_gemm_ms` reports the smoothed lead time.
`backward_first_gemm_samples`, `backward_first_gemm_pending` and
`backward_first_gemm_dropped` report completed, outstanding and skipped
dispatch samples. Feedback is local to the reader and resets on invalidation.

### `packed_stream_timestep_warmup_bins`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `0..64`; positive values require `weight_residency_strategy = "stream_disk"`, `packed_stream_cache_gib > 0`, and a host-backed `packed_stream_backend` (`staged`, `direct_io`, or `io_uring`)

Experimental rolling timestep-bucket warmup derived from MiniMax-AI/MFlashKV §6.3. `0` is fully disabled. Positive values partition normalized timesteps into that many buckets, retain a short rolling window of observed routed expert IDs per bucket, and offer the rolling top-frequency union for the current bucket to the packed host cache before the MAGI-2 training forward pass. This is advisory host warm-up only and does not alter routing or precision.

### `expert_prefetch_predictor_mode`

- **Type:** string
- **Default:** `"off"`
- **Allowed / range:** `"off"`, `"residual"`, `"online"`, `"grouter"`

Predictive cache warming for MAGI-2 packed streams. Off preserves independent controls. Residual looks ahead one layer, online uses a rank-16 probe, and GRouter learns per-head transitions with every fifth step held out for calibration. Explicit modes require full forward passes and conflict with the legacy online rank and family lookahead controls. Online and GRouter require a host cache. Residual also supports GDS lookahead slots.

### `packed_stream_online_lookahead_rank`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `0` or `4..128`; positive values require `weight_residency_strategy = "stream_disk"`, `packed_stream_cache_gib > 0`, and a host-backed `packed_stream_backend` (`staged`, `direct_io`, or `io_uring`)

Experimental detached low-rank lookahead router probes derived from MiniMax-AI/MFlashKV §5.5. `0` is fully disabled. Positive values allocate rank-limited probe parameters per packed MAGI-2 MoE layer, train them with KL divergence only on detached early activations and detached target router logits, and use their predictions solely for best-effort host-cache warm-up. Probe optimizer updates are isolated from backbone, normalization, target-router, and LoRA parameters; no probe gradient enters the model.

MAGI-2 Preview can enable `family_params.expert_contextual_lookahead = true`
(default false) with positive rank. During ordinary training forwards the
probe adds the clip timestep, original modality and normalized grid position
to sampled residuals. The model's dispatcher aligns samples with target router
logits. Layerwise training keeps one detached sample per microbatch and
updates the probe only on the original forward. Probe loss is transferred
to the host only when requesting diagnostics.

### `packed_bitplane_streaming`

- **Type:** bool
- **Default:** `false`

Experimental prefix-coded expert streaming. This requires `model.params.expert_weight_compression="paged_bitplane"`, a matching `frozen_weight_packed_state_path`, `frozen_weight_quantization="int8"`, `frozen_weight_quantization_strategy="compressed_weights"`, `packed_state_preload="off"`, `expert_weight_access="active_dequant"`, token-choice routing and standard autograd. The staged, direct-I/O, io_uring and GDS packed-source readers own files and cache. Speculative prefetch, expert device caches and other expert execution overrides are unsupported. The generic LingBot preview/inference loop provides an explicit step scope for conditional, unconditional and batched CFG calls. Family-owned samplers and calls outside a step scope fail explicitly.

[`compress_experts_bitplane.py`](scripts/tools/compress_experts_bitplane.py) transforms a native packed artifact with a specified group size and records its source fingerprint. It loads the complete input tensor inventory in host RAM and builds dense per-projection working sets; each such working set is limited to 512 MiB. Plan for the input inventory, output fields, and conversion working sets simultaneously. Every group must divide its projection's input width. Each requested depth reads and authenticates its own codebook and uses the first 1–8 authenticated bitplanes. Within one routed invocation, planes are reused between depth buckets only for the same expert, projection and target; at most eight planes per projection and target are retained until that expert completes. The packed source continues to own its own cached ranges. Scores stay unchanged; the reference chooses depth as `min_depth + floor(score * (0.5 + 0.5 * progress) * (max_depth - min_depth))`, with progress `step / (steps - 1)` and zero for a single step. Scores must be in `[0, 1]`. The CPU reference differentiates inputs and LoRA factors without retaining dense frozen weights; CUDA execution is inference-only. The optional scalar-Z HyperQuant cold codec exposes tile RHT and bounded Rice coding as an offline API; it is not a GPU execution format. Evaluate video quality, full-artifact and metadata-inclusive cold reads, peak host RAM, latency and GPU provider parity against the same source artifact before deployment.

The bundled CUDA provider requires Triton and SM80+, accepts `float16`, `bfloat16`, or `float32` inputs, and decodes each prefix inside bounded GEMM tiles. It rounds codebook values to the input dtype before multiplication, accumulates in float32, and uses IEEE float32 multiplication instead of TF32. Input and output element counts must each fit a signed 32-bit index. An installed `mirai_bitplane_cuda` module takes precedence and must provide `supports(device=..., geometry=..., depth=...)` and `linear(inputs, payload)`; a broken or unsupported installed module fails explicitly. Non-GDS providers receive host payloads unless they advertise device payload support.

For `packed_stream_backend="gds"`, create the bitplane artifact with `--alignment-bytes 4096`; the GDS requirements above also apply. The selected provider must support device payloads and implement `sha256_device(bytes_tensor)`, hashing a contiguous one-dimensional CUDA `uint8` tensor on the current PyTorch CUDA stream and returning 32 contiguous digest bytes on the same device without copying payload bytes to host memory. The bundled Triton provider implements this contract for SM80+ with a maximum field size of 1 GiB; its capability check rejects larger requested fields before GDS reads. SHA-256 compression is serial within a field, with at most 128 padded 64-byte blocks per kernel launch, so large fields can require many launches and substantial time. Only the digest and scalar validation results move to the host. An installed `mirai_bitplane_cuda` module takes precedence and must explicitly report device payload support for GDS. Missing capabilities, failed checksums, short reads and unavailable GDS fail the request; there is no CPU payload fallback. The GDS reader reports requested bytes and aligned physical overread separately.

On an exclusively available CUDA GPU, run `MIRAI_ENABLE_CUDA_PROBE=1 python -m pytest mirai/core/models/compressed_weights/packed/contracts/bitplane_streaming_gpu.py -q -rs` for prefix-depth, dtype, expert and tile-tail parity, and SHA-256 vectors, block boundaries, stream ordering and per-launch duration. To verify a SHA-256 bit length above 32 bits, also set `MIRAI_ENABLE_LARGE_CUDA_SHA256_PROBE=1`; this allocates more than 512 MiB and submits many serial launches. On an exclusively available GDS-capable GPU and filesystem, the direct-read acceptance probe is `MIRAI_ENABLE_GDS_PROBE=1 TMPDIR=/path/to/gds-test-directory python -m pytest mirai/core/models/compressed_weights/packed/contracts/bitplane_streaming_gpu.py -q -rs`; the chosen temporary directory must reside on the GDS-capable mount. This requires KvikIO/cuFile and a device-payload provider. The probe checks device SHA-256 vectors, selected ranges, checksums, routed output parity and physical read accounting.

### `moe_device_group_offsets`

- **Type:** bool
- **Default:** `false`
- **Allowed / range:** experimental opt-in

Builds MoE group-offset tables on the compute device and uses one asynchronous pinned device-to-host boundary prefetch per layer. `false` preserves host-owned offset assembly. Routing, expert ordering, tensor values, and gradients are unchanged; execution owners reject unsupported backends or devices.

Experimental `MIRAI_CUDA_MAPPED_OFFSETS=1` (default 0) lets MAGI-2 write
small contiguous integer boundary tables directly into mapped pinned host
memory using Triton. Only tables up to 64 KiB of int64 output qualify.
Unmapped allocations, larger tables, capture and missing Triton keep the
ordinary D2H path. Compare the mapped kernel and event wait with the
ordinary copy at identical group counts. Expert weights stay on the
existing storage path.

On CUDA the histogram has a fixed group count. MAGI-2 streamed active
experts share one host list of physical IDs and one compact device vector
of row ends across projections. Even without early boundary prefetch,
streamed active groups and segmented `bmm` reuse a single boundary copy
for the routed call instead of reading back each segment.

### `moe_dispatch`

- **Type:** str
- **Default:** `"vectorized"`
- **Allowed / range:** `vectorized`, `legacy`, `triton`, `triton_persistent`

MoE dispatch kernel. `triton` (padded count-aware grouped GEMM) and `triton_persistent` (sorted-contiguous persistent grouped GEMM, no padding) both fall back to vectorized if Triton is unavailable or the device is below SM80.

### `moe_dispatch_preprocess`

- **Type:** str
- **Default:** `"host"`
- **Allowed / range:** `host`, `device`, `sonic`

Owner of count/offset/stable-order preprocessing. `host` preserves per-chunk host assembly. `device` builds the plan with PyTorch device operations. `sonic` uses SonicMoE's fused general-routing metadata kernel and requires the optional `sonic-moe` package, Python 3.12+, PyTorch 2.7.1–2.9.1, and SM90, SM100, or SM120. Both device modes preserve the same `DispatchPlan`; explicit disk streaming should use `host` because device preprocessing includes idle experts.

### `moe_dispatch_counting_sort`

- **Type:** bool
- **Default:** `false`
- **Allowed / range:** `true` requires `moe_dispatch_preprocess="device"`, CUDA SM80+, Triton, and chunked compressed LingBot-Video experts with chunk size > 1.

Experimental stable expert counting sort for compressed LingBot-Video routed
experts. MAGI-2 Preview and Agnes reject this policy. MegaBlocks, W4A8, DeepGEMM
FP8 routing, routed GEMM, and per-expert execution do not consume it and are
rejected. The
three-kernel sorter keeps route metadata on the GPU and orders equal expert IDs
by their original flattened slot. It accepts 1–4095 experts, at most 1,048,576
slots, and at most 64 MiB of histogram/prefix scratch, with int32 offsets;
out-of-range IDs fail asynchronously through separate ATen validation operations.
Empty routes are
supported. `false` retains the established dispatch. The sorter retains the
ordinary differentiable score gather and does not change checkpoint state. The
validation path is `python -m pytest tests/test_moe_expert_optimizations.py -k
counting_sort -q` on an exclusively leased CUDA GPU; compare baseline and
candidate latency and peak device/host memory on representative routed batches
before drawing efficiency conclusions. Grouped expert LoRA pads execution-only
rank dimensions to 16-byte alignment while keeping checkpoint factors at their
configured rank.

### `moe_autotune_warmup_rows`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `>= 0`; positive requires `moe_dispatch="triton_persistent"` or `moe_gemm_backend="persistent"`

Representative routed-row count used to populate the persistent grouped-GEMM Triton cache during trainer startup, before training activations occupy device memory. Shapes come from the model provider's typed expert tensor inventory; duplicate projection shapes tune once. `0` preserves lazy first-use autotuning and performs no allocation. Positive values allocate one synthetic expert projection at a time, synchronize after each key, and release its temporary storage before continuing. Triton's device-local cache remains the owner of persisted tuning results ([`autotune_warmup.py`](mirai/core/moe/runtime/autotune_warmup.py), [upstream PR](https://github.com/woct0rdho/transformers-qwen3-moe-fused/pull/21)).

### `moe_gemm_backend`

- **Type:** str
- **Default:** `"auto"`
- **Allowed / range:** `auto`, `bmm`, `persistent`, `torch_grouped`

Grouped-GEMM primitive below `moe_dispatch`. `auto` inherits dispatch selection; explicit unavailable choices fail. `deepgemm_fp8` is forward-only and therefore excluded from this shared key.

### `moe_gemm_backend_forward`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** `""` (inherit), `auto`, `bmm`, `persistent`, `torch_grouped`, `deepgemm_fp8`, `scaled_mm_fp8`, `scaled_mm_fp4`, `triton_nf4_w4a16`, `grouped_fp8_fp4_ref`, `sm120_grouped_fp8_fp4`, `sm120_flashinfer_mxfp8_mxfp4`, `sm120_flashinfer_nvfp4`, `sharq_nvfp4_sm120`, `sharq_nvfp4_dense_sm120`, `sharq_nvfp4_sparse_triton_sm120`, `sharq_nvfp4_cusparselt_sm120`

Forward matmul override. `deepgemm_fp8` uses stored 128×128 FP8 weights and online 1×128 activation scales; it requires `frozen_weight_quantization="fp8"`, DeepGEMM, CUDA SM90, and expert widths divisible by 128. Routed execution accepts stable unequal group boundaries, including empty groups, gathers token rows before the role-specific FP8 projection, and combines grouped output rows directly into weighted token results without an assignment-order output buffer. Input gradients remain high precision, and routing-coefficient and adapter gradients remain differentiable through the adjacent combine and adapter seams.

`scaled_mm_fp8` is an experimental forward-only alternative for FP8
compressed linear layers and routed experts on CUDA SM89 or newer. It
computes native FP8 products per input tile, applies the existing block
scales, and accumulates in FP32. Frozen-weight input gradients use the
high-precision reference path.

`scaled_mm_fp4` is experimental and requires NVFP4 or MXFP4 compressed
weights, Blackwell CUDA, and PyTorch support for the requested scale recipe.
It quantizes activations to the matching FP4 format at execution time,
reorders block scales for the native kernel, and retains reference input
gradients. Input channels must align to the stored scale block.

`grouped_fp8_fp4_ref` is an experimental, device-independent reference for
routed compressed experts. With `quant_grid_rotation_mode="off"`, it quantizes each group's activations to MXFP8,
decodes the stored MXFP4 or NVFP4 weight with its own global scale, and uses
FP32 accumulation. The input gradient uses the decoded frozen weight; LoRA and
routing coefficients remain differentiable. It requires resident unaliased
uniform FP4 weights, `expert_weight_access="active_dequant"` or
`"chunked_dequant"`, the torch expert backend, host routing, standard expert
autograd, and disabled routed-GEMM fusion. It does not select a native SM120
grouped mixed-precision kernel.

`sm120_grouped_fp8_fp4` requests native mixed grouped GEMM on CUDA SM120. It
requires BF16 activations and output and row-aligned input channels divisible
by 32. MXFP4 uses a compatible CUTLASS Operator API provider. NVFP4 uses a
Triton Gluon kernel with two mixed tensor-core products per 32-channel tile so
each 16-channel weight block retains its own scale and the stored expert global
scale. Providers are imported on use. Missing operators, unsupported layouts,
and unsafe numerical ranges fail explicitly.

`sm120_flashinfer_mxfp8_mxfp4` is an experimental, forward-only grouped
MXFP8-by-MXFP4 backend using [FlashInfer 0.7.6](https://docs.flashinfer.ai/generated/flashinfer.gemm.group_gemm_mxfp8_mxfp4_nt_groupwise.html).
It requires CUDA SM120, BF16 activations, MXFP4 weights with unit global
scales, and input widths divisible by 128. It uses the same resident expert,
host-routing and autograd requirements as `grouped_fp8_fp4_ref`; input
gradients retain the reference decoder. It pads nonempty expert rows and
output channels for the provider and removes that padding after the operation.
CUDA graph capture is unsupported. FlashInfer is imported only on use and an
unavailable or different version fails explicitly. The SM120 CUDA contract in
`mirai/core/models/compressed_weights/contracts/sm120_grouped_fp4_gpu.py`
compares output, loss, and input and adapter gradients against the reference;
latency and memory must be evaluated on a representative routed workload.

`sm120_flashinfer_nvfp4` is an experimental forward backend for grouped
NVFP4-by-NVFP4 GEMM through [FlashInfer 0.7.6](https://docs.flashinfer.ai/generated/flashinfer.gemm.group_gemm_nvfp4_nt_groupwise.html).
It requires CUDA SM120, BF16 input and output, NVFP4 frozen weights, and K divisible
by 128. It quantizes activations to NVFP4 per nonempty expert and applies the
product of the activation and weight global scales during GEMM. It retains the
frozen-weight straight-through input gradient, host-routing constraints, and
resident expert payload requirement. CUDA Graph capture is unsupported. An
unavailable FlashInfer backend fails explicitly.

`sharq_nvfp4_sm120` requests the optional SharQ SM120 provider, independently
of the CUTLASS mixed FP8/FP4 backend. Its selector, scale-view and artifact
requirements are specified under `sharq_activation_decomp`.

`sharq_nvfp4_dense_sm120` explicitly requests two dense hardware NVFP4
products per nonempty expert, using PyTorch block-scaled `_scaled_mm` with FP32
output. It requires CUDA SM120 and a compatible PyTorch build; unsupported
operators fail explicitly. See `sharq_activation_decomp` for the shared-scale
artifact and activation requirements.

`sharq_nvfp4_sparse_triton_sm120` requests Mirai's local Triton pair48 sparse
product with the native dense NVFP4 residual. It requires CUDA SM120, Triton,
and the shared-scale artifact and activation constraints specified under
`sharq_activation_decomp`. Missing operators or kernel failures propagate
without an external-provider or reference fallback.

`sharq_nvfp4_cusparselt_sm120` requests the pair48 sparse product through the
optional cuSPARSELt v0.10.0 library, followed by the existing dense NVFP4
residual. It requires CUDA SM120, cuSPARSELt v0.10.0, and a compatible CUDA
runtime installed independently of that library, plus the shared 32-channel
weight-scale artifact and activation constraints specified under
`sharq_activation_decomp`.
The sparse product uses the packed pair48 source geometry with FP32 values; the
residual uses the existing block-scaled NVFP4 operation. Both terms accumulate
in FP32 before conversion to the input dtype. Missing library/runtime support,
unsupported geometry, or kernel failures propagate without a provider or
reference fallback. No throughput claim is made for this backend.

`triton_nf4_w4a16` is experimental for double-quantized NF4 compressed
linear layers and routed experts. It requires Triton, CUDA SM80 or newer, and
FP16 or BF16 input. Forward decodes weight tiles inside the matmul and
accumulates in FP32. Frozen-weight input gradients use the reference decoder.

### `quant_grid_rotation_mode`

- **Type:** str
- **Default:** `"off"`
- **Allowed / range:** `off`, `int8_mxfp4_ref`, `int8_mxfp4_sm80`, `int8_mxfp4_torch_sm80`

Selects an experimental INT8-activation by MXFP4-weight grouped expert
reference, optional external provider, or PyTorch implementation. All require uniform resident MXFP4
`compressed_weights`, `active_dequant` or `chunked_dequant`,
`moe_gemm_backend_forward="grouped_fp8_fp4_ref"`, host routing, standard
autograd and no conflicting expert overrides. The canonical weight payload is
unchanged. Activations use signed INT8 scales per 32 values; doubled E2M1
values multiply them as integers and each block's independent scale is applied
before accumulating across blocks. The reference handles partial row blocks;
its input gradient uses the decoded frozen weight and adapters retain their
separate gradient path.

`int8_mxfp4_sm80` additionally requires CUDA SM80 or SM86, contiguous BF16
inputs, K divisible by 32, N divisible by 16, and an installed
`mirai_int8_mxfp4_provider` that declares support for the exact geometry and
implements `grouped_int8_mxfp4_v1`. No provider is bundled; unavailable or
unsupported requests fail explicitly.

`int8_mxfp4_torch_sm80` requires CUDA SM80 or SM86, PyTorch's `torch._int_mm`
operator, and K divisible by 32. It pads row and output dimensions to the
operator's alignment, applies the scales and accumulates the block results in
FP64, and bounds temporary row workspace in chunks of 256. An unavailable or
unsupported operator fails explicitly. A representative routed-expert output,
gradient, latency, peak VRAM and peak host-memory comparison against the
default path is required to evaluate this option on either GPU architecture.

The code-level `SHQLinear` and `PrismLinear` adapters accept explicit validated
SHq artifacts or calibrated Prism factors. They are separate from this mode:
the trainer and packed-state exporter do not install or persist them. Evaluate
their reconstruction MSE and held-out model-output KL against the matching
uncompressed and existing quantized paths before choosing either representation.

### `sharq_activation_decomp`

- **Type:** bool
- **Default:** `false`
- **Allowed / range:** `true`, `false`

Experimental sparse-backbone and dense-residual NVFP4 activations for direct
token-choice routed compressed experts. Requires uniform resident NVFP4
`compressed_weights`, `active_dequant` or `chunked_dequant`, host routing,
standard expert autograd, and a compatible `moe_gemm_backend_forward`:
`"grouped_fp8_fp4_ref"` for the PyTorch reference,
`"sharq_nvfp4_sm120"` for the optional provider,
`"sharq_nvfp4_dense_sm120"` for the dense SM120 backend,
`"sharq_nvfp4_sparse_triton_sm120"` for the local sparse Triton backend, or
`"sharq_nvfp4_cusparselt_sm120"` for the optional cuSPARSELt backend.
It is incompatible with PACT, fused gated expert execution, expert precision
plans, routed GEMM fusion, temporal caching, in-backward expert updates and
ragged, aliased or FlexMoE-masked experts.

The reference computes one sparse scale for 32 logical channels and a dense
residual scale for each 16 channels. The residual is formed after decoding the
sparse branch. Short final tuples are zero-padded for selection and padding is
discarded; empty expert groups are valid. The combined activation has an
identity straight-through gradient: mask and rounding derivatives are ignored,
the input gradient uses the decoded frozen weight once, and adjacent LoRA and
routing paths retain their normal gradients. The canonical packed weights and
their per-expert global multipliers remain unchanged.

The optional provider accepts only CUDA SM120, BF16, `sharq_selector="pair48"`,
contiguous rows, and K divisible by 128 with K/32 at most 1024. It requires an
installed `mirai_sharq_provider`; no provider is bundled. Mirai prefers its
callable `prepared_nvfp4_v1` entrypoint and uses `grouped_nvfp4_v1` only when
the prepared entrypoint is absent or not callable. Each adjacent pair of
stored 16-channel weight-scale codes must be equal for an exact 32-channel
sparse view; otherwise execution fails. A compatible checkpoint must be
prepared with shared 32-channel weight scales duplicated into the two
16-channel slots. `sharq_weight_scale_views` checks an existing payload and
exposes views over its contiguous scale storage. The portable reference accepts
arbitrary valid canonical NVFP4 scales.

The dense SM120 backend also requires the shared-32-channel weight artifact
and row-aligned K divisible by 32. It supports both selectors and returns the
input dtype. For each nonempty expert, it selects and quantizes activations in
FP32, duplicates each sparse K/32 scale code for the two K/16 positions used by
the dense operand, and retains the residual's K/16 scales. The original FP4
codes and global multipliers are preserved. Two dense NVFP4 products are
summed in FP32 before conversion to the input dtype; this does not use sparse
physical execution. The identity straight-through input gradient and LoRA
paths are the same as in the reference.

The local sparse Triton backend requires CUDA SM120, Triton, BF16 contiguous
rows, `sharq_selector="pair48"`, and K divisible by 128 with K/32 at most
1024. It uses the same shared-32-channel weight artifact as the prepared
provider. Triton computes the compact pair48 sparse product; PyTorch's native
block-scaled NVFP4 operation computes the dense residual. Both branches retain
the projection-global multipliers and are summed in FP32 before conversion to
the input dtype. Missing Triton or native NVFP4 support and kernel failures
propagate without falling back to an external provider or reference path. The
identity straight-through input gradient and LoRA paths are the same as in the
reference.

An existing packed artifact with unaliased, standard-rule NVFP4 grouped experts
can be converted explicitly:

```bash
python scripts/tools/prepare_sharq_weights.py \
  --packed-state source.safetensors --output sharq.safetensors \
  --max-source-bytes 1000000000 --max-artifact-bytes 1000000000 \
  --max-projection-elements 20000000
```

Choose limits for the actual checkpoint. The source limit covers the input
file or shard index plus its shards. The artifact limit covers the converted
expert payload bytes; the projection limit covers one expert matrix's element
count. The converter materializes the source checkpoint and processes one
decoded expert matrix at a time; temporary FP32 encoding buffers and the
source and output tensors add to peak host RAM. It decodes the already
quantized source, then requantizes each weight block with one E4M3 scale for
32 channels, round-to-nearest-even FP4 codes, a minimum E4M3 scale of 2^-9,
and the standard per-expert FP32 global multiplier. This conversion is lossy.
It does not reproduce the upstream preparation's BF16 rounding of normalized
original weights near rounding boundaries. The `4over6` scale rules, aliased
experts and physical weight providers are unsupported inputs.

The result uses the ordinary packed-state loader through
`frozen_weight_packed_state_path`. Each grouped module carries a versioned
source fingerprint and per-projection digests. Save, load and graph re-export
validate the scale views and digests; changing a packed projection invalidates
the descriptor. Validation reads the marked expert payloads, and re-export
from GPU transfers their bytes to the host in bounded chunks for hashing.
Unmarked packed artifacts do not invoke this validation.
The preferred `prepared_nvfp4_v1` entrypoint is called once per nonempty expert
as `prepared_nvfp4_v1(activation_codes, pair_ids, activation_scale_codes_q32,
weight_codes, weight_scale_codes_q32)`. The activation codes and pair IDs are
canonical compact pair48 data with shape `[rows, K/32, 8]`; activation scale
codes have shape `[rows, K/32]`. Weight codes are the expert's original
canonical packed codes, and weight q32 scale codes are a logical strided view
over its original scale storage. The provider applies those q32 block scales
but excludes both per-expert FP32 global multipliers, and returns an FP32
`[rows, N]` sparse product on the same device. Mirai multiplies that product
by the two global scales in FP64, computes the dense residual with PyTorch's
block-scaled NVFP4 operation, sums both FP32 products, then converts to BF16.
An invalid prepared result fails without retrying the legacy entrypoint.

When `prepared_nvfp4_v1` is unavailable, the legacy `grouped_nvfp4_v1`
entrypoint retains its grouped boundary: it receives grouped BF16 rows, the
original packed codes, logical sparse and dense scale views, per-expert FP32
global scales, and expert row endpoints as a tuple. The sparse view is
strided and is not a physical swizzle. The legacy provider prepares pair48
activation metadata and physical scale layouts and accumulates both branches
with the reference's per-expert activation scaling and decoded-sparse residual
semantics.

Correctness, output quality and preparation latency require evaluation for the
target model and selected backend. No performance or video-quality claim is made.
See [SharQ](https://arxiv.org/abs/2606.26587).

### `sharq_selector`

- **Type:** str
- **Default:** `"element24"`
- **Allowed / range:** `element24`, `pair48`

Selects the mask when `sharq_activation_decomp=true`. `element24` retains the
two largest individual magnitudes in each four-channel tuple. `pair48` retains
two adjacent pairs per eight channels, scoring a pair by its largest magnitude.
Equal scores select lower channel or pair indices first. The PyTorch reference
and dense SM120 backend support both; the optional SM120 provider requires
`pair48`.

### `frozen_weight_backward_precision`

- **Type:** str
- **Default:** `"bf16"`

Default `bf16` preserves backend selection. SM120 `fp8_scaled_mm` requires FP8 or NVFP4 weights and inherited, auto or sm120_fp8_dx selection. `nvfp4_scaled_mm` requires NVFP4 and inherited or auto selection. Both require standard autograd without routed fusion, activation quantization, gated fusion, SharQ, grid rotation or packed fused backward. Strict on resume.

### `moe_permutation_elision`

- **Type:** bool
- **Default:** `false`

For resident uncompressed LingBot-Video experts, gather token rows directly for indexed expert projections and scatter weighted results. Execution-only on resume.

### `moe_tile_skip_null_experts`

- **Type:** bool
- **Default:** `false`

For resident uncompressed LingBot-Video experts, schedule only active expert tiles for indexed expert projections. Execution-only on resume.

### `moe_gemm_backend_dx`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** `""` (inherit), `auto`, `bmm`, `persistent`, `torch_grouped`, `w4a16_triton`, `sm120_fp8_dx`

Input-gradient backend selection; forward-only backends (such as `deepgemm_fp8`) are rejected. `w4a16_triton` routes NVFP4 frozen-weight `dX` backward through the fused Triton W4A16 kernel without materializing dense FP16/BF16 weights (requires CUDA SM80+, Triton, `memory.frozen_weight_quantization="nvfp4"`, `memory.moe_expert_autograd="standard"`, and `memory.moe_routed_gemm="disabled"`). `sm120_fp8_dx` runs tiled SM120 FP8 `dX` with FP32 accumulation for `memory.frozen_weight_quantization="fp8"` or `"nvfp4"` (decoding NVFP4 weights and re-quantizing along the reduction axis `N` in `128x1` blocks; requires CUDA SM120, `memory.moe_expert_autograd="standard"`, and `memory.moe_routed_gemm="disabled"`).

### `moe_gemm_backend_dw`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** `""` (inherit), `auto`, `bmm`, `persistent`, `torch_grouped`

Adapter-gradient backend selection; `deepgemm_fp8` is rejected.

### `moe_fused_gated_mlp`

- **Type:** bool
- **Default:** `false`

Enables experimental gated expert MLP execution. The default CPU reference supports
resident INT8, MXFP4, or NVFP4 frozen experts with direct token-choice routing,
SiLU, GELU, or SwiGLU7 gating, and deterministic fixed-scale expert LoRA.
Reference backward rematerializes one expert at a time. This setting requires
`expert_weight_access` of `active_dequant` or `chunked_dequant`,
`moe_kernel_backend` of `auto` or `torch`, standard expert autograd, and the
default GEMM selection, host dispatch preprocessing, and disabled routed GEMM.
Packed streaming, physical aliases, ragged expert widths, rotation, expert or
route masks, observers, temporal caching, and stochastic or gated LoRA are not
supported by this setting.

### `moe_fused_gated_mlp_backend`

- **Type:** str
- **Default:** `"reference"`

The `"reference"` backend runs on CPU. The opt-in `"cudnn"` backend also
requires `moe_fused_gated_mlp = true` and uses NVIDIA cuDNN Frontend
`nvidia-cudnn-frontend[cutedsl]==1.33.0` on CUDA SM100/103 for BF16 inference
with SiLU or SwiGLU7. It dequantizes one active expert at a time, interleaves
gate and up weights, and pads the token group to 256 rows for the fused
producer. cuDNN also allocates its own workspace. The fused epilogue applies
the activation to FP32 accumulators, which can differ numerically from
applying it to separately rounded BF16 projections. This backend requires
no-grad execution and rejects LoRA, autocast, and CUDA graph capture.

The `"cudnn_packed"` backend uses packed MXFP4 or NVFP4 gate and up weights
with matching activation quantization. It has the same device, activation,
and no-grad requirements as `"cudnn"`. A launch can handle multiple active
experts. Each group is padded to a multiple of 256 rows and described by its
cumulative end offset. Launches are split to cap staged tensor payloads at
256 MiB. A single group exceeding the cap is rejected. Quantizer, allocator,
and cuDNN workspace overhead are outside this cap. Input and intermediate
widths must be divisible by 32.
NVFP4 requires the standard scale rule and identical global scales for gate and
up for each expert. The down projection uses the existing BF16 path. The
packed option quantizes activations before the fused projection.

The experimental `"triton_pdl"` backend runs BF16 SiLU or SwiGLU7 inference
on supported CUDA SM90, SM100, and SM120 devices. It dequantizes
one active expert at a time and uses a Triton projection producer and a
same-stream activation consumer with a programmatic dependency. The down
projection uses the existing BF16 linear operation. This backend requires
Triton GDC and `launch_pdl`. With gradients enabled it uses the reference
forward and rematerializes resident packed experts in backward, with a Triton
SiLU or SwiGLU7 derivative and deterministic fixed-scale expert LoRA support.
It rejects LoRA in the no-grad PDL path. Autocast, CUDA graph capture, masked
routes, and ragged intermediate widths are unsupported in both paths.

The experimental `"triton_packed_nvfp4"` backend runs SiLU or SwiGLU7 inference
on CUDA SM120 with resident standard-scale NVFP4 weights and BF16 input and
output. The gate and up projections use native NVFP4 products, then apply
their independent global scale factors before the fused activation. The down
projection uses the existing BF16 linear operation. This backend requires
input channels divisible by 32 and rejects LoRA, autocast, and CUDA graph
capture.

Select `"triton_packed_nvfp4_pdl"` to use the same NVFP4 operands and scale
contract with split execution. The SM120 projection producer writes FP32
gate/up intermediates capped at 128 MiB per expert launch. A dependent Triton
activation launch waits for those writes before applying SiLU or SwiGLU7. This mode requires Triton GDC
and `launch_pdl`, and inherits the packed backend's inference restrictions.

### `pytorch_grouped_mm_dw`

- **Type:** bool
- **Default:** `false`

Use an unquoted TOML boolean for this setting and for `pytorch_scaled_addmm`.

Experimental grouped adapter weight gradients for the explicit
`torch_grouped` dW backend. Compatible CUDA builds use the public 2D × 2D
`torch.nn.functional.grouped_mm` operator with aligned matrix strides and
bounded group segments. Older builds and unsupported layouts use the per-group
reference. Forward and input gradients use the selected grouped backend.

### `pytorch_scaled_addmm`

- **Type:** bool
- **Default:** `false`

Experimental residual accumulation for bias-free FP8 compressed linear LoRA
with `moe_gemm_backend_forward="scaled_mm_fp8"`. CUDA SM90+ builds exposing a
compatible row-scaled `torch.nn.functional.scaled_addmm` may combine the final
FP8 tile with the adapter residual. Unsupported builds use the existing path;
fused rounding can differ from the separate operations. Input and adapter
gradients retain the corresponding reference paths.

### `cudagraph_partition_memory_budget`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** `>= 0`

Experimental Inductor graph-partition budget. A positive value is passed as a
per-compilation option only when the installed Inductor exposes and recognizes
`cudagraph_partition_memory_budget`; its units and valid nonzero values are
defined by that PyTorch build. Zero or an unavailable option leaves the compiler
settings unchanged. It has no effect unless `training.compile=true`.

For grouped and FP8 parity, run the GPU contracts in
`mirai/core/moe/contracts/routed_gemm.py` and
`tests/test_compressed_weights_quantization.py` with
`MIRAI_REMOTE_GPU_TESTS=1` on an exclusively leased compatible CUDA device.
Compare baseline and candidate latency and peak device/host memory on a
representative workload before drawing efficiency conclusions.

### `moe_routed_gemm`

- **Type:** str
- **Default:** `"disabled"`
- **Allowed / range:** `disabled`, `auto`, `triton`

Controls the experimental routed-layout fusion contract below the role-specific
grouped-GEMM seam. `disabled` preserves existing execution. `auto` may select a
compatible implementation and otherwise retains the reference path; `triton`
requires CUDA BF16 operands that are either resident or supplied as bounded,
provider-owned materialized segments, and rejects unsupported training fusion modes
before execution. Supported providers may fuse token gather,
expert projection, routing-coefficient multiplication, and token reduction while
preserving input, routing-coefficient, adapter, and trainable expert-weight
gradients. `auto` retains the provider's existing execution path when device,
dtype, residency, layout, or observation requirements do not pass; explicit
`triton` fails instead. Packed storage is compatible only when its provider exposes
fresh contiguous segment-local BF16 operands and rematerializes them in backward;
active-expert decoding, fused decoding, swapped operands, and trainable compressed
expert weights are rejected. Providers declare effective group axes through
`RoutedGroupLayout`.

### `moe_routed_gemm_tuning`

- **Type:** str
- **Default:** `"off"`
- **Allowed / range:** `off`, `online`, `warmup_only`

Selects shape-configuration tuning for routed grouped GEMM roles. `off` uses a
deterministic conservative configuration and does not read or write tuning
state. `online` benchmarks a finite candidate set on an uncached eager shape,
checks the winner against the reference, and records it. `warmup_only` requires
a compatible pre-populated cache and treats a miss as an error; captured
execution requires this policy.

### `moe_routed_gemm_cache_path`

- **Type:** str
- **Default:** `""`
- **Allowed / range:** filesystem path or empty

Location of the versioned routed-GEMM tuning cache. It is runtime state, is not
embedded in model or adapter checkpoints, and is ignored when tuning is `off`.
A corrupt automatic-mode cache is quarantined and treated as cold state.

### `moe_routed_gemm_architecture`

- **Type:** str
- **Default:** `"auto"`
- **Allowed / range:** `auto`, `indexed`, `tma_regular`, `distribution`, `persistent`

Experimental `distribution` requires explicit `triton` routed GEMM with tuning
off. It uses expert tile prefixes and 16- or 64-row tiles for projections and
input gradients. Weight gradients retain the indexed path. Compare against
`indexed` for uniform and skewed routes, including latency, peak memory,
outputs and gradients. Prefix construction adds overhead on small inputs.

Experimental `persistent` uses the same explicit Triton policy and tile
prefixes. A GPU work queue assigns row and column tiles to at most twice
the SM count in worker programs. Tails of up to 16 rows use the narrow
projection. The queue resets on each launch and graph replay. Compare
kernel duration, competing stream progress, output and gradient parity
against `distribution` under uniform and skewed routing.

Use `scripts/agent/probe_moe_runtime.py --benchmark-routed-layouts` on
CUDA to compare indexed, distribution and persistent launches with
explicit token buffers, indirect gather or indirect scatter. Optionally
pass `--benchmark-group-counts` followed by one nonnegative count per
expert summing to tokens times top-k. Counts determine a synthetic route
histogram, not the original token order. Each comparison includes sorting,
prefix construction and restoring assignment order. Forward and dX
projections report weight strides and memory peaks. The dX probe stops
before the token reduction. Standalone gather and restore bandwidth uses
logical input plus output bytes and excludes index traffic.

Selects the routed-kernel architecture sub-capability. `indexed` uses pointer
loads and stores for routing indirection. `tma_regular` is an explicit profiling
path for non-indexed contiguous forward projections and requires a Hopper target
plus descriptor-compatible shapes, strides, and alignment. Gather, scatter,
input-gradient, and weight-gradient roles remain indexed. `auto` uses the
indexed implementation because the regular-TMA path has no supported
performance envelope or performance recommendation.

### `moe_expert_autograd`

- **Type:** str
- **Default:** `"standard"`
- **Allowed / range:** `standard`, `segmented_recompute`, `relay_per_expert`

Autograd schedule for frozen routed-expert MLPs. `standard` preserves the
projection-by-projection graph. `segmented_recompute` keeps only the sorted
expert input and rematerializes each packed expert segment during backward,
bounding gate/up activation residency at the cost of extra projection work.
`relay_per_expert` is experimental and replays one routed expert at a time,
including routing-score and supported expert-LoRA gradients. LingBot supports
resident INT8/NF4 compressed experts with `active_dequant` or `chunked_dequant`,
host routing and default unfused GEMM. MAGI-2 supports uniform resident packed
grouped experts with dequantizing grouped GEMM. MAGI-2 also supports resident
dense selected-expert weights when all three projection tensors are trainable,
with unfused BMM execution. Mixed frozen/trainable dense projections,
disk/range streaming, aliases, routed observer/gating/mask extensions, compact
LoRA, stochastic LoRA dropout, routed GEMM, hybrid CPU expert execution, and
INT8 expert-checkpoint compression are unsupported. LingBot token-chunk
checkpointing cannot enclose relay. CUDA deterministic algorithms and higher
order gradients are unsupported. The packed buffers used by forward stay alive
through backward, even if the original module is moved; in-place mutation is
rejected. No memory or latency improvement is claimed without the
`relay_recompute_gpu` peak probe. `segmented_recompute` remains provider-owned;
MAGI-2 implements it for packed grouped experts and rejects dense experts.

### `moe_packed_backward`

Defaults to `"reference"`. Select `"triton_w4a16_fused"` for grouped MAGI-2
SwiGLU over uniform NVFP4, MXFP4, INT4, or GGUF IQ2/IQ3/IQ4 expert packs.
The opt-in path supports expert LoRA and `moe_expert_autograd="segmented_recompute"`.
Recompute and input gradients use the frozen packed weights.

For MAGI-2 Preview with unrotated FP8 experts, keep `"reference"` and
enable `family_params.expert_fused_fp8` (default false) to decode a
single E4M3 weight layout inside the forward and dX grouped GEMMs.
Requires CUDA FP16/BF16 inputs, Triton, standard expert autograd and
disabled routed GEMM. Supports persistent packed warmup.

For double-quantized NF4 use `family_params.expert_fused_nf4` (default
false) with the same ordinary autograd settings and persistent execution
disabled. The grouped CUDA kernel reads the existing codes, nested scales
and offsets directly, including paired gate/up payloads.

### `moe_activation_quant`

Defaults to `"none"`. Select `"fp8_e4m3"` for native grouped FP8/FP4 or
`"nvfp4"` for grouped NVFP4/NVFP4 on CUDA `sm_120a`. Requires a matching native
provider and contraction-major FP4 expert packs. Training uses W4A16 input
gradients. This option is incompatible with packed compute-island graph capture
and paged expert graphs.

### `moe_packed_autotune_warmup`

Defaults to `false`. Tunes persistent packed expert projections at trainer startup
with skewed and sparse synthetic routes for both projection directions. A positive
`moe_autotune_warmup_rows` selects a power-of-two bucket. Otherwise warmup uses
16, 64, and 256 rows. For each tile shape and warp count the warmup tries
one, two and three Triton pipeline stages independently of disk and host
prefetch depth. This adds startup work. The compiler decides which loads
can overlap. Untuned launches keep their default pipeline settings.

### `moe_capture_packed_compute_island`

Defaults to `false`. In no-grad MAGI-2 CUDA execution, stages packed weight
ranges before graph replay and caches up to eight compute captures for
power-of-two row buckets. Works with resident and disk-streamed packs.
Requires merged expert adapters and `moe_activation_quant="none"`.

### `moe_packed_graph_ring_depth`

Integer from 1 to 4, default 1. Values above 1 require
`moe_capture_packed_compute_island = true`. During no-grad MAGI-2 execution,
each power-of-two row bucket rotates through fixed graph inputs, packed
weights and workspaces. A separate CUDA stream stages the next segment
while the previous graph runs. The cache holds at most eight captures
in total. Each extra slot can retain a full packed segment and workspace.
Use 1 to keep the original single-stream path and share weight buffers
between compatible row buckets. This option does not capture backward.

### `moe_activation_backend`

- **Type:** str
- **Default:** `"torch"`
- **Allowed / range:** `torch`, `triton`

Provider-owned routed-expert activation backend. `torch` is the portable
reference path. `triton` requires CUDA and an installed Triton runtime; a
provider must implement its exact activation forward and input gradients or
reject the value. MAGI-2 implements fused FP32 SwiGLU7 clamping, sigmoid, and
backward kernels without retaining extra FP32 activation state.

Experimental `MIRAI_MAGI_FUSED_SWIGLU7=1` combines the two frozen
projections and SwiGLU7 in one Triton kernel for paired gate/up files
with the segmented MAGI-2 FP16/BF16 path and `moe_activation_backend="triton"`.
Backward recomputes both projections and writes the paired activation
gradients directly. This option takes precedence over concurrent down
decoding. Disabled by default. Check numerical parity for the target shapes.

### `moe_batched_dequant`

- **Type:** bool
- **Default:** `True`
- **Allowed / range:** —

Enables chunk-batched expert dequantization.

### `moe_pair_dequant`

- **Type:** bool
- **Default:** `True`
- **Allowed / range:** —

Enables paired w1/w3 expert dequantization.

### `moe_batched_gather`

- **Type:** bool
- **Default:** `False`
- **Allowed / range:** —

Enables exact batched expert gather. Without a device cache, supported source
layouts gather the requested expert rows together. With
`expert_device_cache_gib > 0`, resident experts remain in place, duplicate
routed misses share one source row, and only the ordered unique miss set is
gathered. Module-backed tensors support arbitrary miss indices; pinned packed
sources batch contiguous runs. Unsupported or pageable layouts preserve the
per-expert transfer path. The resulting quantized weights, scales, outputs, and
gradients are identical to the per-expert reference path
([`expert_gather.py`](mirai/core/models/compressed_weights/execution/expert_gather.py),
[`experts.py`](mirai/core/models/compressed_weights/execution/experts.py)). The
shared cache snapshot reports request, hit, miss, unique-transfer, deduplicated,
byte, coalesced-request, and fallback-request totals without retaining route
identities.

### `packed_shard_size_mb`

- **Type:** int
- **Default:** `2048`
- **Allowed / range:** >0

Packed-state export shard size in MiB.

### `int8_workspace_mb`

- **Type:** int
- **Default:** `0`
- **Allowed / range:** >=0; 0 = internal default

Compressed-weight quantization workspace in MiB.

### `block_residency_planner`

- **Type:** str
- **Default:** `"uniform"`
- **Allowed / range:** `uniform`, `phase_aware`

Block-swap residency plan ([`block_swap.py`](mirai/core/training/residency/block_swap.py), [`residency_plan.py`](mirai/core/training/residency/residency_plan.py)). `uniform` keeps the first N blocks resident and swaps the remainder uniformly. `phase_aware` retains tail blocks across the forward-to-backward transition and head blocks across the backward-to-forward transition to avoid immediate eviction and refetch. Residency does not change model math.

### `block_swap_prefetch_depth`

- **Type:** int
- **Default:** `1`
- **Allowed / range:** in [1, 4]

Asynchronous prefetch ring depth ([`block_swap.py`](mirai/core/training/residency/block_swap.py)). `1` prefetches the next block. `N` permits N swap blocks of transfer lookahead with per-slot events and reserves storage for N resident swap blocks. Applies only to `async` mode and does not change model math.
The `routed_experts` and `split_block` strategies start the current block's routed-expert transfer at block entry.

### `block_residency_priority`

- **Type:** str
- **Default:** `"index"`
- **Allowed / range:** `index`, `routing_hot`

Selects the resident block set ([`block_swap.py`](mirai/core/training/residency/block_swap.py), [`residency_plan.py`](mirai/core/training/residency/residency_plan.py)). `index` keeps the first N block indices. `routing_hot` keeps the N blocks with the highest routing concentration and uses `index` until routing statistics exist. Residency does not change model math.

### `block_swap_transfer_strategy`

- **Type:** str
- **Default:** `"per_tensor"`
- **Allowed / range:** `per_tensor`, `flat_ring`, `pinned_staging`, `routed_experts`, `split_block`

Frozen-block H2D transfer owner. `per_tensor` preserves the established allocation path. `flat_ring` packs each immutable CPU block into one contiguous master and streams it through `block_swap_prefetch_depth + 1` reusable CUDA slots, reducing copy launches and allocator churn. CUDA-only, opt-in, and compatible only with frozen-base residency.

`pinned_staging` keeps frozen weights in pageable RAM and copies chunks through three reusable pinned host buffers. A CPU worker prepares the next chunk while CUDA transfers the previous one. The pool uses up to 3 GiB within the block-swap host pin budget and system RAM headroom. It requires async CUDA block swapping with RAM backing.

Experimental `MIRAI_CUDA_BATCH_COPY=1` (default 0) allows the shared pinned
staging pool to submit independent H2D chunks together on a non-default
CUDA stream. This uses the CUDA 12.8 driver entry point `cuMemcpyBatchAsync`
when available. Overlapping destinations, captured streams, missing support
and single chunks keep ordinary copies. Other submission errors propagate.
For packed streams inspect `h2d_batch_submissions` and `h2d_batched_chunks`.
`h2d_ops` still counts physical chunks. Compare step time and CPU wait
against ordinary staging at an identical pin budget.

Experimental `MIRAI_CUDA_WRITE_COMBINED=1` (default 0) uses CUDA
write-combined host allocations for the same bounded H2D slots. These
are temporary upload buffers only. CPU-readable weights, caches and D2H
outputs retain their current storage. Inspect `h2d_write_combined` and
compare CPU staging and H2D time independently on the target machine.
An allocation failure is reported to the staging pool caller.

`routed_experts` transfers the current block's provider-defined expert region while attention runs. Attention, shared experts, and dense blocks stay resident. It requires provider support and async CUDA block swapping with RAM backing.

`split_block` extends intra-block splitting to two phases so swapped blocks offload both attention/prelude and routed experts: each swapped block stages its lightweight attention/prelude sub-unit first, starts asynchronous H2D transfer of its routed experts while attention executes, prefetches the next block's prelude while experts compute, and offloads both sub-units after completion. It requires provider support and async CUDA block swapping with RAM backing.

### `block_swap_adaptive_budget`

- **Type:** bool
- **Default:** `false`

Opt-in runtime replanning for block swapping ([`block_swap.py`](mirai/core/training/residency/block_swap.py), [`residency_plan.py`](mirai/core/training/residency/residency_plan.py)). When `true`, `BlockSwapManager` adjusts the swapped block count at step boundaries based on observed free VRAM headroom while preserving deterministic ownership transitions and model math. `false` preserves the fixed initial `blocks_to_swap` plan.

### `block_swap_adaptive_target_free_gib`

- **Type:** float
- **Default:** `0.0`
- **Allowed / range:** non-negative finite float (GiB); positive values require `block_swap_adaptive_budget=true`

Target free VRAM headroom in GiB used by adaptive block-swap replanning when `block_swap_adaptive_budget=true` ([`block_swap.py`](mirai/core/training/residency/block_swap.py)). Setting a positive value without enabling `block_swap_adaptive_budget` fails closed at config load.

### `residency_exclusive_vram_ram`

- **Type:** bool
- **Default:** `false`

Opt-in exclusive VRAM/RAM residency invariant for block residency planning and layerwise execution ([`residency_plan.py`](mirai/core/training/residency/residency_plan.py), [`block_swap.py`](mirai/core/training/residency/block_swap.py), [`layerwise_adapter.py`](mirai/core/models/magi2_preview/layerwise_adapter.py)). When `true`, blocks resident in VRAM are excluded from duplicate host RAM cache residency so VRAM and RAM hold disjoint block sets, reducing host memory footprint without changing model outputs or gradients. `false` preserves the existing residency behavior.

### `residency_unified_boundary_budget`

- **Type:** bool
- **Default:** `false`

Opt-in unified host RAM budget accounting across `ResidencyPlan`, `plan_joint_host_ram_budget`, and `LayerwiseBoundaryStore`. Deducts staging, I/O, warm-up, dataset, snapshot, input, replay, and active DMA double-buffer reservations exactly once and fails closed before allocation if the mandatory first layer boundary anchor cannot fit. `false` preserves the existing budgeting path.

---

## Environment variables (appendix)

Environment variables are limited to operational integration and credentials;
model, training, inference, memory, and kernel behavior belongs in config.

| var | effect |
|---|---|
| `MIRAI_GPU_LEASE_PATH` | GPU-lease lockfile path; explicit override, absolute precedence (default derives from scope, see below) |
| `MIRAI_GPU_LEASE_SCOPE` | lease default-path scope: `global` (one `ROOT/.mirai_gpu_lease.lock`) or `per-gpu` (one file per `CUDA_VISIBLE_DEVICES` value, such as `.mirai_gpu_lease.gpu2.lock`; unpinned runs use the global lock) |
| `MIRAI_GPU_LEASE_TIMEOUT` | lease-acquire timeout in seconds (default `0`) |
| `MIRAI_GPU_LEASE_QUEUE_DIR` | FIFO queue dir for lease fairness |
| `MIRAI_JOB_ID` | job id for live-control DB / event stream |
| `MIRAI_API_DB_PATH` | SQLite path for live-control commands |
| `MIRAI_JOB_EVENTS_PATH` | JSONL event-stream output path |

| `HF_TOKEN`, `HUGGINGFACE_HUB_TOKEN` | Optional Hugging Face download credential. |
