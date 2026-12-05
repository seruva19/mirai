<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/mirai-logo-dark-transparent.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/mirai-logo.png">
    <img src="assets/mirai-logo.png" alt="Mirai" width="420">
  </picture>
</p>

<p align="center">
  Native single-GPU adapter trainer and inference runtime for dynamically routed
  sparse-MoE video diffusion models.
</p>

> [!NOTE]
> **Preview release.** Validate training and inference artifacts before
> production use.

## Install

Requirements: Python 3.10+, a CUDA GPU with compute capability SM80 or newer,
and sufficient host RAM and GPU memory for the selected frozen-weight
representation and residency policy.

```bash
git clone https://github.com/seruva19/mirai.git
cd mirai
python -m pip install -r requirements-cu126.txt
```

Mirai has one dependency set for its complete supported surface. The requirements
file selects the CUDA 12.6 Torch wheels and installs the project with that set;
platform markers select packages such as Triton where a platform-specific wheel
is required.

## Model support

- [LingBot Video](model_support/lingbot_video.md)
- [MAGI-2 Preview](model_support/magi2_preview.md)
- [Agnes Video 2.0](model_support/agnes_video.md)

Each model page documents its supported training and inference paths,
family-specific configuration, and native runtime capabilities.

## Training

Select an example from the supported model’s page, set the model, dataset, and
output paths, then validate and launch:

```bash
python scripts/train.py --config <training-config.toml> --dry-run
python scripts/train.py --config <training-config.toml>
python scripts/train.py --config <training-config.toml> \
  --resume <checkpoint-path>
```

Every configuration key is documented in
[`CONFIG_REFERENCE.md`](CONFIG_REFERENCE.md).

## Inference

Inference is model-provider driven and accepts an optional adapter checkpoint:

```bash
python scripts/infer.py \
  --config <inference-config.toml> \
  --adapter <adapter-path> \
  --prompt "prompt text" \
  --out outputs/clip.mp4
```

Prompt structure, supported solvers, and family-specific arguments are
documented on each model page.

## Features

The catalog below summarizes Mirai's capabilities. Many advanced features are
opt-in; experimental routing topologies are disabled by default. Their
configuration and compatibility rules are documented in
[`CONFIG_REFERENCE.md`](CONFIG_REFERENCE.md).

### Generic

- **SAGE CFG alignment** — Experimental, default-off training-time MoE write
  alignment for supported providers. [(paper)](https://arxiv.org/abs/2609.34525)
- **RhymeFlow Euler reference** — Experimental selected-frame scheduling for
  LingBot video, Agnes joint audio/video, and MAGI-2 Preview with its joint audio
  latent, using causal full-context approximations.
  [(paper)](https://arxiv.org/abs/2606.06309)
- **Dataset bucketing** — Resolution and frame buckets.
- **Sequential text-encoder staging** — Inference can encode prompts before
  placing the denoiser, with optional INT8 or NF4 encoder weights, so the two
  components do not need to occupy VRAM concurrently.
- **Regional graph compilation** — Opt-in `torch.compile` targets repeated
  provider-declared transformer blocks, validates configurable token-shape
  buckets, supplies soft dynamic-shape hints, and reports compiled regions and
  graph counters in dry-run diagnostics. [(repo)](https://github.com/pytorch/pytorch)
- **Capability-gated attention backends** — A shared registry selects
  automatic PyTorch SDPA, forced cuDNN or PyTorch Flash Attention, and optional
  FlashAttention-3/4 fixed- or variable-length kernels. Packed `auto` execution
  falls back to an exact per-sequence PyTorch SDPA reference path when those
  optional kernels are absent. Explicit choices verify CUDA capability and
  package availability and fail instead of silently degrading; no backend
  speedup is claimed without workload-specific evidence.
  [(FA3 repo)](https://github.com/Dao-AILab/flash-attention/tree/main/hopper)
  [(FA4 paper)](https://arxiv.org/abs/2603.05451)
  [(FA4 repo)](https://github.com/Dao-AILab/flash-attention)
- **Open-VC attention backend** — Experimental, default-off support for an
  explicitly selected LingBot dense self-attention path. See the
  [`attention_backend` reference](CONFIG_REFERENCE.md#attention_backend) for
  layout and runtime requirements.
- **FlashInfer NVFP4 attention** — Experimental, default-off SM120 inference
  for compatible BF16 packed self-attention; unsupported layouts fail closed.
  [(FlashInfer)](https://docs.flashinfer.ai/api/diffusion_ops.html)
- **FlashInfer QK RMSNorm/RoPE** — Experimental, default-off LingBot inference
  for compatible dense BF16 video grids, with FP32 norm weights rounded to BF16.
  [(FlashInfer)](https://docs.flashinfer.ai/generated/flashinfer.norm.fused_qk_rmsnorm_rope.html)
- **MXFP4 staged PNQ Triton attention** — Experimental, default-off
  `mx_fp4_sequence_v_triton_pnq` retains native MXFP4 QK/PV GEMMs and exact
  row-global PyTorch shifting, exponentiation, and UOS scale calculation while
  Triton performs E2M1 round-to-nearest-even PNQ packing and decoding. The
  denominator remains the logical-width FP32 reduction of those decoded
  probabilities; this stages PNQ packing only and does not fuse QK, softmax,
  and PV.
- **MXFP4 fused sequence attention** — Experimental, default-off native SM12x
  Triton QK/PNQ/PV backend. Long contexts use a separate row-maximum pass and
  support up to 32,768 key-plus-sink columns.
- **Low-bit video attention reference** — Experimental, default-off bounded
  PyTorch references for VC FP8 and MXFP4 inference, with an explicit kernel
  provider contract. Optional SM12x MXFP4 paths use native QK or QK/PV GEMMs
  and tiled eager normalization.
  [(VC-Attention)](https://arxiv.org/abs/2609.15810)
  [(MXAttention)](https://arxiv.org/abs/2607.24377)
- **NVFP4 sparse video attention reference** — Experimental, default-off
  MpFA and VSQA/Zen/EFQ inference references with explicit provider and video
  layout contracts. An SM120 option uses PyTorch NVFP4 matmul for QK inside
  eager sparse VSQA. Single-sample LingBot inference supports checkpoint-bound
  learned gates and globally visible text tokens; no full fused attention kernel
  is bundled.
  [(JetDiffusion)](https://arxiv.org/abs/2611.33268)
  [(ZenAttention)](https://arxiv.org/abs/2611.35314)
  [(MpFA)](https://arxiv.org/abs/2609.33135)
  [(EFQ-Softmax)](https://arxiv.org/abs/2609.09721)
- **Compiled Zen/EFQ block recurrence** — Experimental, default-off SM120
  option for sparse VSQA with native NVFP4 QK; it compiles the FP32 EFQ block
  recurrence over decoded channel-axis V and leaves routing eager.
- **Triton-fused NVFP4 VSQA EFQ/PV state** — Experimental, default-off SM120
  option for fixed-layout VSQA with native NVFP4 QK. Triton fuses the IEEE FP32
  EFQ/PV update with online attention state while preserving original decoded
  values; PV does not use hardware FP4. Native LingBot inference keeps the
  learned gate bound to its checkpoint and text tokens globally visible. No
  quality or efficiency claim is made.
- **Trainable VSQA attention curriculum** — Experimental, default-off
  LingBot LoRA adaptation with an elementwise coarse gate and a bounded
  fake-NVFP4 sparse-attention reference. [(JetDiffusion)](https://arxiv.org/abs/2611.33268)
- **Selected-query attention backward** — Experimental, default-off training
  policy for fixed LingBot attention, with a CPU reference and fused CUDA
  selected-query replay. [(LazyFlash)](https://arxiv.org/abs/2610.31911)
- **Shifted-window attention** — Experimental, default-off local attention for
  supported native denoisers, with sample-local conditioning visibility.
  [(BASA paper)](https://arxiv.org/abs/2610.08772)
- **Block-sparse video attention reference** — Experimental, default-off eager
  AB, HVA and SPADE selectors for bounded LingBot, Agnes, and MAGI-2 preview inference.
- **Triton HVA anchor assignment** — Experimental, default-off CUDA backend for
  HVA's existing 3-D neighborhood of up to 27 centroid cells. It requires
  `inference.hva_anchor_backend="triton"`, HVA mode with no selector, CUDA
  SM80+, and Triton.
- **Modular attention selector reference** — Optional PARK, GSRS, iCATS, WEST,
  MC-Sparse, PSA and EG-Sparse selectors for bounded LingBot, Agnes and MAGI-2 preview inference.
  [(AB)](https://arxiv.org/abs/2610.39663),
  [(HVA)](https://arxiv.org/abs/2607.03012),
  [(SPADE)](https://arxiv.org/abs/2608.03335)
- **Block-sparse execution planning reference** — Experimental row ordering and
  profile-selected PyTorch tiled execution for bounded block-sparse attention,
  with an opt-in PyTorch FlexAttention CUDA executor.
  [(WaveAlign)](https://arxiv.org/abs/2609.34814),
  [(Tessera)](https://arxiv.org/abs/2609.25869)
- **Triton CSR block-sparse execution** — Experimental, default-off CUDA
  executor for built-in AB, HVA and SPADE plans.
- **Output-guided attention allocation** — Experimental, default-off measured
  per-layer and per-step BASA window or block-sparse selector plans for sequential
  LingBot inference, optionally calibrated against an exact ESEA schedule.
  [(ALLOT paper)](https://arxiv.org/abs/2610.29441)
- **LoSA and RECAP attention caching** — Experimental, default-off retained-mass
  attention and prediction refinement for sequential LingBot inference.
- **ESEA error-aware sparse expert allocation** — Experimental, default-off
  calibration and timestep/layer schedules for LingBot inference.
  [(LoSA)](https://arxiv.org/abs/2608.12032)
  [(RECAP)](https://arxiv.org/abs/2610.26244)
- **Native cache pipeline** — Raw-video preprocessing and indexed latent/text
  caches.
- **Cache integrity** — Lineage, recovery, fingerprints, and sharded
  safetensors.
- **Dataset composition** — Train/validation/test splits and weighted sources.
- **Caption and temporal augmentation** — Caption variants, tag
  shuffling/dropout, temporal resampling, and curricula.
- **T2V, I2V, hybrid, and multi-task conditioning** — Registered strategies
  for fixed-task training and curriculum-selected homogeneous microbatches.
- **Progressive video curriculum** — Step-keyed resolution and frame stages can
  change the deterministic T2I:T2V:I2V sampling ratio. Every active task pool is
  validated before training; task selection derives from the seed and global
  microbatch index, and dynamic flow shifting recomputes from each selected
  latent shape. An experimental default-off mode can instead schedule tagged
  data pools, including physics/general mixtures, while validating every active
  pool before training. [(paper)](https://arxiv.org/abs/2412.03603)
  [(paper)](https://arxiv.org/abs/2511.18870)
  [(paper)](https://arxiv.org/abs/2502.10248)
  [(paper)](https://arxiv.org/abs/2609.18430)
- **Training objectives** — Flow matching, regression, and opt-in recursive
  full-trajectory flow matching for saliency-guided MoE routing.
- **Contrastive flow matching** — Opt-in in-batch negative-flow repulsion with
  one model forward; requires at least two examples per microbatch.
  [(paper)](https://arxiv.org/abs/2506.05350)
  [(repo)](https://github.com/gstoica27/DeltaFM)
- **Latent wavelet supervision** — Opt-in FP32 spatial Haar loss on the
  reconstructed clean latent adds frequency-aware supervision without a VAE
  decode. Video frames remain independent in the transform.
  [(paper)](https://arxiv.org/abs/2604.12163)
- **Rectified-flow timestep sampling** — Deterministic uniform, logit-normal,
  and mode-shift distributions driven by checkpointed RNG state.
  [(paper)](https://arxiv.org/abs/2403.03206)
- **Token-count-aware flow shifting** — Opt-in square-root scaling derives the
  rectified-flow shift from visual patch-token count and uses the same
  post-shift noise coordinate for corruption, model conditioning, adapter
  timestep bands, and inference solvers.
  [(paper)](https://arxiv.org/abs/2403.03206)
- **Robust losses** — MSE, Huber, and pseudo-Huber.
- **Timestep loss weighting** — Uniform, Min-SNR, and cosine-map weighting.
- **Adaptive noise-level loss weighting** — An opt-in Fourier uncertainty head
  learns one log-variance `u(t)` over the rectified-flow noise coordinate and
  optimizes `L / exp(u) + u`. The head is shared across providers, included in
  checkpoint state, and its effective weights and log-variance range are
  reported during training. [(paper)](https://arxiv.org/abs/2312.02696)
  [(repo)](https://github.com/NVlabs/edm2)
- **Dispersive representation regularization** — Opt-in parameter-free
  InfoNCE-L2 repulsion over the physical mini-batch at a configurable
  transformer depth. Providers expose fixed-size video-token representations;
  Mirai evaluates the exact full ordered-pair objective, including its constant
  diagonal, in bounded feature chunks and requires at least two samples per
  microbatch. [(paper)](https://arxiv.org/abs/2506.09027)
  [(repo)](https://github.com/raywang4/DispLoss)
- **Frozen-reference representation preservation** — An experimental,
  default-off cosine objective compares each LoRA prediction with the same
  frozen-base forward while reusing the resident model weights and exact random
  inputs. [(paper)](https://arxiv.org/abs/2608.17402)
- **Loss controls** — Masks, prior preservation, noise offset, and bucket
  normalization.
- **Training-step safety** — Gradient accumulation, clipping, checkpointing,
  and non-finite-step handling.
- **Selective activation residency** — Operator-selective checkpointing,
  bounded pinned CPU offload, layer-aware defer/prefetch, and saved-view replay
  ([PyTorch DevLog](https://docs.pytorch.org/devlogs/distributed/2026-06-23-cpu-offloading/)).
- **TapeSAC activation checkpointing** — Experimental eager producer-tape
  rematerialization with per-shape plans ([paper](https://arxiv.org/abs/2611.04897)).
- **Per-expert relay recomputation** — Experimental routed expert replay for
  supported packed training paths ([paper](https://arxiv.org/abs/2610.07333)).
- **Heterogeneous expert balancing** — Experimental profile-guided CPU/GPU
  partitioning for MAGI-2 packed streams ([paper](https://arxiv.org/abs/2611.40668)).
- **Low-rank activation compression** — Opt-in approximate compression of
  eligible saved activations.
- **Asynchronous checkpoint serialization** — Single-flight immutable
  snapshots.
- **Optimizers** — AdamW, AdamW8bit, paged AdamW8bit, Prodigy, Adafactor, Lion,
  and CAME.
- **Optional Philox BF16 and FlashAdamW optimizers** — Experimental optimizer modes.
- **BF16 stochastic-rounding updates** — Opt-in AdamW, paired-LoRA, and
  selected-expert paths use unbiased mantissa dithering for BF16 parameter
  writes without persistent FP32 master weights. Supported BF16-moment paths
  apply the same unbiased writes to moment EMAs; FP32 and packed-low-bit
  moments retain their documented formats.
  [(paper)](https://arxiv.org/abs/2502.20566)
- **Learning-rate schedulers** — Constant, linear, cosine, cosine-restart,
  polynomial, and REX.
- **Training lifecycle and observability** — EMA, validation, early stopping,
  previews, TensorBoard, and Weights & Biases.
- **Checkpoint persistence and resume** — Adapter-only checkpoints, atomic
  artifacts, migrations, and replay-tested restoration of registered runtime
  scenarios rather than an exactness claim for every optional-feature
  combination.
- **LoRA lifecycle** — Targeting, rank/alpha patterns, rsLoRA, LoRA+, dropout,
  import, export, and sparse expert export. Runtime merge/unmerge is
  capability-gated and is not supported by the currently released provider.
- **Weight-decomposed low-rank adaptation (DoRA)** — DoRA trains independent
  output-channel magnitudes while LoRA updates each dense or grouped
  weight-space direction; native, Kohya, and Diffusers checkpoints preserve
  the magnitude state. [(paper)](https://arxiv.org/abs/2402.09353)
  [(repo)](https://github.com/NVlabs/DoRA)
- **Full-gradient-aligned LoRA optimization (LoRA-Pro)** — LoRA factor
  gradients are corrected in FP32 so their equivalent dense update follows
  the full-weight tangent projection. Adam moments are retained in equivalent
  weight space for dense and grouped-expert adapters.
  [(paper)](https://arxiv.org/abs/2407.18242)
  [(repo)](https://github.com/mrflogs/LoRA-Pro)
- **Momentum-anchored gradient projection** — Opt-in MAOP removes a globally
  antagonistic component from accumulated gradients using the existing FP32
  AdamW first moment, with bounded scratch memory and resumable policy state.
  [(paper)](https://arxiv.org/abs/2607.00293)
- **Gauge-invariant spectral LoRA optimization (LoRA-Muon)** — Whitened
  factor momentum receives a matrix-sign update in the geometry of the
  composed low-rank weight. Dense and grouped-expert adapters use split weight
  decay, first-moment-only state, and optional scalar gauge rebalancing.
  [(paper)](https://arxiv.org/abs/2606.12921)
- **Structured LoRA parameter dropout** — Independent Bernoulli masks over
  input-feature columns of A and output-feature rows of B; the rank axis is
  preserved. [(paper)](https://arxiv.org/abs/2404.09610)
- **Post-hoc adaptive LoRA rank compression** — PARA applies one global
  spectral rank or retained-energy budget across dense and per-expert trained
  LoRA matrices and writes a lineage-bound ragged adapter artifact.
  [(paper)](https://arxiv.org/abs/2604.27796)
- **Post-hoc power-function EMA** — Two or more CPU-FP32 adapter profiles and
  periodic adapter-only snapshots reconstruct arbitrary EMA response lengths
  after training without repeating optimization. Profile state resumes exactly,
  and snapshots contain adapter-owned state rather than frozen model weights.
  [(paper)](https://arxiv.org/abs/2312.02696)
  [(repo)](https://github.com/NVlabs/edm2)
- **LoRA interchange** — Kohya, Diffusers, LyCORIS, and ComfyUI layouts.
- **Inference solvers** — Native Euler, Flow-UniPC, DPM++ 2M, and
  checkpoint-bound stochastic few-step sampling where declared by a provider.
- **Classifier-free guidance** — Sequential execution and a capability-gated
  batched path with explicit variable-length prefix masks.
- **CFG scheduling and unconditional reuse** — Experimental controls for an
  active guidance interval and unconditional prediction refresh cadence.
- **Diffusion timestep caching** — Experimental whole-prediction reuse for
  compatible native denoisers with a configurable drift bound.
- **Batch inference sessions** — Per-request negative prompts, seeds, FPS, and
  decoding of saved latent outputs.
- **MAGI-2 first-frame image conditioning** — Uses the released Preview reference-image path.
- **Conditioned inference** — Provider-owned T2I, text-plus-image-to-video, and
  video-to-video inputs share one conditioning contract. TI2V keeps its
  first-frame latent fixed throughout denoising; V2V truncates the solver
  schedule by an explicit denoising strength.
  [(DiffSynth PR)](https://github.com/modelscope/DiffSynth-Studio/pull/1545)
- **Expert-branch feature caching** — Opt-in cross-timestep reuse of per-routed-slot
  expert features during sampling. A layer's pre-combine expert outputs are held
  between visits; only the slots whose routed expert changed are recomputed, and
  reused features are re-weighted with the current routing probabilities. Input
  drift and an explicit reuse span bound how long an entry survives. Requires
  grouped expert execution, is lossy against the uncached path, and reports its
  per-layer reuse and invalidation counters.
  [(paper)](https://arxiv.org/abs/2606.15615)
- **Video warmup expert pruning** — An experimental reference retains a
  request-specific subset after two denoising steps and drops excluded routed
  contributions. It is disabled by default and requires model-matched,
  paired held-out quality evidence before use.
- **Calibrated scalar expert folding** — An experimental native LingBot
  inference reference replaces excluded routed experts with calibrated scalar
  projections of retained experts. It is default-off and requires a complete
  model- and adapter-matched bundle and paired held-out quality evidence.
- **Operational runtime controls** — Synthetic-step dry-run diagnostics,
  structured metrics/events, resource telemetry, and GPU leases. Dry-run still
  constructs the configured model and therefore requires its model assets and
  sufficient memory.
- **Interactive training controls** — Learning-rate finder, file/SQLite live
  control, and dataset compliance gates.

### MoE

- **Masked co-adaptive routing** — An experimental, default-off LingBot-Video
  training mode learns a shared expert working-set mask and uses its soft prior
  for inference selection. Native adapter checkpoints retain the mask. Its
  held-out video quality and transfer traffic need evaluation.
- **CECAR baseline trace calibration** — An explicit LingBot-Video calibration
  command records native expert accesses and fits a lineage-bound reuse predictor.
  The resulting routing policy is experimental and requires held-out evaluation.
- **Cache-coverage auxiliary training** — Experimental, default-off temporal or
  spatial-temporal scorers train with native LingBot-Video routing; native Top-K
  selection is preserved. Held-out video quality and transfer traffic need
  evaluation.

- **Experimental sparse backward** — Opt-in expert LoRA and native selected-expert
  parameter-gradient compaction and velocity-loss position selection preserve the full forward;
  the reference path and its limitations are described in the configuration
  reference. [(LRMoE)](https://arxiv.org/abs/2610.37720)
  [(Token Hypothesis)](https://arxiv.org/abs/2611.40111)

- **Token-chunk MoE checkpointing** — Routes the complete batch once, then
  checkpoints bounded local expert-compute chunks to reduce routed-activation
  lifetime without changing routing topology.
  [(paper)](https://arxiv.org/abs/2511.21431)
- **Provider-declared expert execution** — Model providers declare expert tensor
  names, projection roles, activation, and combiner. Shared compressed execution
  supports gated three-projection and activated two-projection MLPs; specialized
  canonical-only transforms reject incompatible layouts explicitly.
- **Microbatch weight quantization cache** — Experimental, default-off reuse of
  frozen expert representations within an accumulation step, bounded by a
  configured device residency reservation.
- **Grouped adjugate experts** — Opt-in Grove MoE capacity expansion assigns
  one smaller trainable FFN to each explicit disjoint expert group without
  changing the native router. For a token, routes that land in the same group
  share one adjugate evaluation weighted by their summed gate mass. The output
  projection starts at zero for checkpoint-preserving upcycling; topology and
  weights round-trip with the adapter, and the configured scale is constrained
  by the paper's `scale <= groups / experts` bound.
  [(paper)](https://arxiv.org/abs/2508.07785)
  [(repo)](https://github.com/inclusionAI/GroveMoE)
- **Depth-aware router policy** — Non-overlapping layer bands independently
  override token-choice width, expert working-set fraction, and router z-loss.
  Uncovered layers retain the checkpoint-wide settings, and an empty policy
  constructs no runtime state.
  [(paper)](https://arxiv.org/abs/2505.22582)
  [(paper)](https://arxiv.org/abs/2402.08562)
  [(paper)](https://arxiv.org/abs/2605.19378)
- **Progressive lower-layer sparsification** — Early training can activate more
  experts in explicit lower routed-layer bands, then atomically restore each
  layer's target top-k at a configured step. The schedule is derived from the
  global or depth-aware target policy, remains training-only, and reports its
  active stage and mean route width.
  [(paper)](https://arxiv.org/abs/2512.16248)
  [(repo)](https://github.com/microsoft/ltp-megatron-lm)
- **Checkpoint-preserving Chain-of-Experts** — An opt-in two-step adaptation
  retains the native first expert pass, routes the inner-residual state through
  the same expert pool again, and gives the continuation step its own trainable
  low-rank router delta. A zero-initialized continuation scale preserves the
  pretrained prediction at construction. Both routing steps participate in
  auxiliary statistics, transition telemetry reports route retention and
  switching, and the added topology round-trips with the adapter. This adapter
  form does not claim the paper's scratch-pretraining fixed-compute equivalence.
  [(paper)](https://arxiv.org/abs/2506.18945)
  [(repo)](https://github.com/ZihanWang314/coe)
- **Scheduled balance-loss relaxation** — Auxiliary load-balancing pressure can
  be retained for an explicit exploration phase and disabled at one exact
  global step. The policy changes only the auxiliary balance coefficient:
  router z-loss and other objectives remain intact, and resume behavior is
  derived statelessly from the global step. This adapts DMEP's post-selection
  relaxation stage to native pretrained MoE models without claiming its
  adapter-expert pruning procedure.
  [(paper)](https://arxiv.org/abs/2604.26340)
- **Compressed frozen linears and routed experts** — Frozen dense and expert
  projections can use packed low-bit representations while adapters and router
  gradients remain trainable.
- **Mixed-precision expert storage** — A reviewed precision plan may assign a
  different packed representation to each physical expert while preserving one
  logical routed-expert interface, bounded storage accounting, and reference
  output and gradient checks.
  [(paper)](https://arxiv.org/abs/2505.05799)
- **Imatrix-calibrated per-tensor mixed-precision expert storage** — Routed
  input-square evidence measures every candidate representation independently
  for each module, physical expert, and w1/w2/w3 projection. A versioned plan
  assigns exact packed bytes under a hard ceiling without a padded
  highest-precision stack.
  [(repo)](https://github.com/ggml-org/llama.cpp/tree/master/tools/imatrix)
- **Router-norm-protected expert precision** — Optional expert-wise precision
  floors protect the smallest router-norm changes, with maximum intra-neuron
  variance promotion, before measured-error allocation consumes the remaining
  byte budget.
  [(paper)](https://arxiv.org/abs/2604.06515)
- **Calibration-free spectral expert precision** — An experimental AlphaQ-inspired
  planner uses projection-wise heavy-tailed weight spectra when representative
  calibration data is unavailable, then measures Mirai's real packed formats
  under the existing global byte ceiling. It does not implement AlphaQ's
  GPTQ-noise surrogate or MILP solver.
  [(paper)](https://arxiv.org/abs/2606.04980)
  [(repo)](https://github.com/Superone77/AlphaQ)
- **Joint contrast expert precision** — Experimental offline calibration measures
  joint expert projection distortion, compares routing frequency with sensitivity,
  and scores byte-constrained block allocations against full model predictions.
  [(papers)](https://arxiv.org/abs/2610.20353)
- **Routing-consistent expert input scale** — Experimental, default-off LingBot
  per-channel correction fitted to a sub-4-bit expert precision plan and applied
  after router selection. [(paper)](https://arxiv.org/abs/2610.30779)
- **2:4 semi-structured frozen-expert execution** — Frozen projections retain
  exactly two values per contiguous group of four and use native
  semi-structured CUDA linear when supported, with dense reference math.
  [(repo)](https://github.com/pytorch/pytorch)
- **NF4 frozen-base training** — Blockwise NormalFloat storage reduces frozen
  weight memory while dequantizing only at the execution boundary.
  [(paper)](https://arxiv.org/abs/2305.14314)
- **Block-scaled FP8 frozen weights** — Frozen linears and routed experts use
  E4M3 weights with one FP32 scale per 128×128 tile and online E4M3 activations
  with one scale per token and 128 channels. The portable reference promotes
  every K=128 partial product into an FP32 accumulator; input gradients remain
  high precision rather than applying the unstable block-scaled Dgrad variant.
  [(paper)](https://arxiv.org/abs/2412.19437)
- **Native DeepGEMM FP8 experts** — When the SM90 and DeepGEMM capability probes
  succeed, routed FP8 expert projections execute with stable unequal group
  boundaries and direct routing-weighted token combine while retaining Mirai's
  high-precision frozen-weight input-gradient, routing-coefficient-gradient,
  and adapter-gradient paths. The portable block-scaled implementation remains
  the reference.
  [(repo)](https://github.com/deepseek-ai/DeepGEMM)
  [(repo)](https://github.com/deepseek-ai/DeepSeek-V3)
- **GGUF low-bit storage** — IQ4_XS, IQ3_XXS, and experimental IQ2_XS artifacts
  provide compact, lineage-checked storage for frozen weights. IQ2_XS is a
  calibration-selected candidate and makes no native-kernel speed claim.
  [(repo)](https://github.com/ggml-org/llama.cpp)
- **Microscaling formats** — MXFP4 and NVFP4 reference formats expose
  block-scaled quantization experiments behind explicit configuration.
  [(paper)](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
- **FlashInfer MXFP4 expert inference** — An experimental, default-off backend
  supports fused MXFP4 experts on SM120/SM121 and portable expert LoRA on
  SM90/SM100/SM103/SM107. Training and gradient-bearing calls use the
  differentiable reference.
  [(documentation)](https://docs.flashinfer.ai/api/fused_moe.html)
- **FlashInfer NVFP4 expert inference** — Experimental, default-off W4A4 and
  W4A16 execution for compatible resident experts on SM120/SM121. Training and
  gradient-bearing calls use the differentiable reference.
  [(documentation)](https://docs.flashinfer.ai/api/fused_moe.html)
- **FlashInfer grouped NVFP4 GEMM** — Experimental, default-off SM120
  forward backend for NVFP4 activations and resident NVFP4 expert weights.
  [(documentation)](https://docs.flashinfer.ai/generated/flashinfer.gemm.group_gemm_nvfp4_nt_groupwise.html)
- **FlashInfer SM12x NVFP4 PDL** — Experimental, default-off fused routed
  inference with programmatic dependent launch for eligible SM120/SM121 experts.
  [(provider source)](https://github.com/flashinfer-ai/flashinfer/pull/6510)
- **FlashInfer B12x graph replay** — Experimental, default-off fixed-capacity
  inference replay for one eligible expert layer per shared backend.
  [(documentation)](https://docs.flashinfer.ai/api/fused_moe.html)
- **FlashInfer NVFP4 expert LoRA inference** — Experimental, default-off
  per-expert NVFP4 projection execution on SM100/SM103. Training and
  gradient-bearing calls use the differentiable reference.
  [(documentation)](https://docs.flashinfer.ai/generated/flashinfer.gemm.mm_nvfp4_lora.html)
- **FlashInfer grouped FP8 expert inference** — Experimental, default-off
  SM120 execution for resident blockwise FP8 or MXFP8 SiLU-gated experts.
  Training and gradient-bearing calls use the differentiable reference.
  [(documentation)](https://docs.flashinfer.ai/generated/flashinfer.grouped_mm.moe_gemm_fp8_nt_groupwise.html)
- **Optional NVFP4 4over6 block scaling** — Select per-block MSE or MAE
  scaling for NVFP4 packing and native FP4 activation quantization.
- **MXFP8-E4M3 round-up microscaling** — Frozen linears and routed-expert
  projections can use 32-value E4M3 blocks with one UE8M0 scale per block.
  Conversion rounds `log2(amax / 448)` upward, saturates finite values, and
  applies round-to-nearest-even element encoding. Packed artifacts preserve the
  encoded bytes and scale exponents; the portable path dequantizes before GEMM,
  so the paper's Blackwell throughput and LLM-training accuracy results are not
  claimed for Mirai video training.
  [(paper)](https://arxiv.org/abs/2506.08027)
  [(specification)](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
- **Packed expert artifacts** — Quantized expert tensors, scales, shapes, and
  lineage are serialized as versioned artifacts whose packed payload restores
  losslessly; quantization itself is not claimed to preserve the original BF16
  weights losslessly.
- **Direct packed restore** — Compatible packed weights reconstruct the
  executable graph without first materializing the complete BF16 base.
- **Aligned expert shards** — Safetensors expert payloads can be aligned for
  bounded direct reads and deterministic shard addressing.
- **Paged packed expert inference** — Experimental MAGI-2 Preview inference
  keeps compatible packed experts in host RAM and shares a bounded CUDA page
  arena across layers. Compatible FP4 experts can opt into direct page-table
  reads. See the [configuration reference](CONFIG_REFERENCE.md#unified_paged_vram_pool).
- **Native MAGI-2 transformer graph sampling** — An experimental, explicit
  fixed-layout batched preview mode captures the full transformer with staged
  packed experts. See the [MAGI-2 guide](model_support/magi2_preview.md).
- **RAM-to-VRAM block swapping** — Transformer blocks move between host and
  device under an explicit synchronous or overlapped residency policy, for
  training runs and for sampling runs that stream an uncompressed base.
- **Block-swap host-memory check interval** — Training can configure how often
  block-swap hooks sample available host RAM.
- **Pinned host staging for block swap** — Async CUDA block swapping can keep
  frozen weights in pageable RAM and reuse a bounded pool of pinned buffers.
- **Explicit disk-backed block streaming** — Frozen tensors from non-resident
  transformer blocks are held in atomic safetensors-backed mappings and loaded
  through the same bounded residency schedule; trainable adapter state remains
  independently owned.
- **Routing-aware block residency** — Residency planning retains blocks using
  execution phase and observed routing heat under a configured declared-weight
  residency budget.
- **Bounded H2D residency ring** — Flat pinned buffers and bounded slots limit
  ring-owned in-flight expert transfers and reusable staging allocations.
- **Expert-aware activation checkpointing** — Checkpoint policies preserve
  routed-expert semantics while controlling recomputation and saved tensors.
- **Train-state CPU offload** — Activations, gradients, optimizer state, and
  trainable parameters can be offloaded independently with explicit ownership.
- **Re-dequantized expert backward** — Backward reconstructs frozen expert
  operands across registered dense, per-expert, batched, and grouped projection
  paths for input-gradient computation instead of retaining their dequantized
  forward tensors in autograd.
- **Triton counting-sort dispatch** — Experimental, opt-in stable routing
  metadata for compressed expert execution.
- **Paired and chunked dequantization** — Routed expert projections are
  reconstructed in bounded pairs or chunks per operation; this is not a bound
  on total process VRAM.
- **Routed-expert device cache** — A byte-bounded cache retains reconstructed
  INT8 experts while preserving explicit host/device ownership. Its optional
  bounded routing-frequency admission policy protects repeatedly used experts
  from one-off misses while allowing recurrent candidates to enter.
- **Temporal expert caching** — Experimental, default-off feature reuse for
  eager native inference with sequential CFG and compatible BF16/direct packed
  INT8 experts resident on CUDA. Feature-cache residency has an explicit bound.
  A separate temporal weight policy can prefetch from pinned CPU memory while
  feature reuse is off. Strict runtime guards reject unsupported combinations.
  Evaluate output quality, hit rate, latency, and peak device and host memory
  against paired reference runs.
- **Expert miss recovery** — Experimental, default-off LingBot inference can
  use calibrated low-rank outputs for pinned INT8 expert misses while bounded
  request-local CPU work runs. A model- and policy-matched artifact and paired
  held-out evidence are required; see `inference.expert_miss_surrogate_path`.
- **Measured HOT/STAGE expert cache** — Experimental, default-off LingBot
  pinned-INT8 or heterogeneous-rank SVD inference divides the expert cache into demand and
  prefetch partitions. A device- and layout-matched timing profile ranks
  predicted physical projections by saved transfer time per byte. Evaluate
  paired runs for output parity, traffic, latency and peak memory.
- **Per-expert SVD factors** — Experimental, default-off packed artifacts store
  each expert projection with its own rank and execute a reference factor pair.
  See `model.params.expert_weight_compression` for conversion and evaluation.
- **Learned expert prefetch** — Experimental, default-off LingBot inference uses
  checkpointed joint cache scorers to prefetch pinned expert weights without
  changing native routes. An optional predictor calibrated on same-branch
  denoising trajectories can prefetch the first layer on the next step.
  Evaluate traffic and resource cost with paired runs.
- **Window-budgeted expert prefetch** — Experimental, default-off LingBot inference
  can use a lineage-bound adjacent-layer predictor and measured transfer window
  to schedule pinned CPU expert weights into the device cache. See
  `inference.spec_prefetch_artifact_path` for artifact inputs and evaluation.
- **Cache-aware expert miss coalescing** — Batched gather resolves device-cache
  hits without transfer, deduplicates repeated routed misses, and moves the
  supported unique miss set as one exact batch with a per-expert fallback. Its
  cache snapshot reports transfer bytes, coalescing, deduplication, and fallback
  totals for deployment tuning.
- **Hardware-adaptive expert transfer profiles** — A versioned calibration
  artifact can fill otherwise-unset expert-cache and packed-stream prefetch
  limits from measured routed compute and host-to-device throughput. Explicit
  user values win, and an empty profile path preserves the existing runtime.
  Generate one with `scripts/agent/probe_moe_runtime.py
  --expert-transfer-profile-out <path>` on an explicitly leased GPU.
- **Local-routing cache diagnostics** — An offline, lineage-bound report
  computes Segment Cache Best Hit Rate (SCH) oracle curves from detached route
  traces across explicit look-ahead windows and cache sizes. The oracle uses
  future routes only to assess whether expert offloading is promising; it does
  not alter routing or claim an online cache hit rate. Run
  `scripts/tools/evaluate_local_routing_cache.py`.
  [(paper)](https://arxiv.org/abs/2505.16056)
  [(repo)](https://github.com/ljcleo/moe-lrc)
- **Unified residency ledger** — Block resident sets, transfer windows, and the
  expert-device cache reserve bytes in one configured ledger. It rejects
  declared overcommit but does not
  measure or bound activations, dequantization transients, allocator overhead,
  or total CUDA peak memory.
- **Bounded paged residency reference** — A fixed byte arena supports leased
  weight and workspace pages, temporal request ordering, and CPU reference
  lookup. Device page-table execution and automatic activation management are
  unavailable; the arena accounts only its own reserved allocation.
- **Hardware-tier planning** — Named hardware policies resolve conservative
  memory settings without changing feature defaults.
- **Explicit disk streaming** — Packed experts may stream from disk only when
  selected explicitly; disk is never an implicit offload fallback.
- **Bounded stream cache and prefetch** — Host caching and asynchronous
  prefetch use configured byte and depth limits.
- **GPUDirect Storage transport** — A capability-gated transport can place
  aligned packed reads directly into device-accessible buffers.
- **Vectorized token-choice dispatch** — Tokens are stably grouped by selected
  expert and restored to original order without dense expert execution.
- **On-device dispatch preprocessing** — Counts, offsets, and stable token
  order can be built on device to reduce route-dependent host synchronization.
- **Fused SonicMoE routing metadata** — An optional Hopper/Blackwell kernel
  builds expert counts, offsets, gather order, and inverse order on device while
  retaining Mirai's expert math, adapter path, and routing observers.
  [(paper)](https://arxiv.org/abs/2512.14080)
  [(repo)](https://github.com/Dao-AILab/sonic-moe)
- **Framework grouped matrix multiplication** — Native grouped GEMM is selected
  when the installed framework and tensor layout satisfy its contract.
  [(repo)](https://github.com/pytorch/pytorch)
- **Routed grouped matrix multiplication** — An explicit, default-off CUDA
  mode can fuse routed-row gather, assignment scatter, or weighted token
  reduction for supported expert layouts.
- **Triton grouped GEMM** — Count-aware padded grouped kernels accelerate
  routed projections while retaining the reference dispatch path.
  [(repo)](https://github.com/triton-lang/triton)
- **Persistent grouped GEMM** — Sorted contiguous dispatch can use a
  cache-aware persistent kernel without padding inactive rows.
- **Persistent grouped-GEMM autotune warm-up** — An opt-in trainer-startup
  pass tunes provider-declared projection shapes before training activations
  occupy device memory and reuses Triton's device-local result cache.
  [(source)](https://github.com/woct0rdho/transformers-qwen3-moe-fused/pull/21)
- **Vendored fused MoE kernels** — Attributed native kernels provide fused
  forward and adapter-gradient paths behind capability checks.
  [(repo)](https://github.com/woct0rdho/transformers-qwen3-moe-fused)
- **Activation-rotated INT8 expert execution** — Frozen expert weights are
  quantized after orthogonal rotation; routed execution rotates activations,
  reconstructs FP32 GEMM operands from the stored INT8 tensors at the operation
  boundary, and preserves adapter gradients. This is compact INT8 storage, not
  a packed INT8 GEMM throughput claim.
  [(paper)](https://arxiv.org/abs/2404.00456)
- **Rotated W4A8 expert execution** — Experimental, default-off four-bit
  frozen routed-expert storage with a fixed Hadamard basis. The explicit
  `w4a8_int8` backend uses quantized activations and integer GEMM; input
  gradients reconstruct high-precision weights, and expert adapters remain
  in the original activation basis. No model-quality or speedup claim is
  made.
  [(reference)](https://github.com/Comfy-Org/comfy-kitchen/tree/be003b7c23c5b01328657955b8bc5d3f073d868e)
- **Learned orthogonal expert quantization rotations** — Packed INT8 export can
  replace the fixed Hadamard basis with Cayley-parameterized group rotations
  learned directly from frozen expert weights. Gate/up share one transform so
  activation rotation remains hoistable; down uses its own transform. Hard
  reconstruction checkpoints cannot regress from the fixed-Hadamard baseline,
  optimization residency is bounded, and schema-v5 artifacts retain source
  fingerprints and the exact matrices used by reference dequantization and
  packed execution.
  [(paper)](https://arxiv.org/abs/2405.16406)
  [(repo)](https://github.com/facebookresearch/SpinQuant)
- **Packed INT8 expert operation** — For the canonical `w1`/`w3`/`w2` SwiGLU
  artifact layout, gate/up activation rotation, INT8-backed reference GEMM,
  scale epilogues, and active-expert LoRA share one bounded execution contract.
  Export and import reject other provider-declared layouts.
- **Role-specific grouped backward selection** — Forward and input-gradient
  grouped GEMMs may select different capability-checked backends.
- **Routed FP8/FP4 reference** — An opt-in path evaluates MXFP8 activations
  against frozen MXFP4 or NVFP4 experts with differentiable adapters. An
  experimental FlashInfer SM120 backend supports MXFP8-by-MXFP4 grouped GEMM;
  see [`moe_gemm_backend_forward`](CONFIG_REFERENCE.md#moe_gemm_backend_forward).
- **Gated expert MLP reference** — An experimental CPU path evaluates resident
  INT8, MXFP4, or NVFP4 routed experts and deterministic LoRA with per-expert
  backward recomputation.
- **Experimental Triton PDL SwiGLU7/SiLU gated MoE** — Select `triton_pdl` for
  BF16 inference with a dependent activation launch on supported CUDA devices.
  See [`moe_fused_gated_mlp_backend`](CONFIG_REFERENCE.md#moe_fused_gated_mlp_backend).
- **Experimental packed NVFP4 gated experts** — Select `triton_packed_nvfp4`
  for SM120 inference with packed gate/up projections and independent global scales.
- **Experimental PyTorch GEMM and graph options** — Optional public grouped
  weight gradients, FP8 residual accumulation, and compiler budget settings
  are selected through configuration and checked against runtime capabilities.
- **Autograd-complete dispatch operations** — Routed permutation and
  duplicate-safe weighted combine have explicit inverse-gradient contracts.
- **Expert-Choice routing** — Experts select capacity-bounded token sets,
  providing an alternative to token-choice top-k routing.
  [(paper)](https://arxiv.org/abs/2202.09368)
- **Token-adaptive lightweight experts** — Opt-in zero, identity/copy, and
  learned constant-mixture routes compete with physical experts under one
  fixed-width top-k. Zero routes consume no output mass; all nonzero routes
  share the post-selection normalization. Constant routes learn
  `softmax(Wx)` mixtures of the token and an expert-specific vector. The
  null-aware balance objective treats identical zero slots as one frequency
  class.
  [(paper)](https://arxiv.org/abs/2406.13233)
  [(repo)](https://github.com/SJTU-DENG-Lab/AdaMoE)
  [(paper)](https://arxiv.org/abs/2607.24665)
- **Diffusion-aware decoupled routing** — Expert-Choice routes from the
  unmodulated normalized token state plus an independently learned projection
  of the raw timestep embedding, while expert MLPs retain the fully
  AdaLN-modulated input. The timestep projection is trained and persisted with
  the adapter.
  [(paper)](https://arxiv.org/abs/2604.12163)
  [(repo)](https://github.com/WithNucleusAI/Nucleus-Image)
- **Expert-Choice capacity schedules** — Layer and training-stage schedules
  progressively reduce capacity through validated monotone step bands without
  changing the disabled routing path.
  [(paper)](https://arxiv.org/abs/2410.02098)
- **Timestep-dependent Expert-Choice capacity** — A reverse-linear schedule
  assigns more expert capacity to low-noise samples. Sampler-CDF calibration
  supports uniform, logit-normal, and mode-shift timesteps; symmetric integer
  capacity offsets preserve the static selected-slot budget in expectation.
  [(paper)](https://arxiv.org/abs/2604.01622)
- **Expert-Choice coverage guard** — Detached mean and worst-layer token
  coverage telemetry raises a configurable alarm before capacity schedules
  silently strand tokens.
  [(paper)](https://arxiv.org/abs/2410.02098)
- **Drop-Upcycling expert splitting** — A data-free packed-artifact transform
  retains every source expert byte-for-byte, interleaves uniform physical
  copies, and statistically reinitializes one shared set of intermediate
  channels across each copy's gate, up, and down projections. Sibling router
  rows expand in the same topology; the artifact binds the source fingerprint,
  seed, ratio, masks, and module inventory. This is an opt-in adaptation for
  splitting an existing sparse expert, not a dense-to-MoE conversion.
  [(paper)](https://arxiv.org/abs/2502.19261)
  [(repo)](https://github.com/Taishi-N324/Drop-Upcycling)
- **Expert prototype consolidation** — Calibrated expert prototypes identify
  mergeable experts and preserve aliases in exported artifacts.
  [(paper)](https://arxiv.org/abs/2605.29350)
- **Output-hierarchical expert merging** — Every expert is evaluated on the
  same bounded deterministic calibration-token population. Euclidean distances
  between mean outputs drive deterministic average-linkage clustering, then
  routed-frequency weights form each physical merged expert while logical
  router rows remain available through aliases. The result is re-encoded
  through the source packed-format boundary; calibration, reviewed plan, and
  output manifest remain bound to the exact source fingerprint and module
  inventory.
  [(paper)](https://arxiv.org/abs/2410.08589)
  [(repo)](https://github.com/wazenmai/HC-SMoE)
- **Cross-expert shared-basis compression** — Expert weights are factorized
  into a shared basis plus expert-specific coefficients.
  [(paper)](https://proceedings.mlr.press/v267/li25az.html)
- **Optimized mixture-of-basis expert compression** — A data-free offline
  transform jointly fits expert-specific transformations, softmax mixture
  coefficients, and shared nonlinear bases for `w1/w3` by minimizing weight
  reconstruction error with Adam. Scale normalization is folded into the
  stored transformations, the original packed `w2` projection is preserved,
  and expert/row chunks plus explicit covariance and optimizer-memory ceilings
  bound conversion resources. The schema-v4 artifact records its exact source
  fingerprint and reconstructs only requested physical experts.
  [(paper)](https://arxiv.org/abs/2508.05257)
  [(repo)](https://github.com/inclusionAI/MoBE)
- **Truncation-aware whitened expert factorization** — Routed `w1/w3` inputs
  and post-SwiGLU `w2` inputs are summarized as bounded streaming covariance
  evidence. Shared-basis SVD is then performed in the whitened activation
  metric, supports either factor axis, and binds the result to the exact source
  artifact and calibration lineage.
  [(paper)](https://arxiv.org/abs/2403.07378)
  [(repo)](https://github.com/AIoT-MLSys-Lab/SVD-LLM)
- **Routing-aware quantization calibration** — Calibration weights error by
  expert affinity and observed routed activation statistics.
- **EAQuant-aligned router calibration** — A bounded offline pass calibrates
  symmetric per-output-channel INT8 router scales against the sum of logit MSE
  and reference-top-k probability divergence. The artifact binds dataset,
  model, config, router topology, and the exact floating-point source weights;
  runtime loading rejects any mismatch.
  [(paper)](https://arxiv.org/abs/2506.13329)
  [(repo)](https://github.com/darren-fzq1/EAQuant)
- **Expert-aware LoRA allocation** — Dense, router, shared-MLP, and rank-3
  expert-tensor targets use explicit allocation and export contracts.
- **Activation-space expert LoRA** — Adapter updates are fused into active
  expert execution without materializing dense expert deltas.
  This is the pretrained-router embedded construction studied as PERFT-E.
  [(paper)](https://aclanthology.org/2026.findings-eacl.232/)
  [(repo)](https://github.com/liuyilun2000/PERFT)
- **Routing-aware expert selection** — Calibration selects the experts whose
  adapter coverage best matches observed routing mass.
  [(paper)](https://arxiv.org/abs/2603.24044)
- **LoRA-FA adapters** — The A matrix remains fixed to reduce trainable state
  and activation memory while B receives updates.
  [(paper)](https://arxiv.org/abs/2308.03303)
- **LoftQ initialization** — Adapter initialization compensates low-bit base
  quantization error before training.
  [(paper)](https://arxiv.org/abs/2310.08659)
- **EVA and adaptive expert ranks** — Activation calibration allocates rank
  according to explained variance and an explicit global budget.
  [(paper)](https://arxiv.org/abs/2410.07170)
- **Gradient-driven adaptive expert LoRA (GoRA)** — A bounded pre-optimizer
  calibration pass scores target sensitivity, reallocates physical adapter
  ranks under the paper's smoothed budget, and pseudo-inverse-initializes the
  gradient-aligned factors. Grouped expert tensors retain one shared rank per
  fused tensor so routed execution remains vectorized.
  [(paper)](https://arxiv.org/abs/2502.12171)
  [(repo)](https://github.com/hhnqqq/MyTransformers)
- **PiSSA and LoRA-GA initialization** — Weight-principal or calibrated
  gradient subspaces initialize adapters while an exact frozen residual
  preserves the initial model function.
  [(paper)](https://arxiv.org/abs/2404.02948)
  [(paper)](https://arxiv.org/abs/2407.05000)
- **PACT NVFP4 expert LoRA reference** — Experimental, default-off packed
  activation and frozen-weight execution for resident direct-routed experts.
  Offline activation-aware calibration, a separately quantized backward
  layout and an optional compiled nonlinear backward are available; see [`pact_nvfp4_dataflow`](CONFIG_REFERENCE.md#pact_nvfp4_dataflow)
  for supported hosts, numerical contracts and evaluation requirements.
  [(paper)](https://arxiv.org/abs/2610.25048)
- **FP4 training references** — Experimental, default-off stochastic
  per-microbatch parameter-gradient approximation with FP32 accumulation;
  a materialized hybrid FP4 reference for resident selected-expert training,
  and standalone teacher-forced distillation primitives are also available.
  See [`fp4_training_recipe`](CONFIG_REFERENCE.md#fp4_training_recipe)
  for supported execution and evaluation requirements.
  [(papers)](https://arxiv.org/abs/2607.24953)
- **MXFP4 LRMoE Triton gradient epilogue** — Experimental, default-off Triton
  path for stochastic E2M1 rounding, MXFP4 decode and FP32 accumulation of
  trusted canonical gradient tiles in native LRMoE selected-expert training.
  Enable with `training.fp4_lrmoe_triton_epilogue=true`; it requires
  `training.fp4_training_recipe=mxfp4_grad` and
  `training.backward_compaction_mode=lrmoe`. Only trusted canonical MXFP4 tiles
  use this epilogue; other untrusted, dense/replay and NVFP4 contributions keep
  their existing paths. It preserves the existing random stream and PyTorch
  tile-scale reduction and does not fuse dW GEMM. See
  [`fp4_lrmoe_triton_epilogue`](CONFIG_REFERENCE.md#fp4_lrmoe_triton_epilogue)
  for supported scope.
- **Theseus QAD for routed experts** — Experimental, default-off progressive
  teacher-forced distillation for resident LingBot selected-expert training,
  with a plain INT4 projection reference. See
  [`policy_options`](CONFIG_REFERENCE.md#policy_options) for teacher memory,
  supported scope, checkpoint lineage and evaluation.
  [(paper)](https://arxiv.org/abs/2609.33601)
- **ALTO selected-expert de-oscillation** — An experimental, default-off
  post-update policy for the resident hybrid FP4 training reference. See
  [`policy_options`](CONFIG_REFERENCE.md#policy_options) for selected-row
  state, checkpoint and evaluation requirements.
  [(paper)](https://arxiv.org/abs/2610.32229)
- **SharQ sparse and residual FP4 activations** — Experimental, default-off
  reference and SM120 dense NVFP4 backend for resident direct-routed experts,
  with elementwise and paired selectors and a shared-weight preparation tool;
  see [`sharq_activation_decomp`](CONFIG_REFERENCE.md#sharq_activation_decomp)
  for artifact, gradient, provider and evaluation requirements.
  [(paper)](https://arxiv.org/abs/2606.26587)
- **Mirai-native compact pair48 Triton SharQ** — Experimental and default-off.
  The SM120 backend runs the sparse product locally with Triton and uses the
  native NVFP4 residual.
- **Optional cuSPARSELt pair48 SharQ** — Experimental and default-off SM120
  backend using cuSPARSELt v0.10.0 for the FP32 sparse product and the native
  NVFP4 residual. The library and compatible CUDA runtime must be installed
  separately; see
  [`moe_gemm_backend_forward`](CONFIG_REFERENCE.md#moe_gemm_backend_forward).
- **SHq, PrismQuant and INT8 MXFP4 references** — Experimental typed SHq
  artifact and calibrated Prism linear adapters, plus opt-in grouped INT8
  MXFP4 execution. See [`quant_grid_rotation_mode`](CONFIG_REFERENCE.md#quant_grid_rotation_mode)
  for supported execution and evaluation paths.
  [(SHq)](https://arxiv.org/abs/2611.02966)
  [(PrismQuant)](https://arxiv.org/abs/2609.32429)
  [(integer-exact microscaling)](https://arxiv.org/abs/2611.00486)
- **SHq and Prism expert artifacts** — Experimental, default-off packed SHq
  expert weights with optional calibrated Prism weight rotation and activation
  INT4 in the reference executor. See [`expert_weight_compression`](CONFIG_REFERENCE.md#expert_weight_compression)
  for artifact lineage, supported execution, and evaluation requirements.
- **Paged expert prefixes and HyperQuant cold reference** — Experimental,
  default-off authenticated bitplanes and scalar-lattice cold coding. See
  [`packed_bitplane_streaming`](CONFIG_REFERENCE.md#packed_bitplane_streaming)
  for supported execution and evaluation paths.
  [(PagedMoE)](https://arxiv.org/abs/2611.03173)
  [(HyperQuant)](https://arxiv.org/abs/2606.23406)
- **Fixed-support sparse high-rank deltas** — Persistent indices expose a
  small fraction of dense projection entries as a trainable full-rank update.
  [(paper)](https://arxiv.org/abs/2406.13175)
- **Direct selected-expert tuning with row-sparse optimizer state** — Selected
  dense expert rows update directly while optimizer state and checkpoints
  retain only the configured expert subset.
  [(paper)](https://arxiv.org/abs/2407.01906)
- **In-backward selected-expert updates** — An experimental, default-off mode
  applies the existing selected-row optimizer to whole expert tensors during
  backward and releases their gradients. It requires an unclipped, resident,
  single-microbatch, non-checkpointed graph; see
  [`in_backward_expert_step`](CONFIG_REFERENCE.md#in_backward_expert_step) for
  graph restrictions and the CUDA peak probe.
- **SOLO 4/2-bit selected-expert optimizer state** — The compact row-sparse
  AdamW path can persist its first moment as signed dynamic-exponent 4-bit
  codes and its second moment as unsigned logarithmic 2-bit codes. Both use
  128-value blocks with FP32 metadata; updates are evaluated in temporary FP32
  tensors and the exact state format is checkpoint-bound.
  [(paper)](https://arxiv.org/abs/2505.00347)
  [(repo)](https://github.com/MTandHJ/SOLO)
- **Adam-mini selected-expert neuron partitioning** — Directly tuned grouped
  expert projections retain a full first moment only for selected rows and one
  second-moment scalar per selected expert/output neuron. The partition is
  checkpoint-bound; its compact state round-trips with BF16 stochastic writes.
  [(paper)](https://arxiv.org/abs/2406.16793)
  [(repo)](https://github.com/zyushun/Adam-mini)
- **SkewAdam and MESH-Full selected-expert optimizers** — Experimental,
  default-off factored expert second moments and an explicit-momentum Sinkhorn
  diagnostic. An optional LingBot path jointly trains the dense Transformer
  backbone, router and selected experts. See [`optimizer.type`](CONFIG_REFERENCE.md#type) for the
  state, restrictions and evaluation path.
  [(SkewAdam)](https://arxiv.org/abs/2607.19058)
  [(MESH)](https://arxiv.org/abs/2608.04407)
- **MESH hidden-buffer selected-expert optimizer** — An experimental,
  default-off Sinkhorn update stashes selected expert gradient rows for the next
  backward pass. Buffer bytes and optimizer state are reported separately;
  see [`optimizer.type`](CONFIG_REFERENCE.md#type) for execution restrictions and evaluation.
  [(paper)](https://arxiv.org/abs/2608.04407)
- **Matrix-geometry selected-expert optimization** — Muon applies an
  RMS-aligned polar update independently to every selected expert matrix;
  AdaMuon adds sign-stabilized orthogonal directions and an element-wise
  second moment. Unselected experts remain byte-identical, and both optimizers
  persist compact FP32 state for selected rows only.
  [(paper)](https://arxiv.org/abs/2502.16982)
  [(repo)](https://github.com/MoonshotAI/Moonlight)
  [(paper)](https://arxiv.org/abs/2507.11005)
  [(repo)](https://github.com/Chongjie-Si/AdaMuon)
- **ESFT task-affinity expert selection** — A deterministic pre-optimizer pass
  measures either average selected gate mass or token-selection ratio, then
  chooses the smallest cumulative-relevance expert set independently for every
  MoE layer. Routing remains unrestricted; only the selected rows may update.
  [(paper)](https://arxiv.org/abs/2407.01906)
  [(repo)](https://github.com/deepseek-ai/ESFT)
- **Adapter conditioning diagnostics** — Calibration records per-target
  condition number, stable rank, and allocation correlation.
  [(paper)](https://arxiv.org/abs/2506.16289)
- **Router-health release reports** — Step diagnostics consolidate into a
  versioned coverage report with explicit missing evidence.
- **Routing quantization agreement reports** — Per-layer evidence measures
  top-k expert-selection churn between original and INT8 router weights.
- **Train–inference routing agreement evidence** — An offline paired pass
  compares active expert sets for the same batch, sampled noise, timestep,
  token, layer, and router invocation in training and inference modes. Reports
  exact set churn, Jaccard, fixed-cardinality overlap/k, and route-cardinality
  changes without retaining raw token traces.
  [(R3 paper)](https://arxiv.org/abs/2510.11370)
  [(PR2 metric)](https://arxiv.org/abs/2606.00395)
- **MoE capacity estimator** — Expert storage, adapter state, unique-expert
  bounds, active parameters, host traffic, and memory pressure are estimated
  without allocating hardware.
- **Timestep-conditioned rank masking** — Adapter rank can vary over diffusion
  time using deterministic masks and checkpointed schedules.
  [(paper)](https://arxiv.org/abs/2507.05964)
- **Learned timestep rank gates** — Trainable gates select adapter rank as a
  function of the current diffusion timestep.
  [(paper)](https://arxiv.org/abs/2510.09561)
- **Always-on expert condenser** — A shared low-rank path complements sparse
  expert adapters even when individual experts are not selected.
  [(paper)](https://arxiv.org/abs/2604.23036)
- **Annealed expert working sets** — Per-layer expert subsets bound the unique
  expert working set and anneal back to full routing.
  [(paper)](https://arxiv.org/abs/2509.21892)
- **Native balance and router z-loss** — Auxiliary objectives regulate expert
  utilization and router-logit magnitude with independently gated weights.
  [(balance paper)](https://arxiv.org/abs/1701.06538)
  [(z-loss paper)](https://arxiv.org/abs/2202.08906)
- **Selective Sinkhorn routing** — An opt-in training policy replaces a small,
  deterministic fraction of native token-choice decisions with
  entropy-regularized maximum-cost optimal transport. Uniform token/expert
  marginals balance the transport plan; both top-k expert ids and normalized
  route weights come from that plan, with optional Gaussian cost noise. The
  ordinary training branch and all inference forwards retain native routing,
  and enabling the policy requires other balancing objectives to be disabled.
  [(paper)](https://arxiv.org/abs/2511.08972v2)
- **Residual prototypical routing (ProMoE adaptation)** — One learnable
  prototype per expert adds cosine-similarity guidance to the pretrained native
  router for provider-selected visual tokens. A learned scalar starts at zero,
  so expert ids and gate weights match the checkpoint router at construction;
  after training, the learned route applies during inference. The paper's
  routing contrastive loss aligns every active prototype with the mean of its
  assigned top-k token set while separating active experts. Mirai implements
  this as a checkpoint-preserving PEFT adaptation, not the paper's from-scratch
  replacement router or its conditional/unconditional partitioning stage.
  [(paper)](https://arxiv.org/abs/2510.24711)
  [(repo)](https://github.com/ali-vilab/ProMoE)
- **Saliency-harnessing trajectory routing (SharpMoE adaptation)** — A
  zero-output two-layer SiLU router adds scores derived from the preceding
  predicted clean video latent to each pretrained sparse router. Training uses
  the paper's recursive descending-timestep rollout and detaches each clean
  prediction before it guides the next route; inference carries the same state
  through sequential or batched CFG. The fixed-top-k implementation excludes
  the paper's trajectory-allocation KL term because that term is explicitly not
  applied to fixed-width token-choice DiTs. The policy is opt-in, preserves
  native routes at initialization, and stores both router state and rollout RNG.
  [(paper)](https://arxiv.org/abs/2606.26938)
- **Attention-routed Mixture-of-Depths (A-MoD adaptation)** — Selected blocks
  use the preceding dense block's mean received-attention scores to process an
  exact per-sample top-capacity subset of visual tokens. Conditioning tokens
  remain present in every routed block, omitted visual tokens follow the
  identity residual path, and the gathered token count is fixed by capacity.
  The parameter-free route is shared by training and inference, supports packed
  batches, and alternates with dense blocks so every routed decision has fresh
  attention evidence. Mirai uses the bidirectional A-MoD rule and therefore
  does not add the causal auxiliary router proposed for autoregressive MoD.
  [(paper)](https://arxiv.org/abs/2404.02258)
  [(paper)](https://arxiv.org/abs/2412.20875)
- **Similarity-preserving router balancing (SIMBAL)** — An opt-in,
  batch-independent auxiliary objective applies the paper's entrywise L1
  penalty `||W W^T - I||_1` to every effective router matrix. Under PEFT the
  frozen pretrained matrix remains immutable and gradients flow through its
  router adapter; Mirai does not apply the paper's from-scratch orthogonal
  initialization or transfer its language-model convergence claims.
  [(paper)](https://arxiv.org/abs/2506.14038)
- **Auxiliary-loss-free balancing** — Online router bias updates correct load
  imbalance without adding an auxiliary gradient objective.
  [(paper)](https://arxiv.org/abs/2412.19437)
- **Domain-labelled routing testbed** — An offline, lineage-bound evaluator
  compares observed per-layer routes with an explicit domain-to-expert reference
  and reports assignment accuracy, regret, reference coverage, expert purity,
  normalized mutual information, and per-domain breakdowns without changing the
  model or training path. Run `scripts/tools/evaluate_domain_routing.py` with an
  observations JSON (`num_experts` and per-layer `{domain, selected_experts}`
  records), a reference JSON (`domains` mapped to expert-ID lists), and the
  dataset/model fingerprints; the output is deterministic versioned evidence.
  [(paper)](https://arxiv.org/abs/2604.07030)
- **Accumulation-wide routing balance** — Expert statistics aggregate across
  the complete gradient-accumulation window rather than one microbatch,
  including models whose native auxiliary form is sequence-local.
  [(paper)](https://arxiv.org/abs/2501.11873)
- **Balance-to-task router gradient diagnostics** — Opt-in telemetry compares
  each weighted balancing objective with the task gradient on batch-collapsed
  expert-probability vectors, including a configurable dominance alarm.
  [(paper)](https://arxiv.org/abs/2509.01322)
- **Pairwise expert-combination balancing** — Router-probability correlations
  are weighted by observed expert co-selection, exposing and penalizing pair
  collapse that marginal expert utilization cannot detect.
  [(paper)](https://arxiv.org/abs/2503.16057)
- **Compute-budgeted dynamic top-k** — Route cardinality varies with token
  uncertainty under explicit minimum and mean-compute bounds while fixed-width
  dispatch tensors and gate mass remain unchanged.
- **Spatiotemporal routing consistency** — Router distributions can be
  regularized across bounded samples of adjacent video-patch tokens; model
  providers supply grid geometry and exclude conditioning tokens.
  [(paper)](https://arxiv.org/abs/2505.00792)
- **FP32 router master parameters** — Router updates are accumulated in FP32
  before synchronizing back to the execution dtype.
- **Frozen-router INT8 storage** — Immutable router matrices can use symmetric
  per-output-channel INT8 storage while routing logits are reconstructed at the
  execution boundary; trainable-router combinations fail explicitly.
- **Routing health telemetry** — Entropy, collapse, drift, depth-banded
  deadlock, underflow, and expert utilization are emitted as structured
  diagnostics.
  [(paper)](https://arxiv.org/abs/2605.19378)
- **Mechanism-driven preemptive monitoring** — The routing-health pack reads
  full-softmax per-token entropy, exact pairwise router-weight similarity, and
  centered conditioning before discrete top-k counts need to change. For
  static Q/K LoRA projections it also tracks the alpha-2 spectral entropy and
  effective rank of the exact first-order QK-product update through small QR
  cores. Update-window state resumes exactly; Mirai reports trajectories and
  does not invent an architecture-independent alarm threshold.
  [(paper)](https://arxiv.org/abs/2606.28116)
- **Fisher-Rao specialization telemetry** — The opt-in routing-health pack
  reports the exact Fisher-Rao distance between each layer's empirical marginal
  expert distribution and uniform routing, together with its normalized
  distance to the simplex boundary. Mirai intentionally does not expose the
  source paper's FHS threshold because its printed equation and proof specify
  different heterogeneity statistics.
  [(paper)](https://arxiv.org/abs/2604.14500)
- **Selection-margin telemetry** — Optional diagnostics report how close each
  token's routing decision sits to the top-k selection boundary.
- **Expert-touch guard** — Post-routing checks enforce configured bounds on the
  unique expert working set before expensive expert execution.
- **Phi-balancing** — A population-level potential shapes soft routing mass
  using a detached moving estimate of expert utilization.
  [(paper)](https://arxiv.org/abs/2605.15403)
- **Router variance regularization** — A gated objective discourages collapsed
  routing distributions while preserving the zero-weight path.
- **Expert-output orthogonality** — Co-activated expert outputs are encouraged
  to represent distinct directions using bounded sampled observations.
  [(paper)](https://arxiv.org/abs/2505.22323)
- **SwiGLU expert specialization** — Co-activated expert intermediates receive
  a similarity penalty without repeating expert execution.
  [(paper)](https://arxiv.org/abs/2602.14159)
- **Cross-layer routing coupling** — Adjacent routing distributions can be
  regularized through a bounded cross-layer consistency objective.
  [(paper)](https://arxiv.org/abs/2602.14159)
- **Diversity-aware routing** — Selection can penalize redundant co-activation
  while keeping deterministic top-k behavior under fixed seeds.
  [(paper)](https://openreview.net/forum?id=7FsbfQgti4)
- **Router temperature schedules and jitter** — Constant, linear, or sigmoid
  logit-temperature schedules can stop at an observed assignment-entropy floor;
  optional multiplicative jitter is training-only and checkpoint-replayable.
  [(paper)](https://arxiv.org/abs/2605.15484)
  [(paper)](https://arxiv.org/abs/2202.08906)
- **No-token-drop expert-output dropout** — Selected expert contributions are
  stochastically masked during training. At least one selected expert remains
  per token, and surviving gate weights are renormalized to preserve routed
  mass without discarding tokens.
  [(paper)](https://arxiv.org/abs/2606.31201)
- **Staged router adaptation** — Router trainability and optimizer membership
  change through checkpoint-safe, explicitly scheduled stages.
  [(paper)](https://arxiv.org/abs/2509.16882)
- **Router distillation** — A frozen teacher snapshot constrains trainable
  routing decisions without sharing mutable state.
- **Dataset-domain specialization** — Dataset metadata can apply soft affinity
  priors or hard expert eligibility masks per sample.
- **Structured expert pruning** — Lineage-bound offline calibration can rank
  experts by route frequency, REAP gate-weighted activation norms, MAN mean
  activation norms, or MSAN mean-squared activation norms. Deterministic keep
  sets preserve the configured top-k floor and re-emit expert tensors plus
  router rows as a smaller packed artifact.
  [(REAP paper)](https://arxiv.org/abs/2510.13999)
  [(REAP repo)](https://github.com/CerebrasResearch/reap)
  [(MAN/MSAN paper)](https://arxiv.org/abs/2606.15716)
  [(MAN/MSAN repo)](https://github.com/ZongfangLiu/unified-expert-pruning)
- **DIET expert pruning** — Experimental, default-off paired-CFG deletion
  calibration and ODL survivor selection preserve original router groups while
  compacting expert storage. Artifacts are tied to the exact source checkpoint.
  [Configuration](CONFIG_REFERENCE.md) · [Paper](https://arxiv.org/abs/2609.37829).
- **Calibration-free AIMER expert pruning** — A weight-only offline criterion
  streams bounded dense projection blocks from the selected packed artifact and
  scores each expert as the absolute mean divided by RMS across its combined
  gate, up, and down weights. Higher AIMER scores are treated as more removable;
  deterministic per-layer keep sets preserve the configured top-k floor,
  require no dataset or router observations, and persist the exact packed-source
  fingerprint, raw scores, and kept expert IDs in the output manifest. Mirai
  does not transfer the paper's language-model quality results to video.
  [(paper)](https://arxiv.org/abs/2603.18492)
  [(repo)](https://github.com/ZongfangLiu/AIMER)
- **Structured-then-semi-structured expert compression** — An offline,
  bounded-memory transform clusters experts from router-row similarity,
  retains or reconstructs one centroid representative per cluster, and stores
  the reduced projections in a compact quantized 2:4 physical-weight provider
  with on-demand dense decode. The transform fails unless its expert payload is
  smaller than the source. This is a semi-structured adaptation of STUN; the
  paper's second stage is unstructured Wanda/OWL pruning.
  [(paper)](https://aclanthology.org/2025.acl-long.671/)
- **Nested intra-expert width pruning** — FlexMoE calibration ranks linked
  `w1/w3` rows and `w2` columns from Taylor gradients, then learns one discrete
  prefix width per expert with straight-through Gumbel actions. The video
  adaptation combines the native task loss with full-width teacher-prediction
  MSE; lineage-bound ranking and action artifacts produce physically ragged
  rowwise-INT8 experts executed in equal-width buckets. All calibration
  schedules are explicit, and no language-model quality result is transferred
  to video. [(paper)](https://arxiv.org/abs/2606.27866)
- **Post-compression Router-KD repair** — An offline teacher/student pass
  updates only FP32-master router weights in a compressed model by matching the
  original model's final diffusion prediction on exactly replayed calibration
  inputs. A held-out non-regression gate and complete non-router state
  fingerprint must pass before a lineage-bound router-only patch is emitted;
  teacher and student expert counts may differ.
  [(paper)](https://arxiv.org/abs/2603.02217)
- **Task-loss router adaptation after quantization** — An experimental GEMQ-style
  alternative updates all compressed-model routers against Mirai's native video
  objective while retaining a held-out teacher-prediction non-regression gate
  and the same router-only artifact lineage.
  [(paper)](https://arxiv.org/abs/2605.23078)
  [(repo)](https://github.com/jndeng/GEMQ)
- **Sparse expert adapter checkpoints** — Exports can contain only selected
  expert adapter rows together with the mapping required for restoration.

## License

Apache-2.0. Vendored runtime source retains its upstream attribution and license
notices.

## Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/seruva19/mirai/blob/main/notebooks/mirai_demo.ipynb)
