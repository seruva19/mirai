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

## Quickstart

### Install

Use Python 3.10+ and a CUDA GPU with compute capability 8.0 (SM80) or newer.

```bash
git clone https://github.com/seruva19/mirai.git
cd mirai
```

For SM80–SM90, use the CUDA 12.6 requirements.

```bash
python -m pip install -r requirements-cu126.txt
```

For Blackwell (SM120), use the CUDA 12.8 wheels instead of
`requirements-cu126.txt`. The PyTorch 2.8 CUDA 12.6 wheels lack SM120 support.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
```

The project installs `accelerate` for device-mapped text encoders.
Install system `ffmpeg` and put it on your `PATH` for video and audio muxing.

- **Linux** — The install command pulls in `triton` automatically. On Debian
  or Ubuntu, run `sudo apt install ffmpeg liburing-dev` for the optional `io_uring` disk-streaming
  fast path with `O_DIRECT`.
- **Windows** — [`pyproject.toml`](pyproject.toml) installs `triton` only on
  Linux. For Triton-accelerated MoE or attention kernels, install a
  `triton-windows` wheel compatible with your Python and PyTorch versions.

### Check your hardware

```bash
python scripts/tools/probe_hw.py
```

Check the reported GPU, VRAM and system RAM. For storage benchmarks, add
`--path` followed by an existing checkpoint shard or directory. On Linux,
add `--format json` to see the PCIe topology of GPUs and NVMe controllers.

Choose a model below. Follow its download instructions, then match the profile
to **both** VRAM and host RAM. Check the measured workload before scaling up.

## Model support

Each model page documents its checkpoint layout, hardware profiles, measured
envelopes, and family-specific settings (tasks: Text-to-Video `T2V`,
Image-to-Video `I2V`, Text/Image-to-Video `TI2V`, Text-to-Image `T2I`,
Video-to-Video `V2V`, Audio-to-Video `A2V`):

| Model | Scale (Total / Active) | Tasks & Optional Stages | Training | Configs |
|---|---|---|---|---|
| [LingBot Video](model_support/lingbot_video.md) | `30B / 3B` sparse-MoE | T2V, TI2V, T2I, V2V; optional 1080p Refiner, distilled 4-step LoRA & DMD 8-step student | LoRA / QLoRA (NF4, INT8, experimental W4A8) | [Profiles](model_support/lingbot_video.md#configurations) · [`configs/lingbot_video/`](configs/lingbot_video/) |
| [MAGI-2 Preview](model_support/magi2_preview.md) | `114B / 6B` sparse-MoE | T2V, first-frame I2V; optional `1920×1088` Refiner | LoRA (`attn_only`, `attn_router`, `attn_router_routed_experts`); PERFT-E & ESFT | [Profiles](model_support/magi2_preview.md#configurations) · [`configs/magi2_preview/`](configs/magi2_preview/) |
| [Agnes Video 2.0](model_support/agnes_video.md) | `28.7B / 15.3B` sparse-MoE | T2V, I2V, V2V, A2V (joint audio/video) | LoRA (`BF16`/`FP16`/`FP32`) | [Profiles](model_support/agnes_video.md#configurations) · [`configs/agnes_video/`](configs/agnes_video/) |
| [Vidu-S3](model_support/vidu_s3.md) | `125B / 16B` sparse-MoE + `6B` Refiner | V2V (+ ordered refs, audio remux); optional Refiner | Experimental opt-in QLoRA-W4A8, single-chunk training and paired raw-media caching | [Profiles](model_support/vidu_s3.md#configurations) · [`configs/vidu_s3/`](configs/vidu_s3/) |

## Inference

Run the examples from the repository root in Bash or PowerShell.
Set `INFER_CONFIG` to a text-to-video profile and update its checkpoint paths.

```bash
python scripts/infer.py --config "$INFER_CONFIG" --dry-run
python scripts/infer.py --config "$INFER_CONFIG" --prompt "Waves breaking on a rocky shore" --out outputs/clip.mp4
```

To load an adapter, set `ADAPTER` to its checkpoint path and append
`--adapter "$ADAPTER"`. See the [model guides](#model-support) for tasks
that require image, video or audio inputs.

## Training

Set `TRAIN_CONFIG` to the path of your training TOML file. Edit its model,
dataset and output paths using the [configuration reference](CONFIG_REFERENCE.md).
Training `--dry-run` runs one synthetic step and needs the model and GPU.
Inference `--dry-run` checks configuration only.

```bash
python scripts/train.py --config "$TRAIN_CONFIG" --dry-run
python scripts/train.py --config "$TRAIN_CONFIG"
```

To resume, set `CHECKPOINT` to the saved checkpoint path and run:

```bash
python scripts/train.py --config "$TRAIN_CONFIG" --resume "$CHECKPOINT"
```

## Features

The catalog below summarizes Mirai's capabilities. Many advanced features are
opt-in; experimental routing topologies are disabled by default. Their
configuration and compatibility rules are documented in
[`CONFIG_REFERENCE.md`](CONFIG_REFERENCE.md).

### Generic

#### Attention & Kernels

- **Fused Triton DiT layers** — Opt-in normalization and AdaLN modulation, Q/K rotary transforms and SwiGLU on compatible paths. [(DiT)](https://arxiv.org/abs/2212.09748) [(RoFormer)](https://arxiv.org/abs/2104.09864)
- **Native FP8 or NVFP4 input gradients** — Set `memory.frozen_weight_backward_precision` to select scaled matrix multiplication for compressed weights on SM120. [(PyTorch)](https://github.com/pytorch/pytorch)
- **VSA FlexAttention** — Experimental content-based spatiotemporal block selection for video training.
- **Radial and SLA video attention** — Video training on supported families can restrict self-attention to symmetric spatial and temporal neighborhoods. SLA mixes in normalized linear attention. [(Radial)](https://github.com/mit-han-lab/radial-attention) [(SLA)](https://github.com/thu-ml/SLA)
- **Capability-gated attention backends** — Shared registry for PyTorch SDPA, cuDNN/Flash Attention, and optional FA3/FA4 kernels with fail-closed capability checks. [(FA3 repo)](https://github.com/Dao-AILab/flash-attention/tree/main/hopper) [(FA4 paper)](https://arxiv.org/abs/2603.05451) [(FA4 repo)](https://github.com/Dao-AILab/flash-attention)
- **Modular attention selector reference** — Optional PARK, GSRS, iCATS, WEST, MC-Sparse, PSA, and EG-Sparse selectors for bounded inference on supported families. [(AB)](https://arxiv.org/abs/2610.39663) [(HVA)](https://arxiv.org/abs/2607.03012) [(SPADE)](https://arxiv.org/abs/2608.03335) [(paper)](https://arxiv.org/abs/2609.38978) [(paper)](https://arxiv.org/abs/2610.21129) [(paper)](https://arxiv.org/abs/2610.11302) [(paper)](https://arxiv.org/abs/2606.23019) [(paper)](https://arxiv.org/abs/2610.06801) [(paper)](https://arxiv.org/abs/2609.37001) [(paper)](https://arxiv.org/abs/2610.14672)
- **Open-VC attention backend** — Opt-in backend for a supported dense self-attention path (experimental). [(repo)](https://github.com/MachGen/open-vc-attention)
- **FlashInfer NVFP4 attention** — SM120 inference for compatible BF16 packed self-attention; unsupported layouts fail closed (experimental). [(FlashInfer)](https://docs.flashinfer.ai/api/diffusion_ops.html)
- **FlashInfer QK RMSNorm/RoPE** — Inference kernel for compatible dense BF16 video grids with BF16-rounded norm weights (experimental). [(FlashInfer)](https://docs.flashinfer.ai/generated/flashinfer.norm.fused_qk_rmsnorm_rope.html)
- **MXFP4 staged PNQ Triton attention** — Native MXFP4 QK/PV GEMMs with FP32 row-global normalization and Triton E2M1 PNQ packing (experimental).
- **MXFP4 fused sequence attention** — Native SM12x Triton QK/PNQ/PV backend supporting up to 32,768 key-plus-sink columns (experimental).
- **Low-bit video attention reference** — Bounded PyTorch VC FP8 and MXFP4 inference references with optional SM12x native QK/PV GEMMs (experimental). [(VC-Attention)](https://arxiv.org/abs/2609.15810) [(MXAttention)](https://arxiv.org/abs/2607.24377)
- **NVFP4 sparse video attention reference** — MpFA and VSQA/Zen/EFQ inference references with optional SM120 NVFP4 QK matmul (experimental). [(JetDiffusion)](https://arxiv.org/abs/2611.33268) [(ZenAttention)](https://arxiv.org/abs/2611.35314) [(MpFA)](https://arxiv.org/abs/2609.33135) [(EFQ-Softmax)](https://arxiv.org/abs/2609.09721)
- **Compiled Zen/EFQ block recurrence** — SM120 sparse VSQA option compiling FP32 EFQ block recurrence over decoded V while keeping routing eager (experimental).
- **Triton-fused NVFP4 VSQA EFQ/PV state** — SM120 fixed-layout VSQA kernel fusing IEEE FP32 EFQ/PV updates with online attention state (experimental).
- **Trainable VSQA attention curriculum** — LoRA adaptation with an elementwise coarse gate and bounded fake-NVFP4 sparse-attention reference (experimental). [(JetDiffusion)](https://arxiv.org/abs/2611.33268)
- **Selected-query attention backward** — Fixed-attention training policy with CPU reference and fused CUDA selected-query replay (experimental). [(LazyFlash)](https://arxiv.org/abs/2610.31911)
- **Shifted-window attention** — Local window attention for supported native denoisers with sample-local conditioning visibility (experimental). [(BASA paper)](https://arxiv.org/abs/2610.08772)
- **Block-sparse video attention reference** — Eager AB, HVA, and SPADE selectors for bounded inference on supported model families (experimental).
- **Triton HVA anchor assignment** — CUDA SM80+ Triton backend for HVA's 27-cell 3-D centroid neighborhood (experimental).
- **Block-sparse execution planning reference** — Row ordering and profile-selected PyTorch tiled or FlexAttention CUDA execution for block-sparse plans (experimental). [(WaveAlign)](https://arxiv.org/abs/2609.34814) [(Tessera)](https://arxiv.org/abs/2609.25869)
- **Triton CSR block-sparse execution** — CUDA executor for built-in AB, HVA, and SPADE block-sparse plans (experimental).
- **Output-guided attention allocation** — Measured per-layer/per-step BASA or block-sparse plans, optionally calibrated against ESEA (experimental). [(ALLOT paper)](https://arxiv.org/abs/2610.29441)

#### Data, Conditioning & Curricula

- **Dataset bucketing** — Resolution and frame buckets.
- **Native cache pipeline** — Raw-video preprocessing and indexed latent/text caches.
- **Cache integrity** — Lineage, recovery, fingerprints, and sharded safetensors.
- **Dataset composition** — Train/validation/test splits and weighted sources.
- **Caption and temporal augmentation** — Caption variants, tag shuffling/dropout, temporal resampling, and curricula.
- **T2V, I2V, hybrid, and multi-task conditioning** — Registered strategies for fixed-task training and curriculum-selected homogeneous microbatches.
- **Conditioned inference** — Unified T2I, TI2V (fixed first-frame latent), and V2V (strength-truncated solver) conditioning contract. [(DiffSynth PR)](https://github.com/modelscope/DiffSynth-Studio/pull/1545)
- **Progressive video curriculum** — Step-keyed resolution, frame, and deterministic task-ratio stages, plus opt-in tagged pool scheduling (experimental). [(paper)](https://arxiv.org/abs/2412.03603) [(paper)](https://arxiv.org/abs/2511.18870) [(paper)](https://arxiv.org/abs/2502.10248) [(paper)](https://arxiv.org/abs/2609.18430)

#### Objectives, Losses & Regularization

- **Training objectives** — Flow matching, regression, and opt-in recursive full-trajectory flow matching for saliency-guided MoE routing.
- **Contrastive flow matching** — Opt-in single-forward in-batch negative-flow repulsion requiring at least two examples per microbatch. [(paper)](https://arxiv.org/abs/2506.05350) [(repo)](https://github.com/gstoica27/DeltaFM)
- **Latent wavelet supervision** — Opt-in per-frame FP32 spatial Haar loss on the reconstructed clean latent without VAE decode. [(paper)](https://arxiv.org/abs/2604.12163)
- **Rectified-flow timestep sampling** — Deterministic uniform, logit-normal, and mode-shift distributions driven by checkpointed RNG state. [(paper)](https://arxiv.org/abs/2403.03206)
- **Token-count-aware flow shifting** — Opt-in sqrt shift scaling from patch-token count shared across corruption, conditioning, adapters, and inference. [(paper)](https://arxiv.org/abs/2403.03206)
- **Robust losses** — MSE, Huber, and pseudo-Huber.
- **Timestep loss weighting** — Uniform, Min-SNR, and cosine-map weighting.
- **Adaptive noise-level loss weighting** — Opt-in shared Fourier uncertainty head learning log-variance `u(t)` for `L / exp(u) + u`. [(paper)](https://arxiv.org/abs/2312.02696) [(repo)](https://github.com/NVlabs/edm2)
- **Dispersive representation regularization** — Opt-in parameter-free InfoNCE-L2 repulsion at a configured depth over ≥2-sample mini-batches. [(paper)](https://arxiv.org/abs/2506.09027) [(repo)](https://github.com/raywang4/DispLoss)
- **Loss controls** — Masks, prior preservation, noise offset, and bucket normalization.
- **Frozen-reference representation preservation** — Cosine objective comparing LoRA predictions against a resident frozen-base forward on identical inputs (experimental). [(paper)](https://arxiv.org/abs/2608.17402)
- **SAGE CFG alignment** — Training-time MoE write alignment for supported providers (experimental). [(paper)](https://arxiv.org/abs/2609.34525)
- **Sharded offline teacher and reference cache (offline_teacher_cache)** — Lineage-bound safetensors shard writer and reader with `manifest_sha256`, `eps_sha256`, and `realization_id` integrity checks, populated by `scripts/dump_offline_cache.py`.
- **Offline Diffusion-DPO objective (dpo_offline)** — Preference optimization over precomputed `dpo_pi_ref` MSE pairs using cached reference shards (experimental).
- **Offline teacher velocity distillation (offline_teacher_distill)** — Velocity distillation against precomputed `teacher_velocity` cache shards (experimental).
- **Offline VideoREPA cosine alignment (videorepa_alignment)** — Auxiliary cosine alignment loss and trainable projector for cached `videorepa` teacher features (experimental).
- **Velocity-Diff Transfer objective (velocity_diff_transfer)** — Carrier artifact (`scripts/dump_velocity_diff.py`), alignment math, and target construction for velocity-delta transfer (experimental).

#### Adapters & Optimizers

- **Optimizers** — AdamW, AdamW8bit, paged AdamW8bit, Prodigy, Adafactor, Lion, and CAME. [(Lion)](https://arxiv.org/abs/2302.06675) [(Prodigy)](https://arxiv.org/abs/2306.06101)
- **Asynchronous CPU AdamW** can overlap one delayed adapter update with the next batch using FP32 or compressed moments (experimental).
- **Grouped native AdamW** — Experimental explicit PyTorch foreach and fused updates for adapter parameter groups.
- **BF16 stochastic-rounding updates** — Opt-in unbiased mantissa dithering for BF16 parameter and moment writes without FP32 master weights. [(paper)](https://arxiv.org/abs/2502.20566)
- **Learning-rate schedulers** — Constant, linear, cosine, cosine-restart, polynomial, and REX.
- **LoRA lifecycle** — Targeting, rank/alpha patterns, rsLoRA, LoRA+, dropout, import, export, and sparse expert export (runtime merge capability-gated).
- **Weight-decomposed low-rank adaptation (DoRA)** — Trains independent output-channel magnitudes alongside dense or grouped LoRA directions across native/Kohya/Diffusers checkpoints. [(paper)](https://arxiv.org/abs/2402.09353) [(repo)](https://github.com/NVlabs/DoRA)
- **Full-gradient-aligned LoRA optimization (LoRA-Pro)** — FP32 factor gradient correction matching full-weight tangent projection with equivalent-space Adam moments. [(paper)](https://arxiv.org/abs/2407.18242) [(repo)](https://github.com/mrflogs/LoRA-Pro)
- **Momentum-anchored gradient projection** — Opt-in MAOP removing globally antagonistic components from accumulated gradients using the AdamW first moment. [(paper)](https://arxiv.org/abs/2607.00293)
- **Gauge-invariant spectral LoRA optimization (LoRA-Muon)** — Matrix-sign updates on whitened factor momentum with split weight decay and optional gauge rebalancing. [(paper)](https://arxiv.org/abs/2606.12921)
- **Hybrid vectorized LoRA-Muon optimizer (lora_muon_hybrid)** — Batched `bmm` LoRA-Muon across standard LoRA, `PerftEAdapter`, and packed low-rank adapters combined with built-in AdamW and `optimizer.router_lr_scale` for routers and residual parameters.
- **Ladder-Side Tuning adapter (ladder_side_tuning)** — Opt-in side network attached to frozen transformer trunk taps (`standalone` or `combined`) with zero-initialized output projection; zero trunk backward graph traversal applies to `standalone` mode only (`combined` keeps base adapter gradients).
- **Provider-owned MaskDiT token masking (maskdit_token_masking)** — Default-off `training.maskdit_mask_ratio` visual patch masking with synchronous RoPE, varlen, and `valid_token_mask` rebuilding on supported model families, protected conditioning visibility, unmasked tail recovery, and unreduced loss normalization strictly over supervised kept tokens.
- **Stratified and adaptive timestep sampling with progress curriculum** — Opt-in `training.timestep_stratified`, progress-/loss-adaptive `training.timestep_schedule` (`high_to_low`, `low_to_high`, `adaptive`), and progress-fraction curriculum schedules (`progress_resolution_schedule`, `progress_frame_schedule`) with fail-closed conflict and bucket validation.
- **Structured LoRA parameter dropout** — Independent Bernoulli masks over A input columns and B output rows while preserving the rank axis. [(paper)](https://arxiv.org/abs/2404.09610)
- **Post-hoc adaptive LoRA rank compression** — PARA applies a global spectral rank or retained-energy budget to emit a lineage-bound ragged adapter artifact. [(paper)](https://arxiv.org/abs/2604.27796)
- **Post-hoc power-function EMA** — Reconstructs arbitrary EMA lengths post-training from two or more CPU-FP32 adapter profiles and snapshots. [(paper)](https://arxiv.org/abs/2312.02696) [(repo)](https://github.com/NVlabs/edm2)
- **LoRA interchange** — Kohya, Diffusers, LyCORIS, and ComfyUI layouts.
- **Differentiable Triton 3D RoPE** — Experimental differentiable rotary embeddings with a PyTorch fallback.
- **MoE-only activation checkpointing** — Experimental resident-block FFN replay.
- **Optional factored one-sided Adam moments** — Experimental `foam` for dense adapter gradients.
- **Optional Philox BF16 and FlashAdamW optimizers** — Alternative low-precision optimizer modes (experimental). [(FlashOptim)](https://github.com/databricks/flashoptim)

#### Inference & Caching

- **Inference solvers** — Native Euler, Flow-UniPC, DPM++ 2M, and checkpoint-bound stochastic few-step sampling where declared by a provider.
- **Classifier-free guidance** — Sequential execution and capability-gated batched path with variable-length prefix masks.
- **Batch inference sessions** — Per-request negative prompts, seeds, FPS, and decoding of saved latent outputs.
- **Input audio preservation** — Optionally remuxes the input video's audio track onto `video_to_video` outputs via `ffmpeg` stream copy (experimental).
- **Expert-branch feature caching** — Opt-in cross-timestep reuse of pre-combine routed expert outputs within configurable drift and span bounds. [(paper)](https://arxiv.org/abs/2606.15615)
- **RhymeFlow Euler reference** — Asynchronous selected-frame Euler sampling for video and joint audio/video providers using full-context approximations (experimental). [(paper)](https://arxiv.org/abs/2606.06309)
- **CFG scheduling and unconditional reuse** — Active guidance interval and unconditional prediction refresh cadence controls (experimental).
- **Diffusion timestep caching** — Whole-prediction reuse for compatible native denoisers within a configurable drift bound (experimental).
- **TeaCache and MagCache** — Experimental prediction reuse from consecutive input changes or magnitude ratios.
- **Adaptive prediction caching** — Optional accumulated drift thresholds and first-order forecasts for scalar solver times (experimental). [ACID](https://arxiv.org/abs/2607.12358) · [TaylorSeer](https://arxiv.org/abs/2503.06923)
- **Higher-order diffusion prediction forecasting** — Opt-in quadratic and cubic Lagrange extrapolation (`inference.diffusion_cache_forecast_order=2|3`) on monotonic scalar solver grids (experimental).
- **Picard step-batching inference policy** — Opt-in K=2 fixed-point Picard solver batching for single-step ODE and rectified-flow samplers with explicit convergence fallbacks (experimental).
- **Multi-seed layer-reuse inference policy** — Opt-in unioned expert-layer scheduling across batched inference seeds sharing identical step geometry (experimental).
- **Hybrid draft-to-target relay inference** — Opt-in sigma-switched draft-to-target provider handoff with compatibility fingerprint validation (experimental).
- **Deterministic resident-first inference routing** — Default-off inference-only substitution of evicted low-weight routed slots with resident experts under dropped-mass and score-ratio bounds (experimental).
- **Routed CUDA bit-plane prefix execution** — Opt-in CUDA routed prefix linear execution with configurable FP32/FP16/BF16 lookup-table dtype and separated quantization error diagnostics (experimental).
- **Streaming mixed-precision expert calibration** — Shard-by-shard offline calibration helper and strict disk-streaming budget guard for mixed-precision expert storage (experimental).
- **S3-FIFO eviction and per-layer slot quotas** — Opt-in S3-FIFO host cache eviction with ghost tracking, Belady OPT offline simulator, and JSON per-layer floor/cap slot quotas (experimental).
- **Scatter-gather pinned host slot bank** — Opt-in `io_uring READV` / `preadv` scatter-gather reads into preallocated pinned host slots with optional native victim selection and caller-thread worker mode (experimental).
- **Sparse-only residual expert lookahead** — Opt-in zero-initialized residual MLP corrector for expert lookahead with an active-expert ratio guard that suppresses prefetching on dense batches (experimental).
- **Packed expert read merging** — Coalesces nearby host-backed demand reads within a byte budget (experimental). [MoE-CORE](https://arxiv.org/abs/2610.01950) · [DuoServe-MoE](https://arxiv.org/abs/2509.07379)
- **Distribution-aware routed GEMM** — Schedules Triton projection tiles from device-side expert counts (experimental). [DA-MoE](https://arxiv.org/abs/2607.23099)
- **LoSA and RECAP attention caching** — Retained-mass attention and prediction refinement for sequential inference on supported providers (experimental). [(LoSA)](https://arxiv.org/abs/2608.12032) [(RECAP)](https://arxiv.org/abs/2610.26244)
- **ESEA error-aware sparse expert allocation** — Calibration and timestep/layer schedules for inference on supported providers (experimental). [(paper)](https://arxiv.org/abs/2611.36930)
- **Video warmup expert pruning** — Retains a request-specific expert subset after two denoising steps and drops excluded routed contributions (experimental). [(paper)](https://arxiv.org/abs/2608.24938) [(paper)](https://arxiv.org/abs/2611.36547) [(paper)](https://arxiv.org/abs/2608.21240) [(paper)](https://arxiv.org/abs/2609.18063) [(paper)](https://arxiv.org/abs/2611.31869)
- **Calibrated scalar expert folding** — Replaces excluded routed experts with calibrated scalar projections of retained experts (experimental). [(paper)](https://arxiv.org/abs/2608.24938)

#### Runtime, Compilation & Memory

- **Sequential text-encoder staging** — Encodes prompts before placing the denoiser, with optional INT8/NF4 encoder weights to avoid concurrent VRAM residency. [(LLM.int8)](https://arxiv.org/abs/2208.07339) [(QLoRA)](https://arxiv.org/abs/2305.14314)
- **Regional graph compilation** — Opt-in `torch.compile` over repeated transformer blocks with token-shape bucket validation and dry-run diagnostics. [(repo)](https://github.com/pytorch/pytorch)
- **Training-step safety** — Gradient accumulation, clipping, checkpointing, and non-finite-step handling.
- **Timestep-aware loss-spike guard** — Per-timestep-bucket loss and gradient-norm EMA diagnostics with JSON snapshots and opt-in pre-optimizer single-step rollback rerun (experimental).
- **Layer-wise microbatch accumulation** — Default-off provider-gated accumulation schedule replaying transformer layers from bounded microbatch windows with explicit host-boundary budgets (experimental).
- **INT4 FWHT-128 layerwise boundary codec** — Default-off orthonormal length-128 Walsh-Hadamard INT4 (`int4_block128` and `int4_block128_outlier`) host-boundary codec with bounded DP replay segment limits (experimental).
- **Async compressed layerwise boundary transfers** — Default-off double-buffered asynchronous CUDA boundary encoding, D2H/H2D event chaining, and post-restore host budget release (experimental).
- **Unified residency boundary budget and traffic-aware checkpointing** — Default-off single-source host RAM budget accounting (guaranteeing the mandatory first anchor without double-deducting reserves) coupled with per-layer eviction-churn checkpoint placement (experimental).
- **SM120 NVFP4 forward with fused Triton W4A16 dX backward** — Default-off `memory.moe_gemm_backend_dx="w4a16_triton"` wiring for NVFP4 `CompressedLinear`, direct-routed MoE experts, and packed grouped MoE with fail-closed zero-fallback dispatch counters (experimental).
- **SM120 FP8 dX backward for FP8 and NVFP4 frozen weights** — Default-off `memory.moe_gemm_backend_dx="sm120_fp8_dx"` tiled FP8 `dX` backward with FP32 accumulation (fine-grained `1x128` gradient scaling for `blockwise_fp8` and block-16 decode + `N`-axis `128x1` requantization for `nvfp4`) across linear, residual, cached, direct-routed, and grouped paths (experimental).
- **Scoped packed weight leases** — Default-off layer-wise validation of generation-checked CUDA arena borrows for packed expert weights (experimental).
- **Selective activation residency** — Operator-selective checkpointing, bounded pinned CPU offload, layer-aware defer/prefetch, and saved-view replay. [(PyTorch DevLog)](https://docs.pytorch.org/devlogs/distributed/2026-06-23-cpu-offloading/)
- **Low-rank activation compression** — Opt-in approximate compression of eligible saved activations. [(paper)](https://arxiv.org/abs/2509.23472)
- **Blockwise activation compression** — Opt-in INT8 or FP8 E4M3 block codecs for eligible saved activations (experimental).
- **Asynchronous checkpoint serialization** — Single-flight immutable snapshots.
- **Training lifecycle and observability** — EMA, validation, early stopping, previews, TensorBoard, and Weights & Biases.
- **Checkpoint persistence and resume** — Adapter-only checkpoints, atomic artifacts, migrations, and replay-tested scenario restoration.
- **Operational runtime controls** — Synthetic-step dry-run diagnostics, structured metrics/events, resource telemetry, and GPU leases.
- **Interactive training controls** — Learning-rate finder, file/SQLite live control, and dataset compliance gates.
- **TapeSAC activation checkpointing** — Eager producer-tape rematerialization with per-shape plans (experimental). [(paper)](https://arxiv.org/abs/2611.04897)
- **TapeSAC dependency search** — Evaluates alternative saved activations accounting for shared producers (experimental). [Checkmate](https://arxiv.org/abs/1910.02653) · [Rockmate](https://arxiv.org/abs/2307.01236)
- **TapeSAC MoE activation recompute** — Opt-in extension of the TapeSAC replay-safe operator allowlist to pure normalization and gated-MLP activation primitives (experimental).
- **Per-expert relay recomputation** — Routed expert replay for supported packed training paths (experimental). [(paper)](https://arxiv.org/abs/2610.07333)
- **Heterogeneous expert balancing** — Profile-guided CPU/GPU partitioning for packed expert streams (experimental). [(paper)](https://arxiv.org/abs/2611.40668) [(paper)](https://arxiv.org/abs/2606.10493) [(paper)](https://arxiv.org/abs/2611.27604)

### MoE

#### Training execution

- **Expert-major gradient accumulation** groups compatible samples in windows of up to eight microbatches. Routed projections share expert loads in forward and backward. [Scheduler](mirai/core/training/runtime/expert_major_accum.py)
- **Shared-basis MoE LoRA** projects routed tokens once through a shared input matrix and retains an output factor per expert. [HydraLoRA](https://arxiv.org/abs/2404.19245)
- **Router drift control** penalizes changes in router logits against a frozen or moving anchor and logs entropy and effective rank. [Implementation](mirai/core/moe/monitoring/drift.py)
- **ZenFlow optimizer offload** prioritizes high-gradient experts for synchronous AdamW and delays cold updates on a CPU worker. [DeepSpeed](https://github.com/deepspeedai/DeepSpeed)
- **Dual-orientation packed backward** — Caches exact transposes of resident frozen NF4, INT8 or BF16 projections on the weight device within the configured cache budget. (experimental) [Source](mirai/core/models/compressed_weights/execution/dual_orientation.py)
- **Spatiotemporal token merging** — Averages adjacent video patches within each sample, restores positions in a preallocated buffer and replays discrete expert choices during checkpoint recomputation. (experimental) [ToMe](https://arxiv.org/abs/2210.09461) · [Source](mirai/core/models/spatiotemporal_token_merge.py)
- **Low-bit Muon optimizers** — Uses blockwise INT8 momentum in `muon_8bit` and packed four-bit momentum in `muon_q4` for matrix updates. (experimental) [Muon](https://github.com/KellerJordan/Muon) · [Source](mirai/core/training/optim/muon_lowbit.py)
- **Reload-aware TapeSAC v2** — Prices replay using measured operator times and simulated layer reload costs for resident models. (experimental) [TapeSAC](https://arxiv.org/abs/2611.04897) · [Source](mirai/core/training/residency/tape_sac.py)
- **TapeSAC trace capture** — Records layer timing, parameter bytes and activation sizes from one step supplied by a local factory. (experimental) [Source](scripts/tools/capture_tape_sac_trace.py)
- **GRouter expert prefetch** — Learns cross-layer expert transitions for speculative packed reads on supported models and measures held-out recall without changing executed routes. (experimental) [Source](mirai/core/moe/routing/grouter_prefetch.py)
- **Training stack profiles** resolve execution and adaptation options before validation. Explicit settings take precedence. [Profiles](mirai/config/training_stack_profile.py)
- **Pareto autotuner** measures individual options and compatible combinations on a synthetic routed transformer step. [CLI](scripts/tools/autotune_training_stack.py)
- **Verification matrix** (experimental) runs native CLI probes and writes atomic case receipts and a Markdown summary. Try `python scripts/tools/verify_matrix.py --suite all --synthetic-smoke --out-dir outputs/smoke` for offline config and tensor checks. Only successful real runs with matching inputs and verified artifact hashes qualify for `--resume`. [CLI](scripts/tools/verify_matrix.py)

#### Quantization & Packed Formats

- **Compressed frozen linears and routed experts** — Frozen dense and expert projections use packed low-bit formats while adapters and router gradients stay trainable.
- **Mixed-precision expert storage** — Assigns distinct packed formats per physical expert under one logical interface and bounded storage accounting. [(paper)](https://arxiv.org/abs/2505.05799)
- **Imatrix-calibrated per-tensor mixed-precision expert storage** — Measures input-square evidence per module, expert, and projection under a hard byte ceiling. [(repo)](https://github.com/ggml-org/llama.cpp/tree/master/tools/imatrix)
- **Router-norm-protected expert precision** — Precision floors protect smallest router-norm changes with variance promotion before measured-error allocation. [(paper)](https://arxiv.org/abs/2604.06515)
- **Routing-aware quantization calibration** — Calibration weights error by expert affinity and observed routed activation statistics.
- **EAQuant-aligned router calibration** — Calibrates symmetric per-output-channel INT8 router scales against logit MSE plus top-k probability divergence. [(paper)](https://arxiv.org/abs/2506.13329) [(repo)](https://github.com/darren-fzq1/EAQuant)
- **NF4 frozen-base training** — Blockwise NormalFloat storage reduces frozen weight memory while dequantizing at the execution boundary. [(paper)](https://arxiv.org/abs/2305.14314)
- **Block-scaled FP8 frozen weights** — 128×128 E4M3 weight tiles and per-token 128-channel E4M3 activations with FP32 accumulation and high-precision input gradients. [(paper)](https://arxiv.org/abs/2412.19437)
- **GGUF low-bit storage** — IQ4_XS, IQ3_XXS, experimental IQ2_XS, and IQ1_M artifacts for compact, lineage-checked frozen-weight storage. [(repo)](https://github.com/ggml-org/llama.cpp)
- **Fused GGUF IQ1 grouped expert projection** — Experimental default-off fused IQ1_M grouped projection for packed experts.
- **Microscaling formats** — MXFP4 and NVFP4 reference formats expose block-scaled quantization experiments behind explicit configuration. [(paper)](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
- **Optional NVFP4 4over6 block scaling** — Selects per-block MSE or MAE scaling for NVFP4 packing and native FP4 activation quantization.
- **MXFP8-E4M3 round-up microscaling** — 32-value E4M3 blocks with UE8M0 scales and round-to-nearest-even encoding in lineage-checked packed artifacts. [(paper)](https://arxiv.org/abs/2506.08027) [(spec)](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
- **Packed expert artifacts** — Versioned serialization of quantized expert tensors, scales, shapes, and lineage for lossless payload restore.
- **Direct packed restore** — Reconstructs the executable graph from packed weights without materializing the full BF16 base.
- **Aligned expert shards** — Safetensors expert payloads aligned for bounded direct reads and deterministic shard addressing.
- **Activation-rotated INT8 expert execution** — Quantizes weights after orthogonal rotation, rotates activations, and reconstructs GEMM operands at execution. [(paper)](https://arxiv.org/abs/2404.00456)
- **Learned orthogonal expert quantization rotations** — Cayley-parameterized group rotations for packed INT8 export with non-regression checks vs fixed Hadamard. [(paper)](https://arxiv.org/abs/2405.16406) [(repo)](https://github.com/facebookresearch/SpinQuant)
- **Packed INT8 expert operation** — Bounded execution contract combining gate/up rotation, INT8-backed GEMM, scale epilogues, and active-expert LoRA for `w1`/`w3`/`w2`.
- **Frozen-router INT8 storage** — Symmetric per-output-channel INT8 storage for immutable router matrices reconstructed at execution.
- **Calibration-free spectral expert precision** — Heavy-tailed weight-spectra planner measuring real packed formats under the global byte ceiling (experimental). [(paper)](https://arxiv.org/abs/2606.04980) [(repo)](https://github.com/Superone77/AlphaQ)
- **Rare-expert PTQ audit** — Reports unobserved and under-calibrated expert degradation and can promote low-coverage experts to higher precision (experimental).
- **Joint contrast expert precision** — Offline calibration scoring joint projection distortion and routing frequency against full predictions (experimental). [(paper)](https://arxiv.org/abs/2610.20353) [(paper)](https://arxiv.org/abs/2608.30564)
- **Routing-consistent expert input scale** — Sub-4-bit per-channel input correction applied after router selection (experimental). [(paper)](https://arxiv.org/abs/2610.30779)
- **Rotated W4A8 expert execution** — Four-bit frozen expert storage in a fixed Hadamard basis with quantized-activation `w4a8_int8` execution (experimental). [(repo)](https://github.com/Comfy-Org/comfy-kitchen/tree/be003b7c23c5b01328657955b8bc5d3f073d868e)
- **Routed FP8/FP4 reference** — Evaluates MXFP8 activations against frozen MXFP4/NVFP4 experts with differentiable adapters and optional FlashInfer SM120 GEMM (experimental). [(paper)](https://arxiv.org/abs/2611.16219)
- **SHq, PrismQuant and INT8 MXFP4 references** — Typed SHq artifacts, calibrated Prism adapters, and opt-in grouped INT8 MXFP4 execution (experimental). [(SHq)](https://arxiv.org/abs/2611.02966) [(PrismQuant)](https://arxiv.org/abs/2609.32429) [(integer-exact microscaling)](https://arxiv.org/abs/2611.00486)
- **SHq and Prism expert artifacts** — Packed SHq expert weights with optional Prism rotation and INT4 activations in the reference executor (experimental).
- **Paged expert prefixes and HyperQuant cold reference** — Authenticated bitplanes and scalar-lattice cold coding for compressed expert storage (experimental). [(PagedMoE)](https://arxiv.org/abs/2611.03173) [(HyperQuant)](https://arxiv.org/abs/2606.23406)
- **SharQ sparse and residual FP4 activations** — Reference and SM120 dense NVFP4 backend with elementwise/paired selectors for direct-routed experts (experimental). [(paper)](https://arxiv.org/abs/2606.26587)
- **Mirai-native compact pair48 Triton SharQ** — SM120 Triton sparse product paired with the native NVFP4 residual (experimental).
- **Optional cuSPARSELt pair48 SharQ** — SM120 backend using cuSPARSELt v0.10.0 for the FP32 sparse product and native NVFP4 residual (experimental).

#### Grouped GEMM & Kernels

- **ScatterMoE permutation elision** — Indexed expert projections support compact null-aware tile schedules. [(ScatterMoE)](https://arxiv.org/abs/2403.08245)
- **Provider-declared expert execution** — Model providers declare expert tensor names, projection roles, activation, and combiner for shared compressed execution.
- **Vectorized token-choice dispatch** — Stably groups tokens by selected expert and restores original order without dense expert execution.
- **On-device dispatch preprocessing** — Builds counts, offsets, and stable token order on device to reduce route-dependent host synchronization.
- **Fused SonicMoE routing metadata** — Optional Hopper/Blackwell kernel building expert counts, offsets, and gather/inverse order on device. [(paper)](https://arxiv.org/abs/2512.14080) [(repo)](https://github.com/Dao-AILab/sonic-moe)
- **Framework grouped matrix multiplication** — Selects native PyTorch grouped GEMM when the installed framework and tensor layout satisfy its contract. [(repo)](https://github.com/pytorch/pytorch)
- **Triton grouped GEMM** — Count-aware padded grouped kernels accelerating routed projections while retaining the reference dispatch path. [(repo)](https://github.com/triton-lang/triton)
- **Persistent grouped GEMM** — Sorted contiguous dispatch using a cache-aware persistent kernel without padding inactive rows.
- **Persistent grouped-GEMM autotune warm-up** — Opt-in trainer-startup pass pre-tuning projection shapes before activations occupy VRAM. [(repo)](https://github.com/woct0rdho/transformers-qwen3-moe-fused/pull/21)
- **Vendored fused MoE kernels** — Attributed native kernels providing fused forward and adapter-gradient paths behind capability checks. [(repo)](https://github.com/woct0rdho/transformers-qwen3-moe-fused)
- **Role-specific grouped backward selection** — Allows independent capability-checked backend selection for forward and input-gradient grouped GEMMs.
- **Autograd-complete dispatch operations** — Routed permutation and duplicate-safe weighted combine with explicit inverse-gradient contracts.
- **2:4 semi-structured frozen-expert execution** — Retains two values per four-element group using native semi-structured CUDA linear with dense reference math. [(repo)](https://github.com/pytorch/pytorch)
- **Native DeepGEMM FP8 experts** — SM90 DeepGEMM execution with unequal group boundaries and routing-weighted combine alongside high-precision gradient paths. [(repo)](https://github.com/deepseek-ai/DeepGEMM) [(repo)](https://github.com/deepseek-ai/DeepSeek-V3)
- **Triton counting-sort dispatch** — Opt-in stable routing metadata for compressed expert execution (experimental).
- **Routed grouped matrix multiplication** — CUDA mode fusing routed-row gather, assignment scatter, or weighted token reduction (experimental).
- **Gated expert MLP reference** — CPU path evaluating resident INT8, MXFP4, or NVFP4 routed experts and deterministic LoRA with backward recomputation (experimental). [(paper)](https://arxiv.org/abs/2609.04244)
- **Experimental Triton PDL SwiGLU7/SiLU gated MoE** — BF16 inference kernel with programmatic dependent activation launch on supported CUDA devices (experimental).
- **Experimental packed NVFP4 gated experts** — SM120 inference with packed gate/up projections and independent global scales (experimental).
- **Experimental PyTorch GEMM and graph options** — Configurable grouped weight gradients, FP8 residual accumulation, and compiler budget settings (experimental).
- **FlashInfer MXFP4 expert inference** — Fused MXFP4 experts on SM120/SM121 and portable expert LoRA on SM90/SM100/SM103/SM107 (experimental). [(FlashInfer)](https://docs.flashinfer.ai/api/fused_moe.html)
- **FlashInfer NVFP4 expert inference** — W4A4 and W4A16 execution for compatible resident experts on SM120/SM121 (experimental). [(FlashInfer)](https://docs.flashinfer.ai/api/fused_moe.html)
- **FlashInfer grouped NVFP4 GEMM** — SM120 forward backend for NVFP4 activations and resident NVFP4 expert weights (experimental). [(FlashInfer)](https://docs.flashinfer.ai/generated/flashinfer.gemm.group_gemm_nvfp4_nt_groupwise.html)
- **FlashInfer SM12x NVFP4 PDL** — Fused routed inference with programmatic dependent launch on SM120/SM121 (experimental). [(repo)](https://github.com/flashinfer-ai/flashinfer/pull/6510)
- **FlashInfer B12x graph replay** — Fixed-capacity inference replay for one eligible expert layer per shared backend (experimental). [(FlashInfer)](https://docs.flashinfer.ai/api/fused_moe.html)
- **FlashInfer NVFP4 expert LoRA inference** — Per-expert NVFP4 projection execution on SM100/SM103 (experimental). [(FlashInfer)](https://docs.flashinfer.ai/generated/flashinfer.gemm.mm_nvfp4_lora.html)
- **FlashInfer grouped FP8 expert inference** — SM120 execution for resident blockwise FP8 or MXFP8 SiLU-gated experts (experimental). [(FlashInfer)](https://docs.flashinfer.ai/generated/flashinfer.grouped_mm.moe_gemm_fp8_nt_groupwise.html)

#### Memory, Offload & Residency

- **Token-chunk MoE checkpointing** — Routes the complete batch once, then checkpoints bounded local expert-compute chunks without changing routing topology. [(paper)](https://arxiv.org/abs/2511.21431)
- **RAM-to-VRAM block swapping** — Moves transformer blocks between host and device under synchronous or overlapped residency policies.
- **Block-swap host-memory check interval** — Configures how frequently training block-swap hooks sample available host RAM.
- **Pinned host staging for block swap** — Async CUDA block swapping keeping frozen weights in pageable RAM via a bounded pool of pinned buffers.
- **Explicit disk-backed block streaming** — Holds non-resident frozen block tensors in atomic safetensors mappings loaded through the bounded residency schedule.
- **Direct shard disk residency** — Streams read-only safetensors shards directly via mmap views without materializing per-block offload copies (experimental).
- **Routing-aware block residency** — Retains blocks using execution phase and observed routing heat under a configured residency budget.
- **Bounded H2D residency ring** — Flat pinned buffers and bounded slots limiting ring-owned in-flight expert transfers and staging allocations.
- **Expert-aware activation checkpointing** — Checkpoint policies preserving routed-expert semantics while controlling recomputation and saved tensors.
- **Train-state CPU offload** — Independently offloads activations, gradients, optimizer state, and trainable parameters with explicit ownership.
- **Re-dequantized expert backward** — Reconstructs frozen expert operands during backward instead of retaining dequantized forward tensors in autograd.
- **Paired and chunked dequantization** — Reconstructs routed expert projections in bounded pairs or chunks per operation.
- **Expert cache hysteresis** — Experimental score thresholds for expert replacement and explicit temporary cache budget loans.
- **Routed-expert device cache** — Byte-bounded cache retaining reconstructed INT8 experts with optional frequency-based admission control.
- **Cache-aware expert miss coalescing** — Resolves cache hits locally, deduplicates misses, and transfers unique miss sets in one coalesced batch. [(paper)](https://arxiv.org/abs/2608.16157)
- **Hardware-adaptive expert transfer profiles** — Versioned calibration artifact sizing cache and prefetch limits from measured compute and H2D throughput. [(paper)](https://arxiv.org/abs/2608.16157)
- **Local-routing cache diagnostics** — Offline lineage-bound oracle curves (SCH) evaluating offloading potential across look-ahead windows and cache sizes. [(paper)](https://arxiv.org/abs/2505.16056) [(repo)](https://github.com/ljcleo/moe-lrc)
- **Unified residency ledger** — Accounts block resident sets, transfer windows, and expert-device cache reserves in one overcommit-rejecting ledger.
- **Bounded paged residency reference** — Fixed byte arena supporting leased weight/workspace pages, temporal request ordering, and CPU reference lookup. [(paper)](https://arxiv.org/abs/2609.12978) [(paper)](https://arxiv.org/abs/2610.40305) [(paper)](https://arxiv.org/abs/2606.21868)
- **Hardware-tier planning** — Named hardware policies resolving conservative memory settings without altering feature defaults.
- **Explicit disk streaming** — Streams packed experts from disk only when explicitly configured, never as an implicit fallback.
- **Bounded stream cache and prefetch** — Host caching and asynchronous prefetch bounded by configured byte and depth limits.
- **GPUDirect Storage transport** — Capability-gated transport placing aligned packed reads directly into device-accessible buffers.
- **Microbatch weight quantization cache** — Reuses frozen expert representations within an accumulation step under a device residency reservation (experimental).
- **Paged packed expert inference** — Packed-expert inference keeping packed experts in host RAM with a shared CUDA page arena (experimental).
- **Training paged VRAM pool** — Default-off generation-checked per-step page lifetime guard for training integrations using the unified VRAM pool (experimental).
- **Temporal expert caching** — Cross-timestep feature reuse and optional pinned-CPU temporal weight prefetch for sequential CFG inference (experimental). [(paper)](https://arxiv.org/abs/2611.36634) [(paper)](https://arxiv.org/abs/2609.33385)
- **Expert miss recovery** — Calibrated low-rank outputs for pinned INT8 expert misses while bounded request-local CPU work runs (experimental). [(paper)](https://arxiv.org/abs/2608.21240) [(paper)](https://arxiv.org/abs/2609.18063)
- **Measured HOT/STAGE expert cache** — Splits demand and prefetch expert caches ranked by profiled transfer time per byte (experimental). [(paper)](https://arxiv.org/abs/2609.38090) [(paper)](https://arxiv.org/abs/2611.31869)
- **Learned expert prefetch** — Checkpointed joint cache scorers prefetching pinned expert weights without altering native routes (experimental). [(paper)](https://arxiv.org/abs/2609.04895)
- **Window-budgeted expert prefetch** — Adjacent-layer predictor and measured transfer window scheduling pinned CPU expert weights into device cache (experimental). [(paper)](https://arxiv.org/abs/2607.24787)
- **Packed-stream training prefetch** — Default-off exact backward-oracle, rolling timestep-union, and detached low-rank lookahead host-cache warm-up for packed experts (experimental). Derived in part from MiniMax-AI/MFlashKV.
- **Lossless packed pages** — Optional checksummed, independently compressed pages for staged expert reads on [supported models](#model-support).
- **Batched io_uring packed reads** — Optional Linux batched read waves with bounded queue depth, fixed registered slots, and QoS labels for packed expert streaming (experimental).
- **Batched cuFile GDS and VRAM lookahead** — Default-off bounded cuFile read waves and generation-checked cross-block device lookahead for explicit packed expert streaming (experimental).
- **Packed-stream overlap telemetry** — Deferred I/O wait and block compute overlap telemetry reporting exposed wait and ratio-of-sums stall ratio (experimental).
- **Persistent wave arena and zero-copy O_DIRECT reads** — Reusable aligned read-wave mmap slab and aligned zero-copy O_DIRECT destinations for packed shard streaming (experimental).
- **Scan-resistant packed-stream cache eviction** — Optional pinned-fraction and schedule-guided Belady-OPT eviction policies for cyclic packed-stream host caches (experimental).
- **Experimental cache-ready expert substitution** can redirect a bounded share of routing mass to similar experts already in host memory during preview sampling.
- **Shared expert overlap with packed transfers** — Supported models can run shared projections while fetching the first routed expert weights (experimental, opt-in).
- **Packed LoRA projection fusion** — Supported models can apply grouped LoRA updates inside the CUDA weight decoding kernel (experimental, opt-in).
- **Segment-major expert training** — Supported models can reuse each streamed FP8 or NF4 expert across a bounded window of layerwise forward microbatches (experimental, opt-in).
- **Device-side MoE group offset tables** — Device-built MoE group offsets and tile maps with a single asynchronous pinned host boundary copy per layer (experimental).
- **Cache-coverage auxiliary training** — Temporal or spatial-temporal scorers trained alongside native Top-K MoE routing (experimental).
- **CECAR baseline trace calibration** — Records native expert accesses and fits a lineage-bound reuse predictor for experimental routing (experimental). [(paper)](https://arxiv.org/abs/2611.20119)

#### Adapters & Optimizers

- **Expert-aware LoRA allocation** — Explicit allocation and export contracts for dense, router, shared-MLP, and rank-3 expert-tensor targets.
- **Activation-space expert LoRA** — Fuses adapter updates into active expert execution without materializing dense expert deltas (PERFT-E). [(paper)](https://aclanthology.org/2026.findings-eacl.232/) [(repo)](https://github.com/liuyilun2000/PERFT)
- **Parallel expert low-rank adaptation** — Default-off adapter-owned routed parallel experts for supported native MoE families (experimental). [(paper)](https://aclanthology.org/2026.findings-eacl.232/) [(repo)](https://github.com/liuyilun2000/PERFT)
- **Routing-aware expert selection** — Calibration selects experts by routing mass. Experimental `moe_sieve` compacts expert LoRA rows before optimizer binding. [(paper)](https://arxiv.org/abs/2603.24044)
- **LoRA-FA adapters** — Fixes the A matrix to reduce trainable state and activation memory while updating B. [(paper)](https://arxiv.org/abs/2308.03303)
- **LoftQ initialization** — Initializes adapters to compensate low-bit base quantization error before training. [(paper)](https://arxiv.org/abs/2310.08659)
- **EVA and adaptive expert ranks** — Activation calibration allocates rank by explained variance under an explicit global budget. [(paper)](https://arxiv.org/abs/2410.07170)
- **Gradient-driven adaptive expert LoRA (GoRA)** — Pre-optimizer sensitivity scoring reallocating physical ranks with pseudo-inverse initialization across grouped tensors. [(paper)](https://arxiv.org/abs/2502.12171) [(repo)](https://github.com/hhnqqq/MyTransformers)
- **PiSSA and LoRA-GA initialization** — Initializes adapters from weight-principal or calibrated gradient subspaces with an exact frozen residual. [(paper)](https://arxiv.org/abs/2404.02948) [(paper)](https://arxiv.org/abs/2407.05000)
- **Fixed-support sparse high-rank deltas** — Persistent indices expose a small fraction of dense projection entries as a trainable full-rank update. [(paper)](https://arxiv.org/abs/2406.13175)
- **Direct selected-expert tuning with row-sparse optimizer state** — Updates selected dense expert rows while persisting state only for the configured subset. [(paper)](https://arxiv.org/abs/2407.01906)
- **SOLO 4/2-bit selected-expert optimizer state** — Compresses row-sparse AdamW moments into 4-bit dynamic-exponent and 2-bit logarithmic 128-value blocks. [(paper)](https://arxiv.org/abs/2505.00347) [(repo)](https://github.com/MTandHJ/SOLO)
- **Adam-mini selected-expert neuron partitioning** — Retains full first moments for selected rows and one second-moment scalar per selected expert/output neuron. [(paper)](https://arxiv.org/abs/2406.16793) [(repo)](https://github.com/zyushun/Adam-mini)
- **Matrix-geometry selected-expert optimization** — Muon and AdaMuon apply orthogonal matrix updates independently per selected expert with row-sparse FP32 state. [(paper)](https://arxiv.org/abs/2502.16982) [(repo)](https://github.com/MoonshotAI/Moonlight) [(paper)](https://arxiv.org/abs/2507.11005) [(repo)](https://github.com/Chongjie-Si/AdaMuon)
- **ESFT task-affinity expert selection** — Pre-optimizer pass choosing the smallest cumulative-relevance expert set per layer by gate mass or selection ratio. [(paper)](https://arxiv.org/abs/2407.01906) [(repo)](https://github.com/deepseek-ai/ESFT)
- **Adapter conditioning diagnostics** — Records per-target condition number, stable rank, and allocation correlation during calibration. [(paper)](https://arxiv.org/abs/2506.16289)
- **Timestep-conditioned rank masking** — Varies adapter rank over diffusion time via deterministic masks and checkpointed schedules. [(paper)](https://arxiv.org/abs/2507.05964)
- **Learned timestep rank gates** — Trainable gates selecting adapter rank as a function of the current diffusion timestep. [(paper)](https://arxiv.org/abs/2510.09561)
- **Always-on expert condenser** — Shared low-rank path complementing sparse expert adapters even when individual experts are unselected. [(paper)](https://arxiv.org/abs/2604.23036)
- **Sparse expert adapter checkpoints** — Exports containing only selected expert adapter rows and their restoration mapping.
- **FP32 router master parameters** — Accumulates router updates in FP32 before synchronizing back to the execution dtype.
- **Experimental sparse backward** — Opt-in expert LoRA and selected-expert gradient compaction with velocity-loss position selection (experimental). [(LRMoE)](https://arxiv.org/abs/2610.37720) [(Token Hypothesis)](https://arxiv.org/abs/2611.40111)
- **PACT NVFP4 expert LoRA reference** — Packed activation and frozen-weight execution for resident direct-routed experts with calibrated backward layout (experimental). [(paper)](https://arxiv.org/abs/2610.25048)
- **FP4 training references** — Stochastic per-microbatch gradient approximation, hybrid FP4 selected-expert training, and distillation primitives (experimental). [(paper)](https://arxiv.org/abs/2607.24953) [(paper)](https://arxiv.org/abs/2611.39032) [(paper)](https://arxiv.org/abs/2610.24343) [(paper)](https://arxiv.org/abs/2601.22813)
- **MXFP4 LRMoE Triton gradient epilogue** — Triton stochastic E2M1 rounding, MXFP4 decode, and FP32 accumulation for canonical LRMoE gradient tiles (experimental).
- **Theseus QAD for routed experts** — Progressive teacher-forced distillation with a plain INT4 projection reference for selected-expert training (experimental). [(paper)](https://arxiv.org/abs/2609.33601)
- **ALTO selected-expert de-oscillation** — Post-update de-oscillation policy for the resident hybrid FP4 selected-expert training reference (experimental). [(paper)](https://arxiv.org/abs/2610.32229)
- **In-backward selected-expert updates** — Applies the selected-row optimizer to expert tensors during backward and frees gradients immediately (experimental). [(paper)](https://arxiv.org/abs/2611.03577)
- **SkewAdam and MESH-Full selected-expert optimizers** — Factored expert second moments and Sinkhorn diagnostics with optional joint backbone/router training (experimental). [(SkewAdam)](https://arxiv.org/abs/2607.19058) [(MESH)](https://arxiv.org/abs/2608.04407)
- **MESH hidden-buffer selected-expert optimizer** — Sinkhorn update stashing selected expert gradient rows for the next backward pass (experimental). [(paper)](https://arxiv.org/abs/2608.04407)

#### Routing, Balance & Scheduling

- **Grouped adjugate experts** — Grove MoE capacity expansion assigning one smaller trainable FFN per disjoint expert group with zero-init upcycling. [(paper)](https://arxiv.org/abs/2508.07785) [(repo)](https://github.com/inclusionAI/GroveMoE)
- **Depth-aware router policy** — Non-overlapping layer bands independently override token-choice width, working-set fraction, and router z-loss. [(paper)](https://arxiv.org/abs/2505.22582) [(paper)](https://arxiv.org/abs/2402.08562) [(paper)](https://arxiv.org/abs/2605.19378)
- **Progressive lower-layer sparsification** — Activates more experts in lower layer bands early in training before atomically restoring target top-k. [(paper)](https://arxiv.org/abs/2512.16248) [(repo)](https://github.com/microsoft/ltp-megatron-lm)
- **Checkpoint-preserving Chain-of-Experts** — Two-step adaptation routing the inner residual through the same expert pool via a zero-init router delta. [(paper)](https://arxiv.org/abs/2506.18945) [(repo)](https://github.com/ZihanWang314/coe)
- **Scheduled balance-loss relaxation** — Retains auxiliary load-balancing pressure for an exploration phase and disables it at a configured global step. [(paper)](https://arxiv.org/abs/2604.26340)
- **Expert-Choice routing** — Experts select capacity-bounded token sets as an alternative to token-choice top-k routing. [(paper)](https://arxiv.org/abs/2202.09368)
- **Token-adaptive lightweight experts** — Zero, identity/copy, and learned constant-mixture routes compete with physical experts under fixed top-k. [(paper)](https://arxiv.org/abs/2406.13233) [(repo)](https://github.com/SJTU-DENG-Lab/AdaMoE) [(paper)](https://arxiv.org/abs/2607.24665)
- **Diffusion-aware decoupled routing** — Expert-Choice routes from unmodulated token states plus a learned timestep projection while MLPs keep AdaLN. [(paper)](https://arxiv.org/abs/2604.12163) [(repo)](https://github.com/WithNucleusAI/Nucleus-Image)
- **Expert-Choice capacity schedules** — Layer and training-stage schedules progressively reduce capacity through validated monotone step bands. [(paper)](https://arxiv.org/abs/2410.02098)
- **Timestep-dependent Expert-Choice capacity** — Reverse-linear schedule giving more capacity to low-noise samples with sampler-CDF calibration. [(paper)](https://arxiv.org/abs/2604.01622)
- **Expert-Choice coverage guard** — Detached mean and worst-layer token coverage telemetry raising alarms before capacity schedules strand tokens. [(paper)](https://arxiv.org/abs/2410.02098)
- **Router-health release reports** — Consolidates step diagnostics into a versioned coverage report with explicit missing-evidence tracking.
- **Routing quantization agreement reports** — Per-layer evidence measuring top-k expert-selection churn between original and INT8 router weights.
- **Train–inference routing agreement evidence** — Offline paired pass reporting exact set churn, Jaccard, overlap/k, and cardinality changes across modes. [(R3 paper)](https://arxiv.org/abs/2510.11370) [(PR2 metric)](https://arxiv.org/abs/2606.00395)
- **MoE capacity estimator** — Estimates expert storage, adapter state, unique-expert bounds, active params, and host traffic without hardware allocation.
- **Annealed expert working sets** — Per-layer expert subsets bound the unique expert working set and anneal back to full routing. [(paper)](https://arxiv.org/abs/2509.21892)
- **Native balance and router z-loss** — Auxiliary objectives regulating expert utilization and router-logit magnitude with independent weights. [(balance paper)](https://arxiv.org/abs/1701.06538) [(z-loss paper)](https://arxiv.org/abs/2202.08906)
- **Selective Sinkhorn routing** — Opt-in training policy replacing a small deterministic fraction of token-choice routes with entropy-regularized OT. [(paper)](https://arxiv.org/abs/2511.08972v2)
- **Residual prototypical routing (ProMoE adaptation)** — Zero-init learnable prototypes adding cosine-similarity guidance with routing contrastive loss. [(paper)](https://arxiv.org/abs/2510.24711) [(repo)](https://github.com/ali-vilab/ProMoE)
- **Saliency-harnessing trajectory routing (SharpMoE adaptation)** — Zero-output SiLU router adding clean-latent trajectory scores across recursive rollouts. [(paper)](https://arxiv.org/abs/2606.26938)
- **Attention-routed Mixture-of-Depths (A-MoD adaptation)** — Preceding dense-block attention scores select per-sample top-capacity visual tokens in alternating blocks. [(paper)](https://arxiv.org/abs/2404.02258) [(paper)](https://arxiv.org/abs/2412.20875)
- **Similarity-preserving router balancing (SIMBAL)** — Batch-independent entrywise L1 penalty `||W W^T - I||_1` applied to effective router matrices. [(paper)](https://arxiv.org/abs/2506.14038)
- **Auxiliary-loss-free balancing** — Online router bias updates correcting load imbalance without an auxiliary gradient objective. [(paper)](https://arxiv.org/abs/2412.19437)
- **Domain-labelled routing testbed** — Offline lineage-bound evaluator scoring observed routes against domain-to-expert references (accuracy, regret, purity, NMI). [(paper)](https://arxiv.org/abs/2604.07030)
- **Accumulation-wide routing balance** — Aggregates expert statistics across the complete gradient-accumulation window rather than per microbatch. [(paper)](https://arxiv.org/abs/2501.11873)
- **Balance-to-task router gradient diagnostics** — Compares weighted balancing gradients with task gradients on collapsed expert probabilities with dominance alarms. [(paper)](https://arxiv.org/abs/2509.01322)
- **Pairwise expert-combination balancing** — Weights router-probability correlations by observed co-selection to penalize pair collapse. [(paper)](https://arxiv.org/abs/2503.16057)
- **Compute-budgeted dynamic top-k** — Varies route cardinality with token uncertainty under explicit minimum and mean-compute bounds.
- **Spatiotemporal routing consistency** — Regularizes router distributions across sampled adjacent video-patch tokens excluding conditioning tokens. [(paper)](https://arxiv.org/abs/2505.00792)
- **Experimental routing canaries** — Opt-in silent-failure telemetry for expert-output norms, combine-weight scale, fp32 routing flips, MaxVio, and activation tails.
- **Routing health telemetry** — Emits structured diagnostics for entropy, collapse, drift, depth-banded deadlock, underflow, and utilization. [(paper)](https://arxiv.org/abs/2605.19378)
- **Mechanism-driven preemptive monitoring** — Tracks full-softmax entropy, pairwise router similarity, centered conditioning, and QK spectral entropy. [(paper)](https://arxiv.org/abs/2606.28116)
- **Fisher-Rao specialization telemetry** — Reports Fisher-Rao distance between empirical marginal routing and uniform routing plus boundary distance. [(paper)](https://arxiv.org/abs/2604.14500)
- **Selection-margin telemetry** — Reports how close each token's routing decision sits to the top-k selection boundary.
- **Expert-touch guard** — Post-routing checks enforcing configured bounds on the unique expert working set before expert execution.
- **Phi-balancing** — Population-level potential shaping soft routing mass using a detached moving utilization estimate. [(paper)](https://arxiv.org/abs/2605.15403)
- **Router variance regularization** — Gated objective discouraging collapsed routing distributions while preserving the zero-weight path.
- **Expert-output orthogonality** — Encourages co-activated expert outputs to represent distinct directions via bounded sampled observations. [(paper)](https://arxiv.org/abs/2505.22323)
- **SwiGLU expert specialization** — Penalizes similarity among co-activated expert intermediates without repeating expert execution. [(paper)](https://arxiv.org/abs/2602.14159)
- **Cross-layer routing coupling** — Regularizes adjacent routing distributions through a bounded cross-layer consistency objective. [(paper)](https://arxiv.org/abs/2602.14159)
- **Diversity-aware routing** — Penalizes redundant co-activation while preserving deterministic top-k behavior under fixed seeds. [(paper)](https://openreview.net/forum?id=7FsbfQgti4)
- **Router temperature schedules and jitter** — Constant, linear, or sigmoid logit-temperature schedules with entropy-floor stops and training jitter. [(paper)](https://arxiv.org/abs/2605.15484) [(paper)](https://arxiv.org/abs/2202.08906)
- **No-token-drop expert-output dropout** — Stochastically masks selected expert outputs while keeping at least one expert per token and renormalizing weights. [(paper)](https://arxiv.org/abs/2606.31201)
- **Staged router adaptation** — Transitions router trainability and optimizer membership through checkpoint-safe scheduled stages. [(paper)](https://arxiv.org/abs/2509.16882)
- **Router distillation** — Constrains trainable routing decisions against a frozen teacher snapshot without sharing mutable state.
- **Dataset-domain specialization** — Applies soft affinity priors or hard expert eligibility masks per sample from dataset metadata.
- **Masked co-adaptive routing** — Learns a shared expert working-set mask and uses its soft prior for inference selection (experimental). [(paper)](https://arxiv.org/abs/2609.34077) [(paper)](https://arxiv.org/abs/2609.04895) [(paper)](https://arxiv.org/abs/2611.20119)

#### Pruning, Factorization & Compression

- **Drop-Upcycling expert splitting** — Data-free transform interleaving uniform copies with statistically reinitialized shared intermediate channels. [(paper)](https://arxiv.org/abs/2502.19261) [(repo)](https://github.com/Taishi-N324/Drop-Upcycling)
- **Expert prototype consolidation** — Calibrated expert prototypes identifying mergeable experts while preserving aliases in exported artifacts. [(paper)](https://arxiv.org/abs/2605.29350)
- **Output-hierarchical expert merging** — Average-linkage clustering on calibration-token outputs with frequency-weighted merging and router aliases. [(paper)](https://arxiv.org/abs/2410.08589) [(repo)](https://github.com/wazenmai/HC-SMoE)
- **Cross-expert shared-basis compression** — Factorizes expert weights into a shared basis plus expert-specific coefficients. [(paper)](https://proceedings.mlr.press/v267/li25az.html)
- **Optimized mixture-of-basis expert compression** — Data-free joint fitting of expert transforms, softmax mixture weights, and shared `w1/w3` bases. [(paper)](https://arxiv.org/abs/2508.05257) [(repo)](https://github.com/inclusionAI/MoBE)
- **Truncation-aware whitened expert factorization** — Streaming activation-covariance SVD in the whitened metric with lineage-bound packed artifacts. [(paper)](https://arxiv.org/abs/2403.07378) [(repo)](https://github.com/AIoT-MLSys-Lab/SVD-LLM)
- **Structured expert pruning** — Offline calibration ranking by route frequency, REAP, MAN, or MSAN with top-k-preserving packed export. [(REAP paper)](https://arxiv.org/abs/2510.13999) [(REAP repo)](https://github.com/CerebrasResearch/reap) [(MAN/MSAN paper)](https://arxiv.org/abs/2606.15716) [(MAN/MSAN repo)](https://github.com/ZongfangLiu/unified-expert-pruning)
- **Calibration-free AIMER expert pruning** — Weight-only offline criterion scoring experts by absolute mean over RMS across gate, up, and down weights. [(paper)](https://arxiv.org/abs/2603.18492) [(repo)](https://github.com/ZongfangLiu/AIMER)
- **Structured-then-semi-structured expert compression** — Router-similarity clustering followed by quantized 2:4 physical-weight centroid compression. [(paper)](https://aclanthology.org/2025.acl-long.671/)
- **Nested intra-expert width pruning** — FlexMoE Taylor-gradient ranking and discrete prefix-width selection producing ragged rowwise-INT8 experts. [(paper)](https://arxiv.org/abs/2606.27866)
- **Post-compression Router-KD repair** — Offline teacher/student FP32 router repair matching full-model predictions under a held-out non-regression gate. [(paper)](https://arxiv.org/abs/2603.02217)
- **Per-expert SVD factors** — Packed artifacts storing per-projection ranks for reference factor-pair execution (experimental). [(paper)](https://arxiv.org/abs/2611.31869)
- **DIET expert pruning** — Paired-CFG deletion calibration and ODL survivor selection preserving router groups in compacted artifacts (experimental). [(paper)](https://arxiv.org/abs/2609.37829)
- **Task-loss router adaptation after quantization** — GEMQ-style router adaptation against the native video loss with held-out non-regression gating (experimental). [(paper)](https://arxiv.org/abs/2605.23078) [(repo)](https://github.com/jndeng/GEMQ)

## License

Apache-2.0. Vendored runtime source retains its upstream attribution and license
notices.

## Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/seruva19/mirai/blob/main/notebooks/mirai_demo.ipynb)
