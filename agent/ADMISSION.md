# Extension protocol

### Feature admission gate

Evaluate a proposed technique before implementation. A paper's use of MoE, a
working reference implementation, or mathematical novelty is not sufficient
reason to add it. Record one of four decisions:

- `reject`: no concrete Mirai workflow, duplicates an existing mechanism, or
  its expected value does not justify its runtime and maintenance cost;
- `experimental`: a concrete workflow and technically sound integration exist,
  but Mirai-specific quality or efficiency evidence is still missing;
- `admitted`: behavioral contracts, persistence, compatibility, and measured
  resource cost pass, and a representative Mirai A/B evaluation supports the
  intended use;
- `promoted`: the feature is eligible for recommended defaults or performance
  claims under the evidence requirements below.

An admission review must answer all of the following:

1. Which released Mirai training or inference workflow benefits, and what
   observable failure or limitation does the technique address?
2. Is the mechanism intrinsically generic, native-MoE-specific, or
   model-family-specific? Classify by required architecture, not by the paper's
   title, evaluation model, or current provider coverage. A mechanism remains
   generic when another provider could implement the same contract without
   native experts or routers.
3. Does an existing owner or feature already provide materially equivalent
   behavior?
4. What new configuration, runtime state, checkpoint lineage, incompatibility,
   and migration obligations does it create?
5. What are the measured latency, peak VRAM, peak host RAM, and persistent-state
   costs on the smallest representative probe?
6. Is the implementation and long-term validation burden proportional to the
   expected benefit?
7. Which reference-parity, output, loss, input-gradient, trainable-gradient,
   save/load, disabled-path, and provider-integration checks establish
   correctness?
8. Which representative Mirai baseline/candidate evaluation could falsify the
   claimed quality or efficiency benefit?

Only `experimental`, `admitted`, and `promoted` features may enter the public
tree. Experimental features must be explicit, default-off, described without
quality or efficiency claims, and have a named evaluation path. Correctness
tests alone never advance a feature beyond `experimental`. If no practical
evaluation can be named, reject the feature instead of implementing it.

`agent/features.json` is the machine-readable feature inventory and
`mirai/core/features.py` owns its typed contract. Before adding behavior, run
`python scripts/agent/feature.py lookup <query>`; attach the implementation to an existing
extension kit with `feature.py create`, then require `feature.py validate` to
pass. A descriptor must resolve its owner, config gates and disabled values,
behavioral contract, validation seam, persistence/reference obligations, and
README claim. Record the decision in `status`. Every promoted descriptor must
reference an existing file under `agent/evidence/` via `promotion_evidence`. Do not create a new top-level validation contract for a feature
that fits an existing kit.

Features that change token-to-expert routing topology use
`kind="routing_topology"`. They must remain `default_off=true` until
`promotion_evidence` points to a repository-owned
`agent/evidence/<feature>.json` record containing paired held-out baseline and
candidate quality observations with split and artifact fingerprints. Routing
health telemetry alone is not promotion evidence
([arXiv:2604.14419](https://arxiv.org/abs/2604.14419)).

### Model family admission gate

Mirai is primarily a single-GPU adapter trainer for native dynamic sparse-MoE
video diffusion models. A candidate model family may enter the supported
surface through the **trainable track** (all five criteria below) or, narrowly,
through the **inference-only sparse-MoE track**:

1. **Dynamic sparse-MoE video denoiser:** the main video denoiser FFN contains a
   learned, data-dependent router verified against the model graph or checkpoint
   trace. No minimum expert count or active-parameter ratio is imposed; dense
   denoisers, timestep-split checkpoint schedules without a learned router, and
   models whose MoE blocks live only in text encoders or planners do not qualify.
2. **Trainable open checkpoint (or explicit inference-only sparse-MoE track):**
   on the trainable track, a checkpoint that preserves the continuous
   `t ∈ [0, 1]` denoising trajectory (an undistilled base/teacher, a
   guidance-distilled / CFG-distilled model, an SFT/alignment post-trained
   model, or a frozen quantized checkpoint of one) is publicly available under
   terms permitting fine-tuning and native local execution, with a reproducible
   reference for numerical parity; step-distilled few-step checkpoints are
   optional inference variants within that family. A step-distilled few-step
   dynamic sparse-MoE video denoiser lacking a public continuous-trajectory
   base checkpoint may enter only as an explicitly labeled **inference-only**
   family when upstream execution targets multi-GPU setups without a single-GPU
   packed/streamed MoE path, license and territorial terms are documented in
   `model_support/<family>.md`, and training entry points fail closed unless a
   verified training objective is separately admitted.
3. **Supported offline adapter objective (trainable track):** adapters can be
   trained on offline recorded media with a diffusion or rectified-flow
   objective (including chunk-level Diffusion Forcing) without requiring a live
   simulator, RL loop, or multi-copy distillation (such as DMD or Self-Forcing)
   on a single GPU.
4. **Verified single-GPU cycle (SM80+):** on the trainable track, the full cycle
   (`train -> save -> load in a clean process -> verify`) passes on a single
   declared CUDA SM80+ GPU with measured peak VRAM, host RAM, and step latency;
   on the inference-only track, the native single-GPU inference cycle matches
   the upstream reference numerically with measured peak VRAM, host RAM, and
   latency (no multi-GPU requirement and no real-time SLA).
5. **Generative backbone boundary:** Mirai integrates only the generative
   denoiser, VAE, and conditioning encoders. External application stacks (game
   engines, coding or planning agents, dialogue state machines) remain outside
   Mirai. Compatible task checkpoints sharing an admitted backbone are added as
   profiles or variants rather than separate families.

For a model family, vendor only runtime-used attributed native modules, implement
`NativeVideoPipeline`, register one `ModelFamilyProvider`, declare capabilities,
keep prompt/latent/VAE semantics family-owned, add `configs/<family>/`, and prove
one native train step (or, on the inference-only track, one native single-GPU
inference parity check with fail-closed training guards). Core orchestration
must not acquire a family-name branch.

For an optional feature, create one typed owner, add a default-preserving config
gate, validate incompatible combinations, integrate through a stable contract,
keep feature state/imports absent when disabled, and prove reference parity.

For a config key, update the typed schema, coercion, range/cross-key validation,
consumer, `CONFIG_REFERENCE.md`, and public examples. Unused keys are rejected.

Persistence formats are versioned contracts. Add explicit validation and
migration; never guess when lineage or schema does not match.
