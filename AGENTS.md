# Mirai engineering contract

Mirai trains adapters for native sparse-MoE video diffusion models. The core is
model-agnostic; model families integrate through `ModelFamilyProvider`.

## Supported surface

`README.md` states the whole platform contract: a single-GPU adapter trainer and
inference runtime for dynamically routed sparse-MoE video diffusion models,
requiring Python 3.10+ and CUDA SM80+. Training is adapter-scale, not
pretraining-scale.

## Standing clarifications

The repository does not make the assumptions below. Reason from the code and
from `CONFIG_REFERENCE.md` instead of supplying them.

- There is no required target-GPU tier or device spectrum. SM80+ is the stated
  floor. The optional `memory.hardware_policy="tiered"` profiles choose memory
  defaults from device capability and capacity; they do not narrow the supported
  surface. Hardware required by a technique remains a property of that technique.
- There is no universal host-device memory model. Weight residency, block
  swapping, and expert streaming are optional and default-off;
  `weight_residency_strategy` defaults to `disabled`.
  `configs/lingbot_video/train_bf16.toml` runs fully resident and
  `configs/lingbot_video/train_nf4_24gb_64gb_ram.toml` runs block-swapped. Evaluate behavior
  against the resident path first, and mark anything that only applies under
  swapping as mode-specific rather than general.
- Base weights are not always frozen. Adapter training is the main path, but
  `adapter.type="selected_expert"` updates expert rows directly through the
  selected-expert optimizers in `mirai/core/training/optim/`.
- A config key can carry semantics that its call site does not restate.
  `CONFIG_REFERENCE.md` is normative: read the key's row before concluding that
  an observed behavior is a defect.

## Required invariants

1. Core orchestration never branches on a concrete family name or private module
   layout. Family behavior enters through typed provider capabilities and hooks.
2. Runtime is native-only. Vendored source is plain `torch.nn.Module`; Diffusers
   is not a load or forward dependency.
3. Config is the behavior control surface. New optional behavior is explicit,
   default-off, isolated when disabled, and documented in `CONFIG_REFERENCE.md`.
4. Unsupported combinations and artifact-lineage mismatches fail explicitly.
5. Optimized math retains a reference path and verifies outputs, loss, input
   gradients, and trainable adapter gradients as applicable.
6. Frozen BF16 weights do not survive in autograd. Normal expert offload is
   RAM-to-VRAM; disk streaming is explicit and never an automatic fallback.
7. One feature seam has one searchable owner module and one object-level
   contract. Stable orchestration depends on contracts, not implementations.
8. Comments explain constraints, tensor semantics, or provenance only. They do
   not contain development history, agent names, roadmap notes, or benchmarks.
9. Public documentation describes only the current supported state and
   reproducible evidence. It does not narrate development chronology, rejected
   attempts, prior defaults, session decisions, or implementation history.
   User-facing compatibility and migration requirements are stated as current
   contracts without recounting how they were developed.
10. README lists only implemented behavior. Every public config key is described
    in `CONFIG_REFERENCE.md`.
11. Multi-GPU functionality is outside the current supported release surface.

## Change routing

| Change | Primary owner |
|---|---|
| config | `mirai/config/schema.py`, then `CONFIG_REFERENCE.md` |
| model family | `mirai/core/models/providers.py` and family-owned module |
| MoE routing/kernel/policy | `mirai/core/moe/` |
| frozen compression/residency | `mirai/core/models/compressed_weights/` |
| training/session/runtime | `mirai/core/training/` |
| dataset/cache/lineage | `mirai/core/dataset/` |
| persistence/migrations | `mirai/core/persistence/` |
| inference policy | `mirai/core/inference/` or `inference/<family>/` |
| CLI/reporting | `scripts/` |

Search [`architecture.json`](agent/architecture.json) before adding a new owner. Do
not duplicate an existing seam.

## Implementation rules

- Prefer typed dataclasses, enums, registries, protocols, and boundary
  validators over loose mappings, probing, or import-order magic.
- Add optional heavy imports only at their execution seam.
- Preserve unrelated worktree changes.
- Keep Python 3.10 compatibility.
- Source-derived code or algorithms retain an adjacent public attribution.
- Never claim performance without reproducible latency and peak-memory evidence.

## Validation

Validation is an architectural subsystem, not a test archive. Each seam owns one
named contract in [`checks.json`](agent/checks.json); its commands are executable
behavioral probes for the invariants declared beside them. Use
`python scripts/agent/check.py --changed <paths>` to select the smallest sufficient
set. `--run` executes the fast gate; use `--max-cost extended` for broader
validation. GPU evidence additionally requires `--max-cost gpu
--allow-remote-gpu` on a dedicated CUDA GPU. Deferred contracts
produce `incomplete`, never `passed`. An unowned path is an architecture error
and fails closed. `--all-local --run --max-cost extended` executes the complete
manifest-driven CPU gate without relying on pytest filename discovery.

Dependency boundaries in [`architecture.json`](agent/architecture.json) are executable:
`scripts/agent/architecture.py` parses shipping imports and fails when generic
core reaches into a concrete family or the native runtime imports Diffusers.

For major policy experiments, optionally use `agent/effectiveness.json` and
`scripts/agent/run_agent_evaluation.py` for paired trials with external hidden
graders. Measure time or token savings before claiming efficiency gains.
Routine harness maintenance uses the affected contracts.

## Parallel Writer Hotspots

Assign one writer per shared file: `mirai/config/schema.py`, `CONFIG_REFERENCE.md`,
`agent/features.json`, and `agent/checks.json`. Coordinate additions before
editing, merge against current contents, then rerun the affected checks.

## Lookup and extension

- `python scripts/agent/feature.py summary` counts catalog entries and keys.
- `python scripts/agent/feature.py lookup <query>` searches names, owners,
  symbols and config keys. Use `inspect <name>` for the complete descriptor.
- `python scripts/agent/config_ref.py lookup <query>` returns schema defaults,
  types and reference text for keys or a quoted table such as `"[memory]"`.
  Use `scaffold` for undocumented keys.
- Run `python scripts/agent/architecture.py`, `python scripts/agent/feature.py validate`
  and `python scripts/agent/config_ref.py check` to verify boundaries and catalogs.

Before adding a feature or model family, read [the admission gates](agent/ADMISSION.md).
