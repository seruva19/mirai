"""Create a packed expert artifact with independently specified SVD ranks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mirai.core.models.compressed_weights import (  # noqa: E402
    load_compressed_weights_packed_tensors,
    packed_artifact_fingerprint,
    read_compressed_weights_packed_state_manifest,
    save_compressed_weights_packed_tensors,
)
from mirai.core.models.compressed_weights.factorization.expert_svd_artifact import (  # noqa: E402
    factorize_packed_state_expert_svd,
)
from mirai.core.training.runtime.cli import load_runtime_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--packed-state", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ranks", required=True, help="JSON mapping module to w1/w2/w3 rank lists")
    parser.add_argument("--factor-dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--max-factor-bytes", required=True, type=int)
    parser.add_argument("--allow-noncompressing", action="store_true", help="allow parity-only layouts")
    args = parser.parse_args()
    cfg, _ = load_runtime_config(args.config, entrypoint="expert-svd-factorization")
    if str(cfg.model.params.expert_weight_compression).strip().lower() != "expert_svd":
        raise ValueError("Factorization requires model.params.expert_weight_compression='expert_svd'.")
    source, output = Path(args.packed_state), Path(args.output)
    if output.suffix != ".safetensors" or source.resolve() == output.resolve():
        raise ValueError("Output must be a different .safetensors artifact.")
    stem = output.name.removesuffix(".safetensors")
    if (output.exists() or output.with_name(output.name + ".index.json").exists()
            or any(output.parent.glob(f"{stem}-*-of-*.safetensors"))):
        raise FileExistsError("Output artifact or its shards already exist.")
    rank_file = Path(args.ranks)
    if rank_file.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Expert SVD rank map exceeds its metadata bound.")
    ranks = json.loads(rank_file.read_text(encoding="utf-8"))
    fingerprint = packed_artifact_fingerprint(source)
    manifest = read_compressed_weights_packed_state_manifest(source)
    tensors = load_compressed_weights_packed_tensors(source)
    converted, result_manifest, report = factorize_packed_state_expert_svd(
        tensors, manifest, ranks=ranks, source_fingerprint=fingerprint,
        factor_dtype=args.factor_dtype, max_factor_bytes=args.max_factor_bytes,
        allow_noncompressing=args.allow_noncompressing,
    )
    if packed_artifact_fingerprint(source) != fingerprint:
        raise RuntimeError("Packed source changed during expert SVD conversion.")
    written = save_compressed_weights_packed_tensors(output, converted, result_manifest)
    print(json.dumps({"output": str(written), **report}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
