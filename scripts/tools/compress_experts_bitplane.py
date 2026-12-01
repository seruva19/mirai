"""Convert a native packed expert artifact to prefix-compatible tensor fields."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mirai.core.models.compressed_weights.packed.bitplane_streaming import transform_packed_state_paged_bitplane
from mirai.core.models.compressed_weights.packed.packed_state import (
    load_compressed_weights_packed_tensors,
    packed_artifact_fingerprint,
    read_compressed_weights_packed_state_manifest,
    save_compressed_weights_packed_tensors,
)


def convert(source: Path, output: Path, *, group_size: int, iterations: int, alignment: int) -> Path:
    if source.resolve() == output.resolve() or output.suffix != ".safetensors":
        raise ValueError("Output must be a distinct .safetensors path.")
    stem = output.name.removesuffix(".safetensors")
    if output.exists() or output.with_name(output.name + ".index.json").exists() or any(output.parent.glob(stem + "-?????-of-?????.safetensors")):
        raise FileExistsError("Output artifact or an output shard already exists.")
    fingerprint = packed_artifact_fingerprint(source)
    manifest = read_compressed_weights_packed_state_manifest(source)
    tensors = load_compressed_weights_packed_tensors(source)
    converted, result = transform_packed_state_paged_bitplane(
        tensors, manifest, group_size=group_size, source_fingerprint=fingerprint, iterations=iterations,
    )
    return save_compressed_weights_packed_tensors(
        output, converted, result, metadata={"source_artifact_fingerprint": fingerprint},
        storage_alignment_bytes=alignment,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packed-state", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--group-size", required=True, type=int)
    parser.add_argument("--iterations", default=8, type=int)
    parser.add_argument("--alignment-bytes", default=0, type=int)
    args = parser.parse_args()
    output = convert(args.packed_state, args.output, group_size=args.group_size, iterations=args.iterations, alignment=args.alignment_bytes)
    print(json.dumps({"output": str(output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
