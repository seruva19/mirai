"""Prepare shared-q32 NVFP4 expert weights for the SharQ native provider."""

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
from mirai.core.models.compressed_weights.quantization.sharq_fp4_artifact import (  # noqa: E402
    transform_packed_state_sharq,
)


def _source_bytes(path: Path, limit: int) -> int:
    if limit < 1 or path.stat().st_size > limit:
        raise MemoryError("Packed source exceeds the configured byte bound.")
    if not path.name.endswith(".index.json"):
        return path.stat().st_size
    index = json.loads(path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Packed source index requires a weight_map.")
    if any(not isinstance(name, str) or not name or Path(name).name != name for name in weight_map.values()):
        raise ValueError("Packed source shard names must be local filenames.")
    names = set(weight_map.values())
    return path.stat().st_size + sum(path.with_name(name).stat().st_size for name in names)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packed-state", required=True, help="source packed safetensors or shard index")
    parser.add_argument("--output", required=True, help="new packed .safetensors artifact")
    parser.add_argument("--max-source-bytes", required=True, type=int)
    parser.add_argument("--max-artifact-bytes", required=True, type=int,
                        help="maximum bytes for the converted expert payloads")
    parser.add_argument("--max-projection-elements", required=True, type=int,
                        help="maximum elements in one expert projection")
    args = parser.parse_args()
    source, output = Path(args.packed_state), Path(args.output)
    if output.suffix != ".safetensors" or source.resolve() == output.resolve():
        raise ValueError("Output must be a different .safetensors artifact.")
    stem = output.name.removesuffix(".safetensors")
    if (output.exists() or output.with_name(output.name + ".index.json").exists()
            or any(output.parent.glob(f"{stem}-*-of-*.safetensors"))):
        raise FileExistsError("Output artifact or its shards already exist.")
    if _source_bytes(source, args.max_source_bytes) > args.max_source_bytes:
        raise MemoryError("Packed source exceeds the configured byte bound.")
    fingerprint = packed_artifact_fingerprint(source)
    manifest = read_compressed_weights_packed_state_manifest(source)
    tensors = load_compressed_weights_packed_tensors(source)
    converted, result_manifest, report = transform_packed_state_sharq(
        tensors, manifest, source_fingerprint=fingerprint,
        max_artifact_bytes=args.max_artifact_bytes,
        max_projection_elements=args.max_projection_elements,
    )
    if packed_artifact_fingerprint(source) != fingerprint:
        raise RuntimeError("Packed source changed during SharQ conversion.")
    written = save_compressed_weights_packed_tensors(output, converted, result_manifest)
    print(json.dumps({"output": str(written), **report}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
