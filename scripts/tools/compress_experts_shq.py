"""Create an SHq expert artifact with optional calibrated Prism rotations."""

from __future__ import annotations

import argparse
import hashlib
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
from mirai.core.models.compressed_weights.quantization.shq_prism_artifact import (  # noqa: E402
    PrismCalibration,
    transform_packed_state_shq_prism,
)
from mirai.core.models.compressed_weights.quantization.shq_prism_int8mx import PrismRotation  # noqa: E402
from mirai.core.training.runtime.cli import load_runtime_config  # noqa: E402


def _file_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _read_calibration(path: Path, source_fingerprint: str, max_bytes: int) -> PrismCalibration:
    from safetensors import safe_open

    if max_bytes < 1 or path.stat().st_size > max_bytes:
        raise ValueError("Prism calibration file exceeds its configured byte bound.")
    fingerprint = _file_fingerprint(path)
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        try:
            descriptor = json.loads(metadata["mirai.prism_calibration.v1"])
        except (KeyError, json.JSONDecodeError) as exc:
            raise ValueError("Prism calibration descriptor is missing or invalid.") from exc
        if (not isinstance(descriptor, dict)
                or set(descriptor) != {"format", "schema_version", "source_fingerprint", "rotations"}
                or descriptor["format"] != "mirai.moe.prism_calibration"
                or type(descriptor["schema_version"]) is not int
                or descriptor["schema_version"] != 1
                or descriptor["source_fingerprint"] != source_fingerprint
                or not isinstance(descriptor["rotations"], dict)):
            raise ValueError("Prism calibration descriptor or source lineage is invalid.")
        keys = set(handle.keys())
        used = set()
        rotations = {}
        for name, projections in descriptor["rotations"].items():
            if not isinstance(projections, dict) or set(projections) != {"w1", "w2", "w3"}:
                raise ValueError("Prism calibration must describe w1, w2 and w3.")
            rotations[name] = {}
            for key, raw in projections.items():
                if (not isinstance(raw, dict) or set(raw) != {"w", "y", "group_size"}
                        or type(raw["group_size"]) is not int):
                    raise ValueError("Prism calibration contains an invalid rotation descriptor.")
                names = [raw["w"], raw["y"]]
                if (any(not isinstance(value, str) or not value or value not in keys for value in names)
                        or len(set(names)) != 2 or used.intersection(names)):
                    raise ValueError("Prism calibration factor names must be distinct and present.")
                used.update(names)
                rotations[name][key] = PrismRotation(
                    handle.get_tensor(names[0]), handle.get_tensor(names[1]), raw["group_size"],
                )
        if used != keys:
            raise ValueError("Prism calibration contains unreferenced tensors.")
    if _file_fingerprint(path) != fingerprint:
        raise RuntimeError("Prism calibration changed while it was read.")
    return PrismCalibration(source_fingerprint, fingerprint, rotations)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--packed-state", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bits", type=int, default=4, choices=range(2, 7))
    parser.add_argument("--alpha", type=float, default=1.75)
    parser.add_argument("--offset", type=float, default=-0.1875)
    parser.add_argument("--placement", type=float, default=1.0)
    parser.add_argument("--prism-calibration", help="lineage-bound Prism calibration safetensors")
    parser.add_argument("--prism-activation-int4", action="store_true",
                        help="use calibrated Prism affine INT4 activations at runtime")
    parser.add_argument("--max-calibration-bytes", type=int, default=512 * 1024 * 1024)
    parser.add_argument("--max-artifact-bytes", type=int, required=True)
    parser.add_argument("--max-projection-elements", type=int, required=True)
    parser.add_argument("--allow-noncompressing", action="store_true", help="allow parity-only layouts")
    args = parser.parse_args()
    if args.prism_activation_int4 and not args.prism_calibration:
        parser.error("--prism-activation-int4 requires --prism-calibration")
    cfg, _ = load_runtime_config(args.config, entrypoint="shq-prism-compression")
    if str(cfg.model.params.expert_weight_compression).strip().lower() != "shq_prism":
        raise ValueError("SHq/Prism compression requires model.params.expert_weight_compression='shq_prism'.")
    source, output = Path(args.packed_state), Path(args.output)
    if output.suffix != ".safetensors" or source.resolve() == output.resolve():
        raise ValueError("Output must be a different .safetensors artifact.")
    stem = output.name.removesuffix(".safetensors")
    if (output.exists() or output.with_name(output.name + ".index.json").exists()
            or any(output.parent.glob(f"{stem}-*-of-*.safetensors"))):
        raise FileExistsError("Output artifact or its shards already exist.")
    fingerprint = packed_artifact_fingerprint(source)
    calibration = (_read_calibration(Path(args.prism_calibration), fingerprint, args.max_calibration_bytes)
                   if args.prism_calibration else None)
    manifest = read_compressed_weights_packed_state_manifest(source)
    tensors = load_compressed_weights_packed_tensors(source)
    converted, result_manifest, report = transform_packed_state_shq_prism(
        tensors, manifest, source_fingerprint=fingerprint, bits=args.bits,
        alpha=args.alpha, offset=args.offset, placement=args.placement, calibration=calibration,
        activation_int4=args.prism_activation_int4,
        max_artifact_bytes=args.max_artifact_bytes, max_projection_elements=args.max_projection_elements,
        allow_noncompressing=args.allow_noncompressing,
    )
    if packed_artifact_fingerprint(source) != fingerprint:
        raise RuntimeError("Packed source changed during SHq/Prism compression.")
    if args.prism_calibration and _file_fingerprint(Path(args.prism_calibration)) != calibration.calibration_fingerprint:
        raise RuntimeError("Prism calibration changed during SHq/Prism compression.")
    written = save_compressed_weights_packed_tensors(output, converted, result_manifest)
    print(json.dumps({"output": str(written), **report}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
