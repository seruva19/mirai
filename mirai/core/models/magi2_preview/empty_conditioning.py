"""Offline MAGI-2 empty-prompt Qwen features and their lineage-bound loader."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
from typing import Any

import torch

from mirai.core.lineage import sha256_file, snapshot_descriptor_for_path


_SCHEMA = "mirai.magi2.empty_qwen.v1"
_TEXT_WIDTH = 5120
_MAX_LENGTH = 7000
_MAX_ARTIFACT_BYTES = _MAX_LENGTH * (_TEXT_WIDTH * 4 + 16) + 1024 * 1024
_MAX_METADATA_BYTES = 65536
_PROTOCOL = {
    "prompt": "",
    "padding": "longest",
    "padding_side": "right",
    "truncation": True,
    "max_length": _MAX_LENGTH,
    "skip_layer": 0,
    "weight_dtype": "bfloat16",
    "weight_quantization": "none",
    "hidden_state": "last_hidden_state",
    "stored_dtype": "float32",
}


def _text_assets(model_path: str | Path) -> Path:
    root = Path(model_path).expanduser().resolve()
    if root.name == "preview":
        root = root.parent
    assets = root / "text_encoder"
    if not assets.is_dir():
        raise FileNotFoundError(f"MAGI-2 text encoder assets are missing at {assets}.")
    return assets


def magi2_text_encoder_identity(model_path: str | Path) -> str:
    """Content identity of the complete text model and tokenizer asset tree."""
    assets = _text_assets(model_path)
    if not any(path.is_file() for path in assets.rglob("*")):
        raise ValueError("MAGI-2 text encoder asset directory is empty.")
    return snapshot_descriptor_for_path(assets, manifest_candidates=()).snapshot_id


def _tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def _validate_tensors(hidden: torch.Tensor, input_ids: torch.Tensor, mask: torch.Tensor) -> None:
    if (hidden.device.type != "cpu" or hidden.dtype != torch.float32 or hidden.ndim != 2
            or hidden.shape[1] != _TEXT_WIDTH or hidden.shape[0] > _MAX_LENGTH):
        raise ValueError("MAGI-2 empty conditioning must be CPU float32 [S, 5120], S <= 7000.")
    for name, value in (("input IDs", input_ids), ("attention mask", mask)):
        if (value.device.type != "cpu" or value.dtype != torch.int64
                or value.shape != (hidden.shape[0],)):
            raise ValueError(f"MAGI-2 empty conditioning {name} must be CPU int64 [S].")
    if not bool(torch.isfinite(hidden).all()):
        raise ValueError("MAGI-2 empty conditioning contains non-finite hidden states.")
    # A single input with padding='longest' has no padded positions. This also
    # accepts an actually tokenless result without adding a synthetic token.
    if not bool((mask == 1).all()) or bool((input_ids < 0).any()):
        raise ValueError("MAGI-2 empty conditioning has invalid token IDs or attention mask.")


class _CaptureTokenizer:
    """Record the exact tokenizer result consumed by Qwen35TextEncoder.encode."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self.inputs: tuple[torch.Tensor, torch.Tensor] | None = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.inputs is not None:
            raise ValueError("MAGI-2 empty encoding unexpectedly tokenized more than once.")
        expected = {"return_tensors": "pt", "padding": "longest", "max_length": _MAX_LENGTH,
                    "truncation": True}
        if args != ([""],) or kwargs != expected:
            raise ValueError("The native Qwen empty-prompt tokenizer protocol has changed.")
        result = self._tokenizer(*args, **kwargs)
        self.inputs = (
            result["input_ids"].detach().cpu().clone(),
            result["attention_mask"].detach().cpu().clone(),
        )
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tokenizer, name)


def produce_magi2_empty_conditioning(
    model_path: str | Path, output_path: str | Path, *, device: str = "cpu"
) -> dict[str, Any]:
    """Encode the literal empty string with the native training-cache Qwen protocol.

    The output is a single safetensors file. Existing files are never replaced.
    This offline operation loads the text encoder; the loader below does not.
    """
    from safetensors.torch import save
    from mirai.vendors.magi2_preview.model.qwen35 import Qwen35TextEncoder

    assets = _text_assets(model_path)
    output = Path(output_path).expanduser().resolve()
    if output.is_relative_to(assets):
        raise ValueError("The output must be outside the text encoder asset directory.")
    if output.exists():
        raise FileExistsError(f"MAGI-2 empty conditioning output already exists: {output}")
    if not output.parent.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {output.parent}")
    source = inspect.getsourcefile(Qwen35TextEncoder)
    if not source:
        raise ValueError("The native Qwen encoder source could not be identified.")
    source_hash = sha256_file(source)
    before = magi2_text_encoder_identity(model_path)
    encoder = Qwen35TextEncoder(
        str(assets), device=str(device), precision=torch.bfloat16,
        max_length=_MAX_LENGTH, skip_layer=0, weight_quantization="none",
    )
    tokenizer = encoder.tokenizer
    if tokenizer.padding_side != "right":
        raise ValueError("The native Qwen tokenizer must use right padding.")
    tokenizer_class = f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}"
    tokenizer_sha256 = hashlib.sha256(
        tokenizer.backend_tokenizer.to_str().encode("utf-8")
    ).hexdigest()
    capture = _CaptureTokenizer(tokenizer)
    encoder.tokenizer = capture
    try:
        with torch.inference_mode():
            result = encoder.encode("")
    except Exception as exc:
        raise RuntimeError(
            "The native Qwen encoder could not encode the literal empty prompt; "
            "no conditioning artifact was produced."
        ) from exc
    if capture.inputs is None:
        raise ValueError("The native Qwen encoder did not expose its tokenizer inputs.")
    input_ids, mask = capture.inputs
    if (not isinstance(result, torch.Tensor) or result.ndim != 3 or result.shape[0] != 1
            or result.shape[1] > _MAX_LENGTH or result.shape[2] != _TEXT_WIDTH
            or input_ids.ndim != 2 or mask.ndim != 2
            or input_ids.shape != result.shape[:2] or mask.shape != result.shape[:2]):
        raise ValueError("The native Qwen encoder returned an invalid empty-prompt batch.")
    hidden = result[0].detach().to(device="cpu", dtype=torch.float32).contiguous()
    input_ids = input_ids[0].contiguous()
    mask = mask[0].contiguous()
    _validate_tensors(hidden, input_ids, mask)
    if magi2_text_encoder_identity(model_path) != before or sha256_file(source) != source_hash:
        raise ValueError("MAGI-2 text encoder assets or source changed during empty-prompt encoding.")
    provenance = {
        "schema": _SCHEMA,
        "text_assets": before,
        "encoder_source_sha256": source_hash,
        "tokenizer_class": tokenizer_class,
        "tokenizer_backend_sha256": tokenizer_sha256,
        "protocol": _PROTOCOL,
        "versions": {
            "torch": str(torch.__version__),
            "transformers": importlib.metadata.version("transformers"),
            "tokenizers": importlib.metadata.version("tokenizers"),
        },
        "encoding_device": str(device),
        "representation": {"shape": list(hidden.shape), "mask": "tokenizer_attention_mask"},
        "tensor_sha256": {
            "hidden_states": _tensor_sha256(hidden),
            "input_ids": _tensor_sha256(input_ids),
            "attention_mask": _tensor_sha256(mask),
        },
    }
    encoded_metadata = json.dumps(provenance, sort_keys=True, separators=(",", ":"))
    if len(encoded_metadata.encode("utf-8")) > _MAX_METADATA_BYTES:
        raise ValueError("MAGI-2 empty conditioning metadata exceeds its size limit.")
    payload = save(
        {"hidden_states": hidden, "input_ids": input_ids, "attention_mask": mask},
        metadata={"provenance": encoded_metadata},
    )
    if len(payload) > _MAX_ARTIFACT_BYTES:
        raise ValueError("MAGI-2 empty conditioning exceeds its size limit.")
    with output.open("xb") as stream:
        stream.write(payload)
    return provenance


@dataclass(frozen=True)
class Magi2EmptyConditioning:
    """Validated CPU conditioning, reusable without text encoder residency."""

    _hidden: torch.Tensor
    _mask: torch.Tensor
    _provenance_json: str

    @property
    def provenance(self) -> dict[str, Any]:
        return json.loads(self._provenance_json)

    def batch(
        self, batch_size: int, *, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32
    ) -> dict[str, torch.Tensor]:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("MAGI-2 empty conditioning batch size must be a positive integer.")
        if not torch.empty((), dtype=dtype).is_floating_point():
            raise ValueError("MAGI-2 empty conditioning requires a floating output dtype.")
        hidden = self._hidden.to(device=device, dtype=dtype).unsqueeze(0).repeat(batch_size, 1, 1)
        mask = self._mask.to(device=device, dtype=torch.bool).unsqueeze(0).repeat(batch_size, 1)
        return {"magi2": hidden, "text_mask": mask}


def load_magi2_empty_conditioning(
    path: str | Path, *, model_path: str | Path
) -> Magi2EmptyConditioning:
    """Validate actual model/tokenizer identity once and retain bounded CPU tensors."""
    from safetensors import safe_open

    artifact = Path(path).expanduser()
    if not artifact.is_file() or artifact.stat().st_size > _MAX_ARTIFACT_BYTES:
        raise ValueError("MAGI-2 empty conditioning artifact is missing or oversized.")
    with safe_open(str(artifact), framework="pt", device="cpu") as handle:
        if set(handle.keys()) != {"hidden_states", "input_ids", "attention_mask"}:
            raise ValueError("MAGI-2 empty conditioning tensor names do not match the schema.")
        raw = (handle.metadata() or {}).get("provenance", "")
        if not isinstance(raw, str) or len(raw.encode("utf-8")) > _MAX_METADATA_BYTES:
            raise ValueError("MAGI-2 empty conditioning provenance is missing or oversized.")
        try:
            provenance = json.loads(raw)
        except (ValueError, TypeError) as exc:
            raise ValueError("MAGI-2 empty conditioning provenance is invalid.") from exc
        if not isinstance(provenance, dict) or provenance.get("schema") != _SCHEMA:
            raise ValueError("Unsupported MAGI-2 empty conditioning schema.")
        if provenance.get("protocol") != _PROTOCOL:
            raise ValueError("MAGI-2 empty conditioning encoding protocol does not match.")
        shape = handle.get_slice("hidden_states").get_shape()
        if (len(shape) != 2 or shape[1] != _TEXT_WIDTH or shape[0] > _MAX_LENGTH
                or handle.get_slice("hidden_states").get_dtype() != "F32"
                or any(handle.get_slice(name).get_shape() != [shape[0]]
                       or handle.get_slice(name).get_dtype() != "I64"
                       for name in ("input_ids", "attention_mask"))):
            raise ValueError("MAGI-2 empty conditioning tensor representation is invalid.")
        hidden = handle.get_tensor("hidden_states").contiguous()
        input_ids = handle.get_tensor("input_ids").contiguous()
        mask = handle.get_tensor("attention_mask").contiguous()
    _validate_tensors(hidden, input_ids, mask)
    expected_hashes = {"hidden_states": _tensor_sha256(hidden), "input_ids": _tensor_sha256(input_ids),
                       "attention_mask": _tensor_sha256(mask)}
    if provenance.get("tensor_sha256") != expected_hashes:
        raise ValueError("MAGI-2 empty conditioning tensor integrity check failed.")
    if provenance.get("representation") != {"shape": list(hidden.shape), "mask": "tokenizer_attention_mask"}:
        raise ValueError("MAGI-2 empty conditioning representation provenance does not match.")
    if provenance.get("text_assets") != magi2_text_encoder_identity(model_path):
        raise ValueError("MAGI-2 empty conditioning model/tokenizer asset identity does not match.")
    for key in ("tokenizer_class", "encoding_device"):
        if not isinstance(provenance.get(key), str) or not provenance[key]:
            raise ValueError(f"MAGI-2 empty conditioning provenance lacks {key}.")
    for key in ("encoder_source_sha256", "tokenizer_backend_sha256"):
        value = provenance.get(key)
        if (not isinstance(value, str) or len(value) != 64
                or any(char not in "0123456789abcdef" for char in value)):
            raise ValueError(f"MAGI-2 empty conditioning provenance has an invalid {key}.")
    versions = provenance.get("versions")
    if (not isinstance(versions, dict) or set(versions) != {"torch", "transformers", "tokenizers"}
            or any(not isinstance(value, str) or not value for value in versions.values())):
        raise ValueError("MAGI-2 empty conditioning version provenance is invalid.")
    return Magi2EmptyConditioning(hidden, mask, raw)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, help="MAGI-2 snapshot root or preview directory")
    parser.add_argument("--output", required=True, help="New output safetensors file")
    parser.add_argument("--device", default="cpu", help="Text encoder device (default: cpu)")
    args = parser.parse_args()
    provenance = produce_magi2_empty_conditioning(args.model_path, args.output, device=args.device)
    print(json.dumps({"status": "encoded", "provenance": provenance}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
