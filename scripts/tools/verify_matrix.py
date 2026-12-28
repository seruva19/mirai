"""Run offline contracts or collect checked evidence from native Mirai CLIs.

Real runs read model directories from [weights] (magi2_raw, lingbot, vidu_s3,
agnes) and a training directory or tar from [datasets].train. Optional
[datasets].vidu_s3 accepts cache.pt with its .sha256 sidecar, directly or
inside a directory or tar. Set
[datasets].velocity_diff to a directory containing input safetensors, adapter.pt
and lineage.json. The optional top-level trace_factory is a local module:callable.
disk_budget_gb limits extracted bytes in staging_dir. Weights remain in place.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import stat
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mirai.config.loader import load_config_payload, tomllib

MAGI = "magi2_preview/train_nf4_80gb_fast.toml"
INFER = "magi2_preview/inference_nf4_80gb_fast.toml"
TRAIN = "scripts/train.py"
RENDER = "scripts/infer.py"
TUNE = "scripts/tools/autotune_training_stack.py"
TRACE = "scripts/tools/capture_tape_sac_trace.py"
BENCH = "scripts/tools/benchmark.py"
DUMP = "scripts/dump_velocity_diff.py"
IDENTITY = ("case_fingerprint", "config_digest", "model_digest", "dataset_digest")
METRICS = ("step_ms", "peak_vram_gib", "peak_rss_gib", "cosine", "l2", "loss_start", "loss_end")


@dataclass(frozen=True)
class Case:
    suite: str
    name: str
    config: str
    weight: str
    script: str
    features: tuple[str, ...]
    data: str = "train"

    @property
    def source(self):
        return ROOT / "configs" / self.config


TUNING = Case(
    "magi2",
    "B1a",
    MAGI,
    "magi2_raw",
    TUNE,
    ("autotune_training_stack", "training_stack_profile"),
    "",
)
CASES = (
    TUNING,
    Case(
        "magi2",
        "render",
        INFER,
        "magi2_raw",
        RENDER,
        ("magi2_preview", "magi2_nf4_routed_experts"),
        "",
    ),
    Case("magi2", "trace", MAGI, "magi2_raw", TRACE, ("capture_tape_sac_trace",), ""),
    Case(
        "lingbot",
        "benchmark",
        "lingbot_video/train_bf16.toml",
        "lingbot",
        BENCH,
        ("lingbot_video",),
    ),
    Case(
        "vidu_s3",
        "train",
        "vidu_s3/train_qlora_w4a8_80gb_fast.toml",
        "vidu_s3",
        TRAIN,
        ("vidu_s3_qlora_training",),
        "vidu_s3",
    ),
    Case("agnes", "render", "agnes_video/inference.toml", "agnes", RENDER, ("agnes_video",), ""),
    Case(
        "velocity_diff",
        "dump",
        MAGI,
        "magi2_raw",
        DUMP,
        ("velocity_diff_transfer",),
        "velocity_diff",
    ),
    Case("stage8", "train", MAGI, "magi2_raw", TRAIN, ("magi2_preview", "training_stack_profile")),
)
SUITES = tuple(dict.fromkeys(case.suite for case in CASES))


def read_env(path):
    return tomllib.loads(Path(path).read_text(encoding="utf-8")) if path else {}


def atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8")
    tmp = Path(f.name)
    try:
        with f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def input_digest(path, *, metadata=False):
    if metadata:
        files = [path] if path.is_file() else path.rglob("*")
        entries = []
        for item in files:
            info = item.stat()
            if stat.S_ISREG(info.st_mode):
                entries.append((item.relative_to(path).as_posix(), info.st_size, info.st_mtime_ns))
        return digest([path.resolve(), sorted(entries)])
    if path.is_file():
        return sha256(path)
    if not path.is_dir():
        return digest(["missing", path])
    return digest(
        [(p.relative_to(path), sha256(p)) for p in sorted(path.rglob("*")) if p.is_file()]
    )


def evidence(out, paths):
    checks = {}
    for path in paths:
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing output {path}")
        checks[path.relative_to(out).as_posix()] = sha256(path)
    if not checks:
        raise ValueError("No outputs produced")
    return dict(artifacts=list(checks), artifact_checksums=checks)


def tuning_profile(row, root):
    paths = []
    for name in ("profile.json", "report.json"):
        (path,) = [root / p for p in row["artifacts"] if Path(p).name == name]
        paths.append(path)
    cache, report = map(read_receipt, paths)
    selected = row["selected_training_stack_profile"]
    names = [
        obj[key]
        for obj in (cache, report)
        for key in ("selected_training_stack_profile", "training_stack_profile")
        if key in obj
    ]
    if not cache or not report or any(name != selected for name in names):
        raise ValueError("Inconsistent tuning profile")
    if "pareto" in report or selected == "auto":
        point = report["pareto"][report["selected_point"]]
        if (
            selected != "auto"
            or report["evidence"] != "native_cuda"
            or not isinstance(cache["overrides"], dict)
            or cache["overrides"] != point["overrides"]
            or report.get("selected", point["overrides"]) != point["overrides"]
            or cache["device"] != row["device_identity"]
            or report.get("device", cache["device"]) != cache["device"]
            or not point["applicable"]
            or not point["grad_cos_sim"] >= 0.999
        ):
            raise ValueError("Unverified tuning result")
    elif not names or selected not in ("exact_fast", "balanced", "max_throughput"):
        raise ValueError("Missing tuning profile")
    return selected, paths[0]


def validated(row, expected, root):
    if not isinstance(row, dict):
        return None
    checks = row.get("artifact_checksums")
    files = row.get("artifacts")
    try:
        if not (
            row.get("schema_version") == 1
            and row.get("execution_mode") == "real"
            and row.get("status") == "PASS"
            and all(expected.get(k) and row.get(k) == expected[k] for k in IDENTITY)
            and isinstance(checks, dict)
            and bool(checks)
            and isinstance(files, list)
            and len(files) == len(checks)
            and set(files) == set(checks)
            and all(
                isinstance(p, str)
                and not PureWindowsPath(p).anchor
                and "\\" not in p
                and Path(p).as_posix() == p
                and ".." not in Path(p).parts
                and (root / p).resolve().is_relative_to(root.resolve())
                and (root / p).is_file()
                and (root / p).stat().st_size
                and sha256(root / p) == h
                for p, h in checks.items()
            )
        ):
            return None
        if (row.get("suite"), row.get("case")) == (TUNING.suite, TUNING.name):
            return tuning_profile(row, root)
        return (None, None)
    except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError):
        return None


def valid(row, expected, root):
    return validated(row, expected, root) is not None


def read_receipt(path):
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
        return row if isinstance(row, dict) else {}
    except (OSError, ValueError):
        return {}


def profile_snapshot(path, expected, default="exact_fast"):
    path = Path(path)
    row = read_receipt(path)
    root = path.parents[2] if path.parent.parent.name == "receipts" else path.parent
    if (row.get("suite"), row.get("case")) == (TUNING.suite, TUNING.name):
        return validated(row, expected, root) or (default, None)
    return default, None


def resolve_stage8_profile(path, *, expected, default="exact_fast"):
    return profile_snapshot(path, expected, default)[0]


def write_summary(out, rows):
    lines = [
        "# Verification matrix",
        "",
        "| Suite | Case | Mode | Result | Recommendation |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        rec = ""
        if valid(row, row, Path(out)):
            rec = "admitted " + ", ".join(row["feature_names"])
            if profile := row.get("selected_training_stack_profile"):
                rec += f" ({profile})"
        lines.append(
            f"| {row['suite']} | {row['case']} | {row['execution_mode']} | {row['status']} | {rec} |"
        )
    atomic_write(Path(out) / "SUMMARY.md", "\n".join(lines) + "\n")


def redact(text):
    text = re.sub(r"(?i)authorization['\"]?\s*[:=]\s*[^\n]+", "<secret>", text)
    text = re.sub(
        r"""(?i)(?:bearer|[\w-]*(?:token|password|secret|api[-_]?key))['"]?[\s:=]+(?:"[^"]*"|'[^']*'|\S+)""",
        "<secret>",
        text,
    )
    text = re.sub(r"(?i)\b(?:hf_|sk-)[\w-]+", "<secret>", text)

    def replace_path(match):
        value = match.group()
        if value in (TRAIN, RENDER, TUNE, TRACE, BENCH, DUMP) or (
            value.startswith("configs/") and ".." not in PureWindowsPath(value).parts
        ):
            return value
        return "<path>"

    return re.sub(
        r"""(?:[A-Za-z]:[\\/]|[\\/])[^'"\n]*|[\w.-]+[\\/][^\s'"]*""", replace_path, text
    )


def command_preview(args):
    preview = []
    for i, arg in enumerate(args):
        if i and re.search(
            r"(?i)(token|key|password|secret|authorization|factory)$", str(args[i - 1])
        ):
            preview.append("<redacted>")
        elif str(arg) in (TRAIN, RENDER, TUNE, TRACE, BENCH, DUMP):
            preview.append(str(arg))
        else:
            preview.append(redact(str(arg)))
    return " ".join(preview)


def dry_run_plan(args):
    return command_preview(args)


def cleanup_disk(
    *,
    host,
    free_gb,
    weights,
    dataset,
    owned_cache,
    owned_staging,
    preserve_weights_min_free_gb=350,
    protected_paths=(),
):
    if host != "colab" and not (host == "runpod" and free_gb < preserve_weights_min_free_gb):
        return
    protected = [Path(p).resolve() for p in (weights, dataset, *protected_paths) if p]
    for item in (owned_cache, owned_staging):
        if item is None:
            continue
        path = Path(item)
        if path.is_symlink() or not path.is_dir():
            continue
        target = path.resolve()
        if target == path.absolute() and not any(
            target.is_relative_to(p) or p.is_relative_to(target) for p in protected
        ):
            shutil.rmtree(target)


def synthetic(case):
    import torch
    from mirai.core.training.residency.memory import current_resource_telemetry

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"
    gen = torch.Generator().manual_seed(42 + SUITES.index(case.suite))
    x, w = (torch.randn(16, 16, generator=gen).to(device) for _ in range(2))
    w.requires_grad_()
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    def step():
        loss = (x @ w).square().mean()
        (grad,) = torch.autograd.grad(loss, w)
        with torch.no_grad():
            w.add_(grad, alpha=-0.05)
        if cuda:
            torch.cuda.synchronize()
        return loss.detach()

    first = step()
    times = []
    for _ in range(3):
        start = time.perf_counter()
        step()
        times.append(1000 * (time.perf_counter() - start))
    actual = (x @ w.detach()).flatten()
    ref = (x.double() @ w.detach().double()).float().flatten()
    torch.testing.assert_close(actual, ref, rtol=1e-4, atol=1e-5)
    last = actual.square().mean()
    if not last < first:
        raise ValueError("Synthetic loss did not decrease")
    rss = current_resource_telemetry()["process_peak_rss_mb"] / 1024
    if sys.platform == "linux":
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    return dict(
        step_ms=statistics.median(times),
        peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30 if cuda else 0,
        peak_rss_gib=rss,
        cosine=torch.nn.functional.cosine_similarity(actual, ref, dim=0).item(),
        l2=torch.linalg.vector_norm(actual - ref).item(),
        loss_start=first.item(),
        loss_end=last.item(),
    )


def materialize(source, dest, **sections):
    """Override scalar settings in a shipped preset without flattening inherited defaults."""
    text = source.read_text(encoding="utf-8")
    for section, overrides in sections.items():
        header = f"[{section}]"
        if header not in text.splitlines():
            text += f"\n{header}\n"
        before, body = text.split(header, 1)
        body, sep, after = body.partition("\n[")
        for key, value in overrides.items():
            body = re.sub(rf"(?m)^[ \t]*{re.escape(key)}\s*=.*$", "", body)
            body += f"\n{key} = {json.dumps(value, default=str)}"
        text = before + header + body + sep + after
    tomllib.loads(text)
    atomic_write(dest, text + "\n")
    return dest


def invoke(argv):
    result = subprocess.run(
        list(map(str, argv)),
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    )
    if result.returncode:
        raise RuntimeError(
            f"{Path(argv[1]).name} exited {result.returncode}: {redact(result.stderr)[-500:]}"
        )


def command(case, cfg, work, env):
    args = [sys.executable, case.script]
    if case.script == TRACE:
        return [
            *args,
            "--factory",
            env.get("trace_factory", "<factory>"),
            "--architecture",
            "magi2-preview",
            "--output",
            work / "trace.json",
        ]
    args.extend(["--config", cfg])
    if case.script == TUNE:
        args.extend(
            [
                "--device",
                "cuda",
                "--save-profile",
                work / "profile.json",
                "--json-out",
                work / "report.json",
            ]
        )
    elif case.script == BENCH:
        args.extend(["--out", work / "report.json", "run", "--steps", "4"])
    elif case.script == RENDER:
        args.extend(
            ["--prompt", "A river in morning light", "--seed", "42", "--out", work / "preview.mp4"]
        )
        if case.suite == "magi2":
            args.extend(["--width", "448", "--height", "256", "--frames", "57", "--steps", "8"])
    elif case.script == DUMP:
        inputs = Path(env.get("datasets", {}).get(case.data) or "<inputs>")
        args.extend(
            [
                "--inputs",
                inputs,
                "--adapter",
                inputs / "adapter.pt",
                "--output-dir",
                work / "carriers",
            ]
        )
    return args


@contextmanager
def staged_dataset(matrix, key):
    """Stream regular tar members into an exclusive, size-bounded scratch directory."""
    if not key:
        yield None
        return
    if not matrix.env.get("datasets", {}).get(key):
        raise ValueError(f"Configure datasets.{key} before running this case")
    source = Path(matrix.env["datasets"][key])
    if source.is_dir() or (key == "vidu_s3" and source.name == "cache.pt" and source.is_file()):
        yield source.resolve()
        return
    if not source.is_file() or source.suffix != ".tar":
        raise ValueError(f"Missing dataset for {key}")
    base = matrix.staging
    base.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=base, prefix="matrix-")).resolve()
    try:
        remaining = shutil.disk_usage(root).free
        budget = disk_budget(matrix.env.get("disk_budget_gb", "auto"))
        if budget != "auto":
            remaining = min(remaining, int(budget * 1e9))
        with tarfile.open(source, "r|*") as archive:
            for entry in archive:
                target = (root / entry.name).resolve()
                if not target.is_relative_to(root) or not (entry.isfile() or entry.isdir()):
                    raise ValueError("Unsafe dataset archive member")
                if entry.isdir():
                    continue
                remaining -= entry.size
                if entry.size < 0 or remaining < 0:
                    raise ValueError("Dataset exceeds available staging budget")
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(entry) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                os.utime(target, (entry.mtime, entry.mtime))
        yield root
    finally:
        if matrix.host == "local":
            shutil.rmtree(root)
        else:
            matrix.cleanup(root, staging=True)


def run_real_case(case, matrix):
    source = matrix.env.get("datasets", {}).get(case.data)
    if case.data == "vidu_s3" and (not source or not Path(source).exists()):
        return {
            "status": "SKIP",
            "error": "Configure datasets.vidu_s3 with prebuilt cache.pt and cache.pt.sha256",
        }
    if case.script == DUMP and (not source or not Path(source).exists()):
        return {
            "status": "SKIP",
            "error": "Configure datasets.velocity_diff with input safetensors, adapter.pt and lineage.json",
        }
    with staged_dataset(matrix, case.data) as dataset:
        if case.data == "vidu_s3":
            caches = [dataset] if dataset.is_file() else list(dataset.rglob("cache.pt"))
            if (
                len(caches) != 1
                or not caches[0].is_file()
                or not caches[0].with_suffix(".pt.sha256").is_file()
            ):
                return {
                    "status": "SKIP",
                    "error": "datasets.vidu_s3 requires one prebuilt cache.pt and cache.pt.sha256",
                }
            dataset = caches[0]
        if case.script == DUMP and (
            not (dataset / "adapter.pt").is_file()
            or not (dataset / "lineage.json").is_file()
            or not any(p.is_file() for p in dataset.glob("*.safetensors"))
        ):
            return {
                "status": "SKIP",
                "error": "datasets.velocity_diff requires input safetensors, adapter.pt and lineage.json",
            }
        return run_native(case, matrix, dataset)


def run_native(case, matrix, dataset):
    env, out = matrix.env, matrix.out
    if case.script == TRACE and not env.get("trace_factory"):
        return {"status": "SKIP", "error": "No trace_factory configured"}
    if not env.get("weights", {}).get(case.weight):
        raise ValueError(f"Configure weights.{case.weight} before running this case")
    weight = Path(env["weights"][case.weight]).resolve()
    if not weight.is_dir():
        raise ValueError(f"Missing weights for {case.weight}")
    work = Path(tempfile.mkdtemp(dir=out, prefix=case.suite + "-"))
    options = dict(model=dict(path=weight), logging=dict(output_dir=work / "run"))
    if case.data == "vidu_s3":
        options["dataset"] = dict(
            path=dataset.parent, cache_path=dataset, auto_preprocess_cache=False
        )
    elif case.data:
        scratch = work / "scratch"
        scratch.mkdir()
        matrix.scratch.append(scratch)
        options["dataset"] = dict(
            path=dataset, cache_path=scratch / "cache.pt", auto_preprocess_cache=True
        )
    if case.script == DUMP:
        options["training"] = dict(
            objective="velocity_diff",
            velocity_diff_ref_mode="adapter_toggle",
            offline_lineage_path=dataset / "lineage.json",
            velocity_diff_manifest=work / "carriers/manifest.json",
        )
    if case.script == TRAIN:
        options["training"] = dict(max_steps=2)
        if case.suite == "stage8":
            options["training"].update(matrix.profile())
    cfg = materialize(case.source, work / "config.toml", **options)
    invoke(command(case, cfg, work, {**env, "datasets": {case.data: dataset}}))
    result = {}
    if case.script == TUNE:
        files = [work / "profile.json", work / "report.json"]
        report = read_receipt(files[1])
        point = report["pareto"][report["selected_point"]]
        result.update(
            selected_training_stack_profile="auto",
            step_ms=point["step_ms"],
            peak_vram_gib=point["peak_vram_mb"] / 1024,
            cosine=point["grad_cos_sim"],
        )
    elif case.script == BENCH:
        files = [work / "report.json"]
        metrics = read_receipt(files[0])["metrics"]
        result.update(
            step_ms=metrics["p95_step_time_ms"], peak_vram_gib=metrics["peak_vram_mb"] / 1024
        )
    elif case.script == DUMP:
        files = [p for p in (work / "carriers").rglob("*") if p.is_file()]
    elif case.script == TRAIN:
        adapter = work / "run/adapter.pt"
        files = [adapter, adapter.with_suffix(".pt.sha256")]
        files.extend(p for p in adapter.parent.glob("adapter.pt.bundle-*/**/*") if p.is_file())
    else:
        files = [work / ("trace.json" if case.script == TRACE else "preview.mp4")]
    return {**result, **evidence(out, files)}


class Matrix:
    def __init__(self, env, out, host, mode, resume=False):
        from mirai.core.builtins import register_builtin_components

        register_builtin_components()
        self.env, self.out, self.host = env, Path(out).resolve(), host
        self.mode, self.resume = mode, resume
        if mode not in ("real", "dry_run", "synthetic"):
            raise ValueError("Invalid execution mode")
        if mode != "real" and any(
            read_receipt(self.path(case)).get("execution_mode") == "real" for case in CASES
        ):
            self.out /= mode
        self.out.mkdir(parents=True, exist_ok=True)
        self.rows = []
        self.scratch = []
        self.staging = Path(env.get("staging_dir", self.out / "staging")).absolute()
        if mode == "real" and resume and host == "colab":
            for orphan in self.staging.glob("matrix-*"):
                self.cleanup(orphan, staging=True)
        try:
            self.git = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            self.git = "unknown"
        self.device = "offline"
        if mode != "dry_run":
            from mirai.config.training_stack_profile import device_key

            self.device = device_key()

    def path(self, case):
        return self.out / "receipts" / case.suite / (case.name + ".json")

    def cleanup(self, folder, *, staging=False):
        if self.host not in ("colab", "runpod") or not folder.is_dir():
            return
        threshold = float(self.env.get("preserve_weights_min_free_gb", 350))
        free = shutil.disk_usage(folder).free / 1e9
        if self.host == "runpod" and not free < threshold:
            return
        protected = [self.out / "receipts", self.out / "SUMMARY.md"]
        for group in ("weights", "datasets"):
            protected.extend(self.env.get(group, {}).values())
        for receipt in (self.out / "receipts").glob("*/*.json"):
            files = read_receipt(receipt).get("artifacts")
            if isinstance(files, list):
                protected.extend(self.out / p for p in files if isinstance(p, str))
        cleanup_disk(
            host=self.host,
            free_gb=free,
            preserve_weights_min_free_gb=threshold,
            weights=self.env.get("weights_root"),
            dataset=self.env.get("datasets_root"),
            owned_cache=None if staging else folder,
            owned_staging=folder if staging else None,
            protected_paths=protected,
        )

    def fingerprint_input(self, group, key):
        value = self.env.get(group, {}).get(key)
        if not value or self.mode != "real":
            return digest([group, key, value])
        path = Path(value)
        if group == "datasets" and key == "vidu_s3" and path.name == "cache.pt":
            return digest([input_digest(path), input_digest(path.with_suffix(".pt.sha256"))])
        return input_digest(path, metadata=group == "weights")

    def profile(self):
        profile, cache = profile_snapshot(self.path(TUNING), self.identity(TUNING))
        if profile == "auto":
            return dict(training_stack_profile=profile, training_stack_profile_cache=cache)
        return dict(training_stack_profile=profile)

    def identity(self, case):
        extra = None
        if case.script == TRACE:
            extra = self.env.get("trace_factory")
        if case.suite == "stage8" and self.mode == "real":
            profile = self.profile()
            cache = profile.get("training_stack_profile_cache")
            extra = [
                profile["training_stack_profile"],
                sha256(cache) if cache else None,
                self.env.get("stage8_identity"),
            ]
        dataset_digest = self.fingerprint_input("datasets", case.data)
        return dict(
            case_fingerprint=digest(
                [
                    vars(case),
                    dataset_digest,
                    self.git,
                    self.device,
                    sha256(__file__),
                    sha256(ROOT / case.script),
                    extra,
                ]
            ),
            config_digest=digest([sha256(case.source), load_config_payload(case.source)]),
            model_digest=self.fingerprint_input("weights", case.weight),
            dataset_digest=dataset_digest,
        )

    def execute(self, case, runner=None):
        from mirai.core.training.runtime.cli import validate_runtime_config
        from mirai.core.training.runtime.contract import validate_training_runtime_config

        path = self.path(case)
        row = dict(
            schema_version=1,
            suite=case.suite,
            case=case.name,
            execution_mode=self.mode,
            status="FAIL",
            device_identity=self.device,
            feature_names=list(case.features),
            selected_training_stack_profile=None,
            artifacts=[],
            artifact_checksums={},
            git_sha=self.git,
            host=self.host,
            error=None,
            **dict.fromkeys(METRICS),
            **dict.fromkeys(IDENTITY),
        )
        try:
            row.update(self.identity(case))
            old = read_receipt(path)
            if (
                self.mode == "real"
                and self.resume
                and old.get("suite") == case.suite
                and old.get("case") == case.name
                and old.get("feature_names") == row["feature_names"]
                and valid(old, row, self.out)
            ):
                return old
            infer = case.script == RENDER
            cfg, _ = validate_runtime_config(case.source, entrypoint="infer" if infer else "train")
            if not infer:
                validate_training_runtime_config(cfg)
            if self.mode == "dry_run":
                plan = command(case, "<config>", Path("<output>"), self.env)
                row.update(status="DRY_RUN", plan=dry_run_plan(plan))
                print(case.suite, case.name, row["plan"])
            elif self.mode == "synthetic":
                row.update(status="PASS", **synthetic(case))
            else:
                result = (runner or run_real_case)(case, self)
                row["status"] = "PASS"
                row.update(result)
                if row["status"] == "PASS" and not valid(row, row, self.out):
                    raise ValueError("Invalid artifact checksums")
            for key in METRICS:
                if row[key] is not None and not math.isfinite(row[key]):
                    raise ValueError(f"Invalid measurement: {key}")
        except Exception as exc:
            row.update(
                status="FAIL",
                error=redact(str(exc)),
                selected_training_stack_profile=None,
                **dict.fromkeys(METRICS),
            )
            print(case.suite, case.name, row["error"], file=sys.stderr)
        row["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_write(path, json.dumps(row, indent=2, allow_nan=False) + "\n")
        for scratch in self.scratch:
            self.cleanup(scratch)
        self.scratch.clear()
        return row

    def run(self, suite, runner=None):
        for case in CASES:
            if suite in ("all", case.suite):
                self.rows.append(self.execute(case, runner))
                write_summary(self.out, self.rows)
        return int(any(row["status"] == "FAIL" for row in self.rows))


def disk_budget(value):
    if value == "auto":
        return value
    gb = float(value)
    if not math.isfinite(gb) or gb <= 0:
        raise argparse.ArgumentTypeError("Expected auto or positive GB")
    return gb


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--suite", choices=(*SUITES, "all"), default="all")
    parser.add_argument("--host", choices=("colab", "runpod", "local"), default="local")
    parser.add_argument("--env-config", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--dry-run", action="store_true")
    flags.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--disk-budget-gb", type=disk_budget, default="auto")
    args = parser.parse_args(argv)
    try:
        env = read_env(args.env_config)
        out = args.out_dir or env.get("out_dir", "outputs/verification")
        mode = "dry_run" if args.dry_run else "synthetic" if args.synthetic_smoke else "real"
        env["disk_budget_gb"] = (
            args.disk_budget_gb
            if args.disk_budget_gb != "auto"
            else env.get("disk_budget_gb", "auto")
        )
        return Matrix(env, out, args.host, mode, args.resume).run(args.suite)
    except (OSError, ValueError) as exc:
        print(redact(str(exc)), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
