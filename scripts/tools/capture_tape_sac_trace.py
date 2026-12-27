"""Capture one local training step from a module:factory returning (pipeline, step)."""

import argparse
import importlib
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factory", required=True, help="Local module:callable returning (pipeline, zero-argument step)")
    parser.add_argument("--architecture", required=True, help="Training model.type")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--module-prefix", action="append", help="Repeat to select specific pipeline modules")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from mirai.core.training.residency.tape_sac import capture_tape_sac_layer_profile, tape_sac_module

    module, name = args.factory.split(":", 1)
    model, step = getattr(importlib.import_module(module), name)()
    capture_tape_sac_layer_profile(tape_sac_module(model), step, architecture=args.architecture,
                                   path=args.output, module_prefixes=args.module_prefix)


if __name__ == "__main__":
    main()
