"""Query the config schema and its Markdown reference."""

from __future__ import annotations

import argparse
from dataclasses import fields
import json
from operator import attrgetter
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mirai.config.schema import TrainingConfig, all_config_keys  # noqa: E402


def parse_reference(text: str) -> dict[str, dict[str, str]]:
    tables = {}
    table = None
    lines = text.splitlines(keepends=True)
    headings = [i for i, line in enumerate(lines) if line.strip().startswith(("## ", "### "))]
    for start, end in zip(headings, headings[1:] + [len(lines)]):
        heading = lines[start].strip()
        if heading.startswith("## "):
            tag = re.search(r"`\[([^\]]+)\]`", heading)
            table = None
            if tag:
                name = tag[1].strip()
                table = tables.setdefault("" if name == "root" else name, {})
        elif table is not None:
            key = re.fullmatch(r"###\s+`([^`]+)`", heading)
            if key:
                table[key[1].strip()] = "".join(lines[start:end]).rstrip()
            else:
                table = None
    return tables


def run(command: str, text: str, query: str = "") -> int:
    docs = parse_reference(text)
    schema = all_config_keys()
    defaults = TrainingConfig()
    query = query.casefold()
    found = 0
    drift = False
    for section in sorted(schema.keys() | docs.keys()):
        label = f"[{section or 'root'}]"
        keys = schema.get(section, set())
        entries = docs.get(section, {})
        if command == "check":
            if section not in schema or section not in docs:
                print("extra" if section not in schema else "missing", label)
                drift = True
            for key in sorted(keys ^ entries.keys()):
                print("extra" if key not in keys else "missing", label, key)
                drift = True
            continue

        obj = attrgetter(section)(defaults) if section and keys else defaults
        types = {field.name: field.type for field in fields(obj)}
        for key in sorted(keys | entries.keys()):
            path = f"{section}.{key}" if section else key
            if command == "scaffold":
                if key in entries:
                    continue
            elif query != label.casefold() and query not in path.casefold():
                continue
            found += 1
            if key in keys:
                value = json.dumps(getattr(obj, key), ensure_ascii=False)
                metadata = f"- **Type:** {types[key]}\n- **Default:** `{value}`"
            else:
                metadata = "Absent from schema"
            if command == "scaffold":
                print(f"<!-- {label} -->\n### `{key}`\n\n{metadata}\n\nDescribe behavior and constraints.\n")
            else:
                print(f"{label} {key}\n{metadata}\n\n{entries.get(key, 'Undocumented')}\n")
    if command == "check" and not drift:
        print(f"{sum(map(len, schema.values()))} keys in {len(schema)} tables match.")
    if command == "lookup" and not found:
        print(f"No match for {query!r}", file=sys.stderr)
        return 1
    return int(drift)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("lookup").add_argument("query")
    commands.add_parser("check")
    commands.add_parser("scaffold")
    args = parser.parse_args()
    text = (ROOT / "CONFIG_REFERENCE.md").read_text(encoding="utf-8")
    return run(args.command, text, getattr(args, "query", ""))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
