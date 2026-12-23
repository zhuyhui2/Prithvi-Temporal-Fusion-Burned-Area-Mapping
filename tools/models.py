"""Inspect the study catalog offline and fetch verified checkpoints on request."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG = json.loads((ROOT / "models/catalog.json").read_text(encoding="utf-8"))
MODELS = {row["id"]: row for row in CATALOG["models"]}


def destination(relative: str) -> Path:
    target = (ROOT / relative).resolve()
    if not target.is_relative_to(ROOT) or Path(relative).is_absolute():
        raise ValueError(f"Path outside the project: {relative}")
    return target


def verify(file: Path, info: dict) -> None:
    if not file.is_file() or file.stat().st_size != info["bytes"]:
        raise ValueError(f"File missing or wrong size: {file}")
    h = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != info["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {file}")


def plan(row: dict, with_initializers: bool) -> list[str]:
    paths = []
    path = row["checkpoint"]
    while path:
        if path in paths:
            raise ValueError(f"Initializer cycle at {path}")
        paths.append(path)
        path = CATALOG["weights"][path].get("initializer") if with_initializers else None
    return paths[::-1]


def validate():
    if len(MODELS) != 29 or len(CATALOG["models"]) != 29:
        raise ValueError("Expected 29 distinct configurations")
    primary = {r["checkpoint"] for r in MODELS.values() if r["checkpoint"]}
    if len(primary) != 28:
        raise ValueError("Expected 28 distinct study checkpoints")
    files = json.loads((ROOT / "reproducibility/source_files.json").read_text(encoding="utf-8"))
    for name, info in files.items():
        verify(destination(name), info)
    referenced = set()
    for row in MODELS.values():
        for field in ("template", "resolved"):
            name = row[field]
            if name and name not in files:
                raise ValueError(f"Untracked configuration: {name}")
        referenced.update(plan(row, True))
    if referenced != set(CATALOG["weights"]):
        raise ValueError("Unreferenced or missing checkpoint metadata")
    print(f"OK: {len(files)} source files verified, 29 configurations, 28 selected runs, 1 upstream reference.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_subparsers(dest="command", required=True)
    group.add_parser("list", help="List the 29 configuration IDs")
    group.add_parser("check", help="Verify the local source files without downloading weights")
    for name in ("show", "fetch", "verify"):
        sub = group.add_parser(name)
        sub.add_argument("model", choices=sorted(MODELS), metavar="MODEL_ID")
        sub.add_argument("--with-initializers", action="store_true",
                         help="Include weights referenced by the resolved training configuration")
    args = parser.parse_args()
    if args.command == "list":
        for row in MODELS.values():
            print(f"{row['number']:2d}  {row['id']:<45}  {row['label']}")
        return
    if args.command == "check":
        validate()
        return
    row = MODELS[args.model]
    paths = plan(row, args.with_initializers)
    if args.command == "show":
        print(json.dumps(row, indent=2))
    if not paths:
        print("Official reference distributed upstream:", row["upstream"])
        if args.command != "show":
            raise SystemExit("This command only handles study checkpoints.")
        return
    total = sum(CATALOG["weights"][p]["bytes"] for p in paths)
    print(f"{len(paths)} file(s), {total / 2**30:.3f} GiB in total")
    for relative in paths:
        info = CATALOG["weights"][relative]
        target = destination(relative)
        if args.command == "show":
            print(relative, info["sha256"])
            continue
        if args.command == "fetch" and not target.exists():
            from huggingface_hub import hf_hub_download
            hf_hub_download(repo_id=CATALOG["repository"], revision=CATALOG["revision"],
                            filename=relative, local_dir=str(ROOT))
        verify(target, info)
        print("Verified", relative)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, ValueError, ImportError) as exc:
        sys.exit(str(exc))
