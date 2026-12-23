#!/usr/bin/env python3
"""Capture an immutable software and Paper 1 source inventory before training."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT = Path("/mmfs1/home/jta90/code/prithvi-burn")
PAPER1 = PROJECT / "paper1"
OUTPUT = PAPER1 / "reproducibility/environment_lock.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    packages = sorted(
        ({"name": dist.metadata["Name"], "version": dist.version} for dist in importlib.metadata.distributions()),
        key=lambda row: (row["name"] or "").lower(),
    )
    inventory = []
    roots = [PAPER1 / name for name in ("code", "configs", "slurm")]
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(item for item in root.rglob("*") if item.is_file()):
            if "__pycache__" in path.parts or path.suffix in {".pyc", ".out", ".err"}:
                continue
            inventory.append(
                {
                    "path": str(path.relative_to(PAPER1)),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
    payload = {
        "protocol": "paper1_pre60_post60_cov95_cap180_v1",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "environment": {
            "PYTHONNOUSERSITE": os.environ.get("PYTHONNOUSERSITE", ""),
            "HF_HOME": os.environ.get("HF_HOME", ""),
            "TORCH_HOME": os.environ.get("TORCH_HOME", ""),
        },
        "packages": packages,
        "paper1_source_inventory": inventory,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, OUTPUT)
    print(f"Captured {len(packages)} packages and {len(inventory)} source files: {OUTPUT}")


if __name__ == "__main__":
    main()
