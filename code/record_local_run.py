#!/usr/bin/env python3
"""Write an atomic machine-readable record for one Paper 1 local run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--runner", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--initializer", default="")
    parser.add_argument("--job-id", default="")
    parser.add_argument("--task-id", default="")
    args = parser.parse_args()
    paper1 = next(
        parent
        for parent in (args.run_dir.resolve(), *args.run_dir.resolve().parents)
        if parent.name == "paper1"
    )
    data_registry = paper1 / "data/manifests/paper1_dataset_registry.json"
    environment_lock = paper1 / "reproducibility/environment_lock.json"
    artifact_paths = sorted(
        path.resolve()
        for path in args.run_dir.rglob("*")
        if path.is_file()
        and (
            path.name in {"metrics.csv", "training_summary.json", "initialization_report.json"}
            or path.name.endswith("metrics.json")
            or "per_chip" in path.name
        )
    )
    artifacts = [
        {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in artifact_paths
    ]
    payload = {
        "protocol": "paper1_pre60_post60_cov95_cap180_v1",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "seed": args.seed,
        "stage": args.stage,
        "runner": args.runner,
        "config": str(args.config.resolve()),
        "config_sha256": sha256(args.config),
        "run_dir": str(args.run_dir.resolve()),
        "best_checkpoint": str(args.checkpoint.resolve()),
        "best_checkpoint_sha256": sha256(args.checkpoint),
        "initializer_run_dir": args.initializer,
        "slurm_job_id": args.job_id,
        "slurm_array_task_id": args.task_id,
        "checkpoint_policy": "validation-selected best only",
        "dataset_registry": str(data_registry.resolve()),
        "dataset_registry_sha256": sha256(data_registry),
        "environment_lock": str(environment_lock.resolve()),
        "environment_lock_sha256": sha256(environment_lock),
        "artifacts": artifacts,
        "metrics_files": [
            item["path"]
            for item in artifacts
            if "metrics" in Path(item["path"]).name or Path(item["path"]).name == "training_summary.json"
        ],
        "per_chip_files": [
            item["path"] for item in artifacts if "per_chip" in Path(item["path"]).name
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, args.output)


if __name__ == "__main__":
    main()
