#!/usr/bin/env python3
"""Validate and summarize all completed Paper 1 local runs."""

from __future__ import annotations

import csv
import json
import math
import os
import statistics
from collections import defaultdict
from pathlib import Path


PAPER1 = Path("/mmfs1/home/jta90/code/prithvi-burn/paper1")
REGISTRY_ROOT = PAPER1 / "results/local_matrix/run_registry"
OUTPUT = PAPER1 / "results/local_matrix/summary"
EXPECTED_RUNS = 75


def metric_alias(name: str) -> str | None:
    token = name.lower().replace("-", "_")
    aliases = {
        "iou_1": ("iou_1", "iou1"),
        "miou": ("miou", "mean_iou"),
        "precision_1": ("precision_1", "precision1"),
        "recall_1": ("recall_1", "recall1"),
        "f1_1": ("f1_1", "f1_1", "f1score_1"),
    }
    for canonical, candidates in aliases.items():
        if any(candidate in token for candidate in candidates):
            return canonical
    return None


def read_metrics(payload: dict) -> dict[str, float]:
    run_dir = Path(payload["run_dir"])
    summary = run_dir / "training_summary.json"
    raw: dict[str, float] = {}
    if summary.is_file():
        data = json.loads(summary.read_text(encoding="utf-8"))
        for key, value in data.get("test_metrics", {}).items():
            if isinstance(value, (int, float)):
                raw[key] = float(value)
    else:
        metrics = run_dir / "test_metrics/metrics.csv"
        if not metrics.is_file():
            raise RuntimeError(f"Missing test metrics for {run_dir}")
        with metrics.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                name = row.get("Metric") or row.get("metric")
                value = row.get("Value") or row.get("value")
                if name and value not in (None, ""):
                    raw[name] = float(value)
    normalized: dict[str, float] = {}
    for name, value in raw.items():
        alias = metric_alias(name)
        if alias:
            normalized[alias] = value
    if "iou_1" not in normalized or not math.isfinite(normalized["iou_1"]):
        raise RuntimeError(f"No finite burned-class IoU in metrics for {run_dir}: {raw}")
    return normalized


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def main() -> None:
    records = sorted(REGISTRY_ROOT.rglob("*.json"))
    if len(records) != EXPECTED_RUNS:
        raise RuntimeError(f"Expected {EXPECTED_RUNS} completed run records, found {len(records)}")
    rows = []
    for path in records:
        payload = json.loads(path.read_text(encoding="utf-8"))
        metrics = read_metrics(payload)
        rows.append(
            {
                "model": payload["model"],
                "seed": int(payload["seed"]),
                "stage": payload["stage"],
                "runner": payload["runner"],
                "iou_1": metrics.get("iou_1", ""),
                "miou": metrics.get("miou", ""),
                "precision_1": metrics.get("precision_1", ""),
                "recall_1": metrics.get("recall_1", ""),
                "f1_1": metrics.get("f1_1", ""),
                "checkpoint": payload["best_checkpoint"],
                "checkpoint_sha256": payload["best_checkpoint_sha256"],
                "config": payload["config"],
                "config_sha256": payload["config_sha256"],
            }
        )
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["model"]].append(row)
    summary_rows = []
    for model, values in sorted(grouped.items()):
        seeds = sorted(int(row["seed"]) for row in values)
        if seeds != [0, 1, 2]:
            raise RuntimeError(f"{model} does not have exactly seeds 0,1,2: {seeds}")
        ious = [float(row["iou_1"]) for row in values]
        summary_rows.append(
            {
                "model": model,
                "n": len(ious),
                "iou_1_mean": statistics.mean(ious),
                "iou_1_std": statistics.stdev(ious),
                "iou_1_median": statistics.median(ious),
                "iou_1_min": min(ious),
                "iou_1_max": max(ious),
            }
        )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    per_fields = list(rows[0])
    write_csv(OUTPUT / "paper1_local_per_run.csv", rows, per_fields)
    write_csv(OUTPUT / "paper1_local_by_model.csv", summary_rows, list(summary_rows[0]))
    (OUTPUT / "LOCAL_MATRIX_COMPLETE").write_text(
        f"runs={len(rows)} models={len(grouped)}\n", encoding="utf-8"
    )
    print(json.dumps({"runs": len(rows), "models": len(grouped), "output": str(OUTPUT)}, indent=2))


if __name__ == "__main__":
    main()
