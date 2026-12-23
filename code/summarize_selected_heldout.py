#!/usr/bin/env python3
"""Aggregate final matched held-out metrics across splits and seeds."""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


PAPER1 = Path("/mmfs1/home/jta90/code/prithvi-burn/paper1")
REGISTRY = PAPER1 / "data/manifests/selected_heldout_v1/registry.json"
OUTPUT = PAPER1 / "results/heldout/selected_main_v1"
METRICS = ("IoU_1", "mIoU", "Precision_1", "Recall_1", "FPR", "PR_AUC_approx")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def one_summary(run_dir: Path) -> Path:
    matches = sorted((run_dir / "evaluation/test").glob("*_summary.json"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one held-out test summary under {run_dir}, found {matches}")
    return matches[0]


def main() -> None:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    rows: list[dict] = []
    for manifest in registry["manifests"].values():
        for task in read_rows(Path(manifest)):
            if task["stage"] == "selected_dual_precursor":
                continue
            summary_path = one_summary(Path(task["run_dir"]))
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            metrics = payload["metrics_micro"]
            row = {
                "model": task["model"],
                "split": task["split"],
                "seed": int(task["seed"]),
                "summary_json": str(summary_path),
            }
            row.update({metric: float(metrics[metric]) for metric in METRICS})
            rows.append(row)

    expected = registry["counts"]["reported_runs"]
    if len(rows) != expected:
        raise RuntimeError(f"Collected {len(rows)} reported runs; expected {expected}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    raw_fields = ["model", "split", "seed", *METRICS, "summary_json"]
    with (OUTPUT / "matched_heldout_per_run.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=raw_fields)
        writer.writeheader()
        writer.writerows(rows)

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["model"], row["split"])].append(row)
    aggregates = []
    for (model, split), members in sorted(grouped.items()):
        result = {"model": model, "split": split, "n_seeds": len(members)}
        for metric in METRICS:
            values = [member[metric] for member in members]
            result[f"{metric}_mean"] = statistics.mean(values)
            result[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else 0.0
        aggregates.append(result)
    aggregate_fields = list(aggregates[0])
    with (OUTPUT / "matched_heldout_mean_sd.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=aggregate_fields)
        writer.writeheader()
        writer.writerows(aggregates)

    lines = [
        "# Paper 1 selected matched held-out results",
        "",
        f"Final 3T family was frozen before held-out evaluation: "
        f"`{registry['selected_final_3t']}`.",
        "",
        "| Model | Split | n | IoU_1 mean | IoU_1 SD | mIoU mean |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in aggregates:
        lines.append(
            f"| {row['model']} | {row['split']} | {row['n_seeds']} "
            f"| {row['IoU_1_mean']:.4f} | {row['IoU_1_sd']:.4f} "
            f"| {row['mIoU_mean']:.4f} |"
        )
    (OUTPUT / "MATCHED_HELDOUT_SUMMARY.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    (OUTPUT / "RUN_COMPLETE").write_text("complete\n", encoding="utf-8")
    print(json.dumps({"runs": len(rows), "groups": len(aggregates)}, indent=2))


if __name__ == "__main__":
    main()
