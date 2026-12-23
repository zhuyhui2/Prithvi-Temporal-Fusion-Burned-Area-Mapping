#!/usr/bin/env python3
"""Aggregate the six-split, three-seed U-TAE full-physical held-out results."""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


PAPER1 = Path("/mmfs1/home/jta90/code/prithvi-burn/paper1")
MANIFEST = PAPER1 / "data/manifests/utae_full_physical_heldout_v1.tsv"
OUTPUT = PAPER1 / "results/heldout/utae_full_physical_v1"
METRICS = ("IoU_1", "mIoU", "Precision_1", "Recall_1", "FPR", "PR_AUC_approx")


def main() -> None:
    with MANIFEST.open(newline="", encoding="utf-8") as handle:
        tasks = list(csv.DictReader(handle, delimiter="\t"))
    rows: list[dict] = []
    for task in tasks:
        summaries = sorted(Path(task["run_dir"]).glob("evaluation/test/*_summary.json"))
        if len(summaries) != 1:
            raise RuntimeError(f"Expected one summary for {task['run_dir']}, found {summaries}")
        payload = json.loads(summaries[0].read_text(encoding="utf-8"))
        metrics = payload["metrics_micro"]
        row = {
            "model": task["model"],
            "split": task["split"],
            "seed": int(task["seed"]),
            "summary_json": str(summaries[0]),
        }
        row.update({name: float(metrics[name]) for name in METRICS})
        rows.append(row)
    if len(rows) != 18:
        raise RuntimeError(f"Expected 18 U-TAE held-out runs, collected {len(rows)}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    fields = ["model", "split", "seed", *METRICS, "summary_json"]
    with (OUTPUT / "heldout_per_run.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["split"]].append(row)
    aggregates = []
    for split, members in sorted(grouped.items()):
        result = {"model": "utae_3t_full_physical", "split": split, "n_seeds": len(members)}
        for metric in METRICS:
            values = [member[metric] for member in members]
            result[f"{metric}_mean"] = statistics.mean(values)
            result[f"{metric}_sd"] = statistics.stdev(values)
        aggregates.append(result)
    with (OUTPUT / "heldout_mean_sd.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregates[0]))
        writer.writeheader()
        writer.writerows(aggregates)

    lines = [
        "# U-TAE 3T + Full Physical Change matched held-out results",
        "",
        "Thresholds were selected independently on each split's validation set and frozen for test.",
        "",
        "| Split | n | IoU_1 mean | IoU_1 SD | Precision | Recall | FPR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregates:
        lines.append(
            f"| {row['split']} | {row['n_seeds']} | {row['IoU_1_mean']:.4f} "
            f"| {row['IoU_1_sd']:.4f} | {row['Precision_1_mean']:.4f} "
            f"| {row['Recall_1_mean']:.4f} | {row['FPR_mean']:.4f} |"
        )
    (OUTPUT / "UTAE_FULL_PHYSICAL_HELDOUT_SUMMARY.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    (OUTPUT / "RUN_COMPLETE").write_text("complete\n", encoding="utf-8")
    print(json.dumps({"runs": len(rows), "groups": len(aggregates)}, indent=2))


if __name__ == "__main__":
    main()
