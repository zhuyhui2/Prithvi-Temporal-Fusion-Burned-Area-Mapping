#!/usr/bin/env python3
"""Summarize supplemental 3T+D4 and physical-freeze held-out runs."""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


PAPER1 = Path(__file__).resolve().parents[1]
MANIFESTS = (
    PAPER1 / "data/manifests/selected_heldout_v1/supplemental_high_accuracy_3t.tsv",
    PAPER1 / "data/manifests/selected_heldout_v1/bidirectional_target_residual_3t.tsv",
)
OUTPUT = PAPER1 / "results/heldout/selected_main_v1"


def main() -> None:
    tasks = []
    for manifest in MANIFESTS:
        with manifest.open("r", encoding="utf-8", newline="") as stream:
            tasks.extend(csv.DictReader(stream, delimiter="\t"))
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for task in tasks:
        paths = sorted((Path(task["run_dir"]) / "evaluation/test").glob("*_summary.json"))
        if len(paths) != 1:
            raise RuntimeError(f"Expected one test summary for {task['run_dir']}, found {paths}")
        payload = json.loads(paths[0].read_text(encoding="utf-8"))
        grouped[(task["model"], task["split"])].append(
            float(payload["metrics_micro"]["IoU_1"])
        )
    if len(tasks) != 54 or len(grouped) != 18:
        raise RuntimeError(f"Unexpected supplemental coverage: tasks={len(tasks)} groups={len(grouped)}")

    rows = []
    for (model, split), values in sorted(grouped.items()):
        if len(values) != 3:
            raise RuntimeError(f"Expected three seeds for {model}/{split}, found {len(values)}")
        rows.append(
            {
                "model": model,
                "split": split,
                "n_seeds": len(values),
                "IoU_1_mean": statistics.mean(values),
                "IoU_1_sd": statistics.stdev(values),
            }
        )
    csv_path = OUTPUT / "supplemental_high_accuracy_3t_heldout_mean_sd.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Supplemental high-accuracy 3T matched held-out results",
        "",
        "Post-freeze supplemental analysis; not part of the original seven-family held-out matrix.",
        "",
        "| Model | Split | n | IoU_1 mean | IoU_1 SD |",
        "|---|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['split']} | {row['n_seeds']} | "
            f"{row['IoU_1_mean']:.4f} | {row['IoU_1_sd']:.4f} |"
        )
    md_path = OUTPUT / "SUPPLEMENTAL_HIGH_ACCURACY_3T_HELDOUT_SUMMARY.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(md_path)


if __name__ == "__main__":
    main()
