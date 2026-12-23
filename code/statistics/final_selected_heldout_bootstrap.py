#!/usr/bin/env python3
"""Run seed-pooled paired chip bootstrap for final matched held-out models."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path


PAPER1 = Path("/mmfs1/home/jta90/code/prithvi-burn/paper1")
REGISTRY = PAPER1 / "data/manifests/selected_heldout_v1/registry.json"
BOOTSTRAP = PAPER1 / "code/statistics/paired_cluster_bootstrap.py"
OUTPUT = PAPER1 / "results/heldout/selected_main_v1/paired_chip_bootstrap"


def manifest_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def one_per_chip(run_dir: Path) -> Path:
    matches = sorted((run_dir / "evaluation/test").glob("*_per_chip.csv"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one per-chip file under {run_dir}, found {matches}")
    return matches[0]


def pool(paths: list[Path], destination: Path) -> Path:
    rows = []
    fields = None
    expected_keys = None
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            current = list(reader)
            fields = fields or reader.fieldnames
        keys = {row["key"] for row in current}
        if expected_keys is None:
            expected_keys = keys
        elif keys != expected_keys:
            raise RuntimeError(f"Seed-level held-out key mismatch in {path}")
        rows.extend(current)
    if not rows or not fields:
        raise RuntimeError(f"No rows to pool for {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return destination


def holm(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    adjusted = [0.0] * len(values)
    running = 0.0
    total = len(values)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (total - rank) * values[index]))
        adjusted[index] = running
    return adjusted


def main() -> None:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    final_model = registry["selected_final_3t"]
    all_rows = []
    for manifest in registry["manifests"].values():
        all_rows.extend(manifest_rows(Path(manifest)))
    by_model_split: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in all_rows:
        if row["stage"] == "selected_dual_precursor":
            continue
        by_model_split.setdefault((row["model"], row["split"]), []).append(row)

    pairs = [
        (final_model, "matched_official_recipe_single_t"),
        (final_model, "prithvi_single_t"),
        (final_model, "prithvi_chronological_3t"),
        (final_model, "prithvi_target_residual_2t"),
        ("prithvi_target_residual_2t", "prithvi_single_t"),
        ("prithvi_chronological_3t", "prithvi_single_t"),
    ]
    results = []
    index = 0
    for split in registry["splits"]:
        for model_a, model_b in pairs:
            pooled = {}
            for label, model in (("a", model_a), ("b", model_b)):
                rows = sorted(
                    by_model_split[(model, split)], key=lambda item: int(item["seed"])
                )
                if [int(row["seed"]) for row in rows] != [0, 1, 2]:
                    raise RuntimeError(f"Incomplete seeds for {model}/{split}")
                pooled[label] = pool(
                    [one_per_chip(Path(row["run_dir"])) for row in rows],
                    OUTPUT / "pooled" / f"{split}_{model}.csv",
                )
            output = OUTPUT / "raw" / f"{index:02d}_{split}_{model_a}_vs_{model_b}.json"
            subprocess.run(
                [
                    sys.executable,
                    str(BOOTSTRAP),
                    "--model-a",
                    str(pooled["a"]),
                    "--model-b",
                    str(pooled["b"]),
                    "--label-a",
                    model_a,
                    "--label-b",
                    model_b,
                    "--cluster-field",
                    "key",
                    "--metric",
                    "iou1",
                    "--iterations",
                    "10000",
                    "--seed",
                    str(20260814 + index),
                    "--output",
                    str(output),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            payload = json.loads(output.read_text(encoding="utf-8"))
            payload["split"] = split
            payload["seed_handling"] = "counts pooled by chip across seeds 0/1/2"
            results.append(payload)
            index += 1

    for split in registry["splits"]:
        members = [row for row in results if row["split"] == split]
        adjusted = holm([row["paired_randomization_p_two_sided"] for row in members])
        for row, value in zip(members, adjusted, strict=True):
            row["holm_adjusted_p_within_split"] = value

    OUTPUT.mkdir(parents=True, exist_ok=True)
    fields = [
        "split",
        "label_a",
        "label_b",
        "n_clusters",
        "observed_difference",
        "bootstrap_mean_difference",
        "bootstrap_95_ci",
        "bootstrap_probability_a_gt_b",
        "paired_randomization_p_two_sided",
        "holm_adjusted_p_within_split",
        "seed_handling",
    ]
    with (OUTPUT / "paired_chip_comparisons.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    lines = [
        "# Selected matched held-out paired chip bootstrap",
        "",
        "Training-seed variability is reported separately as mean and SD. Here, per-chip "
        "confusion counts are pooled over seeds 0/1/2 before paired chip resampling.",
        "",
        "| Split | A - B | IoU difference | 95% CI | Holm p |",
        "|---|---|---:|---:|---:|",
    ]
    for row in results:
        ci = row["bootstrap_95_ci"]
        lines.append(
            f"| {row['split']} | {row['label_a']} - {row['label_b']} "
            f"| {row['observed_difference']:.6f} | [{ci[0]:.6f}, {ci[1]:.6f}] "
            f"| {row['holm_adjusted_p_within_split']:.6g} |"
        )
    (OUTPUT / "PAIRED_CHIP_BOOTSTRAP_SUMMARY.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    (OUTPUT / "RUN_COMPLETE").write_text("complete\n", encoding="utf-8")


if __name__ == "__main__":
    main()
