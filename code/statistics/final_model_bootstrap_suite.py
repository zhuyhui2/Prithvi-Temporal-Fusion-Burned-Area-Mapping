#!/usr/bin/env python3
"""Freeze the final 3T candidate on validation and run preregistered paired tests."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path


PROJECT = Path("/mmfs1/home/jta90/code/prithvi-burn")
PAPER1 = PROJECT / "paper1"
EVALUATION = PAPER1 / "results/evaluation"
OUTPUT = PAPER1 / "results/statistics/final_model_selection_20260813"
BOOTSTRAP = PAPER1 / "code/statistics/paired_cluster_bootstrap.py"
SEEDS = (0, 1, 2)
FINAL_FAMILIES = (
    "prithvi_3t_dual_full_freeze",
    "prithvi_3t_dual_dnbr_freeze",
    "prithvi_3t_dual_full_last4",
)


def one(path: Path, pattern: str) -> Path:
    matches = sorted(path.glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {pattern!r} under {path}, found {matches}")
    return matches[0]


def validation_score(model: str, seed: int) -> float:
    path = one(EVALUATION / model / f"seed{seed}" / "calibration", "*_new804_val_summary.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload["metrics_micro"]
    return float(metrics["optimal_threshold_IoU_1_value"])


def selected_seed(model: str) -> tuple[int, dict[int, float]]:
    scores = {seed: validation_score(model, seed) for seed in SEEDS}
    return max(scores, key=lambda seed: (scores[seed], -seed)), scores


def per_chip(model: str, seed: int, dataset: str) -> Path:
    return one(EVALUATION / model / f"seed{seed}" / dataset, f"*_{dataset}_per_chip.csv")


def comparison_input(model: str, dataset: str, selections: dict[str, int]) -> tuple[str, Path]:
    if model == "published_official_burnscars":
        return model, one(EVALUATION / model / dataset, f"*_{dataset}_per_chip.csv")
    seed = selections[model]
    return f"{model}_seed{seed}", per_chip(model, seed, dataset)


def holm(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    adjusted = [0.0] * len(p_values)
    running = 0.0
    total = len(p_values)
    for rank, index in enumerate(order):
        value = min(1.0, (total - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def run_comparison(spec: dict, selections: dict[str, int], index: int) -> dict:
    model_a = spec["a"]
    model_b = spec["b"]
    dataset = spec["dataset"]
    label_a, path_a = comparison_input(model_a, dataset, selections)
    label_b, path_b = comparison_input(model_b, dataset, selections)
    output = OUTPUT / "raw" / f"{index:02d}_{dataset}_{model_a}_vs_{model_b}.json"
    command = [
        sys.executable,
        str(BOOTSTRAP),
        "--model-a", str(path_a),
        "--model-b", str(path_b),
        "--label-a", label_a,
        "--label-b", label_b,
        "--cluster-field", spec["cluster_field"],
        "--metric", spec["metric"],
        "--iterations", "10000",
        "--seed", str(20260813 + index),
        "--output", str(output),
    ]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    result = json.loads(output.read_text(encoding="utf-8"))
    result.update({"comparison_group": spec["group"], "dataset": dataset})
    return result


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    family_scores = {}
    selected_seeds = {}
    seed_scores = {}
    for model in FINAL_FAMILIES:
        seed, scores = selected_seed(model)
        selected_seeds[model] = seed
        seed_scores[model] = scores
        family_scores[model] = sum(scores.values()) / len(scores)
    final_model = max(FINAL_FAMILIES, key=lambda model: (family_scores[model], model))

    fixed_models = (
        "matched_official_recipe_single_t",
        "prithvi_single_t",
        "prithvi_chronological_3t",
        "prithvi_target_residual_2t",
        "prithvi_3t_physical_freeze_encoder",
    )
    for model in fixed_models:
        seed, scores = selected_seed(model)
        selected_seeds[model] = seed
        seed_scores[model] = scores

    # Use a stable alias so comparison definitions remain preregistered.
    selected_seeds["final_dual_3t"] = selected_seeds[final_model]
    evaluation_alias = EVALUATION / "final_dual_3t"
    if evaluation_alias.exists() or evaluation_alias.is_symlink():
        evaluation_alias.unlink()
    evaluation_alias.symlink_to(EVALUATION / final_model, target_is_directory=True)

    specs = [
        {"group": "local_iou", "dataset": "new804_test", "metric": "iou1", "cluster_field": "key", "a": "final_dual_3t", "b": "prithvi_target_residual_2t"},
        {"group": "local_iou", "dataset": "new804_test", "metric": "iou1", "cluster_field": "key", "a": "final_dual_3t", "b": "prithvi_chronological_3t"},
        {"group": "local_iou", "dataset": "new804_test", "metric": "iou1", "cluster_field": "key", "a": "final_dual_3t", "b": "matched_official_recipe_single_t"},
        {"group": "local_iou", "dataset": "new804_test", "metric": "iou1", "cluster_field": "key", "a": "final_dual_3t", "b": "prithvi_single_t"},
        {"group": "local_iou", "dataset": "new804_test", "metric": "iou1", "cluster_field": "key", "a": "prithvi_3t_physical_freeze_encoder", "b": "prithvi_chronological_3t"},
        {"group": "local_iou", "dataset": "new804_test", "metric": "iou1", "cluster_field": "key", "a": "prithvi_target_residual_2t", "b": "prithvi_single_t"},
        {"group": "impactmesh_iou", "dataset": "impactmesh_pilot50", "metric": "iou1", "cluster_field": "event_id", "a": "final_dual_3t", "b": "prithvi_target_residual_2t"},
        {"group": "impactmesh_iou", "dataset": "impactmesh_pilot50", "metric": "iou1", "cluster_field": "event_id", "a": "final_dual_3t", "b": "matched_official_recipe_single_t"},
        {"group": "impactmesh_iou", "dataset": "impactmesh_pilot50", "metric": "iou1", "cluster_field": "event_id", "a": "prithvi_target_residual_2t", "b": "matched_official_recipe_single_t"},
        {"group": "impactmesh_iou", "dataset": "impactmesh_pilot50", "metric": "iou1", "cluster_field": "event_id", "a": "final_dual_3t", "b": "published_official_burnscars"},
        {"group": "impactmesh_iou", "dataset": "impactmesh_pilot50", "metric": "iou1", "cluster_field": "event_id", "a": "prithvi_target_residual_2t", "b": "published_official_burnscars"},
        {"group": "negative_fpr", "dataset": "agriculture_harvest_negative", "metric": "fpr", "cluster_field": "key", "a": "final_dual_3t", "b": "matched_official_recipe_single_t"},
        {"group": "negative_fpr", "dataset": "hls_nonburn_stress", "metric": "fpr", "cluster_field": "key", "a": "final_dual_3t", "b": "matched_official_recipe_single_t"},
        {"group": "negative_fpr", "dataset": "agriculture_harvest_negative", "metric": "fpr", "cluster_field": "key", "a": "final_dual_3t", "b": "published_official_burnscars"},
        {"group": "negative_fpr", "dataset": "hls_nonburn_stress", "metric": "fpr", "cluster_field": "key", "a": "final_dual_3t", "b": "published_official_burnscars"},
    ]
    results = [run_comparison(spec, selected_seeds, index) for index, spec in enumerate(specs)]
    for group in sorted({row["comparison_group"] for row in results}):
        members = [row for row in results if row["comparison_group"] == group]
        adjusted = holm([row["paired_randomization_p_two_sided"] for row in members])
        for row, value in zip(members, adjusted, strict=True):
            row["holm_adjusted_p_within_group"] = value

    selection = {
        "selection_source": "new804 validation only",
        "family_criterion": "highest mean validation optimal IoU_1 across seeds 0/1/2",
        "seed_criterion": "highest validation optimal IoU_1 within selected family/model",
        "final_dual_3t": final_model,
        "final_dual_3t_seed": selected_seeds[final_model],
        "family_mean_validation_iou": family_scores,
        "per_seed_validation_iou": {
            model: {str(seed): score for seed, score in scores.items()}
            for model, scores in seed_scores.items()
        },
        "selected_seeds": {model: seed for model, seed in selected_seeds.items() if model != "final_dual_3t"},
    }
    (OUTPUT / "FINAL_3T_SELECTION.json").write_text(
        json.dumps(selection, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    fields = [
        "comparison_group", "dataset", "metric", "label_a", "label_b", "cluster_field",
        "n_clusters", "observed_difference", "bootstrap_mean_difference", "bootstrap_95_ci",
        "bootstrap_probability_a_gt_b", "paired_randomization_p_two_sided",
        "holm_adjusted_p_within_group",
    ]
    with (OUTPUT / "paired_comparisons.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    lines = [
        "# Final 3T selection and paired cluster statistics",
        "",
        f"Final dual-branch family: `{final_model}` seed `{selected_seeds[final_model]}`.",
        "Selection used new804 validation only.",
        "",
        "| Group | Dataset | A - B | Difference | 95% CI | Holm p |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in results:
        ci = row["bootstrap_95_ci"]
        lines.append(
            f"| {row['comparison_group']} | {row['dataset']} | {row['label_a']} - {row['label_b']} "
            f"| {row['observed_difference']:.6f} | [{ci[0]:.6f}, {ci[1]:.6f}] "
            f"| {row['holm_adjusted_p_within_group']:.6g} |"
        )
    (OUTPUT / "PAIRED_BOOTSTRAP_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUTPUT / "RUN_COMPLETE").write_text("complete\n", encoding="utf-8")
    print(json.dumps(selection, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
