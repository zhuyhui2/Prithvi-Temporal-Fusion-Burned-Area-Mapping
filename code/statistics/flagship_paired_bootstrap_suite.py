#!/usr/bin/env python3
"""Run the final flagship-centered paired bootstrap suite for Paper 1.

The primary estimand is always a benefit of the flagship model:

* IoU benefit = IoU(flagship) - IoU(comparator)
* FPR reduction = FPR(comparator) - FPR(flagship)

Positive values therefore always favor the flagship model. Local and external
analyses use validation-selected checkpoints. Matched held-out analyses average
over three fixed training seeds and six equally weighted held-out splits.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np


PROJECT = Path("/mmfs1/home/jta90/code/prithvi-burn")
PAPER1 = PROJECT / "paper1"
EVALUATION = PAPER1 / "results/evaluation"
IMPACT = PAPER1 / "results/external/impactmesh_hls30m_matched_v2"
HELDOUT = PAPER1 / "runs/heldout/selected_main_v1"
DEFAULT_OUTPUT = PAPER1 / "results/statistics/flagship_paired_bootstrap_20260823"
SELECTION = PAPER1 / "results/statistics/final_model_selection_20260813/FINAL_3T_SELECTION.json"

FLAGSHIP = "prithvi_3t_physical_freeze_encoder"
SEEDS = (0, 1, 2)
SPLITS = ("year2018", "year2019", "year2020", "year2021", "utmT11", "utmT12")
COUNT_FIELDS = ("tp", "fp", "fn", "tn")

DISPLAY = {
    FLAGSHIP: "3T Physical Freeze-Encoder",
    "prithvi_single_t": "Prithvi Single-T",
    "matched_official_recipe_single_t": "Matched official-recipe Single-T",
    "published_official_burnscars": "Published official BurnScars",
    "prithvi_chronological_3t": "Chronological 3T",
    "prithvi_target_residual_2t": "Target-Residual 2T",
    "prithvi_3t_dual_dnbr_freeze": "Dual-Branch dNBR 3T",
    "prithvi_bidirectional_target_residual_3t": "Bidirectional Target-Residual 3T",
}

LOCAL_COMPARATORS = (
    "prithvi_single_t",
    "matched_official_recipe_single_t",
    "prithvi_chronological_3t",
    "prithvi_target_residual_2t",
)
HELDOUT_COMPARATORS = (
    "prithvi_single_t",
    "matched_official_recipe_single_t",
    "prithvi_target_residual_2t",
    "prithvi_3t_dual_dnbr_freeze",
)
IMPACT_COMPARATORS = (
    "prithvi_single_t",
    "matched_official_recipe_single_t",
    "published_official_burnscars",
    "prithvi_bidirectional_target_residual_3t",
)
NEGATIVE_COMPARATORS = (
    "prithvi_single_t",
    "published_official_burnscars",
)


def one(paths: Iterable[Path], description: str) -> Path:
    matches = sorted(set(paths))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {description}; found {len(matches)}: {matches[:8]}")
    return matches[0]


def selected_seeds() -> dict[str, int]:
    payload = json.loads(SELECTION.read_text(encoding="utf-8"))
    seeds = {key: int(value) for key, value in payload["selected_seeds"].items()}
    seeds["published_official_burnscars"] = 0
    required = set(LOCAL_COMPARATORS + IMPACT_COMPARATORS + NEGATIVE_COMPARATORS + (FLAGSHIP,))
    for model in sorted(required - set(seeds)):
        scores = {}
        for seed in SEEDS:
            summary = one(
                (EVALUATION / model / f"seed{seed}" / "calibration").glob("*_summary.json"),
                f"{model}/seed{seed} validation summary",
            )
            metrics = json.loads(summary.read_text(encoding="utf-8"))["metrics_micro"]
            scores[seed] = float(metrics["optimal_threshold_IoU_1_value"])
        seeds[model] = max(scores, key=lambda seed: (scores[seed], -seed))
    return seeds


def evaluation_path(model: str, seed: int, dataset: str) -> Path:
    if model == "published_official_burnscars":
        folder = EVALUATION / model / dataset
    else:
        folder = EVALUATION / model / f"seed{seed}" / dataset
    return one(folder.glob("*_per_chip.csv"), f"{model}/{dataset} per-chip file")


def impact_path(model: str, seed: int) -> Path:
    folder = IMPACT / model / f"seed{seed}"
    return one(folder.glob("*_per_chip.csv"), f"{model} ImpactMesh-v2 per-chip file")


def heldout_path(model: str, seed: int, split: str) -> Path:
    pattern = f"**/{split}/{model}_seed{seed}/evaluation/test/*_per_chip.csv"
    return one(HELDOUT.glob(pattern), f"{model}/seed{seed}/{split} held-out per-chip file")


def load_counts(path: Path, cluster_field: str) -> tuple[list[str], np.ndarray]:
    grouped: dict[str, np.ndarray] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if cluster_field not in (reader.fieldnames or []):
            raise RuntimeError(f"Missing cluster field {cluster_field!r} in {path}")
        for row in reader:
            key = row[cluster_field].strip()
            if not key:
                raise RuntimeError(f"Empty {cluster_field!r} in {path}")
            counts = np.asarray([int(row[field]) for field in COUNT_FIELDS], dtype=np.int64)
            grouped[key] = grouped.get(key, np.zeros(4, dtype=np.int64)) + counts
    if not grouped:
        raise RuntimeError(f"No rows in {path}")
    keys = sorted(grouped)
    return keys, np.stack([grouped[key] for key in keys])


def aligned_counts(path_a: Path, path_b: Path, cluster_field: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    keys_a, counts_a = load_counts(path_a, cluster_field)
    keys_b, counts_b = load_counts(path_b, cluster_field)
    if keys_a != keys_b:
        only_a = sorted(set(keys_a) - set(keys_b))[:5]
        only_b = sorted(set(keys_b) - set(keys_a))[:5]
        raise RuntimeError(f"Paired key mismatch: only_a={only_a}, only_b={only_b}")
    return keys_a, counts_a, counts_b


def metric(counts: np.ndarray, name: str) -> np.ndarray:
    tp, fp, fn, tn = (counts[..., index] for index in range(4))
    if name == "iou1":
        denominator = tp + fp + fn
        return np.divide(tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator > 0)
    if name == "fpr":
        denominator = fp + tn
        return np.divide(fp, denominator, out=np.zeros_like(fp, dtype=float), where=denominator > 0)
    raise ValueError(name)


def benefit(metric_a: np.ndarray, metric_b: np.ndarray, metric_name: str) -> np.ndarray:
    if metric_name == "iou1":
        return metric_a - metric_b
    if metric_name == "fpr":
        return metric_b - metric_a
    raise ValueError(metric_name)


def summarize_distribution(
    *,
    observed: float,
    bootstrap: np.ndarray,
    null: np.ndarray,
    iterations: int,
) -> dict[str, float | list[float]]:
    ci_low, ci_high = np.quantile(bootstrap, [0.025, 0.975])
    p_value = (np.count_nonzero(np.abs(null) >= abs(observed)) + 1) / (iterations + 1)
    return {
        "observed_benefit": float(observed),
        "bootstrap_mean_benefit": float(np.mean(bootstrap)),
        "bootstrap_95_ci": [float(ci_low), float(ci_high)],
        "bootstrap_probability_flagship_better": float(np.mean(bootstrap > 0)),
        "paired_randomization_p_two_sided": float(p_value),
    }


def paired_micro(
    path_a: Path,
    path_b: Path,
    *,
    cluster_field: str,
    metric_name: str,
    iterations: int,
    rng: np.random.Generator,
) -> tuple[dict, list[str]]:
    keys, counts_a, counts_b = aligned_counts(path_a, path_b, cluster_field)
    observed = float(
        benefit(metric(counts_a.sum(axis=0), metric_name), metric(counts_b.sum(axis=0), metric_name), metric_name)
    )
    indices = rng.integers(0, len(keys), size=(iterations, len(keys)))
    sampled_a = counts_a[indices].sum(axis=1)
    sampled_b = counts_b[indices].sum(axis=1)
    bootstrap = benefit(metric(sampled_a, metric_name), metric(sampled_b, metric_name), metric_name)
    swaps = rng.integers(0, 2, size=(iterations, len(keys)), dtype=np.int8).astype(bool)
    null_a = np.where(swaps[..., None], counts_b[None], counts_a[None]).sum(axis=1)
    null_b = np.where(swaps[..., None], counts_a[None], counts_b[None]).sum(axis=1)
    null = benefit(metric(null_a, metric_name), metric(null_b, metric_name), metric_name)
    return summarize_distribution(observed=observed, bootstrap=bootstrap, null=null, iterations=iterations), keys


def paired_event_macro(
    path_a: Path,
    path_b: Path,
    *,
    iterations: int,
    rng: np.random.Generator,
) -> dict:
    keys, counts_a, counts_b = aligned_counts(path_a, path_b, "event_id")
    event_a = metric(counts_a, "iou1")
    event_b = metric(counts_b, "iou1")
    observed = float(np.mean(event_a - event_b))
    indices = rng.integers(0, len(keys), size=(iterations, len(keys)))
    bootstrap = np.mean(event_a[indices] - event_b[indices], axis=1)
    swaps = rng.integers(0, 2, size=(iterations, len(keys)), dtype=np.int8).astype(bool)
    null = np.mean(np.where(swaps, event_b - event_a, event_a - event_b), axis=1)
    return summarize_distribution(observed=observed, bootstrap=bootstrap, null=null, iterations=iterations)


def heldout_distribution(
    comparator: str,
    splits: tuple[str, ...],
    *,
    iterations: int,
    rng: np.random.Generator,
) -> tuple[dict, dict[str, dict]]:
    split_bootstrap = []
    split_null = []
    split_observed = []
    per_split: dict[str, dict] = {}
    for split in splits:
        seed_counts = []
        expected_keys: list[str] | None = None
        for seed in SEEDS:
            keys, counts_a, counts_b = aligned_counts(
                heldout_path(FLAGSHIP, seed, split),
                heldout_path(comparator, seed, split),
                "key",
            )
            if expected_keys is None:
                expected_keys = keys
            elif keys != expected_keys:
                raise RuntimeError(f"Held-out seed key mismatch for {comparator}/{split}/seed{seed}")
            seed_counts.append((counts_a, counts_b))
        assert expected_keys is not None
        n_keys = len(expected_keys)
        indices = rng.integers(0, n_keys, size=(iterations, n_keys))
        swaps = rng.integers(0, 2, size=(iterations, n_keys), dtype=np.int8).astype(bool)
        boot = np.zeros(iterations, dtype=float)
        null = np.zeros(iterations, dtype=float)
        observed_by_seed = []
        for counts_a, counts_b in seed_counts:
            observed_by_seed.append(float(metric(counts_a.sum(axis=0), "iou1") - metric(counts_b.sum(axis=0), "iou1")))
            boot += metric(counts_a[indices].sum(axis=1), "iou1") - metric(counts_b[indices].sum(axis=1), "iou1")
            null_a = np.where(swaps[..., None], counts_b[None], counts_a[None]).sum(axis=1)
            null_b = np.where(swaps[..., None], counts_a[None], counts_b[None]).sum(axis=1)
            null += metric(null_a, "iou1") - metric(null_b, "iou1")
        boot /= len(SEEDS)
        null /= len(SEEDS)
        observed = float(np.mean(observed_by_seed))
        summary = summarize_distribution(observed=observed, bootstrap=boot, null=null, iterations=iterations)
        summary.update({"n_clusters": n_keys, "observed_benefit_by_seed": observed_by_seed})
        per_split[split] = summary
        split_bootstrap.append(boot)
        split_null.append(null)
        split_observed.append(observed)
    overall_bootstrap = np.mean(np.stack(split_bootstrap), axis=0)
    overall_null = np.mean(np.stack(split_null), axis=0)
    overall_observed = float(np.mean(split_observed))
    overall = summarize_distribution(
        observed=overall_observed,
        bootstrap=overall_bootstrap,
        null=overall_null,
        iterations=iterations,
    )
    overall.update({"n_splits": len(splits), "observed_benefit_by_split": split_observed})
    return overall, per_split


def holm(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    adjusted = [0.0] * len(p_values)
    running = 0.0
    total = len(p_values)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (total - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def apply_holm(rows: list[dict], family: str) -> None:
    members = [row for row in rows if row["holm_family"] == family]
    adjusted = holm([float(row["paired_randomization_p_two_sided"]) for row in members])
    for row, value in zip(members, adjusted, strict=True):
        row["holm_adjusted_p"] = value


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def register_input(registry: dict[str, str], path: Path) -> None:
    registry[str(path.resolve())] = file_sha256(path)


def row_base(protocol: str, comparator: str, metric_name: str, family: str, role: str = "primary") -> dict:
    return {
        "protocol": protocol,
        "flagship_model": FLAGSHIP,
        "flagship_display": DISPLAY[FLAGSHIP],
        "comparator_model": comparator,
        "comparator_display": DISPLAY[comparator],
        "metric": metric_name,
        "benefit_definition": (
            "IoU(flagship) - IoU(comparator)" if metric_name.startswith("iou1")
            else "FPR(comparator) - FPR(flagship)"
        ),
        "inference_role": role,
        "holm_family": family,
        "holm_adjusted_p": "",
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"No rows for {path}")
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def discover_inputs(seeds: dict[str, int]) -> list[Path]:
    paths: set[Path] = set()
    for comparator in LOCAL_COMPARATORS:
        paths.add(evaluation_path(FLAGSHIP, seeds[FLAGSHIP], "new804_test"))
        paths.add(evaluation_path(comparator, seeds[comparator], "new804_test"))
    for comparator in IMPACT_COMPARATORS:
        paths.add(impact_path(FLAGSHIP, seeds[FLAGSHIP]))
        paths.add(impact_path(comparator, seeds[comparator]))
    for dataset in ("agriculture_harvest_negative", "hls_nonburn_stress"):
        for comparator in NEGATIVE_COMPARATORS:
            paths.add(evaluation_path(FLAGSHIP, seeds[FLAGSHIP], dataset))
            paths.add(evaluation_path(comparator, seeds[comparator], dataset))
    for comparator in HELDOUT_COMPARATORS:
        for split in SPLITS:
            for seed in SEEDS:
                paths.add(heldout_path(FLAGSHIP, seed, split))
                paths.add(heldout_path(comparator, seed, split))
    return sorted(paths)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260823)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.iterations < 100:
        raise ValueError("Use at least 100 iterations")

    seeds = selected_seeds()
    input_paths = discover_inputs(seeds)
    registry: dict[str, str] = {}
    for path in input_paths:
        register_input(registry, path)
    preflight = {
        "status": "passed",
        "flagship": FLAGSHIP,
        "validation_selected_seeds": seeds,
        "n_input_files": len(input_paths),
        "splits": list(SPLITS),
        "inputs_sha256": registry,
    }
    if args.preflight_only:
        print(json.dumps(preflight, indent=2, sort_keys=True))
        return

    output = args.output_root
    output.mkdir(parents=True, exist_ok=True)
    (output / "INPUT_MANIFEST.json").write_text(
        json.dumps(preflight, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    rng = np.random.default_rng(args.seed)
    rows: list[dict] = []

    flagship_local = evaluation_path(FLAGSHIP, seeds[FLAGSHIP], "new804_test")
    for comparator in LOCAL_COMPARATORS:
        result, keys = paired_micro(
            flagship_local,
            evaluation_path(comparator, seeds[comparator], "new804_test"),
            cluster_field="key",
            metric_name="iou1",
            iterations=args.iterations,
            rng=rng,
        )
        row = row_base("local", comparator, "iou1_pixel_micro", "local_flagship")
        row.update(result)
        row.update({"n_clusters": len(keys), "flagship_seed": seeds[FLAGSHIP], "comparator_seed": seeds[comparator]})
        rows.append(row)

    flagship_impact = impact_path(FLAGSHIP, seeds[FLAGSHIP])
    for comparator in IMPACT_COMPARATORS:
        comparator_path = impact_path(comparator, seeds[comparator])
        micro, keys = paired_micro(
            flagship_impact,
            comparator_path,
            cluster_field="event_id",
            metric_name="iou1",
            iterations=args.iterations,
            rng=rng,
        )
        row = row_base("impactmesh_v2", comparator, "iou1_pixel_micro", "impactmesh_flagship")
        row.update(micro)
        row.update({"n_clusters": len(keys), "cluster_unit": "EMSR event", "flagship_seed": seeds[FLAGSHIP], "comparator_seed": seeds[comparator]})
        rows.append(row)
        macro = paired_event_macro(flagship_impact, comparator_path, iterations=args.iterations, rng=rng)
        macro_row = row_base("impactmesh_v2", comparator, "iou1_event_macro", "auxiliary_no_holm", "auxiliary")
        macro_row.update(macro)
        macro_row.update({"n_clusters": len(keys), "cluster_unit": "EMSR event", "flagship_seed": seeds[FLAGSHIP], "comparator_seed": seeds[comparator]})
        rows.append(macro_row)

    for dataset, protocol, family in (
        ("agriculture_harvest_negative", "agriculture_negative", "agriculture_flagship"),
        ("hls_nonburn_stress", "hls_nonburn_stress", "hls_stress_flagship"),
    ):
        flagship_path = evaluation_path(FLAGSHIP, seeds[FLAGSHIP], dataset)
        for comparator in NEGATIVE_COMPARATORS:
            result, keys = paired_micro(
                flagship_path,
                evaluation_path(comparator, seeds[comparator], dataset),
                cluster_field="key",
                metric_name="fpr",
                iterations=args.iterations,
                rng=rng,
            )
            row = row_base(protocol, comparator, "fpr_reduction", family)
            row.update(result)
            row.update({"n_clusters": len(keys), "flagship_seed": seeds[FLAGSHIP], "comparator_seed": seeds[comparator]})
            rows.append(row)

    heldout_split_rows: list[dict] = []
    heldout_overall_rows: list[dict] = []
    for comparator in HELDOUT_COMPARATORS:
        overall, per_split = heldout_distribution(comparator, SPLITS, iterations=args.iterations, rng=rng)
        overall_row = row_base("heldout_overall_macro", comparator, "iou1_split_macro", "heldout_overall_flagship")
        overall_row.update(overall)
        overall_row.update({"seed_handling": "mean effect over fixed seeds 0/1/2", "split_weighting": "six splits equally weighted"})
        heldout_overall_rows.append(overall_row)
        for split, result in per_split.items():
            split_row = row_base("heldout_by_split", comparator, "iou1_seed_macro", "heldout_all_24_split_tests", "secondary")
            split_row.update(result)
            split_row.update({"split": split, "seed_handling": "mean effect over fixed seeds 0/1/2"})
            heldout_split_rows.append(split_row)

    rows.extend(heldout_overall_rows)
    rows.extend(heldout_split_rows)
    for family in (
        "local_flagship",
        "impactmesh_flagship",
        "agriculture_flagship",
        "hls_stress_flagship",
        "heldout_overall_flagship",
        "heldout_all_24_split_tests",
    ):
        apply_holm(rows, family)

    write_csv(output / "flagship_paired_bootstrap_all.csv", rows)
    write_csv(output / "paired_bootstrap_local.csv", [row for row in rows if row["protocol"] == "local"])
    write_csv(output / "paired_bootstrap_heldout_overall_macro.csv", heldout_overall_rows)
    write_csv(output / "paired_bootstrap_heldout_by_split.csv", heldout_split_rows)
    write_csv(output / "paired_bootstrap_impactmesh_v2.csv", [row for row in rows if row["protocol"] == "impactmesh_v2"])
    write_csv(output / "paired_bootstrap_negative_external.csv", [row for row in rows if row["protocol"] in {"agriculture_negative", "hls_nonburn_stress"}])

    primary = [row for row in rows if row["inference_role"] == "primary"]
    lines = [
        "# Paper 1 flagship paired bootstrap",
        "",
        f"Flagship: **{DISPLAY[FLAGSHIP]}** (`{FLAGSHIP}`, validation-selected seed {seeds[FLAGSHIP]} where applicable).",
        "",
        "Positive benefit always favors the flagship. ImpactMesh event-macro rows are auxiliary; held-out primary inference uses the equal-weight six-split macro.",
        "",
        "| Protocol | Comparator | Metric | Benefit | 95% CI | Holm p |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in primary:
        ci = row["bootstrap_95_ci"]
        holm_value = row.get("holm_adjusted_p", "")
        holm_text = f"{float(holm_value):.6g}" if holm_value != "" else "NA"
        lines.append(
            f"| {row['protocol']} | {row['comparator_display']} | {row['metric']} "
            f"| {float(row['observed_benefit']):.6f} | [{float(ci[0]):.6f}, {float(ci[1]):.6f}] | {holm_text} |"
        )
    (output / "FLAGSHIP_PAIRED_BOOTSTRAP_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    run_metadata = {
        "status": "complete",
        "iterations": args.iterations,
        "random_seed": args.seed,
        "flagship": FLAGSHIP,
        "positive_benefit_always_favors_flagship": True,
        "seed_inference_boundary": "Chip/event sampling uncertainty conditional on fixed trained seeds; training-seed variability is reported separately.",
    }
    (output / "RUN_METADATA.json").write_text(json.dumps(run_metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "RUN_COMPLETE").write_text("complete\n", encoding="utf-8")
    print(json.dumps(run_metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
