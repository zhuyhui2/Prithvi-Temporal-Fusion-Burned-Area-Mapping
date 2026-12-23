#!/usr/bin/env python3
"""Compute official-reference paired comparisons used by Paper 1 Figures 4 and 5.

Figure 4 uses the leakage-free matched official-recipe model as its reference.
Figure 5 uses the published official BurnScars checkpoint because ImpactMesh-v2
is an independent external cohort. Positive differences always favor the model
listed in ``model`` over the protocol-appropriate official reference.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PAPER1 = Path(__file__).resolve().parents[2]
FINAL_RESULTS = PAPER1 / "FINAL_RESULTS"
MASTER = FINAL_RESULTS / "01_MASTER_RESULTS/PAPER1_ALL_29_MODELS_MASTER_RESULTS.csv"
HELDOUT_ROOTS = (
    PAPER1 / "runs/heldout/selected_main_v1",
    PAPER1 / "runs/heldout/utae_full_physical_v1",
)
IMPACT_ROOT = PAPER1 / "results/external/impactmesh_hls30m_matched_v2"
DEFAULT_OUTPUT = PAPER1 / "results/statistics/official_reference_figure_comparisons_20260923"

SEEDS = (0, 1, 2)
SPLITS = ("year2018", "year2019", "year2020", "year2021", "utmT11", "utmT12")
COUNT_FIELDS = ("tp", "fp", "fn", "tn")

MATCHED_OFFICIAL = "matched_official_recipe_single_t"
PUBLISHED_OFFICIAL = "published_official_burnscars"

HELDOUT_MODELS = (
    "prithvi_single_t",
    "prithvi_plain_pre_2t",
    "prithvi_chronological_3t",
    "utae_3t_full_physical",
    "prithvi_target_residual_2t",
    "prithvi_bidirectional_target_residual_3t",
    "prithvi_3t_physical_freeze_encoder",
    "prithvi_3t_dual_dnbr_freeze",
)

IMPACT_MODELS = (
    MATCHED_OFFICIAL,
    "prithvi_single_t",
    "prithvi_chronological_3t",
    "utae_3t_full_physical",
    "prithvi_target_residual_2t",
    "prithvi_bidirectional_target_residual_3t",
    "prithvi_3t_physical_freeze_encoder",
    "prithvi_3t_dual_dnbr_freeze",
)

DISPLAY = {
    PUBLISHED_OFFICIAL: "Published official",
    MATCHED_OFFICIAL: "Matched official",
    "prithvi_single_t": "Prithvi Single-T",
    "prithvi_plain_pre_2t": "Plain Pre-2T",
    "prithvi_chronological_3t": "Chronological 3T",
    "prithvi_target_residual_2t": "Target-Residual 2T",
    "prithvi_bidirectional_target_residual_3t": "Bidir. Target-Residual 3T",
    "prithvi_3t_physical_freeze_encoder": "Physical Freeze 3T",
    "prithvi_3t_dual_dnbr_freeze": "Dual-Branch dNBR 3T",
    "utae_3t_full_physical": "U-TAE Full Physical",
}


def one(paths: Iterable[Path], description: str) -> Path:
    matches = sorted(set(paths))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {description}; found {len(matches)}: {matches[:8]}")
    return matches[0]


def heldout_path(model: str, seed: int, split: str) -> Path:
    pattern = f"**/{split}/{model}_seed{seed}/evaluation/test/*_per_chip.csv"
    return one(
        (path for root in HELDOUT_ROOTS for path in root.glob(pattern)),
        f"{model}/seed{seed}/{split} held-out per-chip file",
    )


def impact_path(model: str, seed: int) -> Path:
    return one(
        (IMPACT_ROOT / model / f"seed{seed}").glob("*_per_chip.csv"),
        f"{model}/seed{seed} ImpactMesh-v2 per-chip file",
    )


def load_counts(path: Path, cluster_field: str) -> tuple[list[str], np.ndarray]:
    grouped: dict[str, np.ndarray] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        recover_event_id = cluster_field == "event_id" and cluster_field not in fieldnames and "key" in fieldnames
        if cluster_field not in fieldnames and not recover_event_id:
            raise RuntimeError(f"Missing {cluster_field!r} in {path}")
        for row in reader:
            if recover_event_id:
                match = re.match(r"^(EMSR\d+)_", row["key"].strip())
                if match is None:
                    raise RuntimeError(f"Cannot recover event_id from key {row['key']!r} in {path}")
                key = match.group(1)
            else:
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
        raise RuntimeError(f"Paired key mismatch between {path_a} and {path_b}")
    return keys_a, counts_a, counts_b


def iou(counts: np.ndarray) -> np.ndarray:
    tp, fp, fn = (counts[..., index] for index in range(3))
    denominator = tp + fp + fn
    return np.divide(tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator > 0)


def summarize(observed: float, bootstrap: np.ndarray, null: np.ndarray, iterations: int) -> dict[str, object]:
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    p_value = (np.count_nonzero(np.abs(null) >= abs(observed)) + 1) / (iterations + 1)
    return {
        "observed_difference": float(observed),
        "bootstrap_mean_difference": float(np.mean(bootstrap)),
        "bootstrap_95_ci": [float(low), float(high)],
        "ci_low": float(low),
        "ci_high": float(high),
        "probability_model_better": float(np.mean(bootstrap > 0)),
        "paired_randomization_p_two_sided": float(p_value),
        "iterations": iterations,
    }


def heldout_comparison(model: str, iterations: int, rng: np.random.Generator) -> dict[str, object]:
    split_bootstrap: list[np.ndarray] = []
    split_null: list[np.ndarray] = []
    split_observed: list[float] = []

    for split in SPLITS:
        seed_counts = []
        expected_keys: list[str] | None = None
        for seed in SEEDS:
            keys, counts_model, counts_reference = aligned_counts(
                heldout_path(model, seed, split),
                heldout_path(MATCHED_OFFICIAL, seed, split),
                "key",
            )
            if expected_keys is None:
                expected_keys = keys
            elif keys != expected_keys:
                raise RuntimeError(f"Held-out seed key mismatch for {model}/{split}/seed{seed}")
            seed_counts.append((counts_model, counts_reference))

        assert expected_keys is not None
        n_chips = len(expected_keys)
        indices = rng.integers(0, n_chips, size=(iterations, n_chips))
        swaps = rng.integers(0, 2, size=(iterations, n_chips), dtype=np.int8).astype(bool)
        bootstrap = np.zeros(iterations, dtype=float)
        null = np.zeros(iterations, dtype=float)
        observed_by_seed = []

        for counts_model, counts_reference in seed_counts:
            observed_by_seed.append(
                float(iou(counts_model.sum(axis=0)) - iou(counts_reference.sum(axis=0)))
            )
            bootstrap += iou(counts_model[indices].sum(axis=1)) - iou(counts_reference[indices].sum(axis=1))
            null_model = np.where(swaps[..., None], counts_reference[None], counts_model[None]).sum(axis=1)
            null_reference = np.where(swaps[..., None], counts_model[None], counts_reference[None]).sum(axis=1)
            null += iou(null_model) - iou(null_reference)

        split_bootstrap.append(bootstrap / len(SEEDS))
        split_null.append(null / len(SEEDS))
        split_observed.append(float(np.mean(observed_by_seed)))

    result = summarize(
        float(np.mean(split_observed)),
        np.mean(np.stack(split_bootstrap), axis=0),
        np.mean(np.stack(split_null), axis=0),
        iterations,
    )
    result.update(
        {
            "protocol": "matched_heldout_six_split",
            "reference_model": MATCHED_OFFICIAL,
            "reference_display": DISPLAY[MATCHED_OFFICIAL],
            "model": model,
            "display_name": DISPLAY[model],
            "metric": "IoU_1 model-minus-reference, percentage-point scale in figure",
            "n_splits": len(SPLITS),
            "observed_difference_by_split": split_observed,
            "seed_handling": "mean paired effect over fixed seeds 0/1/2",
            "split_weighting": "six splits equally weighted",
        }
    )
    return result


def impact_comparison(
    model: str,
    model_seed: int,
    reference_seed: int,
    iterations: int,
    rng: np.random.Generator,
) -> dict[str, object]:
    keys, counts_model, counts_reference = aligned_counts(
        impact_path(model, model_seed),
        impact_path(PUBLISHED_OFFICIAL, reference_seed),
        "event_id",
    )
    observed = float(iou(counts_model.sum(axis=0)) - iou(counts_reference.sum(axis=0)))
    indices = rng.integers(0, len(keys), size=(iterations, len(keys)))
    bootstrap = iou(counts_model[indices].sum(axis=1)) - iou(counts_reference[indices].sum(axis=1))
    swaps = rng.integers(0, 2, size=(iterations, len(keys)), dtype=np.int8).astype(bool)
    null_model = np.where(swaps[..., None], counts_reference[None], counts_model[None]).sum(axis=1)
    null_reference = np.where(swaps[..., None], counts_model[None], counts_reference[None]).sum(axis=1)
    result = summarize(observed, bootstrap, iou(null_model) - iou(null_reference), iterations)
    result.update(
        {
            "protocol": "impactmesh_v2_event_clustered",
            "reference_model": PUBLISHED_OFFICIAL,
            "reference_display": DISPLAY[PUBLISHED_OFFICIAL],
            "model": model,
            "display_name": DISPLAY[model],
            "metric": "pixel-micro IoU_1 model-minus-reference, EMSR-event clustered",
            "n_events": len(keys),
            "model_seed": model_seed,
            "reference_seed": reference_seed,
            "seed_handling": "representative checkpoint selected on new729 validation",
            "cluster_weighting": "EMSR events resampled as paired clusters",
        }
    )
    return result


def holm(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def write_rows(rows: list[dict[str, object]], path: Path) -> None:
    adjusted = holm([float(row["paired_randomization_p_two_sided"]) for row in rows])
    for row, value in zip(rows, adjusted, strict=True):
        row["holm_adjusted_p"] = value
    pd.DataFrame(rows).sort_values("observed_difference", ascending=False).to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260923)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    master = pd.read_csv(MASTER).set_index("model")
    representative_seeds = {
        model: int(master.loc[model, "impactmesh_v2_seed"])
        for model in set(IMPACT_MODELS + (PUBLISHED_OFFICIAL,))
    }

    heldout_rows = [
        heldout_comparison(model, args.iterations, np.random.default_rng(args.seed + index))
        for index, model in enumerate(HELDOUT_MODELS)
    ]
    impact_rows = [
        impact_comparison(
            model,
            representative_seeds[model],
            representative_seeds[PUBLISHED_OFFICIAL],
            args.iterations,
            np.random.default_rng(args.seed + 100 + index),
        )
        for index, model in enumerate(IMPACT_MODELS)
    ]

    write_rows(heldout_rows, args.output / "paired_bootstrap_heldout_all_vs_matched_official.csv")
    write_rows(impact_rows, args.output / "paired_bootstrap_impactmesh_all_vs_published_official.csv")

    metadata = {
        "iterations": args.iterations,
        "random_seed": args.seed,
        "heldout_reference": MATCHED_OFFICIAL,
        "impactmesh_reference": PUBLISHED_OFFICIAL,
        "heldout_models": list(HELDOUT_MODELS),
        "impactmesh_models": list(IMPACT_MODELS),
    }
    (args.output / "RUN_METADATA.txt").write_text(repr(metadata) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
