#!/usr/bin/env python3
"""Generate filtered matched held-out splits and the complete Paper 1 matrix."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import rasterio


PROJECT = Path("/mmfs1/home/jta90/code/prithvi-burn")
PAPER1 = PROJECT / "paper1"
DATA_ROOT = PAPER1 / "data/new804_pre60_post60_cov95_cap180_v1"
SOURCE_SPLITS = (
    PROJECT
    / "hls_burn_scars_sampledata/hls_burn_scars/temporalSamples/external_splits_new804_20260610"
)
OUTPUT_SPLITS = PAPER1 / "data/splits/heldout"
CONFIGS = PAPER1 / "configs/local_matrix"
MANIFESTS = PAPER1 / "data/manifests"
SPLITS = {
    "year2018": "year_holdout_2018",
    "year2019": "year_holdout_2019",
    "year2020": "year_holdout_2020",
    "year2021": "year_holdout_2021",
    "utmT11": "utm_zone_holdout_T11",
    "utmT12": "utm_zone_holdout_T12",
}
MIN_HELDOUT_ROLE_RETENTION = 0.50

BASE_MODELS = (
    ("standard", "matched_official_recipe_single_t"),
    ("standard", "prithvi_single_t"),
    ("standard", "prithvi_plain_pre_2t"),
    ("standard", "prithvi_plain_post_2t"),
    ("standard", "prithvi_chronological_3t"),
    ("utae", "utae_single_t"),
    ("utae", "utae_pre_2t"),
    ("utae", "utae_post_2t"),
    ("utae", "utae_chronological_3t"),
)


def keys(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def metadata_mask_map() -> dict[str, Path]:
    with (DATA_ROOT / "TLmeta_sample_metadata.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        row["key"]: DATA_ROOT
        / "Samples"
        / row["merged_file"].replace("_merged.tif", ".mask.tif")
        for row in rows
    }


def per_key_label_counts(masks: dict[str, Path]) -> dict[str, dict[str, int]]:
    """Read each 512-pixel mask once, then reuse counts across six split schemes."""

    result = {}
    for key, path in masks.items():
        with rasterio.open(path) as src:
            label = src.read(1)
        result[key] = {
            "burned": int(np.count_nonzero(label == 1)),
            "unburned": int(np.count_nonzero(label == 0)),
            "ignored": int(np.count_nonzero(label < 0)),
        }
    return result


def label_counts(sample_keys: list[str], counts: dict[str, dict[str, int]]) -> dict[str, int]:
    return {
        label: sum(counts[key][label] for key in sample_keys)
        for label in ("burned", "unburned", "ignored")
    }


def filter_splits() -> dict:
    valid = set(keys(DATA_ROOT / "splits/train.txt")) | set(keys(DATA_ROOT / "splits/val.txt")) | set(
        keys(DATA_ROOT / "splits/test.txt")
    )
    masks = metadata_mask_map()
    if set(masks) != valid:
        raise RuntimeError("Frozen metadata does not exactly match the valid sample keys")
    mask_counts = per_key_label_counts(masks)
    summary = {}
    for name, source_name in SPLITS.items():
        source = SOURCE_SPLITS / source_name
        destination = OUTPUT_SPLITS / name
        destination.mkdir(parents=True, exist_ok=True)
        roles = {}
        union: set[str] = set()
        for role in ("train", "val", "test"):
            original = keys(source / f"{role}.txt")
            filtered = [key for key in original if key in valid]
            if not filtered or len(filtered) != len(set(filtered)):
                raise RuntimeError(f"Invalid filtered {name}/{role}: n={len(filtered)}")
            if union & set(filtered):
                raise RuntimeError(f"Filtered held-out roles overlap for {name}/{role}")
            union.update(filtered)
            (destination / f"{role}.txt").write_text(
                "".join(f"{key}\n" for key in filtered), encoding="utf-8"
            )
            counts = label_counts(filtered, mask_counts)
            if counts["burned"] <= 0 or counts["unburned"] <= 0:
                raise RuntimeError(f"Held-out {name}/{role} lacks a class: {counts}")
            retention = len(filtered) / len(original)
            if retention < MIN_HELDOUT_ROLE_RETENTION:
                raise RuntimeError(
                    f"Held-out {name}/{role} retains only {retention:.3f} after QA; "
                    f"minimum={MIN_HELDOUT_ROLE_RETENTION:.2f}. Review selection bias before training."
                )
            roles[role] = {
                "source_count": len(original),
                "valid_count": len(filtered),
                "retention_fraction": retention,
                "class_pixels": counts,
            }
        if union != valid:
            raise RuntimeError(
                f"Held-out {name} does not partition the frozen valid set: "
                f"union={len(union)}, valid={len(valid)}"
            )
        summary[name] = roles
    return summary


def row(stage: str, runner: str, model: str, seed: int, split: str, initializer: str = "") -> dict:
    return {
        "stage": stage,
        "runner": runner,
        "model": model,
        "seed": seed,
        "split": split,
        "config": str(CONFIGS / f"{model}.yaml"),
        "split_dir": str(OUTPUT_SPLITS / split),
        "run_dir": str(PAPER1 / f"runs/heldout/{stage}/{split}/{model}_seed{seed}"),
        "initializer_run_dir": (
            str(PAPER1 / f"runs/heldout/base/{split}/{initializer}_seed{seed}")
            if initializer
            else ""
        ),
    }


def write_tsv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if not (MANIFESTS / "DATA_FREEZE_COMPLETE").is_file():
        raise RuntimeError("Data freeze is incomplete")
    split_summary = filter_splits()
    base = [
        row("base", runner, model, seed, split)
        for split in SPLITS
        for runner, model in BASE_MODELS
        for seed in range(3)
    ]
    physical = [
        row(
            "physical",
            "standard",
            "prithvi_3t_physical_e2e",
            seed,
            split,
            initializer="prithvi_chronological_3t",
        )
        for split in SPLITS
        for seed in range(3)
    ]
    write_tsv(MANIFESTS / "paper1_heldout_base_matrix.tsv", base)
    write_tsv(MANIFESTS / "paper1_heldout_physical_matrix.tsv", physical)
    payload = {
        "protocol": "paper1_pre60_post60_cov95_cap180_v1",
        "base_runs": len(base),
        "physical_runs": len(physical),
        "total_runs": len(base) + len(physical),
        "splits": split_summary,
    }
    (MANIFESTS / "paper1_heldout_matrix_registry.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps({"base": len(base), "physical": len(physical)}, indent=2))


if __name__ == "__main__":
    main()
