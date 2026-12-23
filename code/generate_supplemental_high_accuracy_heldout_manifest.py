#!/usr/bin/env python3
"""Build supplemental held-out rows for two frozen high-accuracy 3T models."""

from __future__ import annotations

import csv
import json
from pathlib import Path


PAPER1 = Path(__file__).resolve().parents[1]
MANIFEST_DIR = PAPER1 / "data/manifests"
OUTPUT = MANIFEST_DIR / "selected_heldout_v1/supplemental_high_accuracy_3t.tsv"
REGISTRY = MANIFEST_DIR / "selected_heldout_v1/supplemental_high_accuracy_3t.registry.json"
RUN_ROOT = PAPER1 / "runs/heldout/selected_main_v1/supplemental_high_accuracy_3t"
SPLITS = ("year2018", "year2019", "year2020", "year2021", "utmT11", "utmT12")
SEEDS = (0, 1, 2)
MODELS = (
    "prithvi_3t_d4",
    "prithvi_3t_physical_freeze_encoder",
)


def source_rows() -> dict[tuple[str, int], dict[str, str]]:
    path = MANIFEST_DIR / "paper1_local_ablation_matrix.tsv"
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    return {
        (row["model"], int(row["seed"])): row
        for row in rows
        if row["model"] in MODELS
    }


def main() -> None:
    source = source_rows()
    expected = {(model, seed) for model in MODELS for seed in SEEDS}
    if set(source) != expected:
        raise RuntimeError(f"Source mismatch: missing={sorted(expected - set(source))}")

    rows = []
    for split in SPLITS:
        split_dir = PAPER1 / f"data/splits/heldout/{split}"
        for model in MODELS:
            for seed in SEEDS:
                src = source[(model, seed)]
                initializer = ""
                if model == "prithvi_3t_physical_freeze_encoder":
                    initializer = str(
                        PAPER1
                        / "runs/heldout/selected_main_v1/selected_base"
                        / split
                        / f"prithvi_chronological_3t_seed{seed}"
                    )
                rows.append(
                    {
                        "stage": "supplemental_high_accuracy_3t",
                        "runner": src["runner"],
                        "model": model,
                        "seed": str(seed),
                        "split": split,
                        "config": src["config"],
                        "split_dir": str(split_dir),
                        "run_dir": str(RUN_ROOT / split / f"{model}_seed{seed}"),
                        "initializer_run_dir": initializer,
                    }
                )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    REGISTRY.write_text(
        json.dumps(
            {
                "protocol": "paper1_selected_matched_heldout_v1_supplemental",
                "status": "post-freeze supplemental analysis",
                "models": list(MODELS),
                "selection_basis": {
                    "prithvi_3t_d4": "augmentation control with high local IoU",
                    "prithvi_3t_physical_freeze_encoder": "high local IoU and low negative-stress FPR",
                },
                "splits": list(SPLITS),
                "seeds": list(SEEDS),
                "runs": len(rows),
                "manifest": str(OUTPUT),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"rows={len(rows)}")
    print(OUTPUT)
    print(REGISTRY)


if __name__ == "__main__":
    main()
