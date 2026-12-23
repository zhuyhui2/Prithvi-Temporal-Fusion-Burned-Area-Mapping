#!/usr/bin/env python3
"""Build matched held-out rows for bidirectional target-residual 3T."""

from __future__ import annotations

import csv
import json
from pathlib import Path


PAPER1 = Path(__file__).resolve().parents[1]
MANIFEST_DIR = PAPER1 / "data/manifests"
OUTPUT = MANIFEST_DIR / "selected_heldout_v1/bidirectional_target_residual_3t.tsv"
REGISTRY = MANIFEST_DIR / "selected_heldout_v1/bidirectional_target_residual_3t.registry.json"
MODEL = "prithvi_bidirectional_target_residual_3t"
SPLITS = ("year2018", "year2019", "year2020", "year2021", "utmT11", "utmT12")
SEEDS = (0, 1, 2)


def main() -> None:
    source_path = MANIFEST_DIR / "paper1_local_ablation_matrix.tsv"
    with source_path.open("r", encoding="utf-8", newline="") as stream:
        sources = {
            int(row["seed"]): row
            for row in csv.DictReader(stream, delimiter="\t")
            if row["model"] == MODEL
        }
    if set(sources) != set(SEEDS):
        raise RuntimeError(f"Expected seeds {SEEDS}, found {sorted(sources)}")

    rows = []
    for split in SPLITS:
        for seed in SEEDS:
            source = sources[seed]
            rows.append(
                {
                    "stage": "supplemental_bidirectional_target_residual_3t",
                    "runner": source["runner"],
                    "model": MODEL,
                    "seed": str(seed),
                    "split": split,
                    "config": source["config"],
                    "split_dir": str(PAPER1 / f"data/splits/heldout/{split}"),
                    "run_dir": str(
                        PAPER1
                        / "runs/heldout/selected_main_v1/supplemental_bidirectional_target_residual_3t"
                        / split
                        / f"{MODEL}_seed{seed}"
                    ),
                    "initializer_run_dir": str(
                        PAPER1
                        / "runs/heldout/selected_main_v1/selected_base"
                        / split
                        / f"prithvi_single_t_seed{seed}"
                    ),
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
                "model": MODEL,
                "selection_basis": "highest ImpactMesh-v2 IoU among validation-selected model seeds",
                "impactmesh_used_for_primary_model_selection": False,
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
