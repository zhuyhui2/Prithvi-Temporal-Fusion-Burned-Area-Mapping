#!/usr/bin/env python3
"""Build the frozen Paper 1 main-model calibration/external manifest."""

from __future__ import annotations

import csv
import json
from pathlib import Path


PAPER1 = Path(__file__).resolve().parents[2]
MANIFEST_DIR = PAPER1 / "data" / "manifests"
MAIN_MODELS = (
    "matched_official_recipe_single_t",
    "prithvi_single_t",
    "prithvi_plain_pre_2t",
    "prithvi_plain_post_2t",
    "prithvi_chronological_3t",
    "prithvi_3t_physical_e2e",
    "utae_single_t",
    "utae_pre_2t",
    "utae_post_2t",
    "utae_chronological_3t",
)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def main() -> None:
    source_rows = []
    for name in ("paper1_local_base_matrix.tsv", "paper1_local_ablation_matrix.tsv"):
        source_rows.extend(read_rows(MANIFEST_DIR / name))

    selected = {
        (row["model"], int(row["seed"])): row
        for row in source_rows
        if row["model"] in MAIN_MODELS
    }
    expected = {(model, seed) for model in MAIN_MODELS for seed in range(3)}
    missing = sorted(expected - set(selected))
    extra = sorted(set(selected) - expected)
    if missing or extra:
        raise RuntimeError(f"Evaluation matrix mismatch: missing={missing}, extra={extra}")

    rows = []
    for model in MAIN_MODELS:
        for seed in range(3):
            source = selected[(model, seed)]
            rows.append(
                {
                    "runner": source["runner"],
                    "model": model,
                    "seed": str(seed),
                    "config": source["config"],
                    "run_dir": source["run_dir"],
                    "output_dir": str(
                        PAPER1 / "results" / "evaluation" / model / f"seed{seed}"
                    ),
                }
            )

    output = MANIFEST_DIR / "paper1_main_evaluation_matrix.tsv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    registry = {
        "protocol": "paper1_pre60_post60_cov95_cap180_v1",
        "selection": "pre-registered main matrix only; no test-driven model promotion",
        "models": list(MAIN_MODELS),
        "seeds": [0, 1, 2],
        "runs": len(rows),
        "threshold_source": "new804 validation split only",
        "evaluations": [
            "new804 local test",
            "ImpactMesh pilot50 real HLS",
            "agriculture/harvest negative",
            "HLS non-burn stress",
        ],
    }
    registry_path = MANIFEST_DIR / "paper1_main_evaluation_registry.json"
    registry_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    print(output)
    print(registry_path)


if __name__ == "__main__":
    main()
