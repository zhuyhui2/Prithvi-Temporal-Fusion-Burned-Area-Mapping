#!/usr/bin/env python3
"""Fail unless all artifacts required before releasing Paper 2 exist."""

from __future__ import annotations

import csv
import json
from pathlib import Path


PAPER1 = Path(__file__).resolve().parents[1]


def require(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Required Paper 1 artifact is missing or empty: {path}")


def count_summaries(model: str, dataset: str) -> int:
    root = PAPER1 / "results/evaluation" / model
    return len(list(root.glob(f"seed*/{dataset}/*_summary.json")))


def main() -> None:
    require(PAPER1 / "results/heldout/selected_main_v1/RUN_COMPLETE")
    require(
        PAPER1
        / "results/heldout/selected_main_v1/paired_chip_bootstrap/RUN_COMPLETE"
    )
    require(
        PAPER1
        / "results/heldout/selected_main_v1/SUPPLEMENTAL_HIGH_ACCURACY_3T_HELDOUT_SUMMARY.md"
    )
    require(PAPER1 / "results/heldout/utae_full_physical_v1/RUN_COMPLETE")

    impact_csv = (
        PAPER1
        / "results/external/impactmesh_hls30m_matched_v2/impactmesh_hls30m_matched_v2_model_summary.csv"
    )
    require(impact_csv)
    with impact_csv.open("r", encoding="utf-8", newline="") as stream:
        impact_rows = list(csv.DictReader(stream))
    if len(impact_rows) != 29:
        raise RuntimeError(f"Expected 29 matched-v2 model rows, found {len(impact_rows)}")

    negative_models = (
        "prithvi_3t_d4",
        "prithvi_bidirectional_target_residual_3t",
        "utae_3t_full_physical",
    )
    for model in negative_models:
        for dataset in ("agriculture_harvest_negative", "hls_nonburn_stress"):
            found = count_summaries(model, dataset)
            if found != 3:
                raise RuntimeError(
                    f"Expected three {dataset} summaries for {model}, found {found}"
                )

    output = PAPER1 / "results/PAPER1_COMPLETION_GATE.json"
    output.write_text(
        json.dumps(
            {
                "status": "complete",
                "impactmesh_hls30m_matched_v2_models": len(impact_rows),
                "negative_external_models_checked": list(negative_models),
                "paper2_release_allowed": True,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
