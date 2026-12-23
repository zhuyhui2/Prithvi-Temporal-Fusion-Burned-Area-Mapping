#!/usr/bin/env python3
"""Freeze one validation-selected seed per Paper 1 model for matched-v2."""

from __future__ import annotations

import csv
import json
from pathlib import Path


PAPER1 = Path(__file__).resolve().parents[2]
MANIFEST_DIR = PAPER1 / "data/manifests"
EVALUATION = PAPER1 / "results/evaluation"
OUTPUT = PAPER1 / "results/external/impactmesh_hls30m_matched_v2"
ALL_MANIFEST = MANIFEST_DIR / "impactmesh_hls30m_matched_v2_all_models.tsv"
MISSING_MANIFEST = MANIFEST_DIR / "impactmesh_hls30m_matched_v2_missing_models.tsv"
REGISTRY = MANIFEST_DIR / "impactmesh_hls30m_matched_v2_all_models.registry.json"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def calibration_summary(model: str, seed: int) -> Path:
    paths = sorted((EVALUATION / model / f"seed{seed}" / "calibration").glob("*summary.json"))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one calibration summary for {model} seed{seed}, found {paths}")
    return paths[0]


def validation_score(path: Path) -> float:
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload["metrics_micro"]
    return float(metrics.get("optimal_threshold_IoU_1_value", metrics["IoU_1"]))


def completed(model: str, seed: int) -> bool:
    paths = sorted((OUTPUT / model / f"seed{seed}").glob("*_summary.json"))
    if len(paths) > 1:
        raise RuntimeError(f"Multiple matched-v2 summaries for {model} seed{seed}: {paths}")
    return len(paths) == 1


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    fields = ["runner", "model", "seed", "config", "run_dir", "calibration_summary"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    sources: dict[tuple[str, int], dict[str, str]] = {}
    for name in (
        "paper1_local_base_matrix.tsv",
        "paper1_local_ablation_matrix.tsv",
        "paper1_3t_final_evaluation.tsv",
    ):
        for row in read_rows(MANIFEST_DIR / name):
            key = (row["model"], int(row["seed"]))
            normalized = {
                "runner": row["runner"],
                "model": row["model"],
                "seed": str(row["seed"]),
                "config": row["config"],
                "run_dir": row["run_dir"],
            }
            if key in sources and sources[key] != normalized:
                raise RuntimeError(f"Conflicting source rows for {key}")
            sources[key] = normalized

    models = sorted({model for model, _ in sources})
    expected = {(model, seed) for model in models for seed in range(3)}
    if set(sources) != expected:
        raise RuntimeError(
            f"Local model matrix is incomplete: missing={sorted(expected - set(sources))}, "
            f"extra={sorted(set(sources) - expected)}"
        )

    rows: list[dict[str, str]] = []
    selection: dict[str, dict[str, object]] = {}
    for model in models:
        summaries = {seed: calibration_summary(model, seed) for seed in range(3)}
        scores = {seed: validation_score(path) for seed, path in summaries.items()}
        seed = max(scores, key=lambda candidate: (scores[candidate], -candidate))
        row = dict(sources[(model, seed)])
        row["calibration_summary"] = str(summaries[seed])
        rows.append(row)
        selection[model] = {
            "seed": seed,
            "validation_optimal_IoU_1": scores[seed],
            "all_seed_validation_optimal_IoU_1": scores,
        }

    published = read_rows(MANIFEST_DIR / "impactmesh_hls30m_matched_v2_selected_models.tsv")
    published = [row for row in published if row["runner"] == "published"]
    if len(published) != 1:
        raise RuntimeError(f"Expected one published official row, found {published}")
    rows.append({key: published[0][key] for key in rows[0]})

    missing_rows = [row for row in rows if not completed(row["model"], int(row["seed"]))]
    write_manifest(ALL_MANIFEST, rows)
    write_manifest(MISSING_MANIFEST, missing_rows)
    REGISTRY.write_text(
        json.dumps(
            {
                "protocol": "p1_impactmesh_hls30m_matched_pre60_post60_cov95_cap180_v2",
                "selection_rule": "one seed per model; maximum new804 validation optimal IoU_1; lower seed breaks exact ties",
                "impactmesh_labels_used_for_selection": False,
                "models_total": len(rows),
                "models_already_complete": len(rows) - len(missing_rows),
                "models_missing": len(missing_rows),
                "selected_local_models": selection,
                "all_manifest": str(ALL_MANIFEST),
                "missing_manifest": str(MISSING_MANIFEST),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"all={len(rows)} complete={len(rows) - len(missing_rows)} missing={len(missing_rows)}")
    print(ALL_MANIFEST)
    print(MISSING_MANIFEST)
    print(REGISTRY)


if __name__ == "__main__":
    main()
