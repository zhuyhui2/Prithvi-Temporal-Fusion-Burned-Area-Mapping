#!/usr/bin/env python3
"""Build the current all-family Paper 1 local/external result table."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


PAPER1 = Path("/mmfs1/home/jta90/code/prithvi-burn/paper1")
MANIFESTS = PAPER1 / "data/manifests"
EVALUATION = PAPER1 / "results/evaluation"
IMPACT_V1 = PAPER1 / "results/external/impactmesh_v1_official_test_2796"
OUTPUT = PAPER1 / "results/summary"
MANIFEST_NAMES = (
    "paper1_local_base_matrix.tsv",
    "paper1_local_ablation_matrix.tsv",
    "paper1_3t_final_stage1.tsv",
    "paper1_3t_final_stage2.tsv",
)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def json_metrics(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("metrics_micro", payload.get("metrics", payload))


def one_or_none(paths) -> Path | None:
    matches = sorted(paths)
    return matches[0] if len(matches) == 1 else None


def native_test_iou(run_dir: Path) -> tuple[float | None, str]:
    summary = run_dir / "training_summary.json"
    if summary.is_file():
        payload = json.loads(summary.read_text(encoding="utf-8"))
        value = payload.get("test_metrics", {}).get("test/IoU_1")
        if value is not None:
            return float(value), "native_test@0.5"

    values: list[float] = []
    for event_path in sorted(run_dir.glob("lightning_logs/version_*/events.out.tfevents.*")):
        accumulator = EventAccumulator(str(event_path), size_guidance={"scalars": 0})
        try:
            accumulator.Reload()
        except Exception:
            continue
        tags = accumulator.Tags().get("scalars", [])
        for tag in ("test/IoU_1", "test/IoU_Burn scar"):
            if tag in tags:
                values.extend(item.value for item in accumulator.Scalars(tag))
    if values:
        return float(values[-1]), "native_test@0.5"
    return None, ""


def calibrated_local_iou(model: str, seed: int) -> float | None:
    path = one_or_none(
        (EVALUATION / model / f"seed{seed}" / "new804_test").glob("*_summary.json")
    )
    if path is None:
        return None
    value = json_metrics(path).get("IoU_1")
    return float(value) if value is not None else None


def regular_external(model: str, seed: int | None, dataset: str, metric: str) -> float | None:
    root = EVALUATION / model
    if seed is not None:
        root = root / f"seed{seed}"
    path = one_or_none((root / dataset).glob("*_summary.json"))
    if path is None:
        return None
    value = json_metrics(path).get(metric)
    return float(value) if value is not None else None


def mean_sd(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def fmt(value: float | None, digits: int = 4) -> str:
    return "pending" if value is None else f"{value:.{digits}f}"


def main() -> None:
    manifest_rows: list[dict[str, str]] = []
    for name in MANIFEST_NAMES:
        manifest_rows.extend(read_tsv(MANIFESTS / name))
    unique_runs = {
        (row["model"], int(row["seed"])): row
        for row in manifest_rows
    }
    models = sorted({model for model, _ in unique_runs})

    impact_results: dict[str, list[dict]] = {}
    for path in IMPACT_V1.glob("*/seed[0-2]/summary.json"):
        impact_results.setdefault(path.parents[1].name, []).append(
            json.loads(path.read_text(encoding="utf-8"))
        )
    official_impact = IMPACT_V1 / "published_official_burnscars/reference/summary.json"

    rows = []
    for model in models:
        local_values = []
        local_sources = set()
        for seed in range(3):
            source = unique_runs[(model, seed)]
            value, label = native_test_iou(Path(source["run_dir"]))
            if value is None:
                value = calibrated_local_iou(model, seed)
                label = "validation_calibrated_fallback" if value is not None else "missing"
            if value is not None:
                local_values.append(value)
            local_sources.add(label)
        local_mean, local_sd = mean_sd(local_values)

        pilot_values = [
            value
            for seed in range(3)
            if (value := regular_external(model, seed, "impactmesh_pilot50", "IoU_1"))
            is not None
        ]
        agriculture_values = [
            value
            for seed in range(3)
            if (value := regular_external(model, seed, "agriculture_harvest_negative", "FPR"))
            is not None
        ]
        stress_values = [
            value
            for seed in range(3)
            if (value := regular_external(model, seed, "hls_nonburn_stress", "FPR"))
            is not None
        ]
        impact = impact_results.get(model, [])
        impact_iou = [item["all_test"]["IoU_1"] for item in impact]
        impact_positive = [item["burn_positive_chips"]["IoU_1"] for item in impact]
        impact_fpr = [item["burn_negative_chips"]["FPR"] for item in impact]
        impact_mean, impact_sd = mean_sd(impact_iou)
        rows.append(
            {
                "model": model,
                "local_iou_mean": local_mean,
                "local_iou_sd": local_sd,
                "local_n_seeds": len(local_values),
                "local_metric_source": ";".join(sorted(local_sources)),
                "impactmesh_v1_iou_mean": impact_mean,
                "impactmesh_v1_iou_sd": impact_sd,
                "impactmesh_v1_n_seeds": len(impact),
                "impactmesh_v1_positive_iou_mean": mean_sd(impact_positive)[0],
                "impactmesh_v1_negative_fpr_mean": mean_sd(impact_fpr)[0],
                "pilot50_iou_mean": mean_sd(pilot_values)[0],
                "pilot50_n_seeds": len(pilot_values),
                "agriculture_fpr_mean": mean_sd(agriculture_values)[0],
                "agriculture_n_seeds": len(agriculture_values),
                "hls_stress_fpr_mean": mean_sd(stress_values)[0],
                "hls_stress_n_seeds": len(stress_values),
            }
        )

    official_local = regular_external(
        "published_official_burnscars", None, "new804_test", "IoU_1"
    )
    official_pilot = regular_external(
        "published_official_burnscars", None, "impactmesh_pilot50", "IoU_1"
    )
    official_ag = regular_external(
        "published_official_burnscars", None, "agriculture_harvest_negative", "FPR"
    )
    official_stress = regular_external(
        "published_official_burnscars", None, "hls_nonburn_stress", "FPR"
    )
    impact = json.loads(official_impact.read_text(encoding="utf-8")) if official_impact.is_file() else None
    rows.append(
        {
            "model": "published_official_burnscars",
            "local_iou_mean": official_local,
            "local_iou_sd": 0.0 if official_local is not None else None,
            "local_n_seeds": 1 if official_local is not None else 0,
            "local_metric_source": "validation_calibrated_reference",
            "impactmesh_v1_iou_mean": impact["all_test"]["IoU_1"] if impact else None,
            "impactmesh_v1_iou_sd": 0.0 if impact else None,
            "impactmesh_v1_n_seeds": 1 if impact else 0,
            "impactmesh_v1_positive_iou_mean": impact["burn_positive_chips"]["IoU_1"] if impact else None,
            "impactmesh_v1_negative_fpr_mean": impact["burn_negative_chips"]["FPR"] if impact else None,
            "pilot50_iou_mean": official_pilot,
            "pilot50_n_seeds": 1 if official_pilot is not None else 0,
            "agriculture_fpr_mean": official_ag,
            "agriculture_n_seeds": 1 if official_ag is not None else 0,
            "hls_stress_fpr_mean": official_stress,
            "hls_stress_n_seeds": 1 if official_stress is not None else 0,
        }
    )
    rows.sort(key=lambda row: row["local_iou_mean"] or -1, reverse=True)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT / "paper1_all_model_results_current_20260814.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Paper 1 all-model current results",
        "",
        "Local is the three-seed native test IoU at threshold 0.5 unless the source column says fallback. "
        "ImpactMesh v1 is the three-seed mean where trained seeds exist. Negative datasets report FPR.",
        "",
        "| Model | Local IoU mean +/- SD | Impact2796 IoU | Positive IoU | Negative FPR | Pilot50 IoU | Agriculture FPR | HLS stress FPR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        local = "pending"
        if row["local_iou_mean"] is not None:
            local = f"{row['local_iou_mean']:.4f} +/- {row['local_iou_sd']:.4f} (n={row['local_n_seeds']})"
        pilot = fmt(row["pilot50_iou_mean"])
        if row["pilot50_n_seeds"]:
            pilot += f" (n={row['pilot50_n_seeds']})"
        impact_text = "pending"
        if row["impactmesh_v1_iou_mean"] is not None:
            impact_text = (
                f"{row['impactmesh_v1_iou_mean']:.4f} +/- "
                f"{row['impactmesh_v1_iou_sd']:.4f} (n={row['impactmesh_v1_n_seeds']})"
            )
        lines.append(
            f"| {row['model']} | {local} | {impact_text} | "
            f"{fmt(row['impactmesh_v1_positive_iou_mean'])} | "
            f"{fmt(row['impactmesh_v1_negative_fpr_mean'])} | {pilot} | "
            f"{fmt(row['agriculture_fpr_mean'])} | {fmt(row['hls_stress_fpr_mean'])} |"
        )
    lines.extend(
        [
            "",
            "ImpactMesh v1 includes all three trained seeds; the published official is one fixed reference checkpoint.",
            "The published official local value is a validation-calibrated fixed-checkpoint reference, not a three-seed retraining mean.",
        ]
    )
    md_path = OUTPUT / "PAPER1_ALL_MODEL_RESULTS_CURRENT_20260814.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(csv_path)
    print(md_path)


if __name__ == "__main__":
    main()
