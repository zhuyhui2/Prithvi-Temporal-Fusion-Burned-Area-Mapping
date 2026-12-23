#!/usr/bin/env python3
"""Summarize the pre-registered ImpactMesh HLS-30 m matched-v2 evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[3]
ROOT = PROJECT / "paper1/results/external/impactmesh_hls30m_matched_v2"
MANIFEST = PROJECT / "paper1/data/manifests/impactmesh_hls30m_matched_v2_all_models.tsv"
OUT_CSV = ROOT / "impactmesh_hls30m_matched_v2_model_summary.csv"
OUT_MD = ROOT / "impactmesh_hls30m_matched_v2_model_summary.md"


def event_macro(payload: dict) -> tuple[float, int]:
    group_path = payload.get("group_summary_csv")
    if group_path:
        with Path(group_path).open(newline="", encoding="utf-8") as stream:
            rows = [row for row in csv.DictReader(stream) if row["group"] == "event_id"]
        values = [float(row["IoU_1"]) for row in rows]
        return (sum(values) / len(values), len(values)) if values else (float("nan"), 0)

    # U-TAE writes per-chip confusion counts but no metadata group table.
    # Recover EMSR event IDs from canonical keys and aggregate confusion counts
    # within each event before averaging event IoUs.
    events: dict[str, dict[str, int]] = {}
    with Path(payload["per_chip_csv"]).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            event = row["key"].split("_", 1)[0]
            counts = events.setdefault(event, {"tp": 0, "fp": 0, "fn": 0})
            for field in counts:
                counts[field] += int(row[field])
    values = [
        counts["tp"] / max(counts["tp"] + counts["fp"] + counts["fn"], 1)
        for counts in events.values()
    ]
    return (sum(values) / len(values), len(values)) if values else (float("nan"), 0)


def main() -> None:
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        expected_rows = list(csv.DictReader(stream, delimiter="\t"))
    expected = {(row["model"], int(row["seed"])) for row in expected_rows}
    rows = []
    for path in sorted(ROOT.glob("*/seed*/*_summary.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        metrics = payload["metrics_micro"]
        macro, events = event_macro(payload)
        rows.append(
            {
                "model": payload["model_label"].rsplit("_seed", 1)[0],
                "seed": payload["model_label"].rsplit("_seed", 1)[-1]
                if "_seed" in payload["model_label"]
                else "0",
                "n_chips": metrics["n_chips"],
                "n_events": events,
                "pixel_micro_IoU_1": metrics["IoU_1"],
                "event_macro_IoU_1": macro,
                "F1_1": metrics["F1_1"],
                "Precision_1": metrics["Precision_1"],
                "Recall_1": metrics["Recall_1"],
                "PR_AUC": metrics["PR_AUC_approx"],
                "threshold": metrics["threshold"],
            }
        )
    rows.sort(key=lambda row: float(row["pixel_micro_IoU_1"]), reverse=True)
    actual = {(row["model"], int(row["seed"])) for row in rows}
    if actual != expected:
        raise RuntimeError(
            f"Matched-v2 model set mismatch: missing={sorted(expected - actual)}, "
            f"unexpected={sorted(actual - expected)}"
        )
    fields = list(rows[0])
    with OUT_CSV.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# ImpactMesh HLS-30 m matched-v2 results",
        "",
        "Thresholds were fixed using new804 validation; ImpactMesh labels were not used for calibration.",
        "",
        "| Model | Seed | N | Events | Pixel-micro IoU | Event-macro IoU | F1 | Precision | Recall | PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['seed']} | {row['n_chips']} | {row['n_events']} | "
            f"{float(row['pixel_micro_IoU_1']):.4f} | {float(row['event_macro_IoU_1']):.4f} | "
            f"{float(row['F1_1']):.4f} | {float(row['Precision_1']):.4f} | "
            f"{float(row['Recall_1']):.4f} | {float(row['PR_AUC']):.4f} |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT_MD)


if __name__ == "__main__":
    main()
