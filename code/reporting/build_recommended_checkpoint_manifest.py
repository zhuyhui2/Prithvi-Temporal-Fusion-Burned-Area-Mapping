#!/usr/bin/env python3
"""Select one publication checkpoint per trainable Paper 1 model.

The selection is based only on the validation metric monitored during
training. Test and external-set metrics are deliberately excluded to avoid
test-set model selection. The script writes a machine-readable manifest, a
human-readable summary, and stable symlinks to the selected checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Return the SHA-256 digest of a file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def tensorboard_values(run_dir: Path, tag: str) -> list[float]:
    """Collect finite scalar values for a tag across all event segments."""
    values: list[float] = []
    for event_path in sorted(run_dir.rglob("events.out.tfevents.*")):
        accumulator = EventAccumulator(
            str(event_path), size_guidance={"scalars": 0}
        )
        accumulator.Reload()
        if tag not in accumulator.Tags().get("scalars", []):
            continue
        values.extend(
            float(event.value)
            for event in accumulator.Scalars(tag)
            if math.isfinite(float(event.value))
        )
    return values


def validation_selection(registry: dict[str, Any]) -> tuple[str, str, float]:
    """Return the monitor name, optimization mode, and best validation value."""
    run_dir = Path(registry["run_dir"])
    model = registry["model"]

    if model.startswith("utae_"):
        summary_path = run_dir / "training_summary.json"
        summary = json.loads(summary_path.read_text())
        return "val/IoU_1", "max", float(summary["best_val_iou1"])

    if model == "matched_official_recipe_single_t":
        tag, mode = "val/loss", "min"
    else:
        tag, mode = "val/IoU_1", "max"

    values = tensorboard_values(run_dir, tag)
    if not values:
        raise RuntimeError(f"No {tag!r} values found under {run_dir}")
    return tag, mode, min(values) if mode == "min" else max(values)


def relative_to_project(path: Path, project_root: Path) -> str:
    """Represent project artifacts with portable paths when possible."""
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paper1-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to FINAL_RESULTS/06_REPRODUCIBILITY.",
    )
    args = parser.parse_args()

    paper1_root = args.paper1_root.resolve()
    project_root = paper1_root.parent
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else (paper1_root / "FINAL_RESULTS" / "06_REPRODUCIBILITY").resolve()
    )
    link_dir = paper1_root / "checkpoints" / "recommended_local"
    output_dir.mkdir(parents=True, exist_ok=True)
    link_dir.mkdir(parents=True, exist_ok=True)

    registry_paths = sorted(
        (paper1_root / "results" / "local_matrix" / "run_registry").rglob(
            "*.json"
        )
    )
    candidates: dict[str, list[dict[str, Any]]] = {}
    for registry_path in registry_paths:
        registry = json.loads(registry_path.read_text())
        checkpoint = Path(registry["best_checkpoint"])
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        monitor, mode, value = validation_selection(registry)
        record = {
            "model": registry["model"],
            "seed": int(registry["seed"]),
            "stage": registry["stage"],
            "monitor": monitor,
            "mode": mode,
            "validation_value": value,
            "checkpoint": relative_to_project(checkpoint, project_root),
            "checkpoint_absolute": str(checkpoint.resolve()),
            "checkpoint_sha256": registry.get("best_checkpoint_sha256")
            or sha256(checkpoint),
            "config": relative_to_project(Path(registry["config"]), project_root),
            "registry": relative_to_project(registry_path, project_root),
        }
        candidates.setdefault(registry["model"], []).append(record)

    if len(candidates) != 28:
        raise RuntimeError(
            f"Expected 28 trainable model families, found {len(candidates)}"
        )

    selected: list[dict[str, Any]] = []
    for model, rows in sorted(candidates.items()):
        seeds = sorted(row["seed"] for row in rows)
        if seeds != [0, 1, 2]:
            raise RuntimeError(f"{model}: expected seeds [0, 1, 2], found {seeds}")
        mode = rows[0]["mode"]
        chosen = (
            min(rows, key=lambda row: (row["validation_value"], row["seed"]))
            if mode == "min"
            else max(rows, key=lambda row: (row["validation_value"], -row["seed"]))
        )
        chosen = dict(chosen)
        chosen["all_seed_validation_values"] = ";".join(
            f"seed{row['seed']}={row['validation_value']:.9f}"
            for row in sorted(rows, key=lambda row: row["seed"])
        )
        selected.append(chosen)

        link_path = link_dir / f"{model}_recommended_seed{chosen['seed']}.ckpt"
        if link_path.is_symlink() or link_path.exists():
            link_path.unlink()
        os.symlink(chosen["checkpoint_absolute"], link_path)

    csv_path = output_dir / "RECOMMENDED_LOCAL_CHECKPOINTS.csv"
    fieldnames = [
        "model",
        "seed",
        "stage",
        "monitor",
        "mode",
        "validation_value",
        "all_seed_validation_values",
        "checkpoint",
        "checkpoint_sha256",
        "config",
        "registry",
    ]
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in selected:
            writer.writerow({key: row[key] for key in fieldnames})

    md_path = output_dir / "RECOMMENDED_LOCAL_CHECKPOINTS.md"
    lines = [
        "# Recommended Paper 1 Local Checkpoints",
        "",
        "One checkpoint is selected for each of the 28 trainable model families.",
        "Selection uses only the validation monitor configured during training;",
        "test and external metrics are not used. The published official model is",
        "an upstream reference and is therefore not duplicated here.",
        "",
        "| Model | Seed | Validation selection | Checkpoint |",
        "|---|---:|---:|---|",
    ]
    for row in selected:
        lines.append(
            f"| `{row['model']}` | {row['seed']} | "
            f"`{row['monitor']}` {row['mode']} = {row['validation_value']:.6f} | "
            f"`{row['checkpoint']}` |"
        )
    lines.extend(
        [
            "",
            "The three-seed results remain the basis of the paper's reported mean",
            "and standard deviation. These recommended weights are for convenient",
            "inference and reproducibility, not a replacement for multi-seed statistics.",
            "",
        ]
    )
    md_path.write_text("\n".join(lines))

    print(f"Selected {len(selected)} checkpoints")
    print(csv_path)
    print(md_path)
    print(link_dir)


if __name__ == "__main__":
    main()
