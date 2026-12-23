#!/usr/bin/env python3
"""Generate the preregistered, reduced matched held-out matrix for Paper 1."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


PROJECT = Path("/mmfs1/home/jta90/code/prithvi-burn")
PAPER1 = PROJECT / "paper1"
CONFIGS = PAPER1 / "configs/local_matrix"
SPLIT_ROOT = PAPER1 / "data/splits/heldout"
DEFAULT_OUTPUT = PAPER1 / "data/manifests/selected_heldout_v1"
DEFAULT_RUN_ROOT = PAPER1 / "runs/heldout/selected_main_v1"
DEFAULT_SELECTION = (
    PAPER1
    / "results/statistics/final_model_selection_20260813/FINAL_3T_SELECTION.json"
)
SPLITS = ("year2018", "year2019", "year2020", "year2021", "utmT11", "utmT12")
SEEDS = (0, 1, 2)
BASE_MODELS = (
    "matched_official_recipe_single_t",
    "prithvi_single_t",
    "prithvi_plain_pre_2t",
    "prithvi_plain_post_2t",
    "prithvi_chronological_3t",
)
FINAL_3T_FAMILIES = {
    "prithvi_3t_dual_full_freeze",
    "prithvi_3t_dual_dnbr_freeze",
    "prithvi_3t_dual_full_last4",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument(
        "--final-model",
        choices=sorted(FINAL_3T_FAMILIES),
        help="Testing override; production uses --selection.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    return parser.parse_args()


def read_final_model(args: argparse.Namespace) -> tuple[str, dict]:
    if args.final_model:
        return args.final_model, {
            "selection_source": "explicit testing override",
            "final_dual_3t": args.final_model,
        }
    if not args.selection.is_file():
        raise FileNotFoundError(f"Final model selection is missing: {args.selection}")
    payload = json.loads(args.selection.read_text(encoding="utf-8"))
    model = payload.get("final_dual_3t")
    if model not in FINAL_3T_FAMILIES:
        raise RuntimeError(f"Unsupported final 3T family in {args.selection}: {model!r}")
    if payload.get("selection_source") != "new804 validation only":
        raise RuntimeError("Final 3T family must be selected using new804 validation only")
    return model, payload


def assert_inputs() -> None:
    for split in SPLITS:
        split_dir = SPLIT_ROOT / split
        for role in ("train", "val", "test"):
            path = split_dir / f"{role}.txt"
            if not path.is_file() or not path.read_text(encoding="utf-8").strip():
                raise RuntimeError(f"Missing or empty held-out split: {path}")
    for model in (*BASE_MODELS, "prithvi_target_residual_2t", *FINAL_3T_FAMILIES):
        if not (CONFIGS / f"{model}.yaml").is_file():
            raise FileNotFoundError(CONFIGS / f"{model}.yaml")


def make_row(
    stage: str,
    model: str,
    seed: int,
    split: str,
    run_root: Path,
    initializer_stage: str = "",
    initializer_model: str = "",
) -> dict[str, str | int]:
    initializer = ""
    if initializer_stage:
        initializer = str(
            run_root / initializer_stage / split / f"{initializer_model}_seed{seed}"
        )
    return {
        "stage": stage,
        "runner": "standard",
        "model": model,
        "seed": seed,
        "split": split,
        "config": str(CONFIGS / f"{model}.yaml"),
        "split_dir": str(SPLIT_ROOT / split),
        "run_dir": str(run_root / stage / split / f"{model}_seed{seed}"),
        "initializer_run_dir": initializer,
    }


def write_tsv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty manifest: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    assert_inputs()
    final_model, selection = read_final_model(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    base_rows = [
        make_row("selected_base", model, seed, split, args.run_root)
        for split in SPLITS
        for model in BASE_MODELS
        for seed in SEEDS
    ]
    residual_rows = [
        make_row(
            "selected_target_residual",
            "prithvi_target_residual_2t",
            seed,
            split,
            args.run_root,
            initializer_stage="selected_base",
            initializer_model="prithvi_single_t",
        )
        for split in SPLITS
        for seed in SEEDS
    ]

    precursor_rows: list[dict] = []
    final_initializer_stage = "selected_base"
    final_initializer_model = "prithvi_chronological_3t"
    if final_model == "prithvi_3t_dual_full_last4":
        precursor_rows = [
            make_row(
                "selected_dual_precursor",
                "prithvi_3t_dual_full_freeze",
                seed,
                split,
                args.run_root,
                initializer_stage="selected_base",
                initializer_model="prithvi_chronological_3t",
            )
            for split in SPLITS
            for seed in SEEDS
        ]
        final_initializer_stage = "selected_dual_precursor"
        final_initializer_model = "prithvi_3t_dual_full_freeze"

    final_rows = [
        make_row(
            "selected_final_3t",
            final_model,
            seed,
            split,
            args.run_root,
            initializer_stage=final_initializer_stage,
            initializer_model=final_initializer_model,
        )
        for split in SPLITS
        for seed in SEEDS
    ]

    manifests = {
        "base": args.output_dir / "base.tsv",
        "target_residual": args.output_dir / "target_residual.tsv",
        "final_3t": args.output_dir / "final_3t.tsv",
    }
    write_tsv(manifests["base"], base_rows)
    write_tsv(manifests["target_residual"], residual_rows)
    write_tsv(manifests["final_3t"], final_rows)
    precursor_path = args.output_dir / "dual_precursor.tsv"
    if precursor_rows:
        write_tsv(precursor_path, precursor_rows)
        manifests["dual_precursor"] = precursor_path
    elif precursor_path.exists():
        precursor_path.unlink()

    registry = {
        "protocol": "paper1_selected_matched_heldout_v1",
        "selection_guard": "model family frozen before held-out outcomes",
        "selection_json": str(args.selection),
        "selection_source": selection.get("selection_source"),
        "selected_final_3t": final_model,
        "splits": list(SPLITS),
        "seeds": list(SEEDS),
        "reported_model_families": [
            *BASE_MODELS,
            "prithvi_target_residual_2t",
            final_model,
        ],
        "manifests": {name: str(path) for name, path in manifests.items()},
        "run_root": str(args.run_root),
        "counts": {
            "base": len(base_rows),
            "target_residual": len(residual_rows),
            "dual_precursor": len(precursor_rows),
            "final_3t": len(final_rows),
            "reported_runs": len(base_rows) + len(residual_rows) + len(final_rows),
            "total_training_runs": (
                len(base_rows) + len(residual_rows) + len(precursor_rows) + len(final_rows)
            ),
        },
    }
    registry_path = args.output_dir / "registry.json"
    registry_path.write_text(
        json.dumps(registry, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(registry, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
