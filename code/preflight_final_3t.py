#!/usr/bin/env python3
"""Fail closed when the final Paper 1 3T development manifests drift."""

from __future__ import annotations

import csv
from pathlib import Path

import yaml


PROJECT = Path("/mmfs1/home/jta90/code/prithvi-burn")
PAPER1 = PROJECT / "paper1"
MANIFESTS = PAPER1 / "data/manifests"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def assert_config(path: Path, model: str) -> None:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    data = payload["data"]["init_args"]
    task = payload["model"]["init_args"]
    model_args = task["model_args"]
    if data["image_frame_order"] != ["t_minus", "t", "t_plus"]:
        raise RuntimeError(f"Non-chronological 3T input in {path}")
    if not data["normalize_images"] or data["mask_size"] != 512:
        raise RuntimeError(f"Normalization or mask-size drift in {path}")
    if data["context_frame"] != "both" or not data["mask_invalid_change"]:
        raise RuntimeError(f"Bidirectional-change protocol drift in {path}")
    if model_args["backbone"] != "prithvi_eo_v2_300" or model_args["backbone_num_frames"] != 3:
        raise RuntimeError(f"Backbone drift in {path}")
    if task["model_factory"] != "TemporalBackboneDualBranchPhysicalChangeResidualEncoderDecoderFactory":
        raise RuntimeError(f"Wrong dual-branch factory in {path}")

    expected_features = ["dnbr"] if "dnbr" in model else ["dnbr", "dnir", "dswir2", "dndvi"]
    expected_channels = len(expected_features)
    if data["change_features"] != expected_features or model_args["change_channels"] != expected_channels:
        raise RuntimeError(f"Change-feature/channel mismatch in {path}")
    if model.endswith("last4"):
        if task["verify_neutral_initialization"] is not False:
            raise RuntimeError("Warm-start stage must not require a neutral change branch")
        callbacks = payload["trainer"]["callbacks"]
        matches = [c for c in callbacks if c["class_path"].endswith("FreezeEncoderExceptLastKCallback")]
        if len(matches) != 1 or matches[0]["init_args"]["last_k_blocks"] != 4:
            raise RuntimeError("Partial-unfreeze stage is not fixed to the final four blocks")
    elif task["trainable_mode"] != "freeze_encoder" or task["verify_neutral_initialization"] is not True:
        raise RuntimeError(f"Stage-1 freezing/neutrality mismatch in {path}")


def main() -> None:
    stage1 = rows(MANIFESTS / "paper1_3t_final_stage1.tsv")
    stage2 = rows(MANIFESTS / "paper1_3t_final_stage2.tsv")
    evaluation = rows(MANIFESTS / "paper1_3t_final_evaluation.tsv")
    if (len(stage1), len(stage2), len(evaluation)) != (6, 3, 9):
        raise RuntimeError(
            f"Unexpected final-3T matrix sizes: {(len(stage1), len(stage2), len(evaluation))}"
        )

    expected_stage1 = {"prithvi_3t_dual_full_freeze", "prithvi_3t_dual_dnbr_freeze"}
    if {row["model"] for row in stage1} != expected_stage1:
        raise RuntimeError("Stage-1 model set drifted")
    if {int(row["seed"]) for row in stage1} != {0, 1, 2}:
        raise RuntimeError("Stage-1 seed set drifted")
    if {row["model"] for row in stage2} != {"prithvi_3t_dual_full_last4"}:
        raise RuntimeError("Stage-2 model set drifted")
    if {int(row["seed"]) for row in stage2} != {0, 1, 2}:
        raise RuntimeError("Stage-2 seed set drifted")

    all_training = stage1 + stage2
    run_dirs = {row["run_dir"] for row in all_training}
    if len(run_dirs) != len(all_training):
        raise RuntimeError("Duplicate final-3T run directories")
    for row in all_training:
        config = Path(row["config"])
        if PAPER1 not in config.parents or not config.is_file():
            raise RuntimeError(f"Invalid config path: {config}")
        assert_config(config, row["model"])
        seed = row["seed"]
        initializer = row["initializer_run_dir"]
        expected = (
            PAPER1 / f"runs/local/final_3t/prithvi_3t_dual_full_freeze_seed{seed}"
            if row["model"].endswith("last4")
            else PAPER1 / f"runs/local/base/prithvi_chronological_3t_seed{seed}"
        )
        if initializer != str(expected):
            raise RuntimeError(f"Initializer mismatch for {row['model']} seed{seed}")

    training_keys = {(row["model"], row["seed"]) for row in all_training}
    evaluation_keys = {(row["model"], row["seed"]) for row in evaluation}
    if evaluation_keys != training_keys:
        raise RuntimeError("Evaluation manifest does not exactly cover the nine final-3T runs")
    print("Final 3T preflight passed: 6 dual-branch stage-1 + 3 partial-unfreeze stage-2 runs.")


if __name__ == "__main__":
    main()
