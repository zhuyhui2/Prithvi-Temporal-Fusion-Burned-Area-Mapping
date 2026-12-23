#!/usr/bin/env python3
"""Generate the frozen Paper 1 local main matrix and complete ablations."""

from __future__ import annotations

import csv
import json
from copy import deepcopy
from pathlib import Path

import yaml


PROJECT = Path("/mmfs1/home/jta90/code/prithvi-burn")
PAPER1 = PROJECT / "paper1"
CONFIG_DIR = PAPER1 / "configs/local_matrix"
MANIFEST_DIR = PAPER1 / "data/manifests"
DATA_ROOT = PAPER1 / "data/new804_pre60_post60_cov95_cap180_v1"
SAMPLES = DATA_ROOT / "Samples"
SPLITS = DATA_ROOT / "splits"

PROTOCOL = PROJECT / "experiments/protocol_alignment_20260803/configs"
FINALIZATION = PROJECT / "experiments/paper_finalization_20260804/configs"
CHANGE_MATRIX = PROJECT / "experiments/paper1_temporal_change_matrix_20260805/configs"
IMPROVEMENTS = PROJECT / "experiments/paper1_3t_physical_improvements_20260805/configs"
DIRECTIONS = PROJECT / "experiments/paper1_3t_change_direction_ablation_20260805/configs"
UTAE_SOURCE = PROJECT / "experiments/paper1_utae_temporal_baseline_20260808/configs"
OFFICIAL_SOURCE = PROJECT / "experiments/official_exact_reproduction_20260803/official_exact_config.yaml"

DATA_PATH_REPLACEMENTS = {
    str(PROJECT / "hls_burn_scars_sampledata/hls_burn_scars/temporalSamples/Samples"): str(SAMPLES),
    str(PROJECT / "hls_burn_scars_sampledata/hls_burn_scars/temporalSamples/splits/train.txt"): str(SPLITS / "train.txt"),
    str(PROJECT / "hls_burn_scars_sampledata/hls_burn_scars/temporalSamples/splits/val.txt"): str(SPLITS / "val.txt"),
    str(PROJECT / "hls_burn_scars_sampledata/hls_burn_scars/temporalSamples/splits/test.txt"): str(SPLITS / "test.txt"),
}


def load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def replace_paths(value):
    if isinstance(value, dict):
        return {key: replace_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [replace_paths(item) for item in value]
    if isinstance(value, str):
        return DATA_PATH_REPLACEMENTS.get(value, value)
    return value


def freeze_config(config: dict) -> dict:
    config = replace_paths(deepcopy(config))
    data = config.get("data", {})
    data_args = data.get("init_args", data)
    context = data_args.get("context_frame")
    if context == "both":
        data_args["image_frame_order"] = ["t_minus", "t", "t_plus"]
    elif context == "t_minus":
        data_args.setdefault("image_frame_order", ["t_minus", "t"])
    elif context == "t_plus":
        data_args.setdefault("image_frame_order", ["t", "t_plus"])
    trainer = config.get("trainer", {})
    for callback in trainer.get("callbacks", []):
        if callback.get("class_path", "").endswith("ModelCheckpoint"):
            callback.setdefault("init_args", {})["save_top_k"] = 1
            callback["init_args"]["save_last"] = False
    return config


def write_config(name: str, config: dict, source: Path) -> Path:
    path = CONFIG_DIR / f"{name}.yaml"
    header = (
        "# Frozen Paper 1 local protocol: pre60/post60, coverage >= 0.95, cap 180 d.\n"
        "# Bands: B02/B03/B04/B8A/B11/B12; normalized; native 512 labels.\n"
        f"# Derived from: {source}\n"
    )
    path.write_text(header + yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def standard_config(name: str, source: Path, mutate=None) -> Path:
    config = freeze_config(load(source))
    if mutate:
        mutate(config)
    return write_config(name, config, source)


def set_plain_2t(config: dict, frames: list[str]) -> None:
    data = config["data"]["init_args"]
    data["frame_order"] = frames
    data["normalize_images"] = True
    data["mask_size"] = 512


def set_d4_3t(config: dict) -> None:
    data = config["data"]["init_args"]
    data["frame_order"] = ["t_minus", "t", "t_plus"]
    data["train_augment"] = True
    data["normalize_images"] = True
    data["mask_size"] = 512


def set_pre_change(config: dict) -> None:
    """Make the target-dominant T-1 -> T protocol explicit in frozen YAML."""
    data = config["data"]["init_args"]
    data["context_frame"] = "t_minus"
    data["change_direction"] = "context_to_target"
    data["image_frame_order"] = ["t_minus", "t"]
    data["normalize_images"] = True
    data["mask_size"] = 512
    data["mask_invalid_change"] = True


def official_recipe(config: dict) -> None:
    data = config["data"]["init_args"]
    data["train_data_root"] = str(SAMPLES)
    data["val_data_root"] = str(SAMPLES)
    data["test_data_root"] = str(SAMPLES)
    data["train_split"] = str(SPLITS / "train.txt")
    data["val_split"] = str(SPLITS / "val.txt")
    data["test_split"] = str(SPLITS / "test.txt")


def utae_config(name: str, source: Path) -> Path:
    config = freeze_config(load(source))
    data = config["data"]
    data["data_dir"] = str(SAMPLES)
    data["train_txt"] = str(SPLITS / "train.txt")
    data["val_txt"] = str(SPLITS / "val.txt")
    data["test_txt"] = str(SPLITS / "test.txt")
    data["normalize_images"] = True
    data["mask_size"] = 512
    return write_config(name, config, source)


def record(
    *,
    stage: str,
    runner: str,
    model: str,
    seed: int,
    config: Path,
    role: str,
    initializer: str = "",
) -> dict[str, str]:
    return {
        "stage": stage,
        "runner": runner,
        "model": model,
        "seed": str(seed),
        "config": str(config),
        "run_dir": str(PAPER1 / f"runs/local/{stage}/{model}_seed{seed}"),
        "initializer_run_dir": (
            str(PAPER1 / f"runs/local/base/{initializer}_seed{seed}")
            if initializer
            else ""
        ),
        "matrix_role": role,
    }


def write_manifest(name: str, rows: list[dict[str, str]]) -> Path:
    path = MANIFEST_DIR / name
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return path


def main() -> None:
    freeze_marker = MANIFEST_DIR / "DATA_FREEZE_COMPLETE"
    if not freeze_marker.is_file():
        raise RuntimeError(f"Data freeze marker is missing: {freeze_marker}")
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    configs: dict[str, Path] = {}
    configs["matched_official_recipe_single_t"] = standard_config(
        "matched_official_recipe_single_t", OFFICIAL_SOURCE, official_recipe
    )
    configs["prithvi_single_t"] = standard_config(
        "prithvi_single_t", PROTOCOL / "paper1_single_t_officialnorm512.yaml"
    )
    configs["prithvi_plain_pre_2t"] = standard_config(
        "prithvi_plain_pre_2t",
        PROTOCOL / "paper1_plain_2t_officialnorm512.yaml",
        lambda cfg: set_plain_2t(cfg, ["t_minus", "t"]),
    )
    configs["prithvi_plain_post_2t"] = standard_config(
        "prithvi_plain_post_2t",
        PROTOCOL / "paper1_plain_2t_officialnorm512.yaml",
        lambda cfg: set_plain_2t(cfg, ["t", "t_plus"]),
    )
    configs["prithvi_chronological_3t"] = standard_config(
        "prithvi_chronological_3t",
        PROTOCOL / "paper1_temporal_3t_officialnorm512.yaml",
    )
    configs["prithvi_3t_d4"] = standard_config(
        "prithvi_3t_d4",
        PROTOCOL / "paper1_temporal_3t_officialnorm512.yaml",
        set_d4_3t,
    )

    source_map = {
        "prithvi_3t_physical_e2e": CHANGE_MATRIX / "paper1_3t_bidirectional_change_e2e_officialnorm512.yaml",
        "prithvi_target_residual_2t": PROTOCOL / "paper1_target_residual_2t_officialnorm512.yaml",
        "prithvi_temporal_adapter_2t": PROTOCOL / "paper1_temporal_adapter_2t_officialnorm512.yaml",
        "prithvi_bidirectional_target_residual_3t": FINALIZATION / "paper1_bidirectional_3t_residual_officialnorm512.yaml",
        "prithvi_pre2_prechange_e2e": CHANGE_MATRIX / "paper1_pre2_physical_change_e2e_officialnorm512.yaml",
        "prithvi_post2_postchange_e2e": CHANGE_MATRIX / "paper1_post2_physical_change_e2e_officialnorm512.yaml",
        "prithvi_3t_physical_branch_only": CHANGE_MATRIX / "paper1_3t_bidirectional_change_branch_only_officialnorm512.yaml",
        "prithvi_3t_physical_adapter": IMPROVEMENTS / "paper1_3t_physical_adapter_officialnorm512.yaml",
        "prithvi_3t_physical_multiscale": IMPROVEMENTS / "paper1_3t_physical_multiscale_officialnorm512.yaml",
        "prithvi_3t_physical_freeze_encoder": IMPROVEMENTS / "paper1_3t_physical_freeze_encoder_officialnorm512.yaml",
        "prithvi_3t_cpre_only": DIRECTIONS / "paper1_3t_physical_cpre_only_officialnorm512.yaml",
        "prithvi_3t_cpost_only": DIRECTIONS / "paper1_3t_physical_cpost_only_officialnorm512.yaml",
        "prithvi_3t_bidirectional_dnbr_only": DIRECTIONS / "paper1_3t_physical_bidirectional_dnbr_only_officialnorm512.yaml",
    }
    for name, source in source_map.items():
        mutate = (
            set_pre_change
            if name in {"prithvi_target_residual_2t", "prithvi_temporal_adapter_2t"}
            else None
        )
        configs[name] = standard_config(name, source, mutate)

    utae_sources = {
        "utae_single_t": "utae_single_t.yaml",
        "utae_pre_2t": "utae_pre_2t.yaml",
        "utae_post_2t": "utae_post_2t.yaml",
        "utae_chronological_3t": "utae_3t.yaml",
        "utae_3t_bidirectional_dnbr": "utae_3t_dnbr.yaml",
        "utae_3t_full_physical": "utae_3t_full_physical.yaml",
    }
    for name, filename in utae_sources.items():
        configs[name] = utae_config(name, UTAE_SOURCE / filename)

    base_models = [
        ("standard", "matched_official_recipe_single_t"),
        ("standard", "prithvi_single_t"),
        ("standard", "prithvi_plain_pre_2t"),
        ("standard", "prithvi_plain_post_2t"),
        ("standard", "prithvi_chronological_3t"),
        ("utae", "utae_single_t"),
        ("utae", "utae_pre_2t"),
        ("utae", "utae_post_2t"),
        ("utae", "utae_chronological_3t"),
    ]
    base_rows = [
        record(
            stage="base",
            runner=runner,
            model=model,
            seed=seed,
            config=configs[model],
            role="mandatory_main_matrix",
        )
        for runner, model in base_models
        for seed in range(3)
    ]

    initialized = [
        ("prithvi_3t_physical_e2e", "prithvi_chronological_3t", "mandatory_main_matrix"),
        ("prithvi_target_residual_2t", "prithvi_single_t", "local_complete_ablation"),
        ("prithvi_temporal_adapter_2t", "prithvi_single_t", "local_complete_ablation"),
        ("prithvi_bidirectional_target_residual_3t", "prithvi_single_t", "local_complete_ablation"),
        ("prithvi_pre2_prechange_e2e", "prithvi_plain_pre_2t", "local_complete_ablation"),
        ("prithvi_post2_postchange_e2e", "prithvi_plain_post_2t", "local_complete_ablation"),
        ("prithvi_3t_physical_branch_only", "prithvi_chronological_3t", "local_complete_ablation"),
        ("prithvi_3t_physical_adapter", "prithvi_chronological_3t", "local_complete_ablation"),
        ("prithvi_3t_physical_multiscale", "prithvi_chronological_3t", "local_complete_ablation"),
        ("prithvi_3t_physical_freeze_encoder", "prithvi_chronological_3t", "local_complete_ablation"),
        ("prithvi_3t_cpre_only", "prithvi_chronological_3t", "local_complete_ablation"),
        ("prithvi_3t_cpost_only", "prithvi_chronological_3t", "local_complete_ablation"),
        ("prithvi_3t_bidirectional_dnbr_only", "prithvi_chronological_3t", "local_complete_ablation"),
    ]
    ablation_rows = [
        record(
            stage="ablation",
            runner="standard",
            model=model,
            seed=seed,
            config=configs[model],
            role=role,
            initializer=initializer,
        )
        for model, initializer, role in initialized
        for seed in range(3)
    ]
    for model in ("prithvi_3t_d4", "utae_3t_bidirectional_dnbr", "utae_3t_full_physical"):
        runner = "utae" if model.startswith("utae_") else "standard"
        for seed in range(3):
            ablation_rows.append(
                record(
                    stage="ablation",
                    runner=runner,
                    model=model,
                    seed=seed,
                    config=configs[model],
                    role="local_complete_ablation",
                )
            )

    base_manifest = write_manifest("paper1_local_base_matrix.tsv", base_rows)
    ablation_manifest = write_manifest("paper1_local_ablation_matrix.tsv", ablation_rows)
    write_manifest(
        "paper1_local_base_smoke.tsv",
        # Every standard input path plus one U-TAE smoke; the U-TAE smoke
        # runner itself exercises all six U-TAE variants.
        [base_rows[index] for index in (0, 3, 6, 9, 12, 15)],
    )
    write_manifest(
        "paper1_local_ablation_smoke.tsv",
        [
            row
            for row in ablation_rows
            if row["seed"] == "0"
            and row["model"] != "utae_3t_bidirectional_dnbr"
        ],
    )

    registry = {
        "protocol": "paper1_pre60_post60_cov95_cap180_v1",
        "base_tasks": len(base_rows),
        "ablation_tasks": len(ablation_rows),
        "total_training_tasks": len(base_rows) + len(ablation_rows),
        "base_manifest": str(base_manifest),
        "ablation_manifest": str(ablation_manifest),
        "models": sorted(configs),
        "notes": [
            "Agriculture and HLS non-burn stress are inference-only.",
            "ImpactMesh pilot50 is inference-only.",
            "Hard wildfire positives from new804 are excluded.",
            "Only validation-selected best checkpoints are retained.",
        ],
    }
    (MANIFEST_DIR / "paper1_local_matrix_registry.json").write_text(
        json.dumps(registry, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(registry, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
