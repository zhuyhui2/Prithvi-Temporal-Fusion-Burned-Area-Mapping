#!/usr/bin/env python3
"""Fail closed when the frozen Paper 1 local matrix violates its protocol."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml


PROJECT = Path("/mmfs1/home/jta90/code/prithvi-burn")
PAPER1 = PROJECT / "paper1"
MANIFEST_DIR = PAPER1 / "data/manifests"
DATA_ROOT = PAPER1 / "data/new804_pre60_post60_cov95_cap180_v1"
LEGACY_DATA_TOKEN = "hls_burn_scars_sampledata/hls_burn_scars/temporalSamples"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def walk_strings(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from walk_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk_strings(item)
    elif isinstance(value, str):
        yield value


def assert_frames(model: str, config: dict) -> None:
    data = config.get("data", {})
    args = data.get("init_args", data)
    frame_order = args.get("image_frame_order", args.get("frame_order"))
    explicit = {
        "prithvi_target_residual_2t": ["t_minus", "t"],
        "prithvi_temporal_adapter_2t": ["t_minus", "t"],
    }
    expected = explicit.get(model)
    if expected is None:
        if "pre_2t" in model or "pre2_" in model:
            expected = ["t_minus", "t"]
        elif "post_2t" in model or "post2_" in model:
            expected = ["t", "t_plus"]
        elif "3t" in model:
            expected = ["t_minus", "t", "t_plus"]
    if expected is not None and list(frame_order or []) != expected:
        raise RuntimeError(f"{model} has frame_order={frame_order}; expected {expected}")

    if model in {
        "prithvi_target_residual_2t",
        "prithvi_temporal_adapter_2t",
        "prithvi_pre2_prechange_e2e",
        "prithvi_3t_cpre_only",
    }:
        if args.get("context_frame") != "t_minus" or args.get("change_direction") != "context_to_target":
            raise RuntimeError(f"{model} does not implement T-1 -> T change")
    if model in {"prithvi_post2_postchange_e2e", "prithvi_3t_cpost_only"}:
        if args.get("context_frame") != "t_plus" or args.get("change_direction") != "target_to_context":
            raise RuntimeError(f"{model} does not implement T -> T+1 change")
    if model in {
        "prithvi_3t_physical_e2e",
        "prithvi_3t_physical_branch_only",
        "prithvi_3t_physical_adapter",
        "prithvi_3t_physical_multiscale",
        "prithvi_3t_physical_freeze_encoder",
        "prithvi_3t_bidirectional_dnbr_only",
        "prithvi_bidirectional_target_residual_3t",
    } and args.get("context_frame") != "both":
        raise RuntimeError(f"{model} does not use both pre and post change evidence")

    if args.get("context_frame") in {"t_minus", "t_plus", "both"}:
        if args.get("mask_invalid_change") is not True:
            raise RuntimeError(f"{model} does not mask invalid physical-change pixels")


def validate_config(model: str, runner: str, path: Path) -> None:
    if PAPER1 not in path.parents:
        raise RuntimeError(f"Config is outside paper1: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    strings = list(walk_strings(config))
    legacy = [value for value in strings if LEGACY_DATA_TOKEN in value]
    if legacy:
        raise RuntimeError(f"Legacy data paths remain in {path}: {legacy[:3]}")
    if any("Prithvi-EO-2.0-300M-TL" in value for value in strings):
        raise RuntimeError(f"Paper 2 TL backbone leaked into Paper 1 config: {path}")

    if runner == "utae":
        data = config["data"]
        if not data.get("normalize_images") or data.get("mask_size") != 512:
            raise RuntimeError(f"UTAE normalization/mask protocol mismatch: {path}")
    else:
        data_args = config["data"]["init_args"]
        if model == "matched_official_recipe_single_t":
            if len(data_args.get("means", [])) != 6 or len(data_args.get("stds", [])) != 6:
                raise RuntimeError("Matched official recipe lacks published normalization")
            if data_args.get("no_label_replace") != -1:
                raise RuntimeError("Matched official recipe does not preserve ignore label -1")
        else:
            if not data_args.get("normalize_images") or data_args.get("mask_size") != 512:
                raise RuntimeError(f"Normalization/mask protocol mismatch: {path}")
        model_args = config["model"]["init_args"].get("model_args", {})
        if model_args.get("backbone") != "prithvi_eo_v2_300":
            raise RuntimeError(f"Wrong Paper 1 backbone in {path}")
        for callback in config.get("trainer", {}).get("callbacks", []):
            if callback.get("class_path", "").endswith("ModelCheckpoint"):
                args = callback.get("init_args", {})
                if args.get("save_top_k") != 1 or args.get("save_last") is not False:
                    raise RuntimeError(f"Checkpoint retention mismatch: {path}")
    assert_frames(model, config)


def main() -> None:
    if not (MANIFEST_DIR / "DATA_FREEZE_COMPLETE").is_file():
        raise RuntimeError("Frozen data marker is missing")
    expected = {
        "paper1_local_base_matrix.tsv": 27,
        "paper1_local_ablation_matrix.tsv": 48,
        "paper1_local_base_smoke.tsv": 6,
        "paper1_local_ablation_smoke.tsv": 15,
    }
    seen_runs: set[str] = set()
    seen_configs: set[tuple[str, str, Path]] = set()
    for name, count in expected.items():
        path = MANIFEST_DIR / name
        manifest_rows = rows(path)
        if len(manifest_rows) != count:
            raise RuntimeError(f"{name} has {len(manifest_rows)} rows; expected {count}")
        for row in manifest_rows:
            run_dir = row["run_dir"]
            if "smoke" not in name:
                if run_dir in seen_runs:
                    raise RuntimeError(f"Duplicate full run directory: {run_dir}")
                seen_runs.add(run_dir)
            config_path = Path(row["config"])
            seen_configs.add((row["model"], row["runner"], config_path))
            initializer = row["initializer_run_dir"]
            if initializer and not initializer.startswith(str(PAPER1 / "runs/local/base")):
                raise RuntimeError(f"Initializer is outside frozen Paper 1 base runs: {initializer}")
    for model, runner, config_path in seen_configs:
        validate_config(model, runner, config_path)

    split_counts = {
        name: len([line for line in (DATA_ROOT / "splits" / name).read_text().splitlines() if line])
        for name in ("train.txt", "val.txt", "test.txt")
    }
    if any(count <= 0 for count in split_counts.values()):
        raise RuntimeError(f"One or more filtered splits are empty: {split_counts}")
    registry = json.loads(
        (MANIFEST_DIR / "paper1_dataset_registry.json").read_text(encoding="utf-8")
    )
    frozen = registry["datasets"]["new804_pre60_post60_cov95_cap180_v1"]
    expected_counts = frozen["splits"]
    if split_counts != expected_counts:
        raise RuntimeError(
            f"Frozen split counts differ from the dataset registry: "
            f"actual={split_counts}, registry={expected_counts}"
        )
    if sum(split_counts.values()) != frozen["valid_count"]:
        raise RuntimeError(
            f"Filtered split total={sum(split_counts.values())} does not match "
            f"registry valid_count={frozen['valid_count']}"
        )
    print(
        "Paper 1 local preflight passed: 27 base tasks + 48 initialized/ablation tasks; "
        f"all configs use the common QA-valid source804 subset {split_counts}, valid chronology, "
        "normalized 512 protocol, and best-only checkpoint retention."
    )


if __name__ == "__main__":
    main()
