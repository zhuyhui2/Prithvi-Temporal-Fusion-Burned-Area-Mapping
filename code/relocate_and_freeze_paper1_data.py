#!/usr/bin/env python3
"""Validate and relocate the frozen Paper 1 datasets into paper1/data.

This command is intentionally strict and idempotent. It never rebuilds the two
negative stress sets, never includes the abandoned hard-positive set, and will
not publish a canonical data root unless every expected file passes QA.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import rasterio
import numpy as np


PROJECT = Path("/mmfs1/home/jta90/code/prithvi-burn")
NEW804_SOURCE = (
    PROJECT / "hls_burn_scars_sampledata/hls_burn_scars/temporalSamples"
)
NEW804_DEST = PROJECT / "paper1/data/new804_pre60_post60_cov95_cap180_v1"
AGRICULTURE_SOURCE = (
    PROJECT
    / "external_data/HLS_Agriculture_Harvest_Negative/hls_like_agriculture_harvest"
)
AGRICULTURE_DEST = PROJECT / "paper1/data/external/agriculture_harvest_negative_v1"
STRESS_SOURCE = PROJECT / "external_data/HLS_Stress_Tests/nonburn_false_positive_suite"
STRESS_DEST = PROJECT / "paper1/data/external/hls_nonburn_stress_v1"
IMPACTMESH_DEST = (
    PROJECT
    / "paper1/data/external/impactmesh_pilot50_pre60_post60_cov95_cap180_v1"
)
MANIFEST_DIR = PROJECT / "paper1/data/manifests"
SOURCE804_SELECTION = MANIFEST_DIR / "source804_valid_subset"
DATA_BUILD_SNAPSHOT = PROJECT / "paper1/code/data_build"

EXPECTED_BAND_ORDER = "BLUE,GREEN,RED,NIR_NARROW,SWIR_1,SWIR_2"
EXPECTED_BAND_ROLES = tuple(EXPECTED_BAND_ORDER.split(","))
EXPECTED_S30_CODES = ("B02", "B03", "B04", "B8A", "B11", "B12")


def sample_sets(samples_dir: Path) -> dict[str, dict[str, Path]]:
    suffixes = {
        "mask": ".mask.tif",
        "t_minus": "_merged_t-1.tif",
        "t_plus": "_merged_t+1.tif",
        "t": "_merged.tif",
    }
    result: dict[str, dict[str, Path]] = {}
    for role, suffix in suffixes.items():
        mapping: dict[str, Path] = {}
        for path in samples_dir.glob(f"*{suffix}"):
            key = path.name[: -len(suffix)]
            if key in mapping:
                raise RuntimeError(f"Duplicate {role} sample key: {key}")
            mapping[key] = path
        result[role] = mapping
    return result


def resolve_published_keys(root: Path) -> dict[str, str]:
    """Map published split/metadata keys to exactly one four-file sample key.

    Some legacy external sets append the selected HLS granule identifier to the
    TIFF basename while keeping a shorter, stable key in splits and metadata.
    The mapping is accepted only when it is complete and one-to-one.
    """

    split_dir = root / "splits"
    split_paths = sorted(split_dir.glob("*.txt"))
    if not split_paths:
        raise RuntimeError(f"No published splits found under {split_dir}")
    published: list[str] = []
    for path in split_paths:
        published.extend(line.strip() for line in path.read_text().splitlines() if line.strip())
    published = list(dict.fromkeys(published))

    sets = sample_sets(root / "Samples")
    complete = set.intersection(*(set(mapping) for mapping in sets.values()))
    resolved: dict[str, str] = {}
    used: set[str] = set()
    for key in published:
        matches = [sample_key for sample_key in complete if key == sample_key or key in sample_key]
        if len(matches) != 1:
            raise RuntimeError(
                f"Published key={key!r} resolves to {len(matches)} complete samples under {root}"
            )
        sample_key = matches[0]
        if sample_key in used:
            raise RuntimeError(f"Multiple published keys resolve to sample={sample_key!r}")
        resolved[key] = sample_key
        used.add(sample_key)
    return resolved


def image_valid_mask(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        image = src.read().astype(np.float32)
        nodata = src.nodata
    valid = np.all(np.isfinite(image) & (image > -9990), axis=0)
    if nodata is not None and np.isfinite(nodata):
        valid &= np.all(~np.isclose(image, nodata), axis=0)
    return valid


def canonicalize_band_metadata(path: Path, *, allow_documented_legacy: bool) -> None:
    with rasterio.open(path, "r+") as src:
        descriptions = tuple((value or "").upper() for value in src.descriptions)
        tag_order = tuple(value.upper() for value in src.tags().get("band_order", "").split(",") if value)
        verified = descriptions in (EXPECTED_BAND_ROLES, EXPECTED_S30_CODES) or tag_order in (
            EXPECTED_BAND_ROLES,
            EXPECTED_S30_CODES,
        )
        if not verified:
            if not allow_documented_legacy or "HLS.S30." not in path.name or src.count != 6:
                raise RuntimeError(f"Unverifiable six-band semantics: {path}")
            provenance = "documented_legacy_HLS_S30_order"
        else:
            provenance = "verified_existing_band_metadata"
        for index, role in enumerate(EXPECTED_BAND_ROLES, start=1):
            src.set_band_description(index, role)
            src.update_tags(index, semantic_band=role)
        src.update_tags(
            band_order=EXPECTED_BAND_ORDER,
            band_semantics_provenance=provenance,
        )


def canonicalize_target_support_masks(
    root: Path,
    *,
    allow_documented_legacy_context: bool = False,
) -> dict:
    """Normalize labels and ignore only invalid target-frame pixels.

    Context-frame gaps are intentionally not removed from the primary label
    support. Loaders mean-impute those pixels after normalization. Complete
    three-frame support is retained only as an internal data-QA diagnostic and
    is never used to filter labels or calculate reported metrics.
    """

    sets = sample_sets(root / "Samples")
    keys = sorted(set(sets["t"]) & set(sets["t_minus"]) & set(sets["t_plus"]) & set(sets["mask"]))
    rows = []
    for key in keys:
        canonicalize_band_metadata(sets["t"][key], allow_documented_legacy=True)
        canonicalize_band_metadata(
            sets["t_minus"][key],
            allow_documented_legacy=allow_documented_legacy_context,
        )
        canonicalize_band_metadata(
            sets["t_plus"][key],
            allow_documented_legacy=allow_documented_legacy_context,
        )
        target_valid = image_valid_mask(sets["t"][key])
        common_valid = (
            target_valid
            & image_valid_mask(sets["t_minus"][key])
            & image_valid_mask(sets["t_plus"][key])
        )
        mask_path = sets["mask"][key]
        with rasterio.open(mask_path) as src:
            mask = src.read(1).astype(np.int16)
            profile = src.profile.copy()
            nodata = src.nodata
            tags = src.tags()
        if nodata is not None:
            mask[mask == int(nodata)] = -1
        mask[mask < 0] = -1
        unsupported = set(int(value) for value in np.unique(mask)) - {-1, 0, 1}
        if unsupported:
            raise RuntimeError(f"Unsupported labels for {mask_path}: {sorted(unsupported)}")
        mask[~target_valid] = -1
        temporary = mask_path.with_name(f".{mask_path.name}.canonical.tmp.tif")
        profile.update(dtype="int16", count=1, nodata=-1, compress="LZW")
        output_tags = dict(tags)
        output_tags.update(
            primary_evaluation_support="valid_target_frame_and_label",
            context_nodata_policy="normalized_mean_imputation_zero",
        )
        with rasterio.open(temporary, "w", **profile) as dst:
            dst.write(mask, 1)
            dst.update_tags(**output_tags)
        os.replace(temporary, mask_path)
        labeled = mask >= 0
        rows.append(
            {
                "key": key,
                "target_valid_fraction": f"{float(target_valid.mean()):.8f}",
                "three_frame_common_valid_fraction": f"{float(common_valid.mean()):.8f}",
                "primary_labeled_pixels": int(labeled.sum()),
                "primary_burned_pixels": int(np.count_nonzero(mask == 1)),
                "primary_unburned_pixels": int(np.count_nonzero(mask == 0)),
            }
        )
    qa_dir = root / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    path = qa_dir / "target_support_and_common_support.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    split_dir = root / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    published_mapping = resolve_published_keys(root)
    if set(published_mapping.values()) != set(keys):
        raise RuntimeError(
            f"Published split keys do not cover all canonical samples under {root}: "
            f"published={len(published_mapping)}, samples={len(keys)}"
        )
    (split_dir / "inference_all.txt").write_text(
        "".join(f"{key}\n" for key in published_mapping), encoding="utf-8"
    )
    return {
        "support_policy": "primary=valid T+label; context nodata=normalized zero",
        "support_manifest": str(path),
        "inference_split": str(split_dir / "inference_all.txt"),
        "mean_target_valid_fraction": sum(float(row["target_valid_fraction"]) for row in rows) / len(rows),
        "mean_three_frame_common_valid_fraction": sum(
            float(row["three_frame_common_valid_fraction"]) for row in rows
        ) / len(rows),
    }


def validate_four_file_dataset(
    root: Path,
    expected_count: int,
    *,
    temporal_protocols: dict[str, str] | None,
) -> dict:
    samples_dir = root / "Samples"
    if not samples_dir.is_dir():
        raise RuntimeError(f"Missing Samples directory: {samples_dir}")
    sets = sample_sets(samples_dir)
    counts = {name: len(paths) for name, paths in sets.items()}
    if any(value != expected_count for value in counts.values()):
        raise RuntimeError(
            f"Unexpected four-file counts under {samples_dir}: {counts}; "
            f"expected each={expected_count}"
        )
    reference = set(sets["t"])
    for role, paths in sets.items():
        if set(paths) != reference:
            raise RuntimeError(
                f"Four-file key mismatch for {role}: "
                f"missing={sorted(reference - set(paths))[:5]}, "
                f"extra={sorted(set(paths) - reference)[:5]}"
            )

    for key in sorted(reference):
        for role in ("t_minus", "t", "t_plus"):
            path = sets[role][key]
            with rasterio.open(path) as src:
                if (src.count, src.height, src.width) != (6, 512, 512):
                    raise RuntimeError(
                        f"Invalid image shape/count for {path}: "
                        f"{src.count}x{src.height}x{src.width}"
                    )
                tags = src.tags()
                band_order = tags.get("band_order")
                tag_order = tuple(
                    value.upper()
                    for value in (band_order or "").split(",")
                    if value
                )
                descriptions = tuple((value or "").upper() for value in src.descriptions)
                verified_order = tag_order in (EXPECTED_BAND_ROLES, EXPECTED_S30_CODES)
                verified_descriptions = descriptions in (
                    EXPECTED_BAND_ROLES,
                    EXPECTED_S30_CODES,
                )
                if not (verified_order or verified_descriptions):
                    raise RuntimeError(
                        f"Unverifiable band order for {path}: "
                        f"tag={band_order}, descriptions={descriptions}"
                    )
                if temporal_protocols is not None and role != "t":
                    expected_direction = "t-1" if role == "t_minus" else "t+1"
                    expected_protocol = temporal_protocols[role]
                    if tags.get("temporal_direction") != expected_direction:
                        raise RuntimeError(f"Wrong temporal direction for {path}")
                    if tags.get("temporal_protocol") != expected_protocol:
                        raise RuntimeError(f"Wrong temporal protocol for {path}")
                    lag_key = (
                        "pre_target_min_lag_days"
                        if role == "t_minus"
                        else "post_target_min_lag_days"
                    )
                    if tags.get(lag_key) != "60":
                        raise RuntimeError(f"Wrong minimum temporal lag for {path}")
        with rasterio.open(sets["mask"][key]) as src:
            if (src.count, src.height, src.width) != (1, 512, 512):
                raise RuntimeError(f"Invalid mask shape/count for {sets['mask'][key]}")
            values = {int(value) for value in np.unique(src.read(1))}
            if not values.issubset({-1, 0, 1}) or src.nodata != -1:
                raise RuntimeError(
                    f"Non-canonical labels/nodata for {sets['mask'][key]}: "
                    f"values={sorted(values)}, nodata={src.nodata}"
                )
    return {"count": expected_count, "keys": sorted(reference), "counts": counts}


def validate_new804(root: Path) -> dict:
    split_dir = root / "splits"
    split_keys: dict[str, list[str]] = {}
    for name in ("train.txt", "val.txt", "test.txt"):
        path = split_dir / name
        if not path.is_file():
            raise RuntimeError(f"Missing split: {path}")
        keys = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        if not keys or len(keys) != len(set(keys)):
            raise RuntimeError(f"Invalid {name}: count={len(keys)}, unique={len(set(keys))}")
        split_keys[name] = keys
    all_split_keys = [key for keys in split_keys.values() for key in keys]
    if len(set(all_split_keys)) != len(all_split_keys):
        raise RuntimeError("Filtered train/val/test splits overlap")
    expected_count = len(all_split_keys)
    summary = validate_four_file_dataset(
        root,
        expected_count,
        temporal_protocols={
            "t_minus": "pre_target_minlag_v1",
            "t_plus": "post_target_minlag_v1",
        },
    )

    metadata = root / "TLmeta_sample_metadata.csv"
    if not metadata.is_file():
        raise RuntimeError(f"Missing frozen metadata: {metadata}")
    with metadata.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != expected_count:
        raise RuntimeError(
            f"Metadata has {len(rows)} rows; expected filtered count {expected_count}"
        )
    metadata_keys = [row.get("key", "") for row in rows]
    if set(metadata_keys) != set(all_split_keys) or len(metadata_keys) != len(set(metadata_keys)):
        raise RuntimeError("Filtered metadata keys do not exactly match filtered splits")
    metadata_files = {row["merged_file"] for row in rows}
    sample_files = {path.name for path in (root / "Samples").glob("*_merged.tif")}
    if metadata_files != sample_files:
        raise RuntimeError("Filtered metadata merged_file values do not match Samples")
    required = {
        "t_minus_protocol",
        "t_minus_min_target_lag_days",
        "t_plus_protocol",
        "t_plus_min_target_lag_days",
    }
    missing_columns = required - set(rows[0])
    if missing_columns:
        raise RuntimeError(f"Metadata missing final protocol columns: {missing_columns}")
    if any(
        row["t_minus_protocol"] != "pre_target_minlag_v1"
        or row["t_minus_min_target_lag_days"] != "60"
        or row["t_plus_protocol"] != "post_target_minlag_v1"
        or row["t_plus_min_target_lag_days"] != "60"
        for row in rows
    ):
        raise RuntimeError("Metadata contains non-final temporal protocol rows")
    summary["source_count"] = 804
    summary["valid_count"] = expected_count
    summary["excluded_count"] = 804 - expected_count
    summary["splits"] = {name: len(keys) for name, keys in split_keys.items()}
    summary["metadata_rows"] = len(rows)
    return summary


def move_directory(source: Path, destination: Path) -> None:
    if destination.exists():
        if source.exists():
            raise RuntimeError(f"Both source and destination exist: {source}, {destination}")
        return
    if not source.exists():
        raise RuntimeError(f"Missing source dataset: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.replace(source, destination)


def move_dataset_components(source: Path, destination: Path, names: tuple[str, ...]) -> None:
    if destination.exists():
        if any((source / name).exists() for name in names):
            raise RuntimeError(f"Both source and destination dataset content exist: {source}")
        return
    staging = destination.with_name(destination.name + ".staging")
    if staging.exists():
        raise RuntimeError(f"Unresolved relocation staging directory: {staging}")
    staging.mkdir(parents=True)
    for name in names:
        path = source / name
        if path.exists():
            os.replace(path, staging / name)
    if not (staging / "Samples").is_dir() or not (staging / "splits").is_dir():
        raise RuntimeError(f"Canonical dataset components missing under {source}")
    os.replace(staging, destination)


def move_published_external_dataset(source: Path, destination: Path) -> int:
    """Move only samples admitted by the source splits, leaving stale artifacts behind."""

    if destination.exists():
        return len(resolve_published_keys(destination))
    mapping = resolve_published_keys(source)
    sets = sample_sets(source / "Samples")
    staging = destination.with_name(destination.name + ".staging")
    if staging.exists():
        raise RuntimeError(f"Unresolved relocation staging directory: {staging}")
    (staging / "Samples").mkdir(parents=True)
    for sample_key in mapping.values():
        for paths in sets.values():
            os.replace(paths[sample_key], staging / "Samples" / paths[sample_key].name)
    for name in (
        "splits",
        "TLmeta_sample_metadata.csv",
        "nonburn_false_positive_manifest.json",
        "candidate_failures.csv",
    ):
        path = source / name
        if path.exists():
            os.replace(path, staging / name)
    os.replace(staging, destination)
    return len(mapping)


def load_source804_selection() -> tuple[list[dict[str, str]], dict]:
    valid_path = SOURCE804_SELECTION / "valid_samples.csv"
    summary_path = SOURCE804_SELECTION / "summary.json"
    if not valid_path.is_file() or not summary_path.is_file():
        raise RuntimeError(
            "The source804 QA-valid subset has not been finalized: "
            f"{SOURCE804_SELECTION}"
        )
    with valid_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not rows or len(rows) != summary.get("valid_total"):
        raise RuntimeError("source804 valid-sample manifest is empty or inconsistent")
    keys = [row["key"] for row in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("source804 valid-sample manifest contains duplicate keys")
    return rows, summary


def validate_selected_source(source: Path, rows: list[dict[str, str]]) -> None:
    samples_dir = source / "Samples"
    for row in rows:
        merged = row["merged_file"]
        expected = (
            merged,
            merged.replace("_merged.tif", "_merged_t-1.tif"),
            merged.replace("_merged.tif", "_merged_t+1.tif"),
            merged.replace("_merged.tif", ".mask.tif"),
        )
        missing = [name for name in expected if not (samples_dir / name).is_file()]
        if missing:
            raise RuntimeError(f"Selected key={row['key']} is incomplete: {missing}")


def move_new804(source: Path, destination: Path, rows: list[dict[str, str]]) -> None:
    if destination.exists():
        validate_new804(destination)
        return
    staging = destination.with_name(destination.name + ".staging")
    if staging.exists():
        raise RuntimeError(f"Unresolved relocation staging directory: {staging}")
    staging.mkdir(parents=True)
    (staging / "Samples").mkdir()
    source_samples = source / "Samples"
    selected_names: list[str] = []
    for row in rows:
        merged = row["merged_file"]
        selected_names.extend(
            (
                merged,
                merged.replace("_merged.tif", "_merged_t-1.tif"),
                merged.replace("_merged.tif", "_merged_t+1.tif"),
                merged.replace("_merged.tif", ".mask.tif"),
            )
        )
    if len(selected_names) != len(set(selected_names)):
        raise RuntimeError("Duplicate TIFF names in source804 valid selection")
    for name in selected_names:
        path = source_samples / name
        if not path.is_file():
            raise RuntimeError(f"Missing selected source TIFF: {path}")
        os.replace(path, staging / "Samples" / name)

    # Filtered splits and metadata are generated from the immutable original split roles.
    shutil.copytree(SOURCE804_SELECTION / "splits", staging / "splits")
    shutil.copy2(
        SOURCE804_SELECTION / "TLmeta_sample_metadata.csv",
        staging / "TLmeta_sample_metadata.csv",
    )
    shutil.copytree(SOURCE804_SELECTION, staging / "qa_selection")
    os.replace(staging, destination)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_inventory(dataset_roots: dict[str, Path], summaries: dict[str, dict]) -> None:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    inventory_path = MANIFEST_DIR / "paper1_dataset_inventory.csv"
    rows = []
    for dataset, root in dataset_roots.items():
        for path in sorted(root.rglob("*.tif")):
            rows.append(
                {
                    "dataset": dataset,
                    "relative_path": str(path.relative_to(PROJECT / "paper1")),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
    temporary = inventory_path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("dataset", "relative_path", "bytes", "sha256")
        )
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, inventory_path)

    registry = {
        "protocol": "paper1_pre60_post60_cov95_cap180_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_dataset": "new804_pre60_post60_cov95_cap180_v1",
        "inference_only": [
            "impactmesh_pilot50_pre60_post60_cov95_cap180_v1",
            "agriculture_harvest_negative_v1",
            "hls_nonburn_stress_v1",
        ],
        "excluded": ["hard_wildfire_positives_from_new804"],
        "datasets": {
            name: {"root": str(root), **summaries[name]}
            for name, root in dataset_roots.items()
        },
        "inventory": str(inventory_path),
    }
    registry_path = MANIFEST_DIR / "paper1_dataset_registry.json"
    temporary = registry_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(registry, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, registry_path)
    (MANIFEST_DIR / "DATA_FREEZE_COMPLETE").write_text(
        registry["created_utc"] + "\n", encoding="utf-8"
    )


def snapshot_data_build_sources() -> None:
    DATA_BUILD_SNAPSHOT.mkdir(parents=True, exist_ok=True)
    sources = (
        PROJECT / "code/build_temporal_hls_lab.py",
        PROJECT / "experiments/temporal_tplus_post60_20260810/update_temporal_metadata_pre60_post60.py",
        PROJECT / "experiments/temporal_tminus_pre60_20260810/rebuild_tminus_pre60_array.slurm",
        PROJECT / "experiments/temporal_tplus_post60_20260810/rebuild_tplus_post60_array.slurm",
    )
    for source in sources:
        if not source.is_file():
            raise RuntimeError(f"Required data-build source is missing: {source}")
        shutil.copy2(source, DATA_BUILD_SNAPSHOT / source.name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.project.resolve() != PROJECT.resolve():
        raise RuntimeError(f"This frozen protocol only supports project root {PROJECT}")

    # Validate the frozen common subset before any move. ImpactMesh is already under paper1.
    source804_rows, source804_selection_summary = load_source804_selection()
    if NEW804_DEST.exists():
        validate_new804(NEW804_DEST)
    else:
        validate_selected_source(NEW804_SOURCE, source804_rows)
    agriculture_validation_root = (
        AGRICULTURE_DEST if AGRICULTURE_DEST.exists() else AGRICULTURE_SOURCE
    )
    agriculture_summary = validate_four_file_dataset(
        agriculture_validation_root, 26, temporal_protocols=None
    )
    stress_validation_root = STRESS_DEST if STRESS_DEST.exists() else STRESS_SOURCE
    stress_published_count = len(resolve_published_keys(stress_validation_root))
    if stress_published_count != 38:
        raise RuntimeError(
            f"The published HLS stress set must contain 38 accepted samples, got "
            f"{stress_published_count}"
        )
    impact_manifest = IMPACTMESH_DEST / "qa/final_valid_manifest.csv"
    if not impact_manifest.is_file():
        raise RuntimeError(f"ImpactMesh pilot50 QA manifest is missing: {impact_manifest}")
    with impact_manifest.open(newline="", encoding="utf-8") as handle:
        impact_rows = list(csv.DictReader(handle))
    if not impact_rows:
        raise RuntimeError("ImpactMesh final valid manifest is empty")
    impact_count = len(impact_rows)
    impact_summary = validate_four_file_dataset(
        IMPACTMESH_DEST,
        impact_count,
        temporal_protocols={
            "t_minus": "p1_impactmesh_realhls_pre60_post60_cov95_cap180_v1",
            "t_plus": "p1_impactmesh_realhls_pre60_post60_cov95_cap180_v1",
        },
    )

    move_new804(NEW804_SOURCE, NEW804_DEST, source804_rows)
    move_dataset_components(
        AGRICULTURE_SOURCE,
        AGRICULTURE_DEST,
        (
            "Samples",
            "splits",
            "TLmeta_sample_metadata.csv",
            "agriculture_harvest_negative_manifest.json",
            "candidate_failures.csv",
        ),
    )
    moved_stress_count = move_published_external_dataset(STRESS_SOURCE, STRESS_DEST)
    if moved_stress_count != stress_published_count:
        raise RuntimeError("HLS stress relocation changed the published sample count")

    support_summaries = {
        "new804_pre60_post60_cov95_cap180_v1": canonicalize_target_support_masks(NEW804_DEST),
        "impactmesh_pilot50_pre60_post60_cov95_cap180_v1": canonicalize_target_support_masks(IMPACTMESH_DEST),
        "agriculture_harvest_negative_v1": canonicalize_target_support_masks(AGRICULTURE_DEST),
        "hls_nonburn_stress_v1": canonicalize_target_support_masks(
            STRESS_DEST,
            allow_documented_legacy_context=True,
        ),
    }

    # Revalidate canonical destinations before publishing the freeze marker.
    summaries = {
        "new804_pre60_post60_cov95_cap180_v1": validate_new804(NEW804_DEST),
        "impactmesh_pilot50_pre60_post60_cov95_cap180_v1": validate_four_file_dataset(
            IMPACTMESH_DEST,
            impact_count,
            temporal_protocols={
                "t_minus": "p1_impactmesh_realhls_pre60_post60_cov95_cap180_v1",
                "t_plus": "p1_impactmesh_realhls_pre60_post60_cov95_cap180_v1",
            },
        ),
        "agriculture_harvest_negative_v1": validate_four_file_dataset(
            AGRICULTURE_DEST, 26, temporal_protocols=None
        ),
        "hls_nonburn_stress_v1": validate_four_file_dataset(
            STRESS_DEST, stress_published_count, temporal_protocols=None
        ),
    }
    for name, support in support_summaries.items():
        summaries[name].update(support)
    # Keep pre-move summaries in scope so validation cannot be optimized away.
    assert source804_selection_summary and agriculture_summary and impact_summary
    snapshot_data_build_sources()
    write_inventory(
        {
            "new804_pre60_post60_cov95_cap180_v1": NEW804_DEST,
            "impactmesh_pilot50_pre60_post60_cov95_cap180_v1": IMPACTMESH_DEST,
            "agriculture_harvest_negative_v1": AGRICULTURE_DEST,
            "hls_nonburn_stress_v1": STRESS_DEST,
        },
        summaries,
    )
    print(json.dumps(summaries, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
