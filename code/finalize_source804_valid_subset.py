#!/usr/bin/env python3
"""Freeze the common QA-valid subset derived from the original 804 samples.

The source split membership is preserved. A sample is retained only when its
T-1, T, T+1, and mask files are all present and aligned, all three images pass
the final coverage protocol, and the mask uses {-1, 0, 1}.
No source imagery or split file is modified by this command.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio


PROJECT = Path("/mmfs1/home/jta90/code/prithvi-burn")
SOURCE_ROOT = PROJECT / "hls_burn_scars_sampledata/hls_burn_scars/temporalSamples"
OUTPUT_ROOT = PROJECT / "paper1/data/manifests/source804_valid_subset"
SOURCE_SPLIT_COUNTS = {"train": 524, "val": 160, "test": 120}
MIN_VALID_FRACTION = 0.95
MIN_TARGET_VALID_FRACTION = 0.95
MIN_SPLIT_RETENTION_FRACTION = 0.50
PRE_LAG_DAYS = 60
POST_LAG_DAYS = 60
MAX_TEMPORAL_OFFSET_DAYS = 180


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_source_splits(split_dir: Path) -> tuple[dict[str, list[str]], dict[str, str]]:
    splits: dict[str, list[str]] = {}
    key_to_split: dict[str, str] = {}
    for split, expected in SOURCE_SPLIT_COUNTS.items():
        path = split_dir / f"{split}.txt"
        keys = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(keys) != expected or len(keys) != len(set(keys)):
            raise RuntimeError(
                f"Source {split} split has count={len(keys)}, unique={len(set(keys))}; "
                f"expected {expected}."
            )
        overlap = set(keys) & set(key_to_split)
        if overlap:
            raise RuntimeError(f"Source splits overlap: {sorted(overlap)[:5]}")
        splits[split] = keys
        key_to_split.update({key: split for key in keys})
    if len(key_to_split) != sum(SOURCE_SPLIT_COUNTS.values()):
        raise RuntimeError("Source splits do not contain exactly the original 804 unique keys")
    return splits, key_to_split


def read_metadata(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
    if not {"key", "merged_file", "t_date"}.issubset(fieldnames):
        raise RuntimeError("Metadata must contain key, merged_file, and t_date")
    keys = [row["key"] for row in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("Metadata contains duplicate sample keys")
    return fieldnames, rows


def four_paths(samples_dir: Path, merged_file: str) -> dict[str, Path]:
    if not merged_file.endswith("_merged.tif"):
        raise ValueError(f"Unexpected merged filename: {merged_file}")
    return {
        "t": samples_dir / merged_file,
        "t_minus": samples_dir / merged_file.replace("_merged.tif", "_merged_t-1.tif"),
        "t_plus": samples_dir / merged_file.replace("_merged.tif", "_merged_t+1.tif"),
        "mask": samples_dir / merged_file.replace("_merged.tif", ".mask.tif"),
    }


def read_normalized_mask(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        mask = src.read(1).astype(np.int16)
        nodata = src.nodata
    if nodata is not None:
        mask[mask == int(nodata)] = -1
    mask[mask < 0] = -1
    return mask


def mask_values(path: Path) -> set[int]:
    values: set[int] = set()
    values.update(int(value) for value in np.unique(read_normalized_mask(path)))
    return values


def sample_strata(row: dict[str, str]) -> tuple[str, str]:
    year = row.get("t_year") or row.get("t_date", "")[:4] or "unknown"
    match = re.match(r"^T(\d{2})", row["key"])
    utm_zone = f"T{match.group(1)}" if match else "unknown"
    return year, utm_zone


def inspect_sample(builder, updater, samples_dir: Path, row: dict[str, str]) -> dict:
    paths = four_paths(samples_dir, row["merged_file"])
    missing = [role for role, path in paths.items() if not path.is_file()]
    if missing:
        raise RuntimeError(f"missing files: {missing}")

    profiles = {}
    for role, path in paths.items():
        with rasterio.open(path) as src:
            expected_count = 1 if role == "mask" else 6
            if (src.count, src.height, src.width) != (expected_count, 512, 512):
                raise RuntimeError(
                    f"{role} shape/count={src.count}x{src.height}x{src.width}; "
                    f"expected {expected_count}x512x512"
                )
            profiles[role] = (src.crs, src.transform, src.width, src.height)
    target_grid = profiles["t"]
    misaligned = [role for role, profile in profiles.items() if profile != target_grid]
    if misaligned:
        raise RuntimeError(f"grid mismatch relative to T: {misaligned}")

    label = read_normalized_mask(paths["mask"])
    labels = {int(value) for value in np.unique(label)}
    if not labels.issubset({-1, 0, 1}):
        raise RuntimeError(f"unsupported mask labels: {sorted(labels)}")
    # The original official target TIFFs predate semantic GeoTIFF tags. Their
    # documented S30 channel order is accepted only for the target role; both
    # rebuilt temporal frames must carry machine-verifiable semantics.
    t_semantics_verified = builder.has_expected_band_semantics(paths["t"])
    if not t_semantics_verified and "HLS.S30." not in paths["t"].name:
        raise RuntimeError("T band semantics are neither tagged nor an official HLS.S30 target")
    if not builder.has_expected_band_semantics(paths["t_minus"]):
        raise RuntimeError("T-1 band semantics are invalid")
    if not builder.has_expected_band_semantics(paths["t_plus"]):
        raise RuntimeError("T+1 band semantics are invalid")

    t_date = updater.parse_date(row["t_date"])
    pre_tags = updater.read_verified_tags(
        paths["t_minus"],
        "t-1",
        updater.TMINUS_PROTOCOL,
        "pre_target_min_lag_days",
        PRE_LAG_DAYS,
        t_date,
        MAX_TEMPORAL_OFFSET_DAYS,
    )
    post_tags = updater.read_verified_tags(
        paths["t_plus"],
        "t+1",
        updater.TPLUS_PROTOCOL,
        "post_target_min_lag_days",
        POST_LAG_DAYS,
        t_date,
        MAX_TEMPORAL_OFFSET_DAYS,
    )

    target_valid = builder.valid_pixel_mask(paths["t"])
    target_valid_fraction = float(target_valid.mean())
    if target_valid_fraction < MIN_TARGET_VALID_FRACTION:
        raise RuntimeError(
            f"T absolute coverage={target_valid_fraction:.6f} < "
            f"{MIN_TARGET_VALID_FRACTION:.2f}"
        )
    pre_coverage = builder.temporal_valid_fraction(paths["t_minus"], reference_tif=paths["t"])
    post_coverage = builder.temporal_valid_fraction(paths["t_plus"], reference_tif=paths["t"])
    if pre_coverage < MIN_VALID_FRACTION:
        raise RuntimeError(f"T-1 coverage={pre_coverage:.6f} < {MIN_VALID_FRACTION:.2f}")
    if post_coverage < MIN_VALID_FRACTION:
        raise RuntimeError(f"T+1 coverage={post_coverage:.6f} < {MIN_VALID_FRACTION:.2f}")

    common_valid = (
        builder.valid_pixel_mask(paths["t"])
        & builder.valid_pixel_mask(paths["t_minus"])
        & builder.valid_pixel_mask(paths["t_plus"])
    )
    target_labeled = target_valid & (label >= 0)
    burned = int(np.count_nonzero(target_labeled & (label == 1)))
    unburned = int(np.count_nonzero(target_labeled & (label == 0)))
    if burned + unburned == 0:
        raise RuntimeError("No labeled pixels remain on the valid target-frame support")

    year, utm_zone = sample_strata(row)
    return {
        "key": row["key"],
        "year": year,
        "utm_zone": utm_zone,
        "merged_file": row["merged_file"],
        "target_valid_fraction": f"{target_valid_fraction:.8f}",
        "t_minus_coverage": f"{pre_coverage:.8f}",
        "t_plus_coverage": f"{post_coverage:.8f}",
        "t_minus_window_start": pre_tags["temporal_window_start"],
        "t_minus_window_end": pre_tags["temporal_window_end"],
        "t_plus_window_start": post_tags["temporal_window_start"],
        "t_plus_window_end": post_tags["temporal_window_end"],
        "label_values": ",".join(str(value) for value in sorted(labels)),
        "t_band_semantics": "tagged" if t_semantics_verified else "official_s30_order_assumed",
        "common_valid_fraction": f"{float(common_valid.mean()):.8f}",
        "target_valid_burned_pixels": burned,
        "target_valid_unburned_pixels": unburned,
    }


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()

    builder = load_module("paper1_temporal_builder", PROJECT / "code/build_temporal_hls_lab.py")
    updater = load_module(
        "paper1_temporal_metadata_updater",
        PROJECT
        / "experiments/temporal_tplus_post60_20260810/update_temporal_metadata_pre60_post60.py",
    )
    builder.MIN_VALID_FRACTION_AGAINST_MERGED = MIN_VALID_FRACTION

    splits, key_to_split = read_source_splits(args.source_root / "splits")
    metadata_path = args.source_root / "TLmeta_sample_metadata.csv"
    _, metadata_rows = read_metadata(metadata_path)
    metadata_by_key = {row["key"]: row for row in metadata_rows}
    if set(metadata_by_key) != set(key_to_split):
        raise RuntimeError(
            "Source metadata/split key mismatch: "
            f"missing_metadata={sorted(set(key_to_split) - set(metadata_by_key))[:5]}, "
            f"extra_metadata={sorted(set(metadata_by_key) - set(key_to_split))[:5]}"
        )

    valid_rows: list[dict] = []
    excluded_rows: list[dict] = []
    samples_dir = args.source_root / "Samples"
    for split in ("train", "val", "test"):
        for key in splits[split]:
            metadata_row = metadata_by_key[key]
            try:
                result = inspect_sample(builder, updater, samples_dir, metadata_row)
                result["split"] = split
                valid_rows.append(result)
            except Exception as exc:
                year, utm_zone = sample_strata(metadata_row)
                excluded_rows.append(
                    {
                        "key": key,
                        "year": year,
                        "utm_zone": utm_zone,
                        "split": split,
                        "merged_file": metadata_row["merged_file"],
                        "reason": str(exc),
                    }
                )

    retained = Counter(row["split"] for row in valid_rows)
    excluded = Counter(row["split"] for row in excluded_rows)
    missing_splits = [split for split in SOURCE_SPLIT_COUNTS if retained[split] == 0]
    if missing_splits:
        raise RuntimeError(f"No valid samples remain in splits: {missing_splits}")
    retention_fraction = {
        split: retained[split] / SOURCE_SPLIT_COUNTS[split] for split in SOURCE_SPLIT_COUNTS
    }
    too_small = {
        split: fraction
        for split, fraction in retention_fraction.items()
        if fraction < MIN_SPLIT_RETENTION_FRACTION
    }
    if too_small:
        raise RuntimeError(
            "QA exclusions removed too much of one or more original splits: "
            f"{too_small}; minimum={MIN_SPLIT_RETENTION_FRACTION:.2f}"
        )
    class_pixels = {
        split: {
            "burned": sum(int(row["target_valid_burned_pixels"]) for row in valid_rows if row["split"] == split),
            "unburned": sum(int(row["target_valid_unburned_pixels"]) for row in valid_rows if row["split"] == split),
        }
        for split in SOURCE_SPLIT_COUNTS
    }
    missing_class = [
        split for split, counts in class_pixels.items() if min(counts.values()) <= 0
    ]
    if missing_class:
        raise RuntimeError(f"Filtered splits lack one or more classes: {missing_class}")

    staging = args.output_root.with_name(args.output_root.name + ".staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    (staging / "splits").mkdir()

    valid_fieldnames = [
        "key",
        "year",
        "utm_zone",
        "split",
        "merged_file",
        "target_valid_fraction",
        "t_minus_coverage",
        "t_plus_coverage",
        "t_minus_window_start",
        "t_minus_window_end",
        "t_plus_window_start",
        "t_plus_window_end",
        "label_values",
        "t_band_semantics",
        "common_valid_fraction",
        "target_valid_burned_pixels",
        "target_valid_unburned_pixels",
    ]
    write_csv(staging / "valid_samples.csv", valid_rows, valid_fieldnames)
    write_csv(
        staging / "excluded_samples.csv",
        excluded_rows,
        ["key", "year", "utm_zone", "split", "merged_file", "reason"],
    )

    valid_keys = {row["key"] for row in valid_rows}
    (staging / "valid_keys.txt").write_text(
        "".join(f"{row['key']}\n" for row in valid_rows), encoding="utf-8"
    )
    for split in ("train", "val", "test"):
        filtered = [key for key in splits[split] if key in valid_keys]
        (staging / "splits" / f"{split}.txt").write_text(
            "".join(f"{key}\n" for key in filtered), encoding="utf-8"
        )

    metadata_summary = updater.update_metadata(
        samples_dir,
        metadata_path,
        PRE_LAG_DAYS,
        POST_LAG_DAYS,
        MAX_TEMPORAL_OFFSET_DAYS,
        include_keys=valid_keys,
        output_csv=staging / "TLmeta_sample_metadata.csv",
    )
    summary = {
        "protocol": "source804_valid_pre60_post60_cov95_cap180_v1",
        "source_total": len(key_to_split),
        "valid_total": len(valid_rows),
        "excluded_total": len(excluded_rows),
        "source_split_counts": SOURCE_SPLIT_COUNTS,
        "valid_split_counts": {split: retained[split] for split in SOURCE_SPLIT_COUNTS},
        "excluded_split_counts": {split: excluded[split] for split in SOURCE_SPLIT_COUNTS},
        "valid_year_counts": dict(sorted(Counter(row["year"] for row in valid_rows).items())),
        "excluded_year_counts": dict(
            sorted(Counter(row["year"] for row in excluded_rows).items())
        ),
        "valid_utm_zone_counts": dict(
            sorted(Counter(row["utm_zone"] for row in valid_rows).items())
        ),
        "excluded_utm_zone_counts": dict(
            sorted(Counter(row["utm_zone"] for row in excluded_rows).items())
        ),
        "exclusion_reason_counts": dict(
            sorted(Counter(row["reason"] for row in excluded_rows).items())
        ),
        "split_retention_fraction": retention_fraction,
        "target_support_class_pixels": class_pixels,
        "selection_rule": (
            "Complete aligned T-1/T/T+1/mask; six-band temporal semantics; labels in "
            "{-1,0,1}; strict pre/post 60-day lag within 180 days; T absolute "
            "coverage and T-relative temporal coverage >= 0.95."
        ),
        "metadata": metadata_summary,
    }
    (staging / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    if args.output_root.exists():
        shutil.rmtree(args.output_root)
    os.replace(staging, args.output_root)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
