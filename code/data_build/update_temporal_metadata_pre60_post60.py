#!/usr/bin/env python3
"""Atomically update TL metadata after full pre60/post60 quality assurance."""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import date, datetime, timedelta
from pathlib import Path

import rasterio


TMINUS_PROTOCOL = "pre_target_minlag_v1"
TPLUS_PROTOCOL = "post_target_minlag_v1"
EXTRA_FIELDS = [
    "t_minus_protocol",
    "t_minus_min_target_lag_days",
    "t_minus_window_start",
    "t_minus_window_end",
    "t_minus_scene_count",
    "t_minus_scene_dates",
    "t_minus_scene_date_median",
    "t_minus_date_definition",
    "t_plus_protocol",
    "t_plus_min_target_lag_days",
    "t_plus_window_start",
    "t_plus_window_end",
    "t_plus_scene_count",
    "t_plus_scene_dates",
    "t_plus_scene_date_median",
    "t_plus_date_definition",
]


def parse_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def temporal_path(samples_dir: Path, merged_file: str, suffix: str) -> Path:
    if not merged_file.endswith("_merged.tif"):
        raise ValueError(f"Unexpected merged file name: {merged_file}")
    return samples_dir / merged_file.replace("_merged.tif", suffix)


def read_verified_tags(
    path: Path,
    direction: str,
    protocol: str,
    lag_tag: str,
    lag_days: int,
    t_date: date,
    max_temporal_offset_days: int,
) -> dict:
    with rasterio.open(path) as src:
        tags = src.tags()

    required = {
        "temporal_direction": direction,
        "temporal_protocol": protocol,
        lag_tag: str(lag_days),
    }
    mismatched = {
        key: (tags.get(key), value)
        for key, value in required.items()
        if tags.get(key) != value
    }
    if mismatched:
        raise RuntimeError(f"{path.name} has invalid protocol tags: {mismatched}")

    required_dates = (
        "temporal_window_start",
        "temporal_window_end",
        "temporal_scene_count",
        "temporal_scene_dates",
        "temporal_scene_date_median",
    )
    if any(not tags.get(key) for key in required_dates):
        missing = [key for key in required_dates if not tags.get(key)]
        raise RuntimeError(f"{path.name} is missing required tags: {missing}")

    window_start = parse_date(tags["temporal_window_start"])
    window_end = parse_date(tags["temporal_window_end"])
    median_date = parse_date(tags["temporal_scene_date_median"])
    source_dates = [
        parse_date(value) for value in tags["temporal_scene_dates"].split(",") if value
    ]
    if not source_dates:
        raise RuntimeError(f"{path.name} has no source-scene dates")
    if not window_start <= median_date <= window_end:
        raise RuntimeError(f"{path.name} has median scene date outside requested window")
    if any(value < window_start or value > window_end for value in source_dates):
        raise RuntimeError(f"{path.name} has source-scene date outside requested window")

    if direction == "t-1":
        expected_end = t_date - timedelta(days=lag_days)
        earliest_allowed = t_date - timedelta(days=max_temporal_offset_days)
        if (
            window_end != expected_end
            or window_start < earliest_allowed
            or median_date > expected_end
        ):
            raise RuntimeError(f"{path.name} violates strict pre-target lag")
    else:
        expected_start = t_date + timedelta(days=lag_days)
        latest_allowed = t_date + timedelta(days=max_temporal_offset_days)
        if (
            window_start != expected_start
            or window_end > latest_allowed
            or median_date < expected_start
        ):
            raise RuntimeError(f"{path.name} violates strict post-target lag")
    return tags


def update_metadata(
    samples_dir: Path,
    metadata_csv: Path,
    pre_lag_days: int,
    post_lag_days: int,
    max_temporal_offset_days: int,
    *,
    include_keys: set[str] | None = None,
    output_csv: Path | None = None,
) -> dict:
    with metadata_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
    if "merged_file" not in fieldnames or "t_date" not in fieldnames:
        raise RuntimeError("TL metadata CSV lacks merged_file or t_date")
    if len({row["merged_file"] for row in rows}) != len(rows):
        raise RuntimeError("TL metadata CSV has duplicate merged_file values")

    if include_keys is not None:
        metadata_keys = {row.get("key", "") for row in rows}
        missing_keys = include_keys - metadata_keys
        if missing_keys:
            raise RuntimeError(
                f"Requested metadata keys are missing: {sorted(missing_keys)[:5]}"
            )
        rows = [row for row in rows if row.get("key") in include_keys]
        if len(rows) != len(include_keys):
            raise RuntimeError(
                f"Filtered metadata has {len(rows)} rows; expected {len(include_keys)}"
            )

    samples_merged = {path.name for path in samples_dir.glob("*_merged.tif")}
    metadata_merged = {row["merged_file"] for row in rows}
    if include_keys is None and samples_merged != metadata_merged:
        raise RuntimeError(
            "Samples/metadata mismatch: "
            f"missing_metadata={sorted(samples_merged - metadata_merged)[:5]}, "
            f"missing_samples={sorted(metadata_merged - samples_merged)[:5]}"
        )
    if include_keys is not None and not metadata_merged.issubset(samples_merged):
        raise RuntimeError(
            "Filtered metadata references missing samples: "
            f"{sorted(metadata_merged - samples_merged)[:5]}"
        )

    pre_scene_counts = []
    post_scene_counts = []
    for row in rows:
        t_date = parse_date(row["t_date"])
        tminus = temporal_path(samples_dir, row["merged_file"], "_merged_t-1.tif")
        tplus = temporal_path(samples_dir, row["merged_file"], "_merged_t+1.tif")
        pre_tags = read_verified_tags(
            tminus,
            "t-1",
            TMINUS_PROTOCOL,
            "pre_target_min_lag_days",
            pre_lag_days,
            t_date,
            max_temporal_offset_days,
        )
        post_tags = read_verified_tags(
            tplus,
            "t+1",
            TPLUS_PROTOCOL,
            "post_target_min_lag_days",
            post_lag_days,
            t_date,
            max_temporal_offset_days,
        )
        pre_median = parse_date(pre_tags["temporal_scene_date_median"])
        post_median = parse_date(post_tags["temporal_scene_date_median"])
        pre_scene_counts.append(int(pre_tags["temporal_scene_count"]))
        post_scene_counts.append(int(post_tags["temporal_scene_count"]))

        row.update(
            {
                "t_minus_date": pre_median.isoformat(),
                "t_minus_year": str(pre_median.year),
                "t_minus_doy": f"{pre_median.timetuple().tm_yday:03d}",
                "t_minus_protocol": pre_tags["temporal_protocol"],
                "t_minus_min_target_lag_days": str(pre_lag_days),
                "t_minus_window_start": pre_tags["temporal_window_start"],
                "t_minus_window_end": pre_tags["temporal_window_end"],
                "t_minus_scene_count": pre_tags["temporal_scene_count"],
                "t_minus_scene_dates": pre_tags["temporal_scene_dates"],
                "t_minus_scene_date_median": pre_tags["temporal_scene_date_median"],
                "t_minus_date_definition": (
                    "median valid HLS source-scene acquisition date within the strict "
                    "pre-target composite window"
                ),
                "t_plus_date": post_median.isoformat(),
                "t_plus_year": str(post_median.year),
                "t_plus_doy": f"{post_median.timetuple().tm_yday:03d}",
                "t_plus_protocol": post_tags["temporal_protocol"],
                "t_plus_min_target_lag_days": str(post_lag_days),
                "t_plus_window_start": post_tags["temporal_window_start"],
                "t_plus_window_end": post_tags["temporal_window_end"],
                "t_plus_scene_count": post_tags["temporal_scene_count"],
                "t_plus_scene_dates": post_tags["temporal_scene_dates"],
                "t_plus_scene_date_median": post_tags["temporal_scene_date_median"],
                "t_plus_date_definition": (
                    "median valid HLS source-scene acquisition date within the strict "
                    "post-target composite window"
                ),
            }
        )

    output_fields = fieldnames + [name for name in EXTRA_FIELDS if name not in fieldnames]
    output_csv = output_csv or metadata_csv
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    temporary_csv = output_csv.with_suffix(output_csv.suffix + ".tmp")
    with temporary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_csv, output_csv)

    return {
        "protocol": {"t_minus": TMINUS_PROTOCOL, "t_plus": TPLUS_PROTOCOL},
        "samples": len(rows),
        "pre_target_min_lag_days": pre_lag_days,
        "post_target_min_lag_days": post_lag_days,
        "max_temporal_offset_days": max_temporal_offset_days,
        "metadata_csv": str(output_csv),
        "t_minus_scene_count": {
            "min": min(pre_scene_counts),
            "max": max(pre_scene_counts),
            "mean": sum(pre_scene_counts) / len(pre_scene_counts),
        },
        "t_plus_scene_count": {
            "min": min(post_scene_counts),
            "max": max(post_scene_counts),
            "mean": sum(post_scene_counts) / len(post_scene_counts),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-dir", type=Path, required=True)
    parser.add_argument("--metadata-csv", type=Path, required=True)
    parser.add_argument("--pre-target-min-lag-days", type=int, default=60)
    parser.add_argument("--post-target-min-lag-days", type=int, default=60)
    parser.add_argument("--max-temporal-offset-days", type=int, default=180)
    parser.add_argument(
        "--include-keys",
        type=Path,
        help="Optional text file containing the exact valid sample keys to retain.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        help="Write filtered/enriched metadata here instead of replacing the source CSV.",
    )
    args = parser.parse_args()
    if args.pre_target_min_lag_days < 1 or args.post_target_min_lag_days < 1:
        raise ValueError("Temporal lag days must be positive")
    include_keys = None
    if args.include_keys:
        include_keys = {
            line.strip()
            for line in args.include_keys.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        if not include_keys:
            raise ValueError("--include-keys is empty")
    summary = update_metadata(
        args.samples_dir,
        args.metadata_csv,
        args.pre_target_min_lag_days,
        args.post_target_min_lag_days,
        args.max_temporal_offset_days,
        include_keys=include_keys,
        output_csv=args.output_csv,
    )
    summary_root = args.output_csv or args.metadata_csv
    summary_path = summary_root.with_name(
        "TLmeta_sample_metadata_pre60_post60_summary.json"
    )
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
