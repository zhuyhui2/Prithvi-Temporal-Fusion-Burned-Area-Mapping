#!/usr/bin/env python3
"""Profile spatial, spectral, label, and temporal shift in ImpactMesh-50."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling


BANDS = ("BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2")
MEANS = np.asarray(
    [0.0333497067, 0.0570118552, 0.0588974813, 0.2323245113, 0.1972854854, 0.1194491423]
)
STDS = np.asarray(
    [0.0226913557, 0.0268075602, 0.0400410984, 0.0779173242, 0.0870873884, 0.0724197948]
)


def image_paths(root: Path) -> list[Path]:
    return sorted(root.glob("*_merged.tif"))


def paired_path(target: Path, suffix: str) -> Path:
    return Path(str(target).replace("_merged.tif", suffix))


def read_image(path: Path, size: int = 64) -> tuple[np.ndarray, np.ndarray, dict]:
    with rasterio.open(path) as src:
        image = src.read(
            out_shape=(src.count, size, size), resampling=Resampling.nearest
        ).astype(np.float32)
        metadata = {
            "width": src.width,
            "height": src.height,
            "count": src.count,
            "xres": abs(src.transform.a),
            "yres": abs(src.transform.e),
            "descriptions": list(src.descriptions),
            "nodata": src.nodata,
            "tags": src.tags(),
        }
    valid = np.all(np.isfinite(image) & (image > -9990), axis=0)
    finite = image[:, valid]
    if finite.size and np.nanpercentile(np.abs(finite), 99) > 2:
        image /= 10000.0
    image[:, ~valid] = np.nan
    return image, valid, metadata


def read_mask(path: Path, size: int | None = None) -> np.ndarray:
    with rasterio.open(path) as src:
        kwargs = {}
        if size is not None:
            kwargs = {"out_shape": (size, size), "resampling": Resampling.nearest}
        mask = src.read(1, **kwargs).astype(np.int16)
        if src.nodata is not None:
            mask[mask == int(src.nodata)] = -1
    return mask


def index(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a - b) / np.where(np.abs(a + b) < 1e-6, np.nan, a + b)


def summary(values: list[np.ndarray]) -> dict[str, list[float] | float]:
    array = np.concatenate([v.reshape(-1, v.shape[-1]) for v in values], axis=0)
    return {
        "mean": np.nanmean(array, axis=0).tolist(),
        "std": np.nanstd(array, axis=0).tolist(),
        "p05": np.nanpercentile(array, 5, axis=0).tolist(),
        "p50": np.nanpercentile(array, 50, axis=0).tolist(),
        "p95": np.nanpercentile(array, 95, axis=0).tolist(),
    }


def scalar_summary(values: list[np.ndarray]) -> dict[str, float]:
    array = np.concatenate([v.ravel() for v in values])
    array = array[np.isfinite(array)]
    return {
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
        "p05": float(np.percentile(array, 5)),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
    }


def profile(root: Path, metadata_csv: Path | None) -> dict:
    targets = image_paths(root / "Samples")
    frames = {name: [] for name in ("pre", "target", "post")}
    normalized = {name: [] for name in frames}
    nbr = {name: [] for name in frames}
    ndvi = {name: [] for name in frames}
    burn_nbr = []
    nonburn_nbr = []
    cpre_burn = []
    cpost_burn = []
    burn_fractions = []
    ignored_fractions = []
    valid_fractions = {name: [] for name in frames}
    sensors = Counter()
    resolutions = Counter()
    descriptions = Counter()
    footprints_km = []

    for target in targets:
        match = re.search(r"HLS\.(S30|L30)\.", target.name)
        sensors[match.group(1) if match else "unknown"] += 1
        paths = {
            "pre": paired_path(target, "_merged_t-1.tif"),
            "target": target,
            "post": paired_path(target, "_merged_t+1.tif"),
        }
        arrays = {}
        for name, path in paths.items():
            image, valid, meta = read_image(path)
            arrays[name] = image
            pixels = np.moveaxis(image, 0, -1)
            frames[name].append(pixels)
            normalized[name].append((pixels - MEANS) / STDS)
            nbr[name].append(index(image[3], image[5]))
            ndvi[name].append(index(image[3], image[2]))
            valid_fractions[name].append(float(valid.mean()))
            resolutions[round(meta["xres"], 6)] += 1
            descriptions[tuple(meta["descriptions"])] += 1
            if name == "target":
                footprints_km.append(meta["width"] * meta["xres"] / 1000.0)

        mask_full = read_mask(paired_path(target, ".mask.tif"))
        valid_label = mask_full >= 0
        burn_fractions.append(float(np.mean(mask_full[valid_label] == 1)))
        ignored_fractions.append(float(np.mean(~valid_label)))

        mask = read_mask(paired_path(target, ".mask.tif"), size=64)
        burned = mask == 1
        nonburned = mask == 0
        target_nbr = nbr["target"][-1]
        if burned.any():
            burn_nbr.append(target_nbr[burned])
            cpre_burn.append((nbr["pre"][-1] - target_nbr)[burned])
            cpost_burn.append((target_nbr - nbr["post"][-1])[burned])
        if nonburned.any():
            nonburn_nbr.append(target_nbr[nonburned])

    metadata = []
    if metadata_csv and metadata_csv.exists():
        with metadata_csv.open(newline="", encoding="utf-8") as stream:
            metadata = list(csv.DictReader(stream))
    events = Counter(row.get("event_id", "") for row in metadata)
    regions = Counter(row.get("region", "") for row in metadata)

    return {
        "n_samples": len(targets),
        "sensor_counts": dict(sensors),
        "grid_resolution_counts_m": {str(k): v for k, v in resolutions.items()},
        "footprint_width_km": scalar_summary([np.asarray(footprints_km)]),
        "band_description_counts": {"|".join(k): v for k, v in descriptions.items()},
        "raw_reflectance": {name: summary(values) for name, values in frames.items()},
        "normalized_reflectance": {name: summary(values) for name, values in normalized.items()},
        "nbr": {name: scalar_summary(values) for name, values in nbr.items()},
        "ndvi": {name: scalar_summary(values) for name, values in ndvi.items()},
        "target_nbr_burned": scalar_summary(burn_nbr),
        "target_nbr_nonburned": scalar_summary(nonburn_nbr),
        "cpre_nbr_burned": scalar_summary(cpre_burn),
        "cpost_nbr_burned": scalar_summary(cpost_burn),
        "burn_fraction_per_chip": scalar_summary([np.asarray(burn_fractions)]),
        "ignored_fraction_per_chip": scalar_summary([np.asarray(ignored_fractions)]),
        "valid_fraction_per_frame": {
            name: scalar_summary([np.asarray(values)]) for name, values in valid_fractions.items()
        },
        "unique_events": len([key for key in events if key]),
        "event_counts": dict(events.most_common()),
        "region_counts": dict(regions),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--impact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {
        "bands": list(BANDS),
        "normalization_means": MEANS.tolist(),
        "normalization_stds": STDS.tolist(),
        "new804": profile(args.train_root, args.train_root / "TLmeta_sample_metadata.csv"),
        "impactmesh50": profile(args.impact_root, args.impact_root / "TLmeta_sample_metadata.csv"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
