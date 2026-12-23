"""Shared data handling for the Paper 1 U-TAE temporal control.

The module intentionally uses the final Paper 1 preprocessing implementation:
six HLS bands in B02/B03/B04/B8A/B11/B12 order, published BurnScars
normalization, native 512-pixel masks, and chronological frame names.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable
import re

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from burnscar_preprocessing import normalize_burnscar_image, read_burnscar_image, read_burnscar_mask


VALID_FRAMES = ("t_minus", "t", "t_plus")
FALLBACK_FRAME_POSITIONS = {"t_minus": -60.0, "t": 0.0, "t_plus": 60.0}
VALID_PHYSICAL_MODES = ("none", "dnbr", "full")


@dataclass(frozen=True)
class TemporalSample:
    """Paths for one chronological burn-scar chip."""

    key: str
    t_minus: Path
    t: Path
    t_plus: Path
    mask: Path


HLS_KEY_PATTERN = re.compile(r"(T\d{2}[A-Z]{3}\.\d{7}\.v\d+)")
IMPACTMESH_REALHLS_KEY_PATTERN = re.compile(r"_(EMSR[^.]+)$")
FILE_SUFFIXES = {
    ".4_merged_t-1.tif": "t_minus",
    ".4_merged.tif": "t",
    ".4_merged_t+1.tif": "t_plus",
    ".4.mask.tif": "mask",
}


def _read_split(path: str | Path) -> list[str]:
    with Path(path).open("r", encoding="utf-8") as stream:
        return [line.strip() for line in stream if line.strip()]


def _key_from_filename(name: str, known_keys: set[str]) -> str | None:
    """Recover a split key from local HLS or one of the external naming styles."""

    stem = name.split(".4", 1)[0]
    if stem.startswith("impactmesh_fire_"):
        candidate = stem.removeprefix("impactmesh_fire_")
        if candidate in known_keys:
            return candidate
    # Real-HLS ImpactMesh files retain an HLS identifier before the original
    # EMSR chip key: ``impactmesh_realhls_HLS..._EMSR...``.  Recover the
    # trailing EMSR key instead of treating the HLS prefix as the sample ID.
    impactmesh_match = IMPACTMESH_REALHLS_KEY_PATTERN.search(stem)
    if impactmesh_match:
        candidate = impactmesh_match.group(1)
        if candidate in known_keys:
            return candidate
    if "_HLS." in stem:
        candidate = stem.split("_HLS.", 1)[0]
        if candidate in known_keys:
            return candidate
    hls_match = HLS_KEY_PATTERN.search(stem)
    if hls_match and hls_match.group(1) in known_keys:
        return hls_match.group(1)
    return None


def _index_samples(data_dir: Path, keys: list[str]) -> dict[str, dict[str, Path]]:
    """Index all chip files in one pass, avoiding repeated glob scans for OOD sets."""

    known_keys = set(keys)
    index: dict[str, dict[str, Path]] = {key: {} for key in keys}
    unrecognized = 0
    for path in data_dir.glob("*.tif"):
        role = next((value for suffix, value in FILE_SUFFIXES.items() if path.name.endswith(suffix)), None)
        if role is None:
            continue
        key = _key_from_filename(path.name, known_keys)
        if key is None:
            unrecognized += 1
            continue
        if role in index[key]:
            raise RuntimeError(f"Duplicate {role} file for key={key}: {index[key][role]} and {path}")
        index[key][role] = path
    if unrecognized:
        print(f"[U-TAE data] Ignored {unrecognized} files that are not part of this split.")
    return index


def _safe_index(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    value = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float32),
        where=np.abs(denominator) > 1e-6,
    )
    return np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)


def _change_features(first: np.ndarray, second: np.ndarray) -> dict[str, np.ndarray]:
    """Return change from ``first`` to ``second`` on unnormalized reflectance."""

    red_first, nir_first, swir2_first = first[2], first[3], first[5]
    red_second, nir_second, swir2_second = second[2], second[3], second[5]
    nbr_first = _safe_index(nir_first - swir2_first, nir_first + swir2_first)
    nbr_second = _safe_index(nir_second - swir2_second, nir_second + swir2_second)
    ndvi_first = _safe_index(nir_first - red_first, nir_first + red_first)
    ndvi_second = _safe_index(nir_second - red_second, nir_second + red_second)
    return {
        "dnbr": np.clip(nbr_first - nbr_second, -2.0, 2.0),
        "dnir": np.clip(nir_second - nir_first, -1.0, 1.0),
        "dswir2": np.clip(swir2_second - swir2_first, -1.0, 1.0),
        "dndvi": np.clip(ndvi_second - ndvi_first, -2.0, 2.0),
    }


def _target_date(path: Path):
    match = re.search(r"\.(\d{7})\.v\d+", path.name)
    return datetime.strptime(match.group(1), "%Y%j").date() if match else None


def _composite_median_date(path: Path):
    with rasterio.open(path) as src:
        value = src.tags().get("temporal_scene_date_median", "")
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        return None


def _relative_positions(sample: TemporalSample, frame_order: tuple[str, ...]) -> np.ndarray:
    """Use actual composite median dates when available, with a documented fallback."""

    target = _target_date(sample.t)
    dates = {
        "t_minus": _composite_median_date(sample.t_minus),
        "t": target,
        "t_plus": _composite_median_date(sample.t_plus),
    }
    if target is not None and all(dates[frame] is not None for frame in frame_order):
        return np.asarray([(dates[frame] - target).days for frame in frame_order], dtype=np.float32)
    return np.asarray([FALLBACK_FRAME_POSITIONS[frame] for frame in frame_order], dtype=np.float32)


class TemporalBurnScarDataset(Dataset):
    """Final-protocol HLS data for the U-TAE temporal experiments.

    Images use ``[time, band, height, width]`` order.  Physical features are
    deliberately a separate tensor rather than an extra temporal frame.
    """

    def __init__(
        self,
        data_dir: str | Path,
        split_txt: str | Path,
        frame_order: Iterable[str],
        physical_mode: str = "none",
        augment: bool = False,
        normalize_images: bool = True,
        mask_size: int = 512,
        mask_invalid_change: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split_txt = Path(split_txt)
        self.frame_order = tuple(frame_order)
        self.physical_mode = str(physical_mode).strip().lower()
        self.augment = bool(augment)
        self.normalize_images = bool(normalize_images)
        self.mask_size = int(mask_size)
        self.mask_invalid_change = bool(mask_invalid_change)

        invalid_frames = sorted(set(self.frame_order) - set(VALID_FRAMES))
        if invalid_frames or not self.frame_order:
            raise ValueError(f"Invalid frame_order={self.frame_order!r}")
        if self.physical_mode not in VALID_PHYSICAL_MODES:
            raise ValueError(f"Unsupported physical_mode={self.physical_mode!r}")
        if self.physical_mode != "none" and self.frame_order != VALID_FRAMES:
            raise ValueError("Physical-change U-TAE settings require [t_minus, t, t_plus].")
        if self.mask_size != 512:
            raise ValueError("The frozen Paper 1 U-TAE protocol requires mask_size=512.")
        if not self.normalize_images:
            raise ValueError("The frozen Paper 1 U-TAE protocol requires published normalization.")

        self.keys = _read_split(self.split_txt)
        self.samples: list[TemporalSample] = []
        errors: list[str] = []
        sample_index = _index_samples(self.data_dir, self.keys)
        for key in self.keys:
            paths = sample_index[key]
            missing = [role for role in ("t_minus", "t", "t_plus", "mask") if role not in paths]
            if missing:
                errors.append(f"key={key!r} is missing {missing} in {self.data_dir}")
            else:
                self.samples.append(
                    TemporalSample(
                        key=key,
                        t_minus=paths["t_minus"],
                        t=paths["t"],
                        t_plus=paths["t_plus"],
                        mask=paths["mask"],
                    )
                )
        if errors:
            preview = "\n".join(errors[:5])
            raise RuntimeError(
                f"{len(errors)} split samples are incomplete in {self.data_dir}; first errors:\n{preview}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _augment(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
        rotation = np.random.randint(0, 4)
        flip_x = np.random.rand() < 0.5
        flip_y = np.random.rand() < 0.5
        augmented = []
        for array in arrays:
            value = np.rot90(array, k=rotation, axes=(-2, -1)) if rotation else array
            if flip_x:
                value = np.flip(value, axis=-1)
            if flip_y:
                value = np.flip(value, axis=-2)
            augmented.append(np.ascontiguousarray(value))
        return tuple(augmented)

    @staticmethod
    def _as_path_map(sample: TemporalSample) -> dict[str, Path]:
        return {"t_minus": sample.t_minus, "t": sample.t, "t_plus": sample.t_plus}

    def _read_frames(self, sample: TemporalSample) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        required = set(self.frame_order)
        if self.physical_mode != "none":
            required.update(VALID_FRAMES)
        images: dict[str, np.ndarray] = {}
        valid_masks: dict[str, np.ndarray] = {}
        for frame, path in self._as_path_map(sample).items():
            if frame not in required:
                continue
            image, valid = read_burnscar_image(path, normalize=False, return_valid_mask=True)
            images[frame] = image
            valid_masks[frame] = valid
        return images, valid_masks

    def _physical_tensor(
        self,
        images: dict[str, np.ndarray],
        valid_masks: dict[str, np.ndarray],
    ) -> np.ndarray:
        pre = _change_features(images["t_minus"], images["t"])
        post = _change_features(images["t"], images["t_plus"])
        if self.physical_mode == "dnbr":
            change = np.stack([pre["dnbr"], post["dnbr"]], axis=0)
            valid = np.stack(
                [
                    valid_masks["t_minus"] & valid_masks["t"],
                    valid_masks["t"] & valid_masks["t_plus"],
                ],
                axis=0,
            )
        else:
            names = ("dnbr", "dnir", "dswir2", "dndvi")
            change = np.stack([pre[name] for name in names] + [post[name] for name in names], axis=0)
            pre_valid = valid_masks["t_minus"] & valid_masks["t"]
            post_valid = valid_masks["t"] & valid_masks["t_plus"]
            valid = np.stack([pre_valid] * len(names) + [post_valid] * len(names), axis=0)
        change = np.nan_to_num(change.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if self.mask_invalid_change:
            change[~valid] = 0.0
        return change

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        sample = self.samples[index]
        raw_images, valid_masks = self._read_frames(sample)
        image = np.stack(
            [
                normalize_burnscar_image(raw_images[frame], valid_masks[frame])
                for frame in self.frame_order
            ],
            axis=0,
        ).astype(np.float32)
        mask = read_burnscar_mask(sample.mask, mask_size=self.mask_size)
        positions = _relative_positions(sample, self.frame_order)
        item: dict[str, torch.Tensor | str] = {
            "image": torch.from_numpy(image),
            "mask": torch.from_numpy(mask),
            "positions": torch.from_numpy(positions),
            "key": sample.key,
        }
        if self.physical_mode != "none":
            physical = self._physical_tensor(raw_images, valid_masks)
            if self.augment:
                image, physical, mask = self._augment(image, physical, mask)
                item["image"] = torch.from_numpy(image)
                item["mask"] = torch.from_numpy(mask)
            item["physical"] = torch.from_numpy(physical)
        elif self.augment:
            image, mask = self._augment(image, mask)
            item["image"] = torch.from_numpy(image)
            item["mask"] = torch.from_numpy(mask)
        return item


def make_dataset(
    data_dir: str | Path,
    split_txt: str | Path,
    frame_order: Iterable[str],
    physical_mode: str,
    augment: bool,
) -> TemporalBurnScarDataset:
    """Build a final-protocol dataset with non-negotiable preprocessing flags."""

    return TemporalBurnScarDataset(
        data_dir=data_dir,
        split_txt=split_txt,
        frame_order=frame_order,
        physical_mode=physical_mode,
        augment=augment,
        normalize_images=True,
        mask_size=512,
        mask_invalid_change=True,
    )
