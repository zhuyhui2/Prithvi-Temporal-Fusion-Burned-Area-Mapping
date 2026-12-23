# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from burnscar_preprocessing import read_burnscar_image, read_burnscar_mask
from tl_metadata_utils import (
    center_lat_lon,
    load_tl_metadata_csv,
    location_coords_from_row,
    parse_hls_year_doy,
    temporal_coords_for_frames,
    temporal_coords_from_row,
)


class BurnScarTemporal3TDataset(Dataset):
    """Burn scar dataset using three HLS chips around the target timestamp."""

    CANONICAL_FRAME_ORDER = ("t_minus", "t", "t_plus")
    VALID_FRAMES = {
        "t_minus": "t_minus",
        "t": "t",
        "t_plus": "t_plus",
    }

    def __init__(
        self,
        data_dir,
        split_txt,
        frame_order=None,
        augment=False,
        use_tl_metadata=False,
        tl_context_months=1,
        tl_metadata_csv=None,
        tl_metadata_mode="all",
        normalize_images=True,
        mask_size=512,
    ):
        self.data_dir = Path(data_dir)
        self.split_txt = Path(split_txt)
        self.frame_order = tuple(frame_order or self.CANONICAL_FRAME_ORDER)
        self.augment = augment
        self.use_tl_metadata = use_tl_metadata
        self.tl_context_months = tl_context_months
        self.tl_metadata = load_tl_metadata_csv(tl_metadata_csv) if tl_metadata_csv else None
        self.tl_metadata_mode = self._normalize_tl_metadata_mode(tl_metadata_mode)
        self.normalize_images = bool(normalize_images)
        self.mask_size = int(mask_size)

        if len(self.frame_order) != 3:
            raise ValueError(f"frame_order must contain exactly 3 frames, got {self.frame_order}")
        invalid = sorted(set(self.frame_order) - set(self.VALID_FRAMES))
        if invalid:
            raise ValueError(
                f"Unsupported frame_order values={invalid}. "
                f"Supported values are {sorted(self.VALID_FRAMES)}."
            )
        if self.frame_order != self.CANONICAL_FRAME_ORDER:
            raise ValueError(
                "All 3T experiments must use chronological frame_order="
                f"{self.CANONICAL_FRAME_ORDER}; got {self.frame_order}."
            )

        with open(self.split_txt, "r", encoding="utf-8") as f:
            self.keys = [line.strip() for line in f if line.strip()]

        self.samples = []

        for key in self.keys:
            t_file = list(self.data_dir.glob(f"*{key}*.4_merged.tif"))
            t_minus_file = list(self.data_dir.glob(f"*{key}*.4_merged_t-1.tif"))
            t_plus_file = list(self.data_dir.glob(f"*{key}*.4_merged_t+1.tif"))
            mask_file = list(self.data_dir.glob(f"*{key}*.4.mask.tif"))

            if (
                len(t_file) != 1
                or len(t_minus_file) != 1
                or len(t_plus_file) != 1
                or len(mask_file) != 1
            ):
                raise RuntimeError(
                    "Split/data mismatch for "
                    f"key={key!r}: T-1={len(t_minus_file)}, T={len(t_file)}, "
                    f"T+1={len(t_plus_file)}, mask={len(mask_file)} under {self.data_dir}. "
                    "Refusing to silently skip a split sample."
                )

            sample = {
                "key": key,
                "t_minus": t_minus_file[0],
                "t": t_file[0],
                "t_plus": t_plus_file[0],
                "mask": mask_file[0],
            }

            if self.use_tl_metadata:
                if self.tl_metadata is not None:
                    row = self.tl_metadata[key]
                    if self._uses_temporal_metadata:
                        sample["temporal_coords"] = temporal_coords_from_row(row, self.frame_order)
                    if self._uses_location_metadata:
                        sample["location_coords"] = location_coords_from_row(row)
                else:
                    if self._uses_temporal_metadata:
                        target_date = parse_hls_year_doy(t_file[0].name)
                        sample["temporal_coords"] = temporal_coords_for_frames(
                            target_date,
                            self.frame_order,
                            context_months=self.tl_context_months,
                        )
                    if self._uses_location_metadata:
                        sample["location_coords"] = None

            self.samples.append(sample)

        if len(self.samples) == 0:
            raise RuntimeError("No valid samples found. Please check data_dir and split_txt.")

        print(
            f"Loaded {len(self.samples)} 3T samples from {self.split_txt.name}, "
            f"frame_order={list(self.frame_order)}, augment={self.augment}, "
            f"use_tl_metadata={self.use_tl_metadata}, tl_metadata_mode={self.tl_metadata_mode}"
            f", normalize_images={self.normalize_images}, mask_size={self.mask_size}"
        )

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _normalize_tl_metadata_mode(value):
        aliases = {
            "all": "all",
            "time_location": "all",
            "time+location": "all",
            "time-location": "all",
            "both": "all",
            "time": "time_only",
            "temporal": "time_only",
            "time_only": "time_only",
            "location": "location_only",
            "location_only": "location_only",
            "none": "none",
            "image_only": "none",
        }
        key = str(value).strip().lower()
        if key not in aliases:
            raise ValueError(f"Unsupported tl_metadata_mode={value!r}. Supported: {sorted(aliases)}")
        return aliases[key]

    @property
    def _uses_temporal_metadata(self):
        return self.tl_metadata_mode in {"all", "time_only"}

    @property
    def _uses_location_metadata(self):
        return self.tl_metadata_mode in {"all", "location_only"}

    def _read_image(self, path):
        return read_burnscar_image(path, normalize=self.normalize_images)

    def _read_mask(self, path):
        return read_burnscar_mask(path, mask_size=self.mask_size)

    @staticmethod
    def _augment_image_and_mask(image, mask):
        k = np.random.randint(0, 4)
        if k:
            image = np.rot90(image, k=k, axes=(-2, -1))
            mask = np.rot90(mask, k=k, axes=(-2, -1))
        if np.random.rand() < 0.5:
            image = np.flip(image, axis=-1)
            mask = np.flip(mask, axis=-1)
        if np.random.rand() < 0.5:
            image = np.flip(image, axis=-2)
            mask = np.flip(mask, axis=-2)
        return np.ascontiguousarray(image), np.ascontiguousarray(mask)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        x_minus = self._read_image(sample["t_minus"])
        x_t = self._read_image(sample["t"])
        x_plus = self._read_image(sample["t_plus"])

        frames = {
            "t_minus": x_minus,
            "t": x_t,
            "t_plus": x_plus,
        }

        # [C, T, H, W] = [6, 3, 512, 512]
        x = np.stack([frames[name] for name in self.frame_order], axis=1)
        y = self._read_mask(sample["mask"])

        if self.augment:
            x, y = self._augment_image_and_mask(x, y)

        item = {
            "image": torch.from_numpy(x),
            "mask": torch.from_numpy(y),
        }
        if self.use_tl_metadata:
            if self._uses_temporal_metadata:
                item["temporal_coords"] = torch.from_numpy(sample["temporal_coords"])
            if self._uses_location_metadata and sample["location_coords"] is None:
                sample["location_coords"] = np.asarray(center_lat_lon(sample["t"]), dtype=np.float32)
            if self._uses_location_metadata:
                item["location_coords"] = torch.from_numpy(sample["location_coords"])

        return item
