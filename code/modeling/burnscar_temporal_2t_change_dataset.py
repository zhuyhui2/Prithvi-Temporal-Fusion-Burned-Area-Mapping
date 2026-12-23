# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from burnscar_preprocessing import normalize_burnscar_image, read_burnscar_image, read_burnscar_mask
from tl_metadata_utils import (
    center_lat_lon,
    load_tl_metadata_csv,
    location_coords_from_row,
    parse_hls_year_doy,
    temporal_coords_for_frames,
    temporal_coords_from_row,
)


class BurnScarTemporal2TChangeDataset(Dataset):
    """Burn scar dataset using target T plus a configurable temporal context chip."""

    DEFAULT_CHANGE_FEATURES = ("dnbr", "dnir", "dswir2", "dndvi")
    VALID_CHANGE_FEATURES = ("dnbr", "dnir", "dswir2", "dndvi", "dswir1", "dred", "dndmi")
    VALID_CONTEXT_FRAMES = ("t_minus", "t_plus", "both")
    VALID_CHANGE_DIRECTIONS = ("context_to_target", "target_to_context")

    def __init__(
        self,
        data_dir,
        split_txt,
        change_features=None,
        augment=False,
        context_frame="t_minus",
        change_direction="context_to_target",
        image_frame_order=None,
        use_tl_metadata=False,
        tl_context_months=1,
        tl_metadata_csv=None,
        tl_metadata_mode="all",
        tl_frame_order=None,
        normalize_images=True,
        mask_size=512,
        mask_invalid_change=True,
    ):
        self.data_dir = Path(data_dir)
        self.split_txt = Path(split_txt)
        self.change_features = tuple(change_features or self.DEFAULT_CHANGE_FEATURES)
        self.augment = augment
        self.context_frame = context_frame
        self.change_direction = change_direction
        if image_frame_order is None:
            image_frame_order = (
                ("t_minus", "t", "t_plus")
                if context_frame == "both"
                else (context_frame, "t")
            )
        self.image_frame_order = tuple(image_frame_order)
        self.use_tl_metadata = use_tl_metadata
        self.tl_context_months = tl_context_months
        self.tl_metadata = load_tl_metadata_csv(tl_metadata_csv) if tl_metadata_csv else None
        self.tl_metadata_mode = self._normalize_tl_metadata_mode(tl_metadata_mode)
        self.tl_frame_order = tuple(tl_frame_order or ("t",))
        self.normalize_images = bool(normalize_images)
        self.mask_size = int(mask_size)
        self.mask_invalid_change = bool(mask_invalid_change)

        invalid = sorted(set(self.change_features) - set(self.VALID_CHANGE_FEATURES))
        if invalid:
            raise ValueError(
                f"Unsupported change_features={invalid}. "
                f"Valid options are {list(self.VALID_CHANGE_FEATURES)}."
            )
        if self.context_frame not in self.VALID_CONTEXT_FRAMES:
            raise ValueError(
                f"Unsupported context_frame={self.context_frame!r}. "
                f"Valid options are {list(self.VALID_CONTEXT_FRAMES)}."
            )
        if self.change_direction not in self.VALID_CHANGE_DIRECTIONS:
            raise ValueError(
                f"Unsupported change_direction={self.change_direction!r}. "
                f"Valid options are {list(self.VALID_CHANGE_DIRECTIONS)}."
            )
        expected_change_frames = (
            {"t_minus", "t", "t_plus"}
            if self.context_frame == "both"
            else {self.context_frame, "t"}
        )
        image_frames = set(self.image_frame_order)
        valid_image_frames = {"t_minus", "t", "t_plus"}
        if (
            len(image_frames) != len(self.image_frame_order)
            or not expected_change_frames.issubset(image_frames)
            or not image_frames.issubset(valid_image_frames)
            or (self.context_frame == "both" and image_frames != valid_image_frames)
        ):
            raise ValueError(
                f"image_frame_order={self.image_frame_order} must contain change frames "
                f"{sorted(expected_change_frames)} and only valid frames "
                f"{sorted(valid_image_frames)} for context_frame={self.context_frame!r}."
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

            self.samples.append(
                sample := {
                    "key": key,
                    "t_minus": t_minus_file[0],
                    "t": t_file[0],
                    "t_plus": t_plus_file[0],
                    "mask": mask_file[0],
                }
            )
            if self.use_tl_metadata:
                if self.tl_metadata is not None:
                    row = self.tl_metadata[key]
                    if self._uses_temporal_metadata:
                        sample["temporal_coords"] = temporal_coords_from_row(row, self.tl_frame_order)
                    if self._uses_location_metadata:
                        sample["location_coords"] = location_coords_from_row(row)
                else:
                    if self._uses_temporal_metadata:
                        target_date = parse_hls_year_doy(t_file[0].name)
                        sample["temporal_coords"] = temporal_coords_for_frames(
                            target_date,
                            self.tl_frame_order,
                            context_months=self.tl_context_months,
                        )
                    if self._uses_location_metadata:
                        sample["location_coords"] = None

        if len(self.samples) == 0:
            raise RuntimeError("No valid samples found. Please check data_dir and split_txt.")

        print(
            f"Loaded {len(self.samples)} 2T+Change samples from {self.split_txt.name} "
            f"with context_frame={self.context_frame}, change_direction={self.change_direction}, "
            f"image_frame_order={list(self.image_frame_order)}, "
            f"change_features={list(self.change_features)}, augment={self.augment}, "
            f"use_tl_metadata={self.use_tl_metadata}, tl_metadata_mode={self.tl_metadata_mode}, "
            f"tl_frame_order={list(self.tl_frame_order)}, normalize_images={self.normalize_images}, "
            f"mask_size={self.mask_size}, mask_invalid_change={self.mask_invalid_change}"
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

    def _read_image(self, path, return_valid_mask=False):
        return read_burnscar_image(path, normalize=False, return_valid_mask=return_valid_mask)

    def _read_mask(self, path):
        return read_burnscar_mask(path, mask_size=self.mask_size)

    @staticmethod
    def _reflectance_for_indices(arr):
        finite = arr[np.isfinite(arr)]
        if finite.size > 0 and np.nanpercentile(np.abs(finite), 99) > 2.0:
            return arr / 10000.0
        return arr

    @staticmethod
    def _safe_index(numerator, denominator):
        index = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator, dtype=np.float32),
            where=np.abs(denominator) > 1e-6,
        )
        return np.nan_to_num(index, nan=0.0, posinf=0.0, neginf=0.0)

    @classmethod
    def _compute_all_change_features(cls, x_minus, x_t):
        # Band order: BLUE, GREEN, RED, NIR_NARROW, SWIR_1, SWIR_2.
        pre = cls._reflectance_for_indices(x_minus)
        post = cls._reflectance_for_indices(x_t)

        red_pre, nir_pre, swir1_pre, swir2_pre = pre[2], pre[3], pre[4], pre[5]
        red_post, nir_post, swir1_post, swir2_post = post[2], post[3], post[4], post[5]

        nbr_pre = cls._safe_index(nir_pre - swir2_pre, nir_pre + swir2_pre)
        nbr_post = cls._safe_index(nir_post - swir2_post, nir_post + swir2_post)
        ndvi_pre = cls._safe_index(nir_pre - red_pre, nir_pre + red_pre)
        ndvi_post = cls._safe_index(nir_post - red_post, nir_post + red_post)
        ndmi_pre = cls._safe_index(nir_pre - swir1_pre, nir_pre + swir1_pre)
        ndmi_post = cls._safe_index(nir_post - swir1_post, nir_post + swir1_post)

        return {
            "dnbr": np.clip(nbr_pre - nbr_post, -2.0, 2.0),
            "dnir": np.clip(nir_post - nir_pre, -1.0, 1.0),
            "dswir2": np.clip(swir2_post - swir2_pre, -1.0, 1.0),
            "dndvi": np.clip(ndvi_post - ndvi_pre, -2.0, 2.0),
            "dswir1": np.clip(swir1_post - swir1_pre, -1.0, 1.0),
            "dred": np.clip(red_post - red_pre, -1.0, 1.0),
            "dndmi": np.clip(ndmi_pre - ndmi_post, -2.0, 2.0),
        }

    def _compute_change_features(self, x_minus, x_t):
        all_features = self._compute_all_change_features(x_minus, x_t)
        change = np.stack([all_features[name] for name in self.change_features], axis=0).astype(np.float32)
        return np.nan_to_num(change, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _augment_arrays(*arrays):
        k = np.random.randint(0, 4)
        flip_x = np.random.rand() < 0.5
        flip_y = np.random.rand() < 0.5
        out = []
        for arr in arrays:
            aug = np.rot90(arr, k=k, axes=(-2, -1)) if k else arr
            if flip_x:
                aug = np.flip(aug, axis=-1)
            if flip_y:
                aug = np.flip(aug, axis=-2)
            out.append(np.ascontiguousarray(aug))
        return out

    def __getitem__(self, idx):
        sample = self.samples[idx]

        x_t_raw, target_valid = self._read_image(sample["t"], return_valid_mask=True)

        if self.context_frame == "both":
            x_minus_raw, minus_valid = self._read_image(
                sample["t_minus"], return_valid_mask=True
            )
            x_plus_raw, plus_valid = self._read_image(
                sample["t_plus"], return_valid_mask=True
            )
            # Chronological evidence: pre-event -> target and target -> post-event.
            change_pre = self._compute_change_features(x_minus_raw, x_t_raw)
            change_post = self._compute_change_features(x_t_raw, x_plus_raw)
            if self.mask_invalid_change:
                change_pre[:, ~(minus_valid & target_valid)] = 0.0
                change_post[:, ~(target_valid & plus_valid)] = 0.0
            change = np.concatenate([change_pre, change_post], axis=0)

            if self.normalize_images:
                x_minus = normalize_burnscar_image(x_minus_raw, minus_valid)
                x_t = normalize_burnscar_image(x_t_raw, target_valid)
                x_plus = normalize_burnscar_image(x_plus_raw, plus_valid)
            else:
                x_minus, x_t, x_plus = x_minus_raw, x_t_raw, x_plus_raw
            frame_images = {"t_minus": x_minus, "t": x_t, "t_plus": x_plus}
            x = np.stack([frame_images[name] for name in self.image_frame_order], axis=1)
        else:
            raw_images = {"t": x_t_raw}
            valid_masks = {"t": target_valid}
            for frame_name in self.image_frame_order:
                if frame_name in raw_images:
                    continue
                raw_images[frame_name], valid_masks[frame_name] = self._read_image(
                    sample[frame_name], return_valid_mask=True
                )
            x_context_raw = raw_images[self.context_frame]
            context_valid = valid_masks[self.context_frame]
            # Auxiliary change input: [K, H, W], controlled by self.change_features.
            if self.change_direction == "context_to_target":
                change = self._compute_change_features(x_context_raw, x_t_raw)
            else:
                change = self._compute_change_features(x_t_raw, x_context_raw)
            if self.mask_invalid_change:
                change[:, ~(context_valid & target_valid)] = 0.0

            # Compute physical change indices on reflectance, then normalize only
            # the imagery consumed by the Prithvi backbone.
            if self.normalize_images:
                frame_images = {
                    frame_name: normalize_burnscar_image(
                        raw_images[frame_name], valid_masks[frame_name]
                    )
                    for frame_name in self.image_frame_order
                }
            else:
                frame_images = raw_images
            x = np.stack([frame_images[name] for name in self.image_frame_order], axis=1)
        y = self._read_mask(sample["mask"])

        if self.augment:
            x, change, y = self._augment_arrays(x, change, y)

        item = {
            "image": torch.from_numpy(x),
            "change": torch.from_numpy(change),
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
