"""Dataset adapter for the published Prithvi-EO-2.0-300M-BurnScars checkpoint.

This preserves the published six-band normalization and evaluates masks at the
native 512 x 512 Paper 1 target grid. It is inference-only and does not alter
the frozen checkpoint.
"""

from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


OFFICIAL_MEANS = np.asarray(
    [
        0.033349706741586264,
        0.05701185520536176,
        0.05889748132001316,
        0.2323245113436119,
        0.1972854853760658,
        0.11944914225186566,
    ],
    dtype=np.float32,
)[:, None, None]

OFFICIAL_STDS = np.asarray(
    [
        0.02269135568823774,
        0.026807560223070237,
        0.04004109844362779,
        0.07791732423672691,
        0.08708738838140137,
        0.07241979477437814,
    ],
    dtype=np.float32,
)[:, None, None]


class PublishedOfficialBurnScarsDataset(Dataset):
    """Load target-frame imagery exactly as expected by the published model."""

    def __init__(self, data_dir, split_txt, mask_size=512):
        self.data_dir = Path(data_dir)
        self.split_txt = Path(split_txt)
        self.mask_size = int(mask_size)
        if self.mask_size <= 0:
            raise ValueError(f"mask_size must be positive, got {mask_size}")

        self.keys = [
            line.strip()
            for line in self.split_txt.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.samples = []
        for key in self.keys:
            images = list(self.data_dir.glob(f"*{key}*.4_merged.tif"))
            masks = list(self.data_dir.glob(f"*{key}*.4.mask.tif"))
            if len(images) != 1 or len(masks) != 1:
                raise RuntimeError(
                    f"Expected exactly one target image and mask for {key}; "
                    f"found image={len(images)}, mask={len(masks)}"
                )
            self.samples.append({"key": key, "t": images[0], "mask": masks[0]})

        if not self.samples:
            raise RuntimeError(
                f"No valid samples found in {self.data_dir} for {self.split_txt}"
            )

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _to_reflectance(image):
        finite = image[np.isfinite(image)]
        if finite.size and np.nanpercentile(np.abs(finite), 99) > 2.0:
            return image / 10000.0
        return image

    def _read_image(self, path):
        with rasterio.open(path) as src:
            image = src.read().astype(np.float32)
        if image.shape[0] != 6:
            raise RuntimeError(f"Expected six bands in {path}, got {image.shape[0]}")

        # Published config uses no_data_replace=0 before normalization.
        image[~np.isfinite(image) | (image <= -9990)] = 0.0
        image = self._to_reflectance(image)
        image = (image - OFFICIAL_MEANS) / OFFICIAL_STDS
        return np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32
        )

    def _read_mask(self, path):
        with rasterio.open(path) as src:
            mask = src.read(1).astype(np.int64)
        if mask.shape != (self.mask_size, self.mask_size):
            tensor = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float()
            tensor = F.interpolate(
                tensor, size=(self.mask_size, self.mask_size), mode="nearest"
            )
            mask = tensor.squeeze(0).squeeze(0).long().numpy()
        values = set(np.unique(mask).tolist())
        if not values.issubset({-1, 0, 1}):
            raise RuntimeError(f"Unexpected mask values {sorted(values)} in {path}")
        return mask

    def __getitem__(self, index):
        sample = self.samples[index]
        return {
            "image": torch.from_numpy(self._read_image(sample["t"])),
            "mask": torch.from_numpy(self._read_mask(sample["mask"])),
        }

