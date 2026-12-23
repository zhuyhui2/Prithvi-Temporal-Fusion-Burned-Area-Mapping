# -*- coding: utf-8 -*-

"""Shared, explicit preprocessing for the burn-scar experiments.

The normalization constants match the published
Prithvi-EO-2.0-300M-BurnScars recipe. Paper 1 dataset classes use this as their
fail-safe default, while frozen configs and preflight checks state it explicitly.
"""

from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn.functional as F


BURNSCARS_MEANS = np.asarray(
    [
        0.033349706741586264,
        0.05701185520536176,
        0.05889748132001316,
        0.2323245113436119,
        0.1972854853760658,
        0.11944914225186566,
    ],
    dtype=np.float32,
)

BURNSCARS_STDS = np.asarray(
    [
        0.02269135568823774,
        0.026807560223070237,
        0.04004109844362779,
        0.07791732423672691,
        0.08708738838140137,
        0.07241979477437814,
    ],
    dtype=np.float32,
)


def normalize_burnscar_image(
    image: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply the published standardization and mean-impute invalid pixels.

    ``valid_mask`` is two-dimensional. Invalid pixels are set to zero after
    standardization, where zero represents the published per-band mean.
    """

    image = np.asarray(image, dtype=np.float32)
    if image.ndim < 3 or image.shape[0] != len(BURNSCARS_MEANS):
        raise ValueError(f"Expected [6, ...] image, got shape={image.shape}")
    expand = (slice(None),) + (None,) * (image.ndim - 1)
    normalized = (image - BURNSCARS_MEANS[expand]) / BURNSCARS_STDS[expand]
    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != image.shape[-2:]:
            raise ValueError(
                f"valid_mask shape={valid_mask.shape} does not match image={image.shape}"
            )
        normalized[..., ~valid_mask] = 0.0
    return normalized


def read_burnscar_image(
    path: str | Path,
    normalize: bool = False,
    return_valid_mask: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Read six-band reflectance, replace nodata, and optionally standardize.

    Both 0-1 reflectance and the conventional 0-10000 integer scale are
    accepted. The optional validity mask is captured before nodata replacement.
    """

    with rasterio.open(path) as src:
        image = src.read().astype(np.float32)
        nodata = src.nodata
    if image.shape[0] != len(BURNSCARS_MEANS):
        raise ValueError(f"Expected six bands in {path}, got {image.shape[0]}")
    band_valid = np.isfinite(image) & (image > -9990)
    if nodata is not None and np.isfinite(nodata):
        band_valid &= ~np.isclose(image, nodata)
    valid = np.all(band_valid, axis=0)

    finite_valid = image[band_valid]
    if finite_valid.size and np.nanpercentile(np.abs(finite_valid), 99) > 2.0:
        image = image / 10000.0
    image[:, ~valid] = 0.0
    if normalize:
        image = normalize_burnscar_image(image, valid_mask=valid)
        # A normalized value of zero is the neutral per-band mean. Keeping
        # nodata at raw zero would otherwise create a distinctive -1.5 to -3
        # standard-deviation pattern that temporal models could exploit.
        image[:, ~valid] = 0.0
    if return_valid_mask:
        return image, valid
    return image


def read_burnscar_mask(path: str | Path, mask_size: int = 512) -> np.ndarray:
    """Read a categorical mask and resize with nearest-neighbour sampling."""

    if int(mask_size) <= 0:
        raise ValueError(f"mask_size must be positive, got {mask_size}")
    with rasterio.open(path) as src:
        mask = src.read(1).astype(np.int64)
        nodata = src.nodata
    if nodata is not None and np.isfinite(nodata):
        mask[mask == int(nodata)] = -1
    mask[mask < 0] = -1
    values = {int(value) for value in np.unique(mask)}
    if not values.issubset({-1, 0, 1}):
        raise ValueError(f"Unsupported mask labels {sorted(values)} in {path}")
    target_size = (int(mask_size), int(mask_size))
    if mask.shape != target_size:
        tensor = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float()
        mask = F.interpolate(tensor, size=target_size, mode="nearest").squeeze().long().numpy()
    return mask
