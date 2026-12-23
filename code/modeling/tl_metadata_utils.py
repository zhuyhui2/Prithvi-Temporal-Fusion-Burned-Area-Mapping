# -*- coding: utf-8 -*-
"""Utilities for Prithvi TL metadata used by burn-scar experiments.

The Prithvi-EO-2.0-300M-TL backbone can consume two optional inputs:
``temporal_coords`` with shape ``[T, 2]`` as ``[year, day_of_year]`` and
``location_coords`` with shape ``[2]`` as ``[lat, lon]``.  Burn-scar chips are
median composites, so the non-target temporal labels use the target merged.tif
date shifted by a configurable number of calendar months.
"""

from __future__ import annotations

import calendar
import csv
import re
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform

DATE_RE = re.compile(r"(?:^|\.)(?P<year>(?:19|20)\d{2})(?P<doy>\d{3})(?:\.|$)")


def parse_hls_year_doy(value: str | Path) -> date:
    """Parse the HLS ``YYYYDOY`` token from a sample key or filename."""

    match = DATE_RE.search(str(value))
    if match is None:
        raise ValueError(f"Could not parse YYYYDOY from {value}")

    year = int(match.group("year"))
    doy = int(match.group("doy"))
    return date(year, 1, 1) + timedelta(days=doy - 1)


def shift_calendar_months(value: date, months: int) -> date:
    """Shift a date by whole calendar months, clipping invalid month-end days."""

    month_index = value.month - 1 + months
    year = value.year + month_index // 12
    month = month_index % 12 + 1
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(value.day, last_day))


def year_doy(value: date) -> list[float]:
    """Return ``[year, day_of_year]`` for Prithvi temporal encoding."""

    return [float(value.year), float(value.timetuple().tm_yday)]


def center_lat_lon(path: str | Path) -> list[float]:
    """Return the center latitude/longitude of a raster chip."""

    with rasterio.open(path) as src:
        x = (src.bounds.left + src.bounds.right) / 2.0
        y = (src.bounds.bottom + src.bounds.top) / 2.0
        if src.crs is not None and src.crs.to_string() != "EPSG:4326":
            lon_values, lat_values = transform(src.crs, "EPSG:4326", [x], [y])
            lat = lat_values[0]
            lon = lon_values[0]
        else:
            lat = y
            lon = x

    return [float(lat), float(lon)]


def temporal_coords_for_frames(
    target_date: date,
    frame_order: tuple[str, ...],
    context_months: int = 1,
) -> np.ndarray:
    """Build ``[T, 2]`` temporal coordinates for requested frame order."""

    dates = {
        "t_minus": shift_calendar_months(target_date, -context_months),
        "t": target_date,
        "t_plus": shift_calendar_months(target_date, context_months),
    }
    return np.asarray([year_doy(dates[name]) for name in frame_order], dtype=np.float32)


def load_tl_metadata_csv(path: str | Path) -> dict[str, dict[str, str]]:
    """Load a reusable TL metadata CSV indexed by sample key."""

    with open(path, "r", encoding="utf-8", newline="") as f:
        return {row["key"]: row for row in csv.DictReader(f)}


def temporal_coords_from_row(row: dict[str, str], frame_order: tuple[str, ...]) -> np.ndarray:
    """Build temporal coordinates from a TL metadata CSV row."""

    prefix = {
        "t_minus": "t_minus",
        "t": "t",
        "t_plus": "t_plus",
    }
    coords = [
        [float(row[f"{prefix[name]}_year"]), float(row[f"{prefix[name]}_doy"])]
        for name in frame_order
    ]
    return np.asarray(coords, dtype=np.float32)


def location_coords_from_row(row: dict[str, str]) -> np.ndarray:
    """Build location coordinates from a TL metadata CSV row."""

    return np.asarray([float(row["center_lat"]), float(row["center_lon"])], dtype=np.float32)
