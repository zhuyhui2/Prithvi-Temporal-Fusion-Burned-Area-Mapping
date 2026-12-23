"""Build or repair temporal t-1 and t+1 imagery for HLS burn-scar samples.

The existing ``*_merged.tif`` and ``*.mask.tif`` files anchor each sample.
This program validates and, when necessary, creates:

    *_merged_t-1.tif
    *_merged_t+1.tif

- ``*_merged.tif`` is target frame T and supplies the spatial grid and valid extent.
- ``*_merged_t-1.tif`` is an HLS median composite strictly before T.
- ``*_merged_t+1.tif`` is an HLS median composite at least 60 days after T.

Workflow
--------
1. Parse the HLS sensor, tile, year/day-of-year, and target date from the name.
2. Require t-1 and t+1 to be valid over at least 95% of the valid T footprint.
3. For missing or insufficient composites, progressively expand the temporal
   search window and download the required HLS S30/L30 bands and Fmask.
   The first t-1 window is [T-90, T-60] and expands only backward. The first
   t+1 window is [T+60, T+90] and expands only forward.
4. Mask cloud, adjacent cloud, shadow, and snow with Fmask and median-composite
   the remaining observations.
5. Rebuild samples in ``samples_failed`` and move successful samples to Samples.
6. Delete per-granule and per-sample cache files immediately after use.

Gap criterion
-------------
GeoTIFF file size is not used because compression and value distributions
change the size. A temporal frame passes when its valid-pixel fraction inside
the valid ``*_merged.tif`` footprint is at least
``MIN_VALID_FRACTION_AGAINST_MERGED``. The default is 0.95.
"""

import re
import shutil
import warnings
import argparse
import sys
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import rasterio
import rasterio.warp
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from tqdm import tqdm

try:
    import earthaccess
except ImportError:
    earthaccess = None


# =========================
# Default paths and runtime parameters
# =========================
# Resolve defaults relative to the repository; command-line options may override them.

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "hls_burn_scars_sampledata" / "hls_burn_scars"

# Final sample directory whose t-1 and t+1 files are validated or repaired.
SAMPLES_DIR = DATA_ROOT / "temporalSamples" / "Samples"

# Legacy failed-sample locations, checked in priority order.
FAILED_SAMPLES_DIR = (
    DATA_ROOT / "temporalSamples" / "backup_deleted_tif" / "samples_failed"
)
ALT_FAILED_SAMPLES_DIR = DATA_ROOT / "samples_failed"

# Temporary cache for downloaded HLS bands and Fmask assets.
CACHE_DIR = DATA_ROOT / "temporalSamples" / "cache"

# Process only the first N tasks for smoke tests; use None for full runs.
LIMIT = None

# Candidate search-window lengths, tried from shortest to longest.
# For t-1, the window ends at T - PRE_TARGET_MIN_LAG_DAYS; 30/60/90 days
# therefore map to [T-90, T-60], [T-120, T-60], and [T-150, T-60].
# For t+1, the window starts at T + POST_TARGET_MIN_LAG_DAYS; 30/60/90 days
# map to [T+60, T+90], [T+60, T+120], and [T+60, T+150].
WINDOW_LENGTH_CANDIDATES = [30, 60, 90, 120]

# Source imagery for t-1 must be at least 60 days before T. This is a strict
# pre-target protocol; a recovered fire-event date should replace T if available.
PRE_TARGET_MIN_LAG_DAYS = 60
TMINUS_TEMPORAL_PROTOCOL = "pre_target_minlag_v1"

# Source imagery for t+1 must be at least 60 days after T, symmetrically with
# t-1. This target-relative rule is not a substitute for a fire-event date.
POST_TARGET_MIN_LAG_DAYS = 60
TPLUS_TEMPORAL_PROTOCOL = "post_target_minlag_v1"

# The publication protocol caps the far window boundary at T +/- 180 days.
MAX_TEMPORAL_OFFSET_DAYS = 180

# Legacy compatibility only; gap detection no longer depends on file size.
MIN_VALID_FILE_SIZE_KB = 6148

# Legacy compatibility only; gap detection no longer depends on file size.
SIZE_THRESHOLD_TOLERANCE = 1.0

# Require at least 95% valid temporal pixels inside the valid merged.tif footprint.
MIN_VALID_FRACTION_AGAINST_MERGED = 0.95

# Clear each sample cache immediately to bound temporary disk use.
DELETE_CACHE_AFTER_EACH_SAMPLE = True

# Remove duplicate failed-source files after a successful migration to Samples.
DELETE_SOURCE_FAILED_AFTER_SUCCESS = True

# Force all temporal frames to rebuild during band repairs; disabled by default.
FORCE_REBUILD_TEMPORAL = False

# Legacy compatibility; MIN_VALID_FRACTION_AGAINST_MERGED now controls gaps.
MAX_NODATA_FRACTION = 1.0 - MIN_VALID_FRACTION_AGAINST_MERGED

# Minimum clear fraction for an HLS scene to enter the median composite.
MIN_CLEAR_FRACTION = 0.30

# Maximum number of granules returned per HLSS30/HLSL30 search.
MAX_GRANULES_PER_SEARCH = 200

# Earthdata login strategy: auto permits prompts locally and prefers ~/.netrc on HPC.
LOGIN_STRATEGY = "auto"

# Convert integer-scaled HLS reflectance to decimal reflectance (e.g., 234 -> 0.0234).
HLS_SCALE = 10000.0

# Nodata value written to output GeoTIFF files.
NO_DATA = -9999.0

# Six semantic output channels, ordered to match Prithvi BurnScars:
# Blue, Green, Red, narrow NIR, SWIR1, and SWIR2.
OUTPUT_BAND_ROLES = ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]

# HLS S30 and L30 use different asset identifiers. In particular, S30
# B05/B06/B07 are red-edge bands, not NIR/SWIR1/SWIR2.
SENSOR_BANDS = {
    "S30": {
        "BLUE": "B02",
        "GREEN": "B03",
        "RED": "B04",
        "NIR_NARROW": "B8A",
        "SWIR_1": "B11",
        "SWIR_2": "B12",
    },
    "L30": {
        "BLUE": "B02",
        "GREEN": "B03",
        "RED": "B04",
        "NIR_NARROW": "B05",
        "SWIR_1": "B06",
        "SWIR_2": "B07",
    },
}

FMASK_NAME = "Fmask"

# HLS Fmask bit positions for invalid-pixel classes.
BIT_CLOUD = 1
BIT_ADJACENT = 2
BIT_SHADOW = 3
BIT_SNOW = 4

MASK_HIGH_AEROSOL = False


def parse_hls_name(path: Path):
    """Parse HLS metadata from a sample filename.

    Example:
        subsetted_512x512_HLS.S30.T10SDH.2020248.v1.4_merged.tif

    Returns the sensor (S30 or L30), HLS tile, year/day-of-year token, and
    corresponding acquisition date.
    """
    pattern = (
        r"HLS\.(?P<sensor>S30|L30)\."
        r"(?P<tile>T[0-9A-Z]{5})\."
        r"(?P<yeardoy>\d{7})\."
        r"v(?P<version>\d+\.\d+)"
    )

    m = re.search(pattern, path.name)
    if not m:
        raise ValueError(f"Cannot parse filename: {path.name}")

    sensor = m.group("sensor")
    tile = m.group("tile")
    yeardoy = m.group("yeardoy")

    year = int(yeardoy[:4])
    doy = int(yeardoy[4:])
    date = datetime.strptime(f"{year}-{doy:03d}", "%Y-%j").date()

    return {
        "sensor": sensor,
        "tile": tile,
        "date": date,
        "yeardoy": yeardoy,
    }


def bit_is_set(arr, bit):
    """Return whether a given bit is set in each Fmask pixel."""
    return ((arr >> bit) & 1).astype(bool)


def make_bad_mask(fmask):
    """Create an invalid-pixel mask from HLS Fmask.

    Cloud, adjacent cloud, cloud shadow, and snow are invalid. High-aerosol
    pixels are also invalid when ``MASK_HIGH_AEROSOL`` is enabled.
    """
    cloud = bit_is_set(fmask, BIT_CLOUD)
    adjacent = bit_is_set(fmask, BIT_ADJACENT)
    shadow = bit_is_set(fmask, BIT_SHADOW)
    snow = bit_is_set(fmask, BIT_SNOW)

    bad = cloud | adjacent | shadow | snow

    if MASK_HIGH_AEROSOL:
        aerosol = (fmask >> 6) & 3
        bad = bad | (aerosol == 3)

    return bad


def get_anchor_profile(anchor_tif: Path):
    """Read the target-frame spatial profile.

    Temporal outputs must match its CRS, transform, dimensions, and bounds.
    """
    with rasterio.open(anchor_tif) as src:
        return {
            "bounds": src.bounds,
            "crs": src.crs,
            "transform": src.transform,
            "height": src.height,
            "width": src.width,
            "profile": src.profile.copy(),
        }


def search_hls_granules(tile, start_date, end_date, prefer_sensor=None, bbox=None):
    """Search NASA CMR for HLS v2.0 granules over a tile and date range.

    Both HLSS30 and HLSL30 are searched. Granules from the target frame's
    sensor are ordered first without discarding the other sensor.
    """
    short_names = ["HLSS30", "HLSL30"]
    results_all = []

    for short_name in short_names:
        try:
            results = earthaccess.search_data(
                short_name=short_name,
                version="2.0",
                temporal=(str(start_date), str(end_date)),
                bounding_box=bbox,
                count=MAX_GRANULES_PER_SEARCH,
            )
            results_all.extend(results)
        except Exception as e:
            print(f"Search {short_name} failed: {e}")

    filtered = []
    for g in results_all:
        text = str(g)
        if tile in text:
            filtered.append(g)

    # Prefer the target frame's sensor while retaining the other sensor.
    if prefer_sensor in ["S30", "L30"]:
        preferred = [g for g in filtered if f"HLS.{prefer_sensor}." in str(g)]
        others = [g for g in filtered if f"HLS.{prefer_sensor}." not in str(g)]
        filtered = preferred + others
    else:
        filtered = sorted(filtered, key=lambda g: str(g))

    return filtered


def extract_asset_links(granule):
    """Extract the six semantic band links and Fmask from an HLS granule.

    S30: B02, B03, B04, B8A, B11, B12
    L30: B02, B03, B04, B05, B06, B07

    Return None when any required asset is absent.
    """
    granule_text = str(granule)
    sensor_match = re.search(r"HLS\.(S30|L30)\.", granule_text)
    if sensor_match is None:
        return None

    sensor = sensor_match.group(1)
    role_to_asset = SENSOR_BANDS[sensor]
    links = granule.data_links()
    out = {}

    for url in links:
        for role, asset_band in role_to_asset.items():
            if re.search(rf"\.{asset_band}\.tif$", url) or re.search(
                rf"\.{asset_band}\.tiff$", url
            ):
                out[role] = url

        if re.search(r"\.Fmask\.tif$", url) or re.search(r"\.Fmask\.tiff$", url):
            out[FMASK_NAME] = url

    missing = [role for role in OUTPUT_BAND_ROLES if role not in out]
    if FMASK_NAME not in out:
        missing.append(FMASK_NAME)
    if missing:
        return None

    out["_sensor"] = sensor

    return out


def parse_granule_date(granule):
    """Extract acquisition date from an HLS granule name, or return None."""
    match = re.search(
        r"HLS\.(?:S30|L30)\.T[0-9A-Z]{5}\.(?P<yeardoy>\d{7})",
        str(granule),
    )
    if match is None:
        return None
    try:
        return datetime.strptime(match.group("yeardoy"), "%Y%j").date()
    except ValueError:
        return None


def download_asset(url, cache_dir: Path):
    """Download one HLS asset into the cache.

    Reuse a non-empty cached file. Disk exhaustion is reported explicitly.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)

    local_path = cache_dir / Path(url.split("?")[0]).name

    if local_path.exists() and local_path.stat().st_size > 0:
        return local_path

    try:
        downloaded = earthaccess.download([url], local_path=str(cache_dir))
    except OSError as e:
        if getattr(e, "errno", None) == 28:
            raise RuntimeError("Insufficient disk space (Errno 28)") from e
        raise

    if not downloaded:
        raise RuntimeError(f"Download failed: {url}")

    return Path(downloaded[0])


def read_to_anchor_grid(src_path: Path, anchor, is_fmask=False):
    """Reproject an HLS asset to the target sample's 512x512 grid.

    Fmask uses nearest-neighbor resampling without scaling. Reflectance bands
    are divided by ``HLS_SCALE``. Fill/nodata pixels become NaN and therefore
    do not contribute to the median.
    """
    with rasterio.open(src_path) as src:
        with WarpedVRT(
            src,
            crs=anchor["crs"],
            transform=anchor["transform"],
            height=anchor["height"],
            width=anchor["width"],
            resampling=Resampling.nearest,
        ) as vrt:
            arr = vrt.read(1)

    if is_fmask:
        return arr.astype(np.uint8)

    arr = arr.astype(np.float32)

    # HLS fill / nodata
    nodata_mask = arr <= -9990

    # Convert integer-scaled reflectance to decimal reflectance.
    arr = arr / HLS_SCALE

    arr[nodata_mask] = np.nan

    return arr


def build_composite_for_window(anchor_tif, start_date, end_date, cache_dir, min_clear_fraction=0.30):
    """Build a median composite for one temporal window.

    The function searches HLS S30/L30 in the target footprint, downloads six
    bands plus Fmask, masks invalid observations, and computes a per-pixel
    nanmedian. It returns the float32 [6, H, W] composite, scene counts, gap
    fraction, and acquisition dates used.
    """
    info = parse_hls_name(anchor_tif)
    anchor = get_anchor_profile(anchor_tif)

    with rasterio.open(anchor_tif) as src:
        bbox = rasterio.warp.transform_bounds(
            src.crs,
            "EPSG:4326",
            *src.bounds,
            densify_pts=21,
        )

    granules = search_hls_granules(
        tile=info["tile"],
        start_date=start_date,
        end_date=end_date,
        prefer_sensor=info["sensor"],
        bbox=bbox,
    )

    if not granules:
        raise RuntimeError(
            f"No HLS granule found: {anchor_tif.name}, "
            f"{start_date} to {end_date}, tile={info['tile']}"
        )

    valid_scenes = []
    valid_scene_dates = []

    for granule in granules:
        asset_links = extract_asset_links(granule)

        if asset_links is None:
            continue

        local_files = {}
        try:
            local_files = {}
            granule_cache = cache_dir / f"{info['tile']}_{info['yeardoy']}"

            for key, url in asset_links.items():
                if key.startswith("_"):
                    continue
                local_files[key] = download_asset(url, granule_cache)

            fmask = read_to_anchor_grid(
                local_files[FMASK_NAME],
                anchor,
                is_fmask=True,
            )

            bad = make_bad_mask(fmask)
            clear_fraction = float((~bad).mean())

            if clear_fraction < min_clear_fraction:
                continue

            scene = []

            for band_role in OUTPUT_BAND_ROLES:
                arr = read_to_anchor_grid(
                    local_files[band_role],
                    anchor,
                    is_fmask=False,
                )

                # Invalid Fmask pixels become NaN and do not enter the median.
                arr[bad] = np.nan

                scene.append(arr)

            scene = np.stack(scene, axis=0)  # [6, H, W]
            valid_scenes.append(scene)
            scene_date = parse_granule_date(granule)
            if scene_date is not None:
                valid_scene_dates.append(scene_date)

        except Exception as e:
            print(f"Skipping granule; reason: {e}")
            continue
        finally:
            # Delete each granule after use so the cache cannot fill the disk.
            for p in local_files.values():
                try:
                    Path(p).unlink(missing_ok=True)
                except Exception:
                    pass

    if not valid_scenes:
        raise RuntimeError(
            f"No usable cloud-free imagery: {anchor_tif.name}, "
            f"{start_date} to {end_date}"
        )

    stack = np.stack(valid_scenes, axis=0)  # [N, 6, H, W]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        composite = np.nanmedian(stack, axis=0)

    gap_mask = np.any(~np.isfinite(composite), axis=0)
    gap_fraction = float(gap_mask.mean())

    composite = np.where(np.isnan(composite), NO_DATA, composite)
    composite = composite.astype(np.float32)

    return (
        composite,
        len(granules),
        len(valid_scenes),
        gap_fraction,
        sorted(set(valid_scene_dates)),
    )


def write_composite(out_path, composite, anchor_tif, temporal_tags=None):
    """Write a six-band t-1 or t+1 GeoTIFF.

    Output format:
    - 6 bands
    - float32
    - nodata = -9999
    - CRS, transform, and dimensions identical to ``*_merged.tif``

    Compression settings are removed because file size is not a gap metric;
    temporal coverage is evaluated from valid pixels.
    """
    anchor = get_anchor_profile(anchor_tif)

    profile = anchor["profile"].copy()
    profile.pop("compress", None)
    profile.pop("predictor", None)
    profile.update(
        driver="GTiff",
        count=6,
        dtype="float32",
        nodata=NO_DATA,
        height=anchor["height"],
        width=anchor["width"],
        transform=anchor["transform"],
        crs=anchor["crs"],
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(composite)
        for band_idx, role in enumerate(OUTPUT_BAND_ROLES, start=1):
            dst.set_band_description(band_idx, role)
            dst.update_tags(band_idx, semantic_band=role)
        tags = {
            "band_order": "BLUE,GREEN,RED,NIR_NARROW,SWIR_1,SWIR_2",
            "temporal_builder": "build_temporal_hls_lab.py",
        }
        if temporal_tags:
            tags.update({key: str(value) for key, value in temporal_tags.items()})
        dst.update_tags(**tags)


def valid_pixel_mask(path: Path):
    """Return a two-dimensional valid-pixel mask.

    A pixel is valid only when every band is finite and differs from nodata.
    """
    with rasterio.open(path) as src:
        nodata = src.nodata
        valid = np.ones((src.height, src.width), dtype=bool)

        for band_idx in range(1, src.count + 1):
            arr = src.read(band_idx)
            band_valid = np.isfinite(arr)
            if nodata is not None:
                band_valid &= arr != nodata
            valid &= band_valid

    return valid


def has_expected_band_semantics(path: Path):
    """Check that a temporal GeoTIFF records the expected six band roles."""
    if not path.exists():
        return False

    try:
        with rasterio.open(path) as src:
            if src.count != len(OUTPUT_BAND_ROLES):
                return False
            descriptions = tuple((value or "").upper() for value in src.descriptions)
            expected = tuple(OUTPUT_BAND_ROLES)
            if descriptions == expected:
                return True
            return src.tags().get("band_order", "").split(",") == OUTPUT_BAND_ROLES
    except Exception:
        return False


def has_expected_tminus_timing_protocol(path: Path):
    """Confirm that t-1 follows the current strict pre-target protocol."""
    if not path.exists():
        return False

    try:
        with rasterio.open(path) as src:
            tags = src.tags()
        window_days = int(tags.get("temporal_window_candidate_days", "-1"))
        t_date = parse_hls_name(path)["date"]
        window_start = datetime.strptime(
            tags.get("temporal_window_start", ""), "%Y-%m-%d"
        ).date()
        window_end = datetime.strptime(
            tags.get("temporal_window_end", ""), "%Y-%m-%d"
        ).date()
        expected_end = t_date - timedelta(days=PRE_TARGET_MIN_LAG_DAYS)
        earliest_allowed = t_date - timedelta(days=MAX_TEMPORAL_OFFSET_DAYS)
        return (
            tags.get("temporal_direction") == "t-1"
            and tags.get("temporal_protocol") == TMINUS_TEMPORAL_PROTOCOL
            and int(tags.get("pre_target_min_lag_days", "-1"))
            == PRE_TARGET_MIN_LAG_DAYS
            and window_days in WINDOW_LENGTH_CANDIDATES
            and window_end == expected_end
            and window_start == expected_end - timedelta(days=window_days)
            and window_start >= earliest_allowed
        )
    except (TypeError, ValueError, rasterio.errors.RasterioError):
        return False


def temporal_valid_fraction(path: Path, reference_tif: Path | None = None):
    """Measure temporal coverage inside the valid reference footprint.

    With ``reference_tif``, return the number of valid temporal pixels inside
    the valid reference footprint divided by the valid reference-pixel count.
    Without a reference, return the valid fraction over the temporal raster.
    """
    if not path.exists():
        return 0.0

    temporal_valid = valid_pixel_mask(path)

    if reference_tif is not None and reference_tif.exists():
        reference_valid = valid_pixel_mask(reference_tif)
        if reference_valid.shape != temporal_valid.shape:
            return 0.0
        denominator = int(reference_valid.sum())
        if denominator == 0:
            return 0.0
        return float((temporal_valid & reference_valid).sum() / denominator)

    return float(temporal_valid.mean())


def temporal_nodata_fraction(path: Path, reference_tif: Path | None = None):
    """Return one minus temporal coverage for legacy compatibility."""
    return 1.0 - temporal_valid_fraction(path, reference_tif=reference_tif)


def is_gap_tif(path: Path, min_size_kb: int, reference_tif: Path | None = None):
    """Return whether a temporal frame must be rebuilt.

    ``min_size_kb`` is retained for API compatibility but ignored. A gap is
    defined by coverage below ``MIN_VALID_FRACTION_AGAINST_MERGED``.
    """
    return temporal_valid_fraction(path, reference_tif=reference_tif) < MIN_VALID_FRACTION_AGAINST_MERGED


def temporal_status(path: Path, min_size_kb: int, reference_tif: Path | None = None):
    """Return existence, size, valid fraction, gap fraction, and gap status."""
    if not path.exists():
        return {
            "exists": False,
            "size_kb": 0.0,
            "valid_fraction": 0.0,
            "gap_fraction": 1.0,
            "gap": True,
        }

    valid_fraction = temporal_valid_fraction(path, reference_tif=reference_tif)
    size_kb = path.stat().st_size / 1000.0

    return {
        "exists": True,
        "size_kb": size_kb,
        "valid_fraction": valid_fraction,
        "gap_fraction": 1.0 - valid_fraction,
        "gap": valid_fraction < MIN_VALID_FRACTION_AGAINST_MERGED,
    }


def compute_window_dates(t_date, direction, window_days):
    """Compute a target-relative temporal search window.

    t-1 ends at ``T - PRE_TARGET_MIN_LAG_DAYS`` and expands backward only.
    t+1 begins at ``T + POST_TARGET_MIN_LAG_DAYS`` and expands forward only.
    """
    if direction == "t-1":
        end_date = t_date - timedelta(days=PRE_TARGET_MIN_LAG_DAYS)
        start_date = end_date - timedelta(days=window_days)
    elif direction == "t+1":
        start_date = t_date + timedelta(days=POST_TARGET_MIN_LAG_DAYS)
        end_date = start_date + timedelta(days=window_days)
    else:
        raise ValueError(f"Unknown direction: {direction}")

    return start_date, end_date


def build_adaptive_temporal_file(anchor_tif, out_path, direction, cache_dir, min_clear_fraction=0.30):
    """Rebuild one temporal frame with progressively wider search windows.

    Each candidate window is searched and composited into a temporary file.
    The final output is replaced only after the temporary composite passes the
    valid-pixel threshold, preserving any prior valid output on failure.
    """
    info = parse_hls_name(anchor_tif)
    t_date = info["date"]

    last_error = None
    last_status = None

    for window_days in WINDOW_LENGTH_CANDIDATES:
        start_date, end_date = compute_window_dates(t_date, direction, window_days)
        tmp_path = out_path.with_name(f".{out_path.stem}.tmp.tif")
        tmp_path.unlink(missing_ok=True)

        try:
            comp, n_found, n_used, gap_fraction, scene_dates = build_composite_for_window(
                anchor_tif=anchor_tif,
                start_date=start_date,
                end_date=end_date,
                cache_dir=cache_dir,
                min_clear_fraction=min_clear_fraction,
            )
            write_composite(
                tmp_path,
                comp,
                anchor_tif,
                temporal_tags={
                    "temporal_direction": direction,
                    "temporal_window_start": start_date.isoformat(),
                    "temporal_window_end": end_date.isoformat(),
                    "temporal_window_candidate_days": window_days,
                    "temporal_protocol": (
                        TMINUS_TEMPORAL_PROTOCOL
                        if direction == "t-1"
                        else TPLUS_TEMPORAL_PROTOCOL
                    ),
                    "pre_target_min_lag_days": (
                        PRE_TARGET_MIN_LAG_DAYS if direction == "t-1" else 0
                    ),
                    "post_target_min_lag_days": (
                        POST_TARGET_MIN_LAG_DAYS if direction == "t+1" else 0
                    ),
                    "temporal_scene_count": len(scene_dates),
                    "temporal_scene_dates": ",".join(
                        date.isoformat() for date in scene_dates
                    ),
                    "temporal_scene_date_median": (
                        scene_dates[len(scene_dates) // 2].isoformat()
                        if scene_dates
                        else ""
                    ),
                },
            )

            status = temporal_status(
                tmp_path,
                MIN_VALID_FILE_SIZE_KB,
                reference_tif=anchor_tif,
            )
            last_status = status
            print(
                f"{direction} window={window_days} days | {out_path.name} | "
                f"found={n_found}, used={n_used}, "
                f"size={status['size_kb']:.1f}KB, "
                f"valid pixels within target footprint={status['valid_fraction'] * 100:.2f}%, "
                f"raw composite gap={gap_fraction * 100:.4f}%"
            )

            if not status["gap"]:
                tmp_path.replace(out_path)
                return

            print(
                f"{direction} still has a suspected gap (valid pixels within target footprint="
                f"{status['valid_fraction'] * 100:.2f}% < "
                f"{MIN_VALID_FRACTION_AGAINST_MERGED * 100:.1f}%); expanding window"
            )
            tmp_path.unlink(missing_ok=True)

        except Exception as e:
            last_error = e
            print(f"{direction} window={window_days} days failed: {e}")
            tmp_path.unlink(missing_ok=True)

    if last_status is not None:
        raise RuntimeError(
            f"{direction} Tried windows {WINDOW_LENGTH_CANDIDATES} days,"
            f"Output still fails the gap check: {last_status}"
        )

    raise RuntimeError(
        f"{direction} All window expansions failed; last error: {last_error}"
    )


def mask_to_merged_name(mask_name: str):
    """Derive the corresponding ``*_merged.tif`` name from a mask name."""
    return re.sub(r"\.mask\.tif$", "_merged.tif", mask_name)


def collect_anchor_tasks(samples_dir: Path, failed_dir: Path):
    """Collect mask-driven validation and rebuild tasks.

    Every mask must have a matching ``*_merged.tif``. Existing Samples are
    validated and repaired; entries in ``samples_failed`` are rebuilt.
    """
    tasks = []

    for src_dir in [samples_dir, failed_dir]:
        if not src_dir.exists():
            continue

        for mask_path in sorted(src_dir.glob("*.mask.tif")):
            merged_name = mask_to_merged_name(mask_path.name)
            merged_path = src_dir / merged_name

            if not merged_path.exists():
                print(f"Skipping: corresponding merged file not found -> {mask_path.name}")
                continue

            tasks.append((merged_path, mask_path, src_dir))

    return tasks


def should_rerun_task(mask_tif: Path, source_dir: Path, output_dir: Path):
    """Return whether a sample needs temporal rebuilding.

    Failed-source samples always rerun. Existing Samples rerun if either frame
    is missing, has incorrect band semantics, covers less than 95% of the valid
    target footprint, or if t-1 lacks the strict pre-target protocol metadata.
    """
    merged_name = mask_to_merged_name(mask_tif.name)
    stem = Path(merged_name).stem

    out_tminus = output_dir / f"{stem}_t-1.tif"
    out_tplus = output_dir / f"{stem}_t+1.tif"
    out_t = output_dir / merged_name

    if source_dir != output_dir:
        return True

    if FORCE_REBUILD_TEMPORAL:
        return True

    if (
        not has_expected_band_semantics(out_tminus)
        or not has_expected_tminus_timing_protocol(out_tminus)
        or not has_expected_band_semantics(out_tplus)
    ):
        return True

    return is_gap_tif(
        out_tminus,
        MIN_VALID_FILE_SIZE_KB,
        reference_tif=out_t,
    ) or is_gap_tif(
        out_tplus,
        MIN_VALID_FILE_SIZE_KB,
        reference_tif=out_t,
    )


def build_temporal_for_one(anchor_tif, mask_tif, source_dir, output_dir, cache_dir, min_clear_fraction=0.30):
    """Build or repair temporal files for one sample.

    The output directory must contain the four-file contract:
    - `*_merged.tif`
    - `*.mask.tif`
    - `*_merged_t-1.tif`
    - `*_merged_t+1.tif`

    An existing t-1 is retained only if it passes coverage, band semantics,
    and strict pre-target timing checks. t+1 must pass coverage and semantics.
    """
    stem = anchor_tif.stem
    out_tminus = output_dir / f"{stem}_t-1.tif"
    out_tplus = output_dir / f"{stem}_t+1.tif"
    out_t = output_dir / anchor_tif.name
    out_mask = output_dir / mask_tif.name

    output_dir.mkdir(parents=True, exist_ok=True)

    if source_dir != output_dir or not out_t.exists():
        shutil.copy2(anchor_tif, out_t)

    if source_dir != output_dir or not out_mask.exists():
        shutil.copy2(mask_tif, out_mask)

    if (
        FORCE_REBUILD_TEMPORAL
        or not has_expected_band_semantics(out_tminus)
        or not has_expected_tminus_timing_protocol(out_tminus)
        or is_gap_tif(out_tminus, MIN_VALID_FILE_SIZE_KB, reference_tif=out_t)
    ):
        build_adaptive_temporal_file(
            anchor_tif=out_t,
            out_path=out_tminus,
            direction="t-1",
            cache_dir=cache_dir,
            min_clear_fraction=min_clear_fraction,
        )

    if (
        FORCE_REBUILD_TEMPORAL
        or not has_expected_band_semantics(out_tplus)
        or is_gap_tif(out_tplus, MIN_VALID_FILE_SIZE_KB, reference_tif=out_t)
    ):
        build_adaptive_temporal_file(
            anchor_tif=out_t,
            out_path=out_tplus,
            direction="t+1",
            cache_dir=cache_dir,
            min_clear_fraction=min_clear_fraction,
        )

    if is_gap_tif(
        out_tminus,
        MIN_VALID_FILE_SIZE_KB,
        reference_tif=out_t,
    ) or is_gap_tif(
        out_tplus,
        MIN_VALID_FILE_SIZE_KB,
        reference_tif=out_t,
    ):
        raise RuntimeError("t-1/t+1 outputs still contain gaps")

    if DELETE_CACHE_AFTER_EACH_SAMPLE:
        info = parse_hls_name(out_t)
        sample_cache = cache_dir / f"{info['tile']}_{info['yeardoy']}"
        if sample_cache.exists():
            shutil.rmtree(sample_cache, ignore_errors=True)

    if DELETE_SOURCE_FAILED_AFTER_SUCCESS and source_dir != output_dir:
        anchor_tif.unlink(missing_ok=True)
        mask_tif.unlink(missing_ok=True)
        for suffix in ["_merged_t-1.tif", "_merged_t+1.tif"]:
            source_dir.joinpath(anchor_tif.name.replace("_merged.tif", suffix)).unlink(
                missing_ok=True
            )


def require_earthaccess():
    """Require earthaccess and raise an actionable error when unavailable."""
    if earthaccess is None:
        raise RuntimeError(
            "Missing earthaccess. First run: python -m pip install earthaccess"
        )


def login_earthdata(strategy: str):
    """Authenticate with Earthdata without blocking noninteractive jobs.

    In ``auto`` mode, interactive terminals use earthaccess ``all``; batch
    jobs prefer ``~/.netrc`` and otherwise use environment credentials.
    """
    if strategy == "auto":
        if sys.stdin.isatty():
            strategy = "all"
        elif (Path.home() / ".netrc").exists():
            strategy = "netrc"
        else:
            strategy = "environment"

    try:
        return earthaccess.login(strategy=strategy)
    except Exception as e:
        raise RuntimeError(
            "Earthdata login failed. For HPC batch jobs configure ~/.netrc, "
            "or export EARTHDATA_USERNAME and EARTHDATA_PASSWORD before retrying."
        ) from e


def resolve_failed_dir(explicit_failed_dir=None):
    """Resolve the failed-sample directory in documented priority order.

    An explicit ``--failed-dir`` wins, followed by the temporal backup path
    and then the legacy project-level ``samples_failed`` directory.
    """
    if explicit_failed_dir is not None:
        return explicit_failed_dir

    for candidate in [FAILED_SAMPLES_DIR, ALT_FAILED_SAMPLES_DIR]:
        if candidate.exists():
            return candidate

    return FAILED_SAMPLES_DIR


def audit_samples(samples_dir: Path):
    """Audit Samples without downloading or rebuilding data.

    Report sample count, missing files, insufficient temporal coverage,
    incorrect band semantics, and outdated t-1 timing metadata.
    """
    masks = sorted(samples_dir.glob("*.mask.tif"))
    missing = []
    gap_temporal = []
    wrong_band_semantics = []
    outdated_tminus_protocol = []

    for mask_path in masks:
        merged_name = mask_to_merged_name(mask_path.name)
        stem = Path(merged_name).stem
        expected = [
            samples_dir / merged_name,
            samples_dir / f"{stem}_t-1.tif",
            samples_dir / f"{stem}_t+1.tif",
        ]
        reference_tif = expected[0]

        for path in expected:
            if not path.exists():
                missing.append(path.name)

        for path in expected[1:]:
            if path.exists() and is_gap_tif(
                path,
                MIN_VALID_FILE_SIZE_KB,
                reference_tif=reference_tif,
            ):
                gap_temporal.append(path.name)
            if path.exists() and not has_expected_band_semantics(path):
                wrong_band_semantics.append(path.name)
        if expected[1].exists() and not has_expected_tminus_timing_protocol(expected[1]):
            outdated_tminus_protocol.append(expected[1].name)

    return {
        "samples": len(masks),
        "missing": missing,
        "gap_temporal": gap_temporal,
        "wrong_band_semantics": wrong_band_semantics,
        "outdated_tminus_protocol": outdated_tminus_protocol,
    }


def parse_window_days(raw: str):
    """Parse a comma-separated window string such as ``30,60,90``."""
    out = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        out.append(int(item))
    if not out:
        raise ValueError("--windows requires at least one window length")
    return sorted(set(out))


def parse_args():
    """Parse command-line overrides for paths and protocol thresholds."""
    parser = argparse.ArgumentParser(
        description="Rebuild HLS burn-scar t-1/t+1 composites per sample"
    )
    parser.add_argument("--samples-dir", type=Path, default=SAMPLES_DIR)
    parser.add_argument("--failed-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--limit", type=int, default=LIMIT)
    parser.add_argument(
        "--windows",
        default=",".join(str(v) for v in WINDOW_LENGTH_CANDIDATES),
        help="Adaptive window lengths: 30,60,90,120 days (maximum T +/- 180 days)",
    )
    parser.add_argument(
        "--pre-target-min-lag-days",
        type=int,
        default=PRE_TARGET_MIN_LAG_DAYS,
        help="Minimum lag between T and latest permitted t-1 acquisition; default 60 days",
    )
    parser.add_argument(
        "--post-target-min-lag-days",
        type=int,
        default=POST_TARGET_MIN_LAG_DAYS,
        help="Minimum lag between T and earliest permitted t+1 acquisition; default 60 days",
    )
    parser.add_argument(
        "--min-size-kb",
        type=int,
        default=MIN_VALID_FILE_SIZE_KB,
        help="Legacy option; current gap checks no longer depend on file size",
    )
    parser.add_argument(
        "--min-valid-fraction",
        type=float,
        default=MIN_VALID_FRACTION_AGAINST_MERGED,
        help="Minimum temporal valid-pixel fraction within the valid target footprint",
    )
    parser.add_argument("--min-clear-fraction", type=float, default=MIN_CLEAR_FRACTION)
    parser.add_argument(
        "--login-strategy",
        default=LOGIN_STRATEGY,
        choices=["auto", "all", "interactive", "netrc", "environment"],
        help="Earthdata login strategy; default auto for HPC batch jobs",
    )
    parser.add_argument(
        "--max-nodata-fraction",
        type=float,
        default=None,
        help="Legacy option; converts to a valid fraction of 1 - max_nodata_fraction",
    )
    parser.add_argument(
        "--keep-failed-source",
        action="store_true",
        help="Keep original copies in the failed directory after successful migration",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Audit four-file completeness and temporal gaps without downloading",
    )
    parser.add_argument(
        "--strict-audit",
        action="store_true",
        help="Return nonzero on missing files, gaps, or incorrect band semantics",
    )
    parser.add_argument(
        "--fail-on-sample-error",
        action="store_true",
        help="Return nonzero if any sample in this shard cannot be rebuilt",
    )
    parser.add_argument(
        "--skip-final-audit",
        action="store_true",
        help="Skip full-directory audit inside shards; run a separate final audit",
    )
    parser.add_argument(
        "--force-rebuild-temporal",
        action="store_true",
        help="Safely rebuild all temporal images regardless of existing gaps; intended for corrections",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Number of deterministic parallel shards",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="Current shard index, from 0 to num_shards-1",
    )
    return parser.parse_args()


def run(
    samples_dir,
    failed_dir,
    cache_dir,
    limit,
    login_strategy,
    num_shards=1,
    shard_index=0,
    fail_on_sample_error=False,
    skip_final_audit=False,
):
    """Run the complete temporal reconstruction workflow.

    Authenticate, collect and shard tasks, rebuild required composites one
    sample at a time, record failures, and optionally run the final audit.
    """
    samples_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    require_earthaccess()

    # Prefer saved credentials so noninteractive HPC jobs never await input.
    login_earthdata(login_strategy)

    tasks = collect_anchor_tasks(samples_dir, failed_dir)
    all_tasks_to_run = [
        (anchor_tif, mask_tif, source_dir)
        for anchor_tif, mask_tif, source_dir in tasks
        if should_rerun_task(mask_tif, source_dir, samples_dir)
    ]

    if num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError("--shard-index must be in [0, num_shards)")

    # Shard the stable full task list before checking rebuild status. Filtering
    # first would let early array tasks mutate files and alter the candidate
    # list observed by later tasks, causing samples to be skipped.
    tasks_in_shard = [
        task
        for task_index, task in enumerate(tasks)
        if task_index % num_shards == shard_index
    ]
    tasks_to_run = [
        (anchor_tif, mask_tif, source_dir)
        for anchor_tif, mask_tif, source_dir in tasks_in_shard
        if should_rerun_task(mask_tif, source_dir, samples_dir)
    ]

    if limit is not None:
        tasks_to_run = tasks_to_run[:limit]

    print(f"Total samples: {len(tasks)}")
    print(f"Total samples requiring rebuild: {len(all_tasks_to_run)}")
    print(f"Current shard: {shard_index}/{num_shards - 1}")
    print(f"Samples to rebuild in this shard: {len(tasks_to_run)}")
    print(f"Already valid / skipped samples: {len(tasks) - len(all_tasks_to_run)}")
    print(f"Samples: {samples_dir}")
    print(f"samples_failed: {failed_dir}")
    print(
        "Gap criterion within valid target footprint: "
        f"t-1/t+1 valid pixels >= {MIN_VALID_FRACTION_AGAINST_MERGED * 100:.1f}%"
    )
    print(f"Window expansion sequence: {WINDOW_LENGTH_CANDIDATES}")
    print(
        "t-1 strict pre-target protocol: "
        f"latest date=T-{PRE_TARGET_MIN_LAG_DAYS} days; initial window="
        f"[T-{PRE_TARGET_MIN_LAG_DAYS + WINDOW_LENGTH_CANDIDATES[0]} days, "
        f"T-{PRE_TARGET_MIN_LAG_DAYS} days]"
    )
    print(
        "t+1 strict post-target protocol: "
        f"earliest date=T+{POST_TARGET_MIN_LAG_DAYS} days; initial window="
        f"[T+{POST_TARGET_MIN_LAG_DAYS} days, "
        f"T+{POST_TARGET_MIN_LAG_DAYS + WINDOW_LENGTH_CANDIDATES[0]} days]"
    )
    print("Temporary files: delete downloaded files immediately after each granule")
    if DELETE_SOURCE_FAILED_AFTER_SUCCESS:
        print("Cleanup: remove duplicate failed-directory copies after successful migration")

    failed = []

    for idx, (anchor_tif, mask_tif, source_dir) in enumerate(
        tqdm(tasks_to_run, total=len(tasks_to_run), desc="Rebuild progress"),
        start=1,
    ):
        try:
            print(
                f"[{idx}/{len(tasks_to_run)}] Processing: {mask_tif.name} | "
                f"Valid-pixel threshold={MIN_VALID_FRACTION_AGAINST_MERGED * 100:.1f}%"
            )
            build_temporal_for_one(
                anchor_tif=anchor_tif,
                mask_tif=mask_tif,
                source_dir=source_dir,
                output_dir=samples_dir,
                cache_dir=cache_dir,
                min_clear_fraction=MIN_CLEAR_FRACTION,
            )
        except Exception as e:
            print(f"failed: {anchor_tif.name}: {e}")
            failed.append((anchor_tif.name, str(e)))

    if failed:
        fail_log = samples_dir / f"failed_samples_retry_shard{shard_index:02d}.txt"
        with open(fail_log, "w", encoding="utf-8") as f:
            for name, err in failed:
                f.write(f"{name}\t{err}\n")

        print(f"Failed-sample list saved: {fail_log}")

        if fail_on_sample_error:
            raise RuntimeError(f"Current shard has {len(failed)} sample rebuilds failed")

    if not skip_final_audit:
        audit = audit_samples(samples_dir)
        print(
            "Final audit: "
            f"samples={audit['samples']}, "
            f"missing files={len(audit['missing'])}, "
            f"suspected gaps={len(audit['gap_temporal'])}, "
            f"incorrect band semantics={len(audit['wrong_band_semantics'])}, "
            f"outdated t-1 time protocol={len(audit['outdated_tminus_protocol'])}"
        )

    print("Completed")


if __name__ == "__main__":
    # Apply command-line overrides before audit or reconstruction.
    args = parse_args()

    MIN_VALID_FILE_SIZE_KB = args.min_size_kb
    WINDOW_LENGTH_CANDIDATES = parse_window_days(args.windows)
    PRE_TARGET_MIN_LAG_DAYS = args.pre_target_min_lag_days
    if PRE_TARGET_MIN_LAG_DAYS < 1:
        raise ValueError("--pre-target-min-lag-days must be >= 1")
    POST_TARGET_MIN_LAG_DAYS = args.post_target_min_lag_days
    if POST_TARGET_MIN_LAG_DAYS < 1:
        raise ValueError("--post-target-min-lag-days must be >= 1")
    if PRE_TARGET_MIN_LAG_DAYS + max(WINDOW_LENGTH_CANDIDATES) > MAX_TEMPORAL_OFFSET_DAYS:
        raise ValueError("t-1 window exceeds protocol limit T-180")
    if POST_TARGET_MIN_LAG_DAYS + max(WINDOW_LENGTH_CANDIDATES) > MAX_TEMPORAL_OFFSET_DAYS:
        raise ValueError("t+1 window exceeds protocol limit T+180")
    MIN_CLEAR_FRACTION = args.min_clear_fraction
    MIN_VALID_FRACTION_AGAINST_MERGED = args.min_valid_fraction
    if args.max_nodata_fraction is not None:
        MIN_VALID_FRACTION_AGAINST_MERGED = 1.0 - args.max_nodata_fraction
    MAX_NODATA_FRACTION = 1.0 - MIN_VALID_FRACTION_AGAINST_MERGED
    DELETE_SOURCE_FAILED_AFTER_SUCCESS = not args.keep_failed_source
    FORCE_REBUILD_TEMPORAL = args.force_rebuild_temporal

    failed_dir = resolve_failed_dir(args.failed_dir)

    if args.audit_only:
        # Audit only: do not download or modify existing TIFF files.
        audit = audit_samples(args.samples_dir)
        print(f"Samples: {args.samples_dir}")
        print(f"Sample count: {audit['samples']}")
        print(f"Missing-file count: {len(audit['missing'])}")
        print(f"Suspected temporal gap count: {len(audit['gap_temporal'])}")
        print(f"Incorrect temporal band-semantics count: {len(audit['wrong_band_semantics'])}")
        print(f"Outdated t-1 protocol count: {len(audit['outdated_tminus_protocol'])}")
        if audit["missing"]:
            print("Missing-file examples:")
            for name in audit["missing"][:20]:
                print(name)
        if audit["gap_temporal"]:
            print("Suspected gap examples:")
            for name in audit["gap_temporal"][:20]:
                print(name)
        if audit["wrong_band_semantics"]:
            print("Incorrect band-semantics examples:")
            for name in audit["wrong_band_semantics"][:20]:
                print(name)
        if args.strict_audit and (
            audit["missing"]
            or audit["gap_temporal"]
            or audit["wrong_band_semantics"]
            or audit["outdated_tminus_protocol"]
        ):
            raise RuntimeError("Strict audit failed")
    else:
        # Run reconstruction and convert RuntimeError into a nonzero exit status.
        try:
            run(
                args.samples_dir,
                failed_dir,
                args.cache_dir,
                args.limit,
                args.login_strategy,
                args.num_shards,
                args.shard_index,
                args.fail_on_sample_error,
                args.skip_final_audit,
            )
        except RuntimeError as e:
            print(f"Error: {e}")
            raise SystemExit(1)
