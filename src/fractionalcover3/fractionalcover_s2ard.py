#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Memory-optimized version using block-based windowed processing.
Processes images using native block structure to reduce memory footprint and optimize I/O.
Handles mixed resolution bands (10m and 20m) by resampling to match window dimensions.
"""

import base64

import zlib
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, cast

import numpy as np
import rasterio
import typer
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.windows import Window
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
    TimeRemainingColumn,
)
from rio_cogeo.cogeo import cog_translate
from rio_cogeo.profiles import cog_profiles

from fractionalcover3 import unmixcover
from fractionalcover3.data import get_model

try:
    from eo_history import history

    has_history = True
except ModuleNotFoundError:
    has_history = False

import re

app = typer.Typer()

Satellite = Literal["A", "B", "C"]
Band = Literal["B02", "B03", "B04", "B08", "B11", "B12"]
SCALE_STRING = "GAIN:0.01 OFFSET:0.0 UNITS:fraction USAGE:val=DN*gain+offset NULLVAL_DN:255 NULLVAL_UNITS:-1.0"


@dataclass(frozen=True)
class CalibrationCoefficients:
    """Calibration coefficients for a specific satellite."""

    c0: tuple[float, ...]
    c1: tuple[float, ...]

    BAND_INDEX = {"B02": 0, "B03": 1, "B04": 2, "B08": 3, "B11": 4, "B12": 5}

    def get_coeffs(self, band: Band) -> tuple[float, float]:
        """Get c0 and c1 coefficients for a specific band."""
        idx = self.BAND_INDEX[band]
        return self.c0[idx], self.c1[idx]


@dataclass(frozen=True)
class Sentinel2Landsat7Harmonisation:
    """Harmonisation coefficients for converting Sentinel-2 to Landsat 7 ETM+ equivalent."""

    coefficients: dict[Satellite, CalibrationCoefficients]

    @classmethod
    def from_default(cls) -> "Sentinel2Landsat7Harmonisation":
        """Create harmonisation with default coefficients."""
        coefficients: dict[Satellite, CalibrationCoefficients] = {
            "A": CalibrationCoefficients(
                c0=(0.0036823, 0.0027763, 0.0038619, 0.0139450, -0.0074043, -0.0142448),
                c1=(0.8825943, 0.9714844, 0.9382358, 0.9314584, 0.9463955, 0.9661485),
            ),
            "B": CalibrationCoefficients(
                c0=(0.0002009, 0.0020268, 0.0037332, 0.0128549, -0.0066788, -0.0127553),
                c1=(0.8831448, 0.9739604, 0.9367057, 0.9289600, 0.9409419, 0.9206631),
            ),
            "C": CalibrationCoefficients(
                c0=(0.0036401, 0.0028089, 0.0051121, 0.0121410, -0.0060115, -0.0101665),
                c1=(0.8642742, 0.9527244, 0.9231661, 0.9240945, 0.9294761, 0.9378700),
            ),
        }
        return cls(coefficients)

    def harmonise(
        self, reflectance: np.ndarray, satellite: Satellite, band: Band
    ) -> np.ndarray:
        """Harmonise Sentinel-2 reflectance to Landsat 7 ETM+ equivalent."""
        c0, c1 = self.coefficients[satellite].get_coeffs(band)
        return (c0 + c1 * reflectance).astype("float32")

    harmonize = harmonise


Sentinel2Landsat7Harmonization = Sentinel2Landsat7Harmonisation


def get_satellite(fname: str) -> Satellite:
    """Extract satellite identifier from filename."""
    pattern = r"^c([efg])msre"
    match = re.match(pattern, Path(fname).name)

    if not match:
        raise ValueError(
            f"Filename '{Path(fname).name}' does not match expected pattern 'c[efg]msre_...'"
        )

    satellite_map = {"e": "A", "f": "B", "g": "C"}
    second_char = match.group(1)
    return cast(Satellite, satellite_map[second_char])


def transform_window_for_resolution(window: Window, scale_factor: float) -> Window:
    """
    Transform a window from one resolution to another.

    Args:
        window: Window in the reference (higher) resolution
        scale_factor: Ratio of resolutions (e.g., 0.5 for 20m->10m)

    Returns:
        Window in the target resolution coordinate space
    """
    return Window(
        col_off=int(window.col_off * scale_factor),
        row_off=int(window.row_off * scale_factor),
        width=int(window.width * scale_factor),
        height=int(window.height * scale_factor),
    )


def read_and_harmonise_band(
    src: rasterio.DatasetReader,
    band_name: Band,
    satellite: Satellite,
    harmonisation: Sentinel2Landsat7Harmonization,
    window: Window,
    out_shape: tuple[int, int],
    out_nodata: float,
    is_20m_band: bool = False,
) -> np.ndarray:
    """Read, resample, scale, and harmonise a single band for a specific window.

    Handles different resolution bands (10m vs 20m) by transforming window coordinates
    and resampling to out_shape.

    Args:
        src: Source rasterio dataset
        band_name: Band identifier
        satellite: Satellite identifier
        harmonisation: Harmonisation coefficients
        window: Window in 10m coordinate space
        out_shape: Output shape (10m resolution dimensions)
        out_nodata: No data value
        is_20m_band: True if this is a 20m resolution band (B11, B12)
    """
    # For 20m bands, transform the window to 20m pixel coordinates
    if is_20m_band:
        read_window = transform_window_for_resolution(window, 0.5)
    else:
        read_window = window

    # Read with window in appropriate coordinate space, resample to out_shape
    data = src.read(
        1, window=read_window, out_shape=out_shape, resampling=Resampling.cubic
    )
    ref = src.scales[0] * data + src.offsets[0]
    harmonised = harmonisation.harmonise(ref, satellite, band_name)
    # make sure we don't harmonise nodata values
    harmonised[data == src.nodata] = out_nodata
    return harmonised


def process_window(
    sources: dict,
    window: Window,
    satellite: Satellite,
    harmonisation: Sentinel2Landsat7Harmonisation,
    fc_tfmodel,
    null_val_units: float,
    outUnmixNullVal: float,
    out_scale: float,
    out_nodata: int,
) -> np.ndarray:
    """
    Process a single window through the entire pipeline.

    Returns:
        3-band uint8 array with fractional cover for this window
    """
    # Use window dimensions as the output shape (this is the 10m resolution)
    win_shape = (window.height, window.width)
    ref_data = np.ones((6,) + win_shape, dtype="float32")

    # Read and harmonise all bands for this window
    # B03, B04, B08 are 10m - read directly with window coordinates
    ref_data[1] = read_and_harmonise_band(
        sources["b03"],
        "B03",
        satellite,
        harmonisation,
        window,
        win_shape,
        null_val_units,
        is_20m_band=False,
    )
    ref_data[2] = read_and_harmonise_band(
        sources["b04"],
        "B04",
        satellite,
        harmonisation,
        window,
        win_shape,
        null_val_units,
        is_20m_band=False,
    )
    ref_data[3] = read_and_harmonise_band(
        sources["b08"],
        "B08",
        satellite,
        harmonisation,
        window,
        win_shape,
        null_val_units,
        is_20m_band=False,
    )
    # B11, B12 are 20m - transform window to 20m coordinates before reading
    ref_data[4] = read_and_harmonise_band(
        sources["b11"],
        "B11",
        satellite,
        harmonisation,
        window,
        win_shape,
        null_val_units,
        is_20m_band=True,
    )
    ref_data[5] = read_and_harmonise_band(
        sources["b12"],
        "B12",
        satellite,
        harmonisation,
        window,
        win_shape,
        null_val_units,
        is_20m_band=True,
    )

    # Run unmixing on this window
    tffractions = unmixcover.unmix_fractional_cover(
        ref_data, fc_tfmodel, null_val_units, outUnmixNullVal
    )

    # Normalize fractions
    fcLayers = np.clip(tffractions, 0, 2)
    fcLayerSum = fcLayers.sum(axis=0) + np.finfo("float32").eps
    fractions = fcLayers / fcLayerSum

    # Identify bad pixels
    badinputvalues = np.any(ref_data == null_val_units, axis=0)
    badoutputvalues = np.any(tffractions == outUnmixNullVal, axis=0)

    # Convert to output format
    out_fractions = np.zeros((3,) + win_shape, dtype="uint8")
    for i in range(3):
        out_fractions[i] = np.where(
            (badinputvalues) | (badoutputvalues),
            out_nodata,
            fractions[i] / out_scale,
        )

    # Clean up to free memory immediately
    del ref_data, tffractions, fcLayers, fractions
    return out_fractions


def prepare_metadata(
    name: str,
    parent_list: list[str],
    optional_dict: dict,
    script: Optional[str] = None,
    argv: Optional[list] = None,
    strict: bool = True,
) -> bytes:
    """Prepare compressed metadata for output file."""
    obj = history.insertHistory(
        name, parent_list, optional_dict, script, argv, strict=strict
    )
    objectString = str(obj.toString())
    # Convert to bytes if it's a string
    if isinstance(objectString, str):
        objectBytes = objectString.encode("utf-8")
    else:
        objectBytes = objectString  # Already bytes
    compressedString = base64.b64encode(zlib.compress(objectBytes, 9))
    return compressedString


def bj0_metadata(parents: list[str], output_path: str) -> bytes:
    """Create metadata for fractional cover output."""
    opt = {}
    opt["DESCRIPTION"] = """
        Fractional vegetation cover v3.0 for Sentinel-2. This implementation is
        just the existing Landsat model applied directly to the corresponding
        bands of Sentinel-2, after fudging them to look like Landsat using
        the adjustments published in Flood (2017).

        Output is a 3 band image, with bands bare, green and Non-Green. Each
        pixel represesents percentage cover of each component (scaled between
        0 and 100).
    """
    compressedString = prepare_metadata(output_path, parents, opt)
    return compressedString


@app.command()
def unmix_sentinel(
    band03: Path,
    band04: Path,
    band08: Path,
    band11: Path,
    band12: Path,
    outfile: Path,
    fc_model: Optional[str] = None,
    satellite: Optional[Satellite] = typer.Option(
        None,
        "--satellite",
        "-s",
        help="Satellite identifier (A, B, or C). If omitted, inferred from filename.",
    ),
) -> None:
    """Generate fractional cover image from Sentinel-2 surface reflectance using block-based windowed processing."""

    # Load model
    if not fc_model:
        fc_tfmodel = get_model()
    else:
        try:
            nmodel = int(fc_model)
            fc_tfmodel = get_model(n=nmodel)
            typer.echo(f"using package model no {nmodel}")
        except ValueError:
            # use a custom model
            fc_model_path = fc_model
            try:
                import tensorflow as tf

                fc_tfmodel = tf.keras.models.load_model(fc_model_path, compile=False)
                typer.echo(f"using model from file {fc_model_path}")
            except Exception:
                typer.echo(
                    f"Could not open path to model file {fc_model_path}", err=True
                )
                raise typer.Exit(1)

    harmonisation = Sentinel2Landsat7Harmonisation.from_default()

    # Determine satellite
    if satellite is None:
        try:
            satellite = get_satellite(str(band03))
        except ValueError:
            typer.secho(
                f"ERROR: Could not derive satellite from filename {band03.name}",
                fg=typer.colors.RED,
                err=True,
            )
            typer.echo(
                "       Check inputs and consider passing --satellite on the command line."
            )
            raise typer.Exit(code=1)

    out_scale = 0.01
    out_offset = 0
    out_nodata = 255
    null_val_units = 100

    # Prepare metadata
    if has_history:
        histobj = bj0_metadata(
            [str(band03), str(band04), str(band08), str(band11), str(band12)],
            str(outfile),
        )

    # Open all source files
    with ExitStack() as stack:
        sources = {
            "b03": stack.enter_context(rasterio.open(band03)),
            "b04": stack.enter_context(rasterio.open(band04)),
            "b08": stack.enter_context(rasterio.open(band08)),
            "b11": stack.enter_context(rasterio.open(band11)),
            "b12": stack.enter_context(rasterio.open(band12)),
        }

        # Use the 10m band (B03) as reference for output dimensions
        src_b03 = sources["b03"]
        height, width = src_b03.height, src_b03.width

        # Prepare output profile (based on 10m resolution)
        dest_profile = src_b03.profile.copy()
        dest_profile.update(
            count=3,
            dtype="uint8",
            nodata=out_nodata,
            tiled=True,
            blockxsize=512,
            blockysize=512,
            compress="zstd",
            predictor=2,
            zstd_level=9,
            width=width,
            height=height,
        )

        # Process in windows and write to temporary file
        with MemoryFile() as memfile:
            with memfile.open(**dest_profile) as dst:
                # Get block windows from the 10m reference band
                block_windows = list(src_b03.block_windows(1))
                total_windows = len(block_windows)

                typer.echo(
                    f"Processing {total_windows} blocks using native block structure"
                )

                # Create rich progress bar
                with Progress(
                    SpinnerColumn(),
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(),
                    TaskProgressColumn(),
                    TimeRemainingColumn(),
                ) as progress:
                    task = progress.add_task(
                        "[cyan]Processing blocks...", total=total_windows
                    )

                    for ji, window in block_windows:
                        # Process this window
                        out_fractions = process_window(
                            sources,
                            window,
                            satellite,
                            harmonisation,
                            fc_tfmodel,
                            null_val_units,
                            -10,  # outUnmixNullVal
                            out_scale,
                            out_nodata,
                        )

                        # Write window to output
                        dst.write(out_fractions, window=window)

                        # Update progress
                        progress.update(task, advance=1)

                # Apply metadata and tags
                if has_history:
                    dst.update_tags(1, SLATS_Metadata2_zipped=histobj)

                for b in range(1, dst.count + 1):
                    dst.update_tags(b, PIXEL_SCALING=SCALE_STRING)

                dst.scales = [out_scale] * 3
                dst.offsets = [out_offset] * 3
                dst.set_band_description(1, "bare")
                dst.set_band_description(2, "photosynthetic")
                dst.set_band_description(3, "non-photosynthetic")

            # Convert to COG
            typer.echo("Converting to Cloud Optimized GeoTIFF...")
            with memfile.open(mode="r") as src_for_cog:
                cog_config = cog_profiles.get("zstd")
                cog_config.update(dict(predictor=2, blockxsize=512, blockysize=512))

                cog_translate(
                    src_for_cog,
                    outfile,
                    cog_config,
                    in_memory=True,
                    nodata=out_nodata,
                    overview_resampling="average",
                    forward_band_tags=True,
                    quiet=True,
                )

    typer.echo(f"✓ Completed: {outfile}")


if __name__ == "__main__":
    app()
