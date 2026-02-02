#!/usr/bin/env python
# -*- coding: utf-8 -*-

import base64
import zlib
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, cast

import numpy as np
import rasterio
import typer
import tensorflow as tf
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rio_cogeo.cogeo import cog_translate
from rio_cogeo.profiles import cog_profiles
from fractionalcover3 import __version__, unmixcover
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
        return (c0 + c1 * reflectance).astype('float32')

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

# FIX: I think you should not use src.nodata as the destination nodata
#      that is typically 0, but you could get 0 reflectance.
#      suggest using 100 (won't get 100 reflectance)
def read_and_harmonise_band(
    src: rasterio.DatasetReader,
    band_name: Band,
    satellite: Satellite,
    harmonisation: Sentinel2Landsat7Harmonization,
    out_shape: tuple[int, int],
    out_nodata: int
) -> np.ndarray:
    """Read, resample, scale, and harmonise a single band."""
    data = src.read(1, out_shape=out_shape, resampling=Resampling.cubic)
    ref = src.scales[0] * data + src.offsets[0]
    ref[data == src.nodata] = out_nodata
    harmonised = harmonisation.harmonise(ref, satellite, band_name)
    return harmonised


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
    objectString = bytes(objectString, "utf-8")
    compressedString = base64.b64encode(zlib.compress(objectString, 9))
    return compressedString


def bj0_metadata(parents: list[str], output_path: str) -> bytes:
    """Create metadata for fractional cover output."""
    opt = {}
    opt[
        "DESCRIPTION"
    ] = """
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


def process_in_chunks(
    data: np.ndarray,
    fc_tfmodel,
    nodata: float,
    out_unmix_null_val: float,
    chunk_size: int = 1000
) -> np.ndarray:
    """Process data in chunks along the spatial dimensions."""
    bands, height, width = data.shape
    result = np.zeros((3, height, width), dtype=np.float32)
    
    for row_start in range(0, height, chunk_size):
        row_end = min(row_start + chunk_size, height)
        
        for col_start in range(0, width, chunk_size):
            col_end = min(col_start + chunk_size, width)
            
            chunk = data[:, row_start:row_end, col_start:col_end]
            
            chunk_result = unmixcover.unmix_fractional_cover(
                chunk, fc_tfmodel, int(nodata), int(out_unmix_null_val)
            )
            
            result[:, row_start:row_end, col_start:col_end] = chunk_result
    
    return result

def process_full_raster(
    data: np.ndarray,
    fc_tfmodel,
    nodata: float,
    out_unmix_null_val: float,
    ) -> np.ndarray:
    bands, height, width = data.shape
    flat_data = data.reshape(bands, -1).T 
    mask = np.all(flat_data != nodata, axis=1)
    result_flat = np.full((flat_data.shape[0], 3), out_unmix_null_val, dtype=np.float32)
    if np.any(mask):
        valid_pixels = flat_data[mask].astype(np.float32)
        predictions = fc_tfmodel.predict(valid_pixels, batch_size=65536, verbose=0)
        result_flat[mask] = predictions
    return result_flat.T.reshape(3, height, width)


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
        "--satellite", "-s", 
        help="Satellite identifier (A, B, or C). If omitted, inferred from filename."
    ),
) -> None:
    """Generate fractional cover image from Sentinel-2 surface reflectance."""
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
                fc_tfmodel = tf.keras.models.load_model(fc_model_path,compile=False)
                typer.echo(f"using model from file {fc_model_path}")
            except ValueError:
                typer.echo(
                    f"Could not open path to model file {fc_model_path}", err=True
                )
                raise typer.Exit(1)

    harmonisation = Sentinel2Landsat7Harmonisation.from_default()
    if satellite is None:
        try:
            satellite = get_satellite(str(band03))
        except ValueError:
            typer.secho(
                f"ERROR: Could not derive satellite from filename {band03.name}", 
                fg=typer.colors.RED, 
                err=True
            )
            typer.echo("       Check inputs and consider passing --satellite on the command line.")
            raise typer.Exit(code=1)


    out_scale = 0.01
    out_offset = 0
    out_nodata = 255

    if has_history:
        histobj = bj0_metadata(
            [str(band03), str(band04), str(band08), str(band11), str(band12)],
            str(outfile),
        )


    with ExitStack() as stack:
        src_b03 = stack.enter_context(rasterio.open(band03))
        src_b04 = stack.enter_context(rasterio.open(band04))
        src_b08 = stack.enter_context(rasterio.open(band08))
        src_b11 = stack.enter_context(rasterio.open(band11))
        src_b12 = stack.enter_context(rasterio.open(band12))

        out_shape = (src_b03.height, src_b03.width)
        ref_data = np.ones((6,) + out_shape)
        # a value for reflectance that is not going to get
        # mixed up with the 0 nodata value
        null_val_units = 100 
        ref_data[1] = read_and_harmonise_band(
            src_b03, "B03", satellite, harmonisation, out_shape, null_val_units
        )

        ref_data[2] = read_and_harmonise_band(
            src_b04, "B04", satellite, harmonisation, out_shape, null_val_units
        )
        ref_data[3] = read_and_harmonise_band(
            src_b08, "B08", satellite, harmonisation, out_shape,  null_val_units
        )
        ref_data[4] = read_and_harmonise_band(
            src_b11, "B11", satellite, harmonisation, out_shape,  null_val_units
        )
        ref_data[5] = read_and_harmonise_band(
            src_b12, "B12", satellite, harmonisation, out_shape,  null_val_units
        )

        outUnmixNullVal = -10
        tffractions = unmixcover.unmix_fractional_cover(ref_data, fc_tfmodel, 
                           null_val_units, outUnmixNullVal)      


        fcLayers = np.clip(tffractions, 0, 2)
        fcLayerSum = fcLayers.sum(axis=0) + np.finfo("float32").eps
        fractions = fcLayers / fcLayerSum

        badinputvalues = np.any(ref_data == null_val_units, axis=0)
        badoutputvalues = np.any(tffractions == outUnmixNullVal, axis=0)

        out_fractions = np.zeros((3,) + out_shape, "uint8")
        for i in range(3):
            out_fractions[i] = np.where(
                (badinputvalues) | (badoutputvalues),
                out_nodata,
                fractions[i] / out_scale,
            )

        dest_profile = src_b03.profile.copy()
        dest_profile.update(count=3, 
                            dtype="uint8", 
                            nodata=out_nodata,
                            tiled=True,
                            blockxsize=512,
                            blockysize=512,
                            compress='zstd',
                            predictor=2,
                            zstd_level=9
                        )


        with MemoryFile() as memfile:
            # Use your existing dest_profile for the initial write
            with memfile.open(**dest_profile) as dst:
                dst.write(out_fractions)
                
                # Apply your metadata and tags
                if has_history:
                    dst.update_tags(1, SLATS_Metadata2_zipped=histobj)
                
                for b in range(1, dst.count + 1):
                    dst.update_tags(b, PIXEL_SCALING=SCALE_STRING)
                
                dst.scales = [out_scale] * 3
                dst.offsets = [out_offset] * 3
                dst.set_band_description(1, 'bare')
                dst.set_band_description(2, 'photosynthetic')
                dst.set_band_description(3, 'non-photosynthetic')

            with memfile.open(mode='r') as src_for_cog:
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
                    quiet=True
                )




if __name__ == "__main__":
    app()
