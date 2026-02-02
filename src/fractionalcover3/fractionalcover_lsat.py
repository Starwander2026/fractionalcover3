#!/usr/bin/env python
# -*- coding: utf-8 -*-

import base64
import zlib

from pathlib import Path
from typing import Optional

import numpy as np
import rasterio
import typer
import tensorflow as tf
from rasterio.profiles import DefaultGTiffProfile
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

SCALE_STRING = "GAIN:0.01 OFFSET:0.0 UNITS:fraction USAGE:val=DN*gain+offset NULLVAL_DN:255 NULLVAL_UNITS:-1.0"


def fudgeOLItoETM_sfcRef(refimage, nullVal):
    """
    This comes from https://gitlab.com/jrsrp/sys/rscutils/-/blob/main/src/rsc/utils/spectra.py?ref_type=heads
    but is included here to reduce the dependencies.

    Convert Landsat-8 OLI surface reflectance to look like Landsat-7 ETM+
    surface reflectance.

    This is an empirical fudge, based on all the cloud-free Landsat-8 data we had
    for the period April 11, 2013 to January 12, 2014. Details are given on a
    Wiki page, rsc:free_landsat:landsat8, in the section called
        Reflectance Comparison Re-Analysis - February 2014.
    Most of the points used for this were vegetation pixels.

    The input should be the reflectance values (0-1) as given in the
    Landsat-8 dbg stage, i.e. unscaled back to physical units. The
    input array is likely to be an image stack, which means that the first
    index should be the band index. The array should be for only the bands
    which correspond to the ETM+ bands, i.e. the OLI ultra-blue band should
    already have been removed.

    Output is the fudged version of the same thing. Null values in
    input are copied across to the output.

    """
    nBands = 6

    # Univariate model coefficients.
    c0 = [0.00041, 0.00289, 0.00274, 0.00004, 0.00256, -0.00327]
    c1 = [0.97470, 0.99779, 1.00446, 0.98906, 0.99467, 1.02551]

    outRef = []
    for i in range(nBands):
        fudged = c0[i] + c1[i] * refimage[i]
        fudged = fudged.clip(0, 1)
        outRef.append(fudged)

    outImage = np.array(outRef)

    nullMask = (refimage == nullVal)
    outImage[nullMask] = nullVal
    return outImage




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


def dp0_metadata(parents: list[str], output_path: str) -> bytes:
    """Create metadata for fractional cover output."""
    opt = {}
    opt[
        "DESCRIPTION"
    ] = """
        Fractional vegetation cover v3.0 for JRSRP Surface reflectance landsat (dbg). 
        Landsat is harmonised to Landsat 7.

	    Output is a 3 band image, with bands bare, green and Non-Green. Each
        pixel represesents percentage cover of each component (scaled between
        0 and 100).
    """
    compressedString = prepare_metadata(output_path, parents, opt)
    return compressedString



@app.command()
def unmix_sentinel(
    inimage: Path,
    outfile: Path,
    fc_model: Optional[str] = None,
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

    out_scale = 0.01
    out_offset = 0
    out_nodata = 255

    if has_history:
        histobj = dp0_metadata(
            [str(inimage)],
            str(outfile),
        )

    with rasterio.open(inimage) as src:

        ref_data = src.read()
        # if it is 7 band then it's landsat 8 or 9
        # our use case is only for stage dbg
        # we assume that nodata is 32767
        # scale is 0.0001, offset is 0
        # null value reflectance is 100

        nodata = 32767
        badinputvalues = np.any(ref_data == nodata, axis=0)

        null_val_units = 100
        if ref_data.shape[0] == 7:
            ref_data = ref_data[1:,:,:]
        # convert to reflectance
        
        ref = (0.0001 * ref_data).astype('float32')
        ref[ref_data==nodata] = null_val_units
        ref = fudgeOLItoETM_sfcRef(ref, null_val_units)

        out_shape = ref.shape[1:]
        del ref_data

        outUnmixNullVal = -10
        tffractions = unmixcover.unmix_fractional_cover(ref, fc_tfmodel, 
                           null_val_units, outUnmixNullVal)      


        fcLayers = np.clip(tffractions, 0, 2)
        fcLayerSum = fcLayers.sum(axis=0) + np.finfo("float32").eps
        fractions = fcLayers / fcLayerSum
        badoutputvalues = np.any(tffractions == outUnmixNullVal, axis=0)

        out_fractions = np.zeros((3,) + out_shape, "uint8")
        for i in range(3):
            out_fractions[i] = np.where(
                (badinputvalues) | (badoutputvalues),
                out_nodata,
                fractions[i] / out_scale,
            )

        dest_profile = DefaultGTiffProfile.defaults

        dest_profile.update(count=3, 
                            dtype="uint8", 
                            nodata=out_nodata,
                            tiled=True,
                            blockxsize=512,
                            blockysize=512,
                            compress='zstd',
                            predictor=2,
                            zstd_level=9,
                            crs=src.profile['crs'],
                            width=src.profile['width'],
                            height=src.profile['height'],
                            transform=src.profile['transform'],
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
