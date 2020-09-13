#!/usr/bin/env python
"""
Use the existing Landsat fractional cover model to calculate
fractional cover for Sentinel-2 imagery.

"""
from __future__ import print_function, division

import sys
import argparse

import numpy
import tflite_runtime.interpreter as tflite
from scipy.ndimage import median_filter

from rios import applier
from rios import imageio

import qvf
import fractionalcover.unmixcover as unmix_fractional_cover
from fractionalcover.data import get_model
from fractionalcover import data
from osgeo import gdal

from rsc.utils import DNscaling
from rsc.utils import history
from rsc.utils import spectra


def getCmdargs(args):
    """
    Get commandline arguments
    """
    p = argparse.ArgumentParser()
    p.add_argument(
        "sfcref10", help="Name of input surface reflectance file (10m bands)"
    )
    p.add_argument(
        "--outfile",
        help="""Name of output fractional cover image (default is deduced from \
input)""",
    )
    p.add_argument(
        "--sharpenswir",
        default=False,
        action="store_true",
        help=(
            "Use LTSE sharpening instead of relying on cubic convolution"
            + " resample to get the 20m SWIR to 10m"
        ),
    )
    p.add_argument(
        "--tf",
        default=False,
        action="store_true",
        help="Use the tensorflow model",
        dest="use_tensorflow",
    )
    p.add_argument(
        "--fc_model",
        dest="fc_model",
        help="""Supply the name of the tensor flow model. \
If not supplied and --tf is used, the default version of the model distributed \
with the package will be used. If an integer 'n' is supplied it will use the nth
model distributed with the package. If a filename is supplied it will use the
model from the given path."""
    )
    cmdargs = p.parse_args(args)

    if qvf.stage(cmdargs.sfcref10) != "aba":
        print("sfcref10 stage should be aba")
        sys.exit()
    cmdargs.sfcref20 = qvf.changestage(cmdargs.sfcref10, "abb")
    if cmdargs.outfile is None:
        cmdargs.outfile = qvf.changestage(cmdargs.sfcref10, "ac0")
    return cmdargs



def mainRoutine(args):
    """
    Main routine
    """
    cmdargs = getCmdargs(args)
    infiles = applier.FilenameAssociations()
    outfiles = applier.FilenameAssociations()
    otherargs = applier.OtherInputs()
    controls = applier.ApplierControls()

    infiles.sfcref10 = cmdargs.sfcref10
    infiles.sfcref20 = cmdargs.sfcref20
    outfiles.outimg = cmdargs.outfile

    otherargs.sfcRef10scaleStack = DNscaling.getDNscaleStackFromFile(cmdargs.sfcref10)
    otherargs.sfcRef20scaleStack = DNscaling.getDNscaleStackFromFile(cmdargs.sfcref20)
    otherargs.outNull = 255
    # Currently the input sensor is assumed to be S2A, because we do not have
    # any fudge for later S2. However, if we do fit such fudges, we need to
    # change this.
    otherargs.sen2sat = "A"

    # are we using a tensorflow model
    if cmdargs.use_tensorflow or cmdargs.fc_model:
        # get the path to the model
        if not cmdargs.fc_model:
            # then we use the default one
            fc_model = data.get_default_model()
        else:
            # need to work out if an integer or a filename
            try:
                nmodel = int(cmdargs.fc_model)
                fc_model = get_model(n=nmodel)
            except ValueError:
                fc_model_path = cmdargs.fc_model
                # now instantiate it
                fc_model = tflite.Interpreter(model_path=fc_model_path)
        # instantiate the model
        otherargs.fc_model = fc_model
    fracScale = DNscaling.DNscale(
        gain=0.01,
        offset=0.0,
        units="fraction",
        nullValDN=otherargs.outNull,
        nullValUnits=-1.0,
    )
    residualScale = DNscaling.DNscale(
        gain=1.0, offset=-100.0, nullValDN=otherargs.outNull, nullValUnits=-10
    )
    otherargs.outDNscaleStack = DNscaling.DNscaleStack(
        [fracScale, fracScale, fracScale, residualScale]
    )

    controls.setStatsIgnore(otherargs.outNull)
    controls.setReferenceImage(cmdargs.sfcref10)
    controls.setResampleMethod("cubic")
    otherargs.sharpenswir = cmdargs.sharpenswir

    if cmdargs.sharpenswir:
        otherargs.windowsize = 7
        controls.setOverlap(otherargs.windowsize // 2)

    applier.apply(unmixSen2sfcRef, infiles, outfiles, otherargs, controls=controls)

    DNscaling.writeDNscaleStackToFile(cmdargs.outfile, otherargs.outDNscaleStack)
    addHistory(cmdargs)


def unmixSen2sfcRef(info, inputs, outputs, otherargs):
    """
    Called from RIOS

    Unmixes Sentinel-2 surface reflectance image to fractional cover, using
    the Landsat ETM+ model.

    I copied this function straight out of the unmixlandsat module, and it is
    possible it should be merged back in there eventually. Not sure...

    The inputs have separate arrays for the 10m and 20m bands, since the 20m
    bands are in a separate file. They are being resampled on-the-fly.

    The output array contains one layer for the fraction of
    each endmembers plus one layer for:
      - the model residual.

    Scaling is applied as per the otherargs.outDNscaleStack object.

    otherargs contains the following members:
      - sfcRef10scaleStack - the DNscaleStack object for the 10m bands.
      - sfcRef20scaleStack - the DNscaleStack object for the 20m bands.
      - outDNscaleStack - DNscaleStack object for scaling output image.
      - fc_model [optional] - name for the tensorflow model file path.

    """
    # convert to reflectance and synthesise
    ref10 = otherargs.sfcRef10scaleStack.DNtoUnits(inputs.sfcref10)
    ref20 = otherargs.sfcRef20scaleStack.DNtoUnits(inputs.sfcref20)

    inNullVal = otherargs.sfcRef10scaleStack.scaleList[0].nullValUnits

    # Make a stack of the selected bands to correspond to ETM+ bands.
    # The selection of Sentinel-2 bands to match Landsat bands is fairly
    # obvious, except for the NIR band. There are two of these on
    # Sentinel-2, 8 and 8a. I have chosen the wide band 8 to match the
    # Landsat NIR band, because it is fairly close in width to the ETM+
    # NIR band, and is at 10m resolution. Sadly, it has a fairly different
    # response profile, especially on the right hand side of the curve.
    # The narrow band 8a is very close in response to the narrow Landsat-8
    # OLI NIR band, and less affected by water vapour as it avoids the
    # water vapour absorption band, but:
    #    (a) the current fractional cover model was fitted on ETM+; and
    #    (b) the narrow band 8a is at 20m resolution.
    # So, we have a trade-off between radiometrics and resolution,
    # and for the moment, I have chosen to go with resolution.
    swir = ref20[-2:]
    if otherargs.sharpenswir:
        nullmask = swir == inNullVal
        swir = sharpen(swir, ref10[2], otherargs.windowsize)
        swir[nullmask] = inNullVal
    ref = numpy.vstack((ref10, swir))

    # Fudge the Sentinel-2 reflectances to match Landsat-7, which is what
    # Peter actually used to fit the fractional cover model.
    ref = spectra.fudgeSen2toLandsat_sfcRef(
        ref, 7, inNullVal, inputSensor=otherargs.sen2sat
    )

    # Call the unmixing code.
    outUnmixNullVal = -10  # Fill output image with this value on errors.
    # use tensorflow if specified
    if hasattr(otherargs, "fc_model"):
        tffractions = unmix_fractional_cover.unmix_fractional_cover(
            ref, inNullVal, outUnmixNullVal, fc_model=otherargs.fc_model
        )
        nOutputBands = 3
        # the tensorflow doesn't implicitly deal with null input
        # values, so we set them here
        badinputvalues = numpy.any(ref == inNullVal, axis=0)
        for i in range(3):
            tffractions[i] = numpy.where(badinputvalues, outUnmixNullVal,
                                        tffractions[i])
        # and pop the last entry off the scalestack if needed
        if len(otherargs.outDNscaleStack.scaleList) == 4:
            _ = otherargs.outDNscaleStack.scaleList.pop(3)
        fcLayers = numpy.clip(tffractions, 0, 2)
        fcLayerSum = fcLayers.sum(axis=0) + numpy.finfo('float32').eps
        fractions = fcLayers / fcLayerSum

    else:
        fractions = unmix_fractional_cover.unmix_fractional_cover(
            ref,
            inNullVal,
            outUnmixNullVal,
            endmembers=unmix_fractional_cover.ENDMEMBERS_TMSURF,
        )
        nOutputBands = 4
        # for historical reasons, we expect the 4th layer to
        # be scaled from 0 to 100 (not 0 to 1)
        fractions[3] = fractions[3] * 100.0

    # clamp output values. Pixels that are poorly modelled, e.g. water,
    # can cause large values to be predicted. These need to be clamped
    # or they causes problems when scaled and converted to Byte.
    # I use 254 here, because 255 is interpreted as a null value
    # and gets mapped to -1.0
    maxVals = otherargs.outDNscaleStack.DNtoUnits(numpy.array([254] * nOutputBands))
    maxVals.shape = (nOutputBands, 1, 1)
    maxVals = numpy.ones(fractions.shape) * maxVals
    clampArea = fractions > maxVals
    fractions[clampArea] = maxVals[clampArea]

    # Data is only valid if a fraction exists for all values in the pixels.
    badFractionImage = numpy.any(fractions == outUnmixNullVal, axis=0)
    for idx, scaleStack in enumerate(otherargs.outDNscaleStack.scaleList):
        dnScale = otherargs.outDNscaleStack.scaleList[idx]
        fractions[idx][badFractionImage] = dnScale.nullValUnits

    # Apply scaling and convert array to the correct type.
    outArray = otherargs.outDNscaleStack.unitsToDN(fractions)
    outDType = imageio.GDALTypeToNumpyType(gdal.GDT_Byte)
    outArray = outArray.astype(outDType)

    # Set the output
    outputs.outimg = outArray


def sharpen(swir, red, windowsize):
    """
    Sharpen the given swir against the given red, using LTSE algorithm, with
    the given window size. The swir argument is of shape (2, nRows, nCols),
    being both swir bands, while the red is of shape (nRows, nCols).
    """
    ratio = swir / red
    windowRatio = numpy.array(
        [median_filter(ratio[i], size=windowsize) for i in [0, 1]]
    )
    swirSharpened = windowRatio * red
    # Anywhere that red is zero, just use the unsharpened swir
    nanmask = numpy.isnan(swirSharpened)
    swirSharpened[nanmask] = swir[nanmask]
    return swirSharpened


def addHistory(cmdargs):
    """
    Add processing history
    """
    opt = {}
    opt[
        "DESCRIPTION"
    ] = """
        Fractional vegetation cover for Sentinel-2. This implementation is
        just the existing Landsat model applied directly to the corresponding
        bands of Sentinel-2, after fudging them to look like Landsat using
        the adjustments published in Flood (2017).
    """
    parents = [cmdargs.sfcref10, cmdargs.sfcref20]
    history.insertMetadataFilename(cmdargs.outfile, parents, opt)



def run():
    """Entry point for console_scripts
    """
    mainRoutine(sys.argv[1:])


if __name__ == "__main__":
    run()
