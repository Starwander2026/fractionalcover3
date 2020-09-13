# -*- coding: utf-8 -*-

__author__ = "Robert Denham"
__copyright__ = "Robert Denham"
__license__ = "mit"

from fractionalcover import compute_fractionalcover as cfc
from fractionalcover import qv_fractionalcover_sentinel2 as qvs2
from fractionalcover import data
import tempfile
from pathlib import Path
import pkg_resources
import pytest
# these are going to require qvf, rsc etc
# so only do those if the rsc module is available

def test_compute_fractionalcover():
    """
    Test the console script "compute_fractionalcover.py"
    """
    pytest.importorskip("rsc")
    with tempfile.TemporaryDirectory() as tmpdirname:
        inimage = data.landsat7_refimage()
        outimage = Path(tmpdirname) / 'l7tmre_sub_20190511_dilm3.img'
        args = ["-i", inimage, "-o", outimage.as_posix()]
        cfc.main(args)

def test_compute_fractionalcover_tf():
    """
    Test the console script "compute_fractionalcover.py"
    """
    # default model
    pytest.importorskip("rsc")
    with tempfile.TemporaryDirectory() as tmpdirname:
        inimage = data.landsat7_refimage()
        outimage = Path(tmpdirname) / 'l7tmre_sub_20190511_dpam3.img'
        args = ["--tf", "-i", inimage, "-o", outimage.as_posix()]
        cfc.main(args)

    # specify a model by file
    example_model = Path(pkg_resources.resource_filename('fractionalcover', 'pkgdata/fcModel_32x32x32.tflite'))
    with tempfile.TemporaryDirectory() as tmpdirname:
        inimage = data.landsat7_refimage()
        outimage = Path(tmpdirname) / 'l7tmre_sub_20190511_dilm3.img'
        args = ["--fc_model", str(example_model),  "-i", inimage, "-o", outimage.as_posix()]
        cfc.main(args)

    # specify a model by number
    with tempfile.TemporaryDirectory() as tmpdirname:
        inimage = data.landsat7_refimage()
        outimage = Path(tmpdirname) / 'l7tmre_sub_20190511_dilm3.img'
        args = ["--fc_model", 1 ,  "-i", inimage, "-o", outimage.as_posix()]
        cfc.main(args)


def test_qv_fractionalcover_sentinel2():
    """
    Test the console script "compute_fractionalcover.py"
    """
    pytest.importorskip("rsc")
    with tempfile.TemporaryDirectory() as tmpdirname:
        inimage = data.sentinel2_refimage()[0]
        args = [inimage]
        qvs2.mainRoutine(args)
    # specify a model by file
    example_model = Path(pkg_resources.resource_filename('fractionalcover', 'pkgdata/fcModel_32x32x32.tflite'))
    with tempfile.TemporaryDirectory() as tmpdirname:
        inimage = data.sentinel2_refimage()[0]
        args = [inimage, "--fc_model", str(example_model)]
        qvs2.mainRoutine(args)
    # specify a model by number
    with tempfile.TemporaryDirectory() as tmpdirname:
        inimage = data.sentinel2_refimage()[0]
        args = [inimage, "--fc_model", "2"]
        qvs2.mainRoutine(args)

