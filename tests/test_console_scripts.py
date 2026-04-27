import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds
from typer.testing import CliRunner

from fractionalcover3 import data
from fractionalcover3.fractionalcover_lsat import app as lsat_app
from fractionalcover3.fractionalcover_s2ard import app as s2ard_app

runner = CliRunner()


def test_fractionalcover_lsat(tmp_path):
    inimage = data.landsat7_refimage()
    outfile = tmp_path / "output_lsat.tif"
    result = runner.invoke(lsat_app, [str(inimage), str(outfile)])
    assert result.exit_code == 0, result.output
    assert outfile.exists()


@pytest.fixture
def s2_band_files(tmp_path):
    """Synthetic single-band Sentinel-2 files at 10m (B03/B04/B08) and 20m (B11/B12)."""
    height_10m, width_10m = 64, 64
    height_20m, width_20m = 32, 32
    transform_10m = from_bounds(148, -28, 149, -27, width_10m, height_10m)
    transform_20m = from_bounds(148, -28, 149, -27, width_20m, height_20m)

    rng = np.random.default_rng(42)
    files = {}

    profile_10m = {
        "driver": "GTiff",
        "dtype": "float32",
        "width": width_10m,
        "height": height_10m,
        "count": 1,
        "crs": "EPSG:4326",
        "transform": transform_10m,
        "nodata": -9999.0,
        "tiled": True,
        "blockxsize": 32,
        "blockysize": 32,
    }
    for band in ["B03", "B04", "B08"]:
        path = tmp_path / f"cfmsre_test_{band}.tif"
        arr = rng.uniform(0.05, 0.3, (1, height_10m, width_10m)).astype(np.float32)
        with rasterio.open(path, "w", **profile_10m) as dst:
            dst.write(arr)
        files[band] = path

    profile_20m = {
        **profile_10m,
        "width": width_20m,
        "height": height_20m,
        "transform": transform_20m,
    }
    for band in ["B11", "B12"]:
        path = tmp_path / f"cfmsre_test_{band}.tif"
        arr = rng.uniform(0.05, 0.3, (1, height_20m, width_20m)).astype(np.float32)
        with rasterio.open(path, "w", **profile_20m) as dst:
            dst.write(arr)
        files[band] = path

    return files


def test_fractionalcover_s2ard(tmp_path, s2_band_files):
    outfile = tmp_path / "output_s2.tif"
    result = runner.invoke(
        s2ard_app,
        [
            str(s2_band_files["B03"]),
            str(s2_band_files["B04"]),
            str(s2_band_files["B08"]),
            str(s2_band_files["B11"]),
            str(s2_band_files["B12"]),
            str(outfile),
            "--satellite",
            "B",
        ],
    )
    assert result.exit_code == 0, result.output
    assert outfile.exists()
