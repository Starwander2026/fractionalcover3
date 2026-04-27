# Fractionalcover version 3

https://gitlab.com/jrsrp/themes/cover/fractionalcover3

![Pipeline Status](https://gitlab.com/jrsrp/cover/fractionalcover3/badges/main/pipeline.svg)
![Security](https://gitlab.com/jrsrp/cover/fractionalcover3/badges/main/pipeline.svg?job=secret_gatekeeper&key_text=secrets)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)
[![Latest Release](https://img.shields.io/gitlab/v/tag/jrsrp/cover/fractionalcover3?label=version&color=blue)](https://gitlab.com/jrsrp/cover/fractionalcover3/-/tags)

Vegetation fractional cover package.


## Description

Vegetation fractional cover represents the exposed proportion of green, non-green, and bare cover within each pixel.
Landsat-scale ground cover information is important for soil erosion and nutrient flux estimates into the stream
network, as well as assessing the impact of human activities.

The fractional cover v3.0 model is a Multi Layer Perceptron (neural network) model architecture that uses surface
reflectance to estimate the three cover fractions of bare ground, photosynthetic vegetation (PV) and non-photosynthetic
vegetation (NPV). The MLP model was trained with Tensorflow using Landsat TM, ETM+ and OLI surface reflectance and
a collection of 4000 field observations of overstorey and ground cover. The field observations covered a wide
variety of vegetation, soil and climate types across Australia, collected between 1997 and 2018 following the
procedure outlined in:

Muir, J., Schmidt, M., Tindall, D., Trevithick, R., Scarth, P. and Stewart, J.B., 2011. _Field measurement of
fractional ground cover: a technical handbook supporting ground cover monitoring for Australia_.
Australian Bureau of Agricultural and Resource Economics and Sciences (ABARES): Canberra, Australia.



## Installation:

The package requires recent version of  [tensorflow](https://www.tensorflow.org/) (version 2.16.1 or greater).

For uv projects, installation should be just a matter of:

```sh
uv add fractionalcover3
```

There are two dependency groups that might be of interest. If you have access to JRSRP packages `eo-history` then images
created will include some processing information in their metadata. You need also to have `gdal` installed. The version
of which is dependent on your gdal system libraries. The easiest way to install this would be:

```sh
export UV_INDEX_JRSRP_USERNAME=<username>
export UV_INDEX_JRSRP_PASSWORD=<password>
uv add fractionalcover3[rsc] \
  --index jrsrp=https://gitlab.com/api/v4/projects/64206106/packages/pypi/simple
```

You might also wish to use gpu, although doing so with this model is unlikely to be of much benefit. To do so, you'll
need the cuda packages;

```sh
uv add fractionalcover3[cuda]
```

These could be combined, ie

```sh
uv add fractionalcover3[rsc, cuda] \
  --index jrsrp=https://gitlab.com/api/v4/projects/64206106/packages/pypi/simple

```

The package comes with two scripts to produce fractional cover images on RSC standard
landsat surface reflectance and Sentinel2 Surface Reflectance.




## Basic Usage

The main function in the package is `unmix_fractional_cover`, which takes
a numpy 3d array for surface reflectance (scaled between 0 and 1), and
produces a 3d array of fractional cover. The output has 3 bands, one for
each bare, green and non-green components.

The unmixing uses a tensorflow model. This is supplied as a
[`keras`](https://keras.io/guides/serialization_and_saving/) object.
There are four models provided with the package,
each at varying levels of complexity. These can be selected by number, with 1
the simplest and 4 the most complex.

The simplest example might look like:

```python
from fractionalcover3.unmixcover import unmix_fractional_cover
from fractionalcover3 import data
import numpy as np
inref = np.array([562, 825, 1088, 2056, 2951, 2187]) * 0.0001
inref.shape = (6, 1, 1)

# use the default model provided
fractions = unmix_fractional_cover(inref,
                                       fc_model=data.get_model()
                                  )
for i,fraction in enumerate(['bare','green','dry']):
  print(fraction, fractions[i,0,0])
print('total', fractions.sum())
```

Output should be:

```python
bare 0.12142971
green 0.23126282
dry 0.6459608
total 0.99865335
```


## Creating a Sentinel 2 Fractional Cover Image

The same model is used for the Sentinel 2 data, with Sentinel 2 harmonised to
match Landsat 7 ETM+. This uses bands blue, green, red, nir, swir16 and swir22,
and a set of calibration co-efficients, one for each of the current sentinel 2
satellites (A, B and C). These calibration coeffcients were based on a sample
of points coincident with Landsat. Data was extracted from JRSRP Landsat
and harmonised to Landsat 7 ETM+, and from the corresponding
[JRSRP Sentinel 2 ARD](https://gitlab.com/jrsrp/sys/sentinel2/s2ard).

The fractional cover can now be produced using `fractionalcover_s2ard.py`;

```sh
 Usage: fractionalcover_s2ard.py [OPTIONS] BAND03 BAND04 BAND08 BAND11 BAND12
                                 OUTFILE

 Generate fractional cover image from Sentinel-2 surface reflectance using block-based windowed
 processing.

╭─ Arguments ──────────────────────────────────────────────────────────────────────────────────╮
│ *    band03       PATH  [required]                                                           │
│ *    band04       PATH  [required]                                                           │
│ *    band08       PATH  [required]                                                           │
│ *    band11       PATH  [required]                                                           │
│ *    band12       PATH  [required]                                                           │
│ *    outfile      PATH  [required]                                                           │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
╭─ Options ────────────────────────────────────────────────────────────────────────────────────╮
│ --fc-model                    TEXT                                                           │
│ --satellite           -s      [A|B|C]  Satellite identifier (A, B, or C). If omitted,        │
│                                        inferred from filename.                               │
│ --install-completion                   Install completion for the current shell.             │
│ --show-completion                      Show completion for the current shell, to copy it or  │
│                                        customize the installation.                           │
│ --help                                 Show this message and exit.                           │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
```

For example:

```sh
fractionalcover_s2ard.py \
    cfmsre_t54kwv_20201205_bbam4_B03.tif \
    cfmsre_t54kwv_20201205_bbam4_B04.tif \
    cfmsre_t54kwv_20201205_bbam4_B08.tif \
    cfmsre_t54kwv_20201205_bbam4_B11.tif \
    cfmsre_t54kwv_20201205_bbam4_B12.tif \
    cfmsre_t54kwv_20201205_bj0m4.tif
```

See [JRSRP Sentinel 2 ARD](https://gitlab.com/jrsrp/sys/sentinel2/s2ard) for details on how
to create the input images.



## How to Cite this Package

You can cite this package using the DOI:

```
@misc{scarthp2022,
  title={JRSRP} {F}ractional {C}over 3.0,
  author={Peter Scarth, Robert Denham, Fiona Watson},
  year={2022},
  month={08},
  howpublished={\url{https://gitlab.com/jrsrp/themes/cover/fractionalcover3}},
  doi={10.5281/zenodo.7008343}
}
```
