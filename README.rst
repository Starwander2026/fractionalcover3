===============
Fractionalcover
===============

Vegetation fractional cover package.


Description
===========

Vegetation fractional cover represents the exposed proportion of green, non-green, and bare cover within each pixel.
Landsat-scale ground cover information is important for soil erosion and nutrient flux estimates into the stream
network, as well as assessing the impact of human activities.


Container
=========

This repository includes the code to build a singularity container.

Notes:
=======

Due to GLIb problems, I don't think this will work for 3.8. Stick with 3.7


Installation:
==============

This package requires [numpy](https://numpy.org/) and the
[tensoflow lite](https://www.tensorflow.org/lite) set of tools.
The python packages for this are available from the 
[python quickstart](https://www.tensorflow.org/lite/guide/python) page.

If those packages are available, then installation should be straightforward. 
Here is an example:

```
python3 -m venv fc3
source fc3/bin/activate

python3 -m pip install -U pip
python3 -m pip install numpy
python3 -m pip install https://dl.google.com/coral/python/tflite_runtime-2.1.0.post1-cp37-cp37m-linux_x86_64.whl

# and now the fc3 package:
# from a wheel
pip install fractionalcover3-0.0-py2.py3-none-any.whl
```

The package comes with two scripts to produce fractional cover images on RSC standard
landsat surface reflectance and Sentinel2 Surface Reflectance. To use these scripts, you
will require some additional dependencies:

```
python3 -m pip install click coloredlogs gdal==$(gdal-config --version) rios rsc scipy
```

Not all of these are on PyPI. The Raster Processing pacage `rios`, is
available from github (check their 
[documentatio](http://www.rioshome.org/en/latest/) ), but the `rsc` package
is internal to the [JRSRP](https://www.jrsrp.org.au/). Contact the authors for
more information on access.

While the scripts won't function without these packages, they are included in 
case they are useful templates for writing similar scripts to operate on 
complete images. 



Basic Usage
============

The main function in the package is `unmix_fractional_cover`, which takes
a numpy 3d array for surface reflectance (scaled between 0 and 1), and 
produces a 3d array of fractional cover. The output has 3 bands, one for
each bare, green and non-green components.

The unmixining uses a tensoflow model. This is suppliedad as a 
`tflite.Interpreter` object. There are three models provided with the package,
each at varying levels of complexity. These can be selected by number, with 1 
the simplest and 3 the most complex.

The simplest example might look like:

```python
from fractionalcover3 import unmix_fractional_cover
from fractionalcover3 import data
import numpy as np
inref = np.array([562, 825, 1088, 2056, 2951, 2187]) * 0.0001
inref.shape = (6, 1, 1)

# use the default model provided
fc_model = data.get_model()
fractions = unmix_fractional_cover(inref,
                                       fc_model=data.get_model()
                                  )
```


