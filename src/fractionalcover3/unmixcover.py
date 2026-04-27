import numpy as np


class Error(Exception):
    """Base class for exceptions in this module."""

    pass


class UnmixError(Error):
    """
    Exception raised to trap errors in the unmixing routine.
    """

    pass


def unmix_fractional_cover(surface_reflectance, fc_model, inNull=0, outNull=0):
    """
    Unmixes an array of surface reflectance.

    :param surface_reflectance: The surface reflectance data organized in a 3D array
        with shape (nbands, nrows, ncolumns). There should be 6 bands with values
        scaled between 0 and 1. For memory efficiency, it is a good idea to have
        this as float32 already.
    :type surface_reflectance: numpy.ndarray
    :param fc_model: A TensorFlow Keras model, loaded via
        ``tf.keras.models.load_model()``.
    :type fc_model: keras.Model
    :param inNull: The null value for the input image. Values in the input array
        equal to this will be replaced by ``outNull``.
    :type inNull: float, optional
    :param outNull: The null value to replace in the output array.
    :type outNull: float, optional

    :return: A 3D array where the first layer corresponds to bare ground,
        the second layer corresponds to green vegetation, and the third layer
        corresponds to non-green vegetation.
    :rtype: numpy.ndarray
    """

    # Drop the Blue band. Blue is yukky
    inshape = surface_reflectance[1:].shape
    # reshape and transpose so it is (nrow x ncol) x 5
    ref_data = np.reshape(surface_reflectance[1:], (inshape[0], -1)).T

    if ref_data.dtype != np.float32:
        # only cast if we need to.
        ref_data = ref_data.astype(np.float32)

    # Run the prediction
    predictions = fc_model.predict(ref_data, batch_size=1_048_576, verbose=0)
    fc_layers = predictions.T
    output_fc = np.reshape(fc_layers, (3, inshape[1], inshape[2]))
    # now do the null value swap
    badinputvalues = np.any(surface_reflectance == inNull, axis=0)
    output_fc[:, badinputvalues] = outNull
    return output_fc
