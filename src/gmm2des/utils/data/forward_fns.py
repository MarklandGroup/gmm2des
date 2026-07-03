"""
Forward functions for data processing.
"""

from torch import Tensor
from typing import Any
import gmm2des.utils.spectra.constants as consts
import gmm2des.utils.spectra.fourier as fourier


def identityForwardFn(data: dict[str, Tensor], **kwargs) -> dict[str, Tensor]:
    """
    A forward function that simply returns the input data without any processing. This can be used as a placeholder or when no specific processing is needed for the data.

    Arguments
    ----------
    data: dict[str, Tensor]
        The input data dictionary containing the spectra and axes.
    kwargs: dict
        Additional keyword arguments that may be needed for specific processing steps. The expected keys and values in this dictionary will depend on the specific processing being performed.

    Returns
    --------
    dict[str, Tensor]
        The same input data dictionary, unchanged.
    """
    return {
        "2DES": data["spectra"],
        "population_time": data["axis"],
        "axes": data["axes"],
    }


def realMultidimSpectrum(data: dict[str, Tensor], **kwargs) -> dict[str, Tensor]:
    """
    A forward function for processing multidimensional spectra data. This function can be used to process the data in a specific way before feeding it into the model.

    Arguments
    ----------
    data: dict[str, Tensor]
        The input data dictionary containing the multidimensional spectra.
    kwargs: dict
        Additional keyword arguments that may be needed for specific processing steps. The expected keys and values in this dictionary will depend on the specific processing being performed.

    Returns
    --------
    dict[str, Tensor]
        A dictionary containing the real part of the multidimensional spectra.
    """
    return {
        "2DES": data["spectra"].real,
        "population_time": data["axis"],
        "axes": data["axes"],
    }


def realWTWMultidimSpectrum(data: dict[str, Tensor], **kwargs) -> dict[str, Tensor]:
    """
    A forward function for processing multidimensional spectra data. This function can be used to process the data in a specific way before feeding it into the model.

    Arguments
    ----------
    data: dict[str, Tensor]
        The input data dictionary containing the multidimensional spectra.
    kwargs: dict
        Additional keyword arguments that may be needed for specific processing steps. The expected keys and values in this dictionary will depend on the specific processing being performed.

    Returns
    --------
    dict[str, Tensor]
        A dictionary containing the real part of the multidimensional spectra.
    """
    axes = data["axes"]
    x, _, y = axes
    spectra = data["spectra"]

    if len(x.shape) > 1:
        x = x.squeeze()
    if len(y.shape) > 1:
        y = y.squeeze()

    # Get t1 index by matching shape of spectra to length of t1 axis
    t1_idx = list(spectra.shape).index(len(x))

    x, y, spectra = fourier.ttwToWtw(x, y, spectra, t1_idx)

    if len(x.shape) == 1:
        x = x.unsqueeze(0)
    if len(y.shape) == 1:
        y = y.unsqueeze(0)

    axes[0] = x
    axes[2] = y

    return {
        "2DES": spectra.real,
        "population_time": data["axis"],
        "axes": axes,
    }


def realMultidimSpectrumWithLinearAbsorption(data: dict[str, Any], **kwargs) -> dict[str, Any]:
    """
    A forward function for processing multidimensional spectra data. This function can be used to process the data in a specific way before feeding it into the model.

    Arguments
    ----------
    data: dict[str, Tensor]
        The input data dictionary containing the multidimensional spectra.
    kwargs: dict
        Additional keyword arguments that may be needed for specific processing steps. The expected keys and values in this dictionary will depend on the specific processing being performed.

    Returns
    --------
    dict[str, Tensor]
        A dictionary containing the real part of the multidimensional spectra.
    """
    linear_absorption_obj = data["aux_spectra"]["linear_absorption"]
    linear_absorption_freqs = linear_absorption_obj[0] / (1e3 * consts.thz_to_eV)
    linear_absorption_spec = linear_absorption_obj[1].real
    return {
        "2DES": data["spectra"].real,
        "population_time": data["axis"],
        "axes": data["axes"],
        "linear_absorption_freqs": linear_absorption_freqs,
        "linear_absorption": linear_absorption_spec,
    }