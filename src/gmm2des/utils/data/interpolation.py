"""
Functions for interpolation. To be used with pulse profiles, 2DES, and other data that may need to be interpolated onto different axes.
"""

from scipy.interpolate import make_interp_spline
from torch import Tensor
from collections.abc import Callable


def createInterpolator1d(
    x: Tensor, y: Tensor, interpolator_args: dict = dict(), **kwargs
) -> Callable:
    """
    Creates a 1D interpolator function using scipy's make_interp_spline. The returned function takes a new set of x values and returns the corresponding interpolated y values.

    Arguments
    ----------
    x: Tensor
        The original x values of the data points.
    y: Tensor
        The original y values of the data points.
    interpolator_args: dict (Default=dict())
        Additional arguments to pass to the make_interp_spline function, such as the degree of the spline (k) or the number of knots to use for interpolation (t).
        For reference, k=1 corresponds to linear interpolation, k=2 to quadratic interpolation, and k=3 to cubic interpolation.
        Default is an empty dictionary, which will use the default settings of make_interp_spline (k=3).
    kwargs: dict
        Additional keyword arguments that may be needed for specific interpolation tasks.

    Returns
    --------
    Callable
        A function that takes a new set of x values and returns the corresponding interpolated y values.
    """
    interpolator = make_interp_spline(x, y, **interpolator_args)
    return interpolator
