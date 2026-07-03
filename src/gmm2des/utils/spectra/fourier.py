"""
Contains common Fourier transform functions.
These use the appropriate conventions for 2DES.
"""

import torch
import gmm2des.utils.spectra.constants as consts


def fft(
    x: torch.Tensor,
    y: torch.Tensor,
    axis: int = -1,
    x_starts_at_zero: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fourier transform of a function y with respect to x along the specified axis.
    This function uses the appropriate conventions for 2DES, which uses the e^(+iwt) convention, so it uses the inverse FFT instead of the forward FFT.

    Arguments
    ----------
    x: torch.Tensor
        The independent variable over which the Fourier transform happens, shape (num_points,).
    y: torch.Tensor
        The function to transform along the chosen dimension.
    axis: int (Default=-1)
        The axis along which to perform the Fourier transform. Default is the last axis.
    x_starts_at_zero: bool (Default=False)
        If True, skip the GPU-syncing check for whether x[0]==0 and assume it does start at
        zero (no ifftshift needed). Set this when the caller knows the axis starts at 0,
        e.g. the t3 axis always starts at 0. Avoids a GPU/CPU sync per FFT call.

    Returns
    -------
    w: torch.Tensor
        The frequency axis of the Fourier transform in ascending order, shape (num_points,).
    yft: torch.Tensor
        The Fourier transform of the function along the chosen axis.
    """
    dx = x[1] - x[0]
    w = torch.fft.fftshift(torch.fft.fftfreq(len(x), dx)).to(x.device)

    # If x[0] is not zero, we need to ifftshift y before performing the Fourier transform
    # to ensure that the frequencies are in the correct order.
    # This is because the Fourier transform assumes that the input function is periodic, and if x[0] is not zero, it can cause a shift in the frequencies.
    # NOTE: the if x[0] != 0 check forces a GPU/CPU sync when x is a CUDA tensor.
    # Callers that know their axis starts at 0 should pass x_starts_at_zero=True to skip this.
    if not x_starts_at_zero and x[0] != 0:
        y = torch.fft.ifftshift(y, dim=axis)

    yft = (
        torch.fft.ifft(y, axis=axis) * dx
    )  # Cho uses the e^(+iwt) convention, so ifft instead of fft
    yft = torch.fft.fftshift(yft, dim=axis)  # Sort the frequencies into ascending order

    return w, yft


def ifft(x: torch.Tensor, y: torch.Tensor, axis: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Calculates the inverse one-dimensional Fourier transform of a function, y, with respect to x along the specified axis.
    This function uses the appropriate conventions for 2DES, which uses the e^(-iwt) convention, so it uses the FFT instead of the inverse FFT.

    Arguments
    ----------
    x: torch.Tensor
        The independent variable over which the Fourier transform happens, shape (num_points,).
    y: torch.Tensor
        The function to transform along the chosen dimension.
    axis: int (Default=-1)
        The axis along which to perform the Fourier transform. Default is the last axis.

    Returns
    -------
    t: torch.Tensor
        The time axis of the Fourier transform in ascending order, shape (num_points,).
    ift: torch.Tensor
        The Fourier transform of the function along the chosen axis.
    """
    dx = torch.abs(x[1] - x[0])
    times = torch.fft.fftshift(torch.fft.fftfreq(len(x), dx))
    ift = torch.fft.fftshift(torch.fft.fft(torch.fft.ifftshift(y, dim=axis), axis=axis), dim=axis)
    return times, ift


def ttwToWtw(t1, w3, ttw, t1_axis=-1):
    """
    Fourier transforms S(t1, t2, w3) spectra to S(w1, t2, w3) spectra.

    Aruments
    ----------
    t1: torch.Tensor
        The t1 time axis.
    w3: torch.Tensor
        The w3 frequency axis.
    ttw: torch.Tensor
        The S(t1, t2, w3) spectra.
    t1_axis: int (Default=-1)
        The axis along which to perform the Fourier transform for t1.

    Returns
    -------
    w1: torch.Tensor
        The w1 frequency axis.
    w3: torch.Tensor
        The w3 frequency axis (unchanged from input).
    wtw: torch.Tensor
        The S(w1, t2, w3) spectra.
    """
    # Perform the Fourier transform along t1
    w1, wtw = fft(t1, ttw, t1_axis)
    # Flip frequencies -- signal appears in negative w1, but we want it in positive w1
    w1 = -w1 * 1e3 * consts.thz_to_eV  # From fs^(-1) to eV
    return w1, w3, wtw
