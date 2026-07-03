"""
Functions for calculating model outputs from model parameters, such as calculating the 2DES or linear absorption spectrum from the GMM parameters.
These should return dictionaries of name: value, where the name is used to track metrics during training and the value is the calculated spectrum or other output from the model parameters.
"""

import torch
from torch import Tensor
from typing import cast
import gmm2des.utils.spectra.physical_calculations as spectral_calculations
import gmm2des.utils.utils as utils


def normalizeSpectrum(
    axes: list[Tensor],
    spectra: Tensor,
    norm_t2: Tensor | None = None,
    apply_norm: bool = True,
) -> tuple[list[Tensor], Tensor]:
    """
    Normalizes the spectrum by the maximum absolute value of the real part of the spectrum at a specified population time.

    Arguments
    ----------
    axes: list[Tensor]
        A list of tensors containing the axes of the spectrum, in the order [t1, t2, t3].
    spectra: Tensor
        A tensor containing the calculated spectrum, shape (num_population_times, num_t1_points, num_t3_points).
    norm_t2: Tensor | None (Default=None)
        An optional tensor specifying a population time at which to normalize the spectrum. If provided, the spectrum will be normalized by the maximum absolute value of the real part of the spectrum at this population time, and the norm_t2 time will be removed from the returned spectrum and axes.
    apply_norm: bool (Default=True)
        A boolean specifying whether to apply normalization to the spectrum based on norm_t2.

    Returns
    --------
    Tensor
        The normalized spectrum tensor, with the norm_t2 time removed if norm_t2 is provided.
    """
    if (norm_t2 is None) or (not apply_norm):
        return_spectra: Tensor = spectra
        return_axes = axes
    elif norm_t2 is not None:
        norm_spec = spectra[0]  # Get the spectrum at the norm_t2 time
        spectra = spectra[1:]  # Remove the norm_t2 time from the spectrum
        spectra = (
            spectra / norm_spec.real.abs().max()
        )  # Normalize the spectrum by the maximum absolute value of the real part of the spectrum at the norm_t2 time
        return_spectra: Tensor = spectra
        axes[1] = axes[1][1:]  # Remove the norm_t2 time from the t2 axis
        return_axes = axes
    else:
        raise ValueError(
            f"Invalid norm_t2 value: {norm_t2}. norm_t2 should be a tensor specifying the population time at which to normalize the spectrum, or None to not apply this normalization."
        )

    return return_axes, return_spectra


def multidimSpectrum(
    time_axis: Tensor,
    population_times: Tensor,
    lineshape: Tensor,
    wegav: Tensor,
    domain: str,
    t1_values: Tensor,
    t3_values: Tensor,
    w3_values: Tensor | None = None,
    paths: list[int] = [1, 1, 1, 1, 0, 0, 0, 0],
    gamma: float = 0.0,
    detach_wegav: bool = False,
    norm_t2: Tensor | None = None,
    t1_align_idxs: Tensor | None = None,
    w3_align_idxs: Tensor | None = None,
    return_axes: bool = True,
    apply_norm: bool = True,
    t1_idxs_precomp: Tensor | None = None,
    t3_idxs_precomp: Tensor | None = None,
    **kwargs,
) -> dict[str, Tensor | list[Tensor]]:
    """
    Calculates the 2DES spectrum from the lineshape function and population times.

    Arguments
    ----------
    time_axis: Tensor
        A tensor containing the time axis for the 2DES data.
    population_times: Tensor
        A tensor containing the population times for the 2DES data, shape (num_population_times).
    lineshape: Tensor
        A tensor containing the values of the lineshape function at each point in the time axis, shape (num_spectral_densities, num_time_points).
    wegav: Tensor
        A tensor containing the average energy gap value between the ground and excited states.
    domain: str
        A string specifying the domain in which to calculate the spectrum.
        Options:
            - "ttt": Purely time domain spectrum, no Fourier transform applied.
            - "ttw": Fourier transform applied along the t3 axis
            - "wtw": Fourier transform applied along the t1 and t3 axes
    t1_values:  Tensor
        A tensor containing the values of the time points along the t1 axis at which to evaluate the response functions.
        This can save computational cost by reducing the number of time points at which to evaluate the response functions, which can be computationally expensive.
    t3_values:  Tensor
        A tensor containing the values of the time points along the t3 axis at which to evaluate the response functions.
        This can save computational cost by reducing the number of time points at which to evaluate the response functions, which can be computationally expensive.
    paths: list[int] (Default=[1, 1, 1, 1, 0, 0, 0, 0])
        A list of integers specifying which Liouville pathways to include in the calculation. The order of the pathways is [R1, R2, R3, R4, R1*, R2*, R3*, R4*].
        Default corresponds to including all rephasing and nonrephasing pathways and excluding all double-quantum pathways, which is a common choice for 2DES data.
    time_axis: int (Default=0)
        An integer specifying which time axis to use for the Fourier transform when calculating the spectrum in the frequency domain. Options are 0, 1, or 2, corresponding to the first, second, or third time axis, respectively.
    gamma: Tensor (Default=torch.tensor(0.0))
        A tensor specifying the inhomogeneous broadening parameter to use when calculating the spectra.
    detach_wegav: bool (Default=False)
        A boolean specifying whether to detach the wegav parameter from the computational graph when calculating the spectrum
        This can be useful if you want to use a fixed value of wegav for calculating the spectrum, rather than allowing it to be a trainable parameter in the model.
    norm_t2: Tensor | None (Default=None)
        An optional tensor specifying a population time at which to normalize the spectrum. If provided, the spectrum will be normalized by the maximum absolute value of the real part of the spectrum at this population time, and the norm_t2 time will be removed from the returned spectrum and axes.
    t1_align_idxs: Tensor (Default=None)
        A tensor to truncate the t1 axis to (and the spectrum's corresponding axis) to ensure prediction and reference spectra align.
    w3_align_idxs: Tensor (Default=None)
        A tensor to truncate the w3 axis to (and the spectrum's corresponding axis) to ensure prediction and reference spectra align.
    return_axes: bool (Default=True)
        A boolean specifying whether to return the axes of the calculated spectrum.
    apply_norm: bool (Default=True)
        A boolean specifying whether to apply normalization to the spectrum based on norm_t2. This is included as an option because for some models we want to apply the normalization as a post-processing step after the forward function, rather than within the forward function, so that we can track the max value of the spectrum before normalization as a separate metric during training.
    t1_idxs_precomp: Tensor | None (Default=None)
        An optional tensor containing precomputed indices for the t1 axis to use when evaluating the response functions. If provided, these indices will be used directly instead of computing them from the t1_values and time_axis, which can save computational cost if the same t1 indices are used across multiple forward passes during training.
    t3_idxs_precomp: Tensor | None (Default=None)
        An optional tensor containing precomputed indices for the t3 axis to use when evaluating the response functions. If provided, these indices will be used directly instead of computing them from the t3_values and time_axis, which can save computational cost if the same t3 indices are used across multiple forward passes during training.
    **kwargs:
        Included for compatibility with different forward functions that may require additional arguments. Not used in this function.

    Returns
    --------
    dict
        A dictionary containing the calculated 2DES spectrum, with key "2DES" and value equal to the calculated spectrum tensor.
    """
    # Detach wegav if specified
    wegav = wegav.detach() if detach_wegav else wegav

    # Add norm_t2 to forward_fn_args if specified
    if norm_t2 is not None:
        population_times = torch.cat(
            [norm_t2, population_times]
        )  # Put at beginning and pop off later

    t1_idxs = (
        t1_idxs_precomp.to(time_axis.device)
        if t1_idxs_precomp is not None
        else utils.indicesFromValues(time_axis, t1_values.to(time_axis.device))
    )
    t2_idxs = utils.indicesFromValues(time_axis, population_times.to(time_axis.device))
    t3_idxs = (
        t3_idxs_precomp.to(time_axis.device)
        if t3_idxs_precomp is not None
        else utils.indicesFromValues(time_axis, t3_values.to(time_axis.device))
    )

    axes, spectrum = spectral_calculations.multidimSpectrum(
        time_axis,
        t1_idxs,
        t2_idxs,
        t3_idxs,
        lineshape,
        wegav,
        paths=paths,
        gamma=gamma,
    )

    if domain == "ttt":
        pass  # No Fourier transform applied, return time domain spectrum
    elif domain == "ttw":
        t3 = axes[-1]
        if w3_values is None:  # Do a FFT along t3 axis
            # t3 always starts at 0. Skip the GPU/CPU sync check in fft()
            w3, spectrum = spectral_calculations.fourier.fft(
                t3, spectrum, axis=-1, x_starts_at_zero=True
            )
            axes[-1] = w3
        else:  # Use manual FT to get specified t3 values
            phase = (
                torch.exp(-2j * torch.pi * torch.outer(t3, w3_values))
                .to(spectrum.device)
                .to(spectrum.dtype)
            )  # Shape (num_t3_points, num_w3_points)
            spectrum = torch.matmul(
                spectrum, phase
            )  # (num_t1, num_t2, num_t3) x (num_t3, num_w3) -> (num_t1, num_t2, num_w3)
            axes[-1] = w3_values
    elif domain == "wtw":
        t3 = axes[-1]
        # t3 always starts at 0. Skip the GPU/CPU sync check in fft()
        w3, spectrum = spectral_calculations.fourier.fft(
            t3, spectrum, axis=-1, x_starts_at_zero=True
        )
        t1 = axes[0]
        w1, spectrum = spectral_calculations.fourier.fft(t1, spectrum, axis=-3)
        axes[0] = -w1
        axes[-1] = w3
    else:
        raise ValueError(f"Invalid domain specified: {domain}. Options are 'ttt', 'ttw', or 'wtw'.")

    # Truncate the spectrum and corresponding axes to ensure they align with the reference data
    if t1_align_idxs is not None:
        spectrum = spectrum[t1_align_idxs]
        axes[0] = axes[0][t1_align_idxs]
    if w3_align_idxs is not None:
        spectrum = spectrum[..., w3_align_idxs]
        axes[-1] = axes[-1][w3_align_idxs]
    # Spectrum is of shape (t1, t3, t3). Reshape to have population times as first axis
    spectrum = spectrum.permute(1, 0, 2)  # Shape (t2, t1, t3)

    axes, spectrum = normalizeSpectrum(axes, spectrum, norm_t2=norm_t2, apply_norm=apply_norm)

    if return_axes:
        return {"2DES": spectrum, "axes": axes}

    return {"2DES": spectrum}


def realMultidimSpectrum(
    return_axes: bool = True, apply_norm: bool = True, *args, **kwargs
) -> dict[str, Tensor | list[Tensor]]:
    """
    Calculates the real part of the 2DES spectrum from the lineshape function and population times. This is a wrapper around the multidimSpectrum function that takes the real part of the calculated spectrum.

    Arguments
    ----------
    *args, **kwargs:
        Arguments to pass to the multidimSpectrum function. See the multidimSpectrum function for details on the available arguments.

    Returns
    --------
    dict[str, Tensor | list[Tensor]]
        A dictionary containing the real part of the calculated 2DES spectrum, with key "2DES" and value equal to the real part of the spectrum tensor.
    """
    res = multidimSpectrum(return_axes=return_axes, apply_norm=False, *args, **kwargs)
    axes = cast(list[Tensor], res["axes"])
    spectrum = res["2DES"].real
    axes, spectrum = normalizeSpectrum(
        axes, spectrum, norm_t2=kwargs.get("norm_t2", None), apply_norm=apply_norm
    )
    if return_axes:
        axes = res["axes"]
        return {"2DES": spectrum, "axes": axes}
    return {"2DES": spectrum}


def realWTWMultidimSpectrum(
    return_axes: bool = True, apply_norm: bool = True, *args, **kwargs
) -> dict[str, Tensor | list[Tensor]]:
    """
    Calculates the real part of the 2DES spectrum from the lineshape function and population times. This is a wrapper around the multidimSpectrum function that takes the real part of the calculated spectrum.

    Arguments
    ----------
    *args, **kwargs:
        Arguments to pass to the multidimSpectrum function. See the multidimSpectrum function for details on the available arguments.

    Returns
    --------
    dict[str, Tensor | list[Tensor]]
        A dictionary containing the real part of the calculated 2DES spectrum, with key "2DES" and value equal to the real part of the spectrum tensor.
    """
    res = multidimSpectrum(return_axes=return_axes, apply_norm=False, *args, **kwargs)
    axes = cast(list[Tensor], res["axes"])
    spectrum = res["2DES"]

    x, _, y = axes

    x, y, spectrum = spectral_calculations.fourier.ttwToWtw(x, y, spectrum, t1_axis=1)
    spectrum = spectrum.real
    axes[0] = x
    axes[2] = y

    axes, spectrum = normalizeSpectrum(
        axes, spectrum, norm_t2=kwargs.get("norm_t2", None), apply_norm=apply_norm
    )
    if return_axes:
        axes = res["axes"]
        return {"2DES": spectrum, "axes": axes}
    return {"2DES": spectrum}


def realMultidimSpectrumPulseProfile(
    return_axes: bool = True, apply_norm: bool = True, *args, **kwargs
) -> dict[str, Tensor | list[Tensor]]:
    """
    Calculates the real part of the 2DES spectrum from the lineshape function and population times and applies the pulse profile. This is a wrapper around the multidimSpectrum function that takes the real part of the calculated spectrum.

    Arguments
    ----------
    *args, **kwargs:
        Arguments to pass to the multidimSpectrum function. See the multidimSpectrum function for details on the available arguments.

    Returns
    --------
    dict[str, Tensor | list[Tensor]]
        A dictionary containing the real part of the calculated 2DES spectrum, with key "2DES" and value equal to the real part of the spectrum tensor.
    """
    res = multidimSpectrum(return_axes=return_axes, apply_norm=False, *args, **kwargs)
    axes = cast(list[Tensor], res["axes"])
    spectrum = res["2DES"]
    spectrum = spectral_calculations.applyPulseProfile(
        axes,
        spectrum,
        pulse_profile=kwargs["pulse_profile"],
        current_domain=kwargs["domain"],
    )
    spectrum = spectrum.real
    axes, spectrum = normalizeSpectrum(
        axes, spectrum, norm_t2=kwargs.get("norm_t2", None), apply_norm=apply_norm
    )
    if return_axes:
        axes = res["axes"]
        return {"2DES": spectrum, "axes": axes}
    return {"2DES": spectrum}


def realMultidimSpectrumWithLinearAbsorption(
    return_axes: bool = True, apply_norm: bool = True, *args, **kwargs
) -> dict[str, Tensor | list[Tensor]]:
    """
    Calculates the real part of the 2DES spectrum from the lineshape function and population times and applies the pulse profile. This is a wrapper around the multidimSpectrum function that takes the real part of the calculated spectrum.

    Arguments
    ----------
    *args, **kwargs:
        Arguments to pass to the multidimSpectrum function. See the multidimSpectrum function for details on the available arguments.

    Returns
    --------
    dict[str, Tensor | list[Tensor]]
        A dictionary containing the real part of the calculated 2DES spectrum, with key "2DES" and value equal to the real part of the spectrum tensor.
    """
    res = multidimSpectrum(return_axes=return_axes, apply_norm=False, *args, **kwargs)
    spectrum = res["2DES"]
    axes = cast(list[Tensor], res["axes"])
    spectrum = spectrum.real
    # Calculate the linear absorption spectrum
    linear_freqs, linear_spectrum = spectral_calculations.linearAbsorptionSpectrum(
        time_axis=kwargs["time_axis"],
        lineshape=kwargs["lineshape"],
        shift=1j * kwargs["wegav"],
        to_freqs=kwargs["linear_absorption_freqs"] if "linear_absorption_freqs" in kwargs else None,
    )
    axes, spectrum = normalizeSpectrum(
        axes, spectrum, norm_t2=kwargs.get("norm_t2", None), apply_norm=apply_norm
    )

    # Shift each linear spectrum by first element of corresponding linear spectrum
    linear_spectrum = linear_spectrum - linear_spectrum[..., 0]
    # Normalize each linear spectrum by the maximum absolute value of the first element of the linear spectrum
    linear_spectrum = linear_spectrum / linear_spectrum.max(dim=-1, keepdim=True)[0]

    if return_axes:
        axes = res["axes"]
        return {
            "2DES": spectrum,
            "linear_absorption_freqs": linear_freqs,
            "linear_absorption": linear_spectrum,
            "axes": axes,
        }
    return {
        "2DES": spectrum,
        "linear_absorption_freqs": linear_freqs,
        "linear_absorption": linear_spectrum,
    }


def realMultidimSpectrumPulseProfileWithLinearAbsorption(
    return_axes: bool = True, apply_norm: bool = True, *args, **kwargs
) -> dict[str, Tensor | list[Tensor]]:
    """
    Calculates the real part of the 2DES spectrum from the lineshape function and population times and applies the pulse profile. This is a wrapper around the multidimSpectrum function that takes the real part of the calculated spectrum.

    Arguments
    ----------
    *args, **kwargs:
        Arguments to pass to the multidimSpectrum function. See the multidimSpectrum function for details on the available arguments.

    Returns
    --------
    dict[str, Tensor | list[Tensor]]
        A dictionary containing the real part of the calculated 2DES spectrum, with key "2DES" and value equal to the real part of the spectrum tensor.
    """
    res = multidimSpectrum(return_axes=return_axes, apply_norm=False, *args, **kwargs)
    spectrum = res["2DES"]
    axes = cast(list[Tensor], res["axes"])
    spectrum = spectral_calculations.applyPulseProfile(
        axes,
        spectrum,
        pulse_profile=kwargs["pulse_profile"],
        current_domain=kwargs["domain"],
    )
    spectrum = spectrum.real
    # Calculate the linear absorption spectrum
    linear_freqs, linear_spectrum = spectral_calculations.linearAbsorptionSpectrum(
        time_axis=kwargs["time_axis"],
        lineshape=kwargs["lineshape"],
        shift=1j * kwargs["wegav"],
        to_freqs=kwargs["linear_absorption_freqs"] if "linear_absorption_freqs" in kwargs else None,
    )
    axes, spectrum = normalizeSpectrum(
        axes, spectrum, norm_t2=kwargs.get("norm_t2", None), apply_norm=apply_norm
    )

    # Shift each linear spectrum by first element of corresponding linear spectrum
    linear_spectrum = linear_spectrum - linear_spectrum[..., 0]
    # Normalize each linear spectrum by the maximum absolute value of the first element of the linear spectrum
    linear_spectrum = linear_spectrum / linear_spectrum.max(dim=-1, keepdim=True)[0]

    if return_axes:
        axes = res["axes"]
        return {
            "2DES": spectrum,
            "linear_absorption_freqs": linear_freqs,
            "linear_absorption": linear_spectrum,
            "axes": axes,
        }
    return {
        "2DES": spectrum,
        "linear_absorption_freqs": linear_freqs,
        "linear_absorption": linear_spectrum,
    }