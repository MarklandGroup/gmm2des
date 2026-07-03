"""
Functions for calculating spectra and physical observables.
"""

from gmm2des.data.linear import PulseProfile
import torch
from torch import Tensor
import gmm2des.utils.spectra.constants as consts
import gmm2des.utils.spectra.fourier as fourier
from torch.profiler import record_function


def precomputeLineshapeBase(
    spectral_density_axis: Tensor, time_axis: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Precomputes the fixed integration basis for lineshape calculations and folds in the
    trapezoid-rule weights and 1/pi normalization:
        lineshape = complex(sd @ matmul_base_re, sd @ matmul_base_im)

    This replaces the old approach of materializing a (1, N_freq, N_time) intermediate
    tensor via element-wise multiply then trapezoid. The matmul approach:
      - Never allocates that intermediate
      - Has a clean backward (grad_sd = grad_out @ base.T) with no trapezoid

    Returns
    -------
    omega : Tensor, shape (N_freq,)
    matmul_base_re : Tensor, shape (N_freq, N_time)
    matmul_base_im : Tensor, shape (N_freq, N_time)
        lineshape = complex(spectral_density.real @ matmul_base_re,
                            spectral_density.real @ matmul_base_im)
        where spectral_density.real has shape (S, N_freq).
    """
    if spectral_density_axis[0] == 0:
        spectral_density_axis = spectral_density_axis[1:]
    omega = spectral_density_axis * 2 * torch.pi
    omega_t = torch.outer(omega, time_axis)  # (N_freq, N_time)
    omega_hbar = omega.unsqueeze(-1) * consts.hbar  # (N_freq, 1)
    omega_tanh = torch.tanh(omega_hbar / (2 * consts.k_B * consts.T))
    integrand_real = (1 - torch.cos(omega_t)) / omega_tanh  # (N_freq, N_time)
    integrand_imag = torch.sin(omega_t) - omega_t  # (N_freq, N_time)
    integrand_base = ((integrand_real + 1j * integrand_imag) / omega_hbar**2).to(torch.complex64)

    d_omega = torch.diff(omega)  # (N_freq-1,)
    trap_weights = torch.zeros_like(omega)
    trap_weights[:-1] += d_omega / 2
    trap_weights[1:] += d_omega / 2  # (N_freq,)
    scale = (trap_weights / torch.pi).to(torch.complex64)  # (N_freq,)
    weighted = integrand_base * scale.unsqueeze(-1)  # (N_freq, N_time)

    matmul_base_re = weighted.real.contiguous()  # (N_freq, N_time)
    matmul_base_im = weighted.imag.contiguous()  # (N_freq, N_time)
    return omega, matmul_base_re, matmul_base_im


@record_function("lineshapeFromSpectralDensity")
def lineshapeFromSpectralDensity(
    spectral_density: Tensor,
    spectral_density_axis: Tensor,
    time_axis: Tensor,
    _lineshape_omega: Tensor | None = None,
    _lineshape_integrand_base: Tensor | None = None,
    _lineshape_matmul_base_re: Tensor | None = None,
    _lineshape_matmul_base_im: Tensor | None = None,
) -> Tensor:
    """
    Calculates the lineshape function(s) from the spectral density function(s).

    Arguments
    ----------
    spectral_density: Tensor
        A tensor containing the values of the spectral density function at each point in the spectral_density_axis, shape (num_spectral_densities, num_spectral_density_points).
    spectral_density_axis: Tensor
        A tensor containing the points at which the spectral density function is evaluated, shape (num_spectral_density_points).
    time_axis: Tensor
        A tensor containing the time points at which to evaluate the lineshape function, shape (num_time_points).
    _lineshape_omega: Tensor | None
        Precomputed omega array from precomputeLineshapeBase. Avoids recomputing on every call.
    _lineshape_integrand_base: Tensor | None
        (Legacy) Precomputed complex integration kernel. Kept for backward compatibility;
        the matmul path is preferred when _lineshape_matmul_base_re/im are available.
    _lineshape_matmul_base_re: Tensor | None
        Precomputed real part of the weighted integration basis, shape (N_freq, N_time).
        Enables the matmul fast path: lineshape_re = spectral_density.real @ base_re.
    _lineshape_matmul_base_im: Tensor | None
        Precomputed imaginary part of the weighted integration basis, shape (N_freq, N_time).

    Returns
    --------
    Tensor
        A tensor containing the values of the lineshape function at each point in the time_axis, shape (num_spectral_densities, num_time_points).
    """
    if _lineshape_matmul_base_re is not None and _lineshape_matmul_base_im is not None:
        # Matmul fast path: trapezoid weights and 1/pi are already in the bases.
        # lineshape = complex(sd @ base_re, sd @ base_im), so no large intermediate tensor.
        n_omega = _lineshape_matmul_base_re.shape[0]
        sd = spectral_density.real[..., -n_omega:].to(
            torch.float32
        )  # (S, N_freq); cast to match float32
        lineshape = torch.complex(
            torch.matmul(sd, _lineshape_matmul_base_re),  # (S, N_time)
            torch.matmul(sd, _lineshape_matmul_base_im),  # (S, N_time)
        ).to(torch.complex64)
    elif _lineshape_omega is not None and _lineshape_integrand_base is not None:
        # Legacy fast path: element-wise multiply then trapezoid (kept for compatibility).
        # Strip zero-frequency component to match the pre-stripped omega/integrand buffers.
        n_omega = _lineshape_omega.shape[0]
        spectral_density = spectral_density[..., -n_omega:]
        omega = _lineshape_omega
        integrand = spectral_density.real.unsqueeze(-1) * _lineshape_integrand_base
        lineshape = (torch.trapezoid(integrand, x=omega, dim=1) / torch.pi).to(torch.complex64)
    else:
        # Slow path: compute from scratch; strip zero-frequency component if present
        if spectral_density_axis[0] == 0:
            spectral_density = spectral_density[..., 1:]
            spectral_density_axis = spectral_density_axis[1:]
        omega = spectral_density_axis * 2 * torch.pi
        omega_t = torch.outer(omega, time_axis).unsqueeze(0)
        omega_hbar = omega.unsqueeze(0).unsqueeze(-1) * consts.hbar
        omega_tanh = torch.tanh(omega_hbar / (2 * consts.k_B * consts.T))
        integrand_real = (1 - torch.cos(omega_t)) / omega_tanh
        integrand_imag = torch.sin(omega_t) - omega_t
        integrand = (
            spectral_density.unsqueeze(-1).real
            * (integrand_real + 1j * integrand_imag)
            / omega_hbar**2
        )
        lineshape = (torch.trapezoid(integrand, x=omega, dim=1) / torch.pi).to(torch.complex64)
    return lineshape


@record_function("linearAbsorptionSpectrum")
def linearAbsorptionSpectrum(
    time_axis: Tensor,
    lineshape: Tensor,
    shift: float = 0.0,
    gamma: float = 0.0,
    to_freqs: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """
    Calculates the linear absorption spectrum from the lineshape function.
    # NOTE: This is only able to be used for a two-electronic-level system at the moment. I.e., only one lineshape function can be used, which corresponds to the ground to excited state transition.

    Arguments:
    ----------
    time_axis: Tensor
        A tensor containing the time points at which the lineshape function is evaluated, shape (num_time_points).
    lineshape: Tensor
        A tensor containing the values of the lineshape function at each point in the time_axis, shape (num_spectral_densities, num_time_points).
    shift: Tensor | None (Default=0.0)
        A tensor containing the shift to apply to the lineshape function.
    gamma: Tensor | None (Default=0.0)
        A tensor containing the inhomogeneous broadening parameter to apply to the lineshape function.
    to_freqs: Tensor | None (Default=None)
        A tensor containing the frequency points at which to evaluate the linear absorption spectrum, shape (num_frequency_points).
            If None, the linear absorption spectrum will be evaluated at the frequencies corresponding to the Fourier transform of the time axis. If provided, the linear absorption spectrum will be evaluated at the specified frequency points using a direct Fourier transform.
    Returns:
    --------
    tuple[Tensor, Tensor]
        A tuple containing the frequency axis and the linear absorption spectrum. The frequency axis is a tensor containing the frequency points at which the linear absorption spectrum is evaluated, shape (num_frequency_points). The linear absorption spectrum is a tensor containing the values of the linear absorption spectrum at each point in the frequency axis, shape (num_spectral_densities, num_frequency_points).
    """

    # Shift the lineshape function by the given shift value
    # Time axis is always uniformly spaced (enforced at data-loading time).
    interp_time_axis = time_axis
    interp_lineshape = lineshape

    interp_lineshape = interp_lineshape + shift * interp_time_axis

    # Calculate the response function, shape (num_spectral_densities, num_time_points)
    response_function = torch.exp(-interp_lineshape - 0.5 * (gamma * interp_time_axis) ** 2)
    # Calculate the linear absorption spectrum by Fourier transforming the response function, shape (num_spectral_densities, num_time_points)
    if to_freqs is not None:
        frequency_axis = to_freqs
        dx = interp_time_axis[1] - interp_time_axis[0]
        phase = torch.exp(2j * torch.pi * torch.outer(interp_time_axis, frequency_axis)).to(
            response_function.dtype
        )
        linear_absorption = torch.matmul(response_function, phase) * dx
    else:
        frequency_axis, linear_absorption = fourier.fft(
            interp_time_axis, response_function, axis=-1
        )
    return frequency_axis, linear_absorption.real


def _responseFunctionsComplex(
    time_axis: Tensor,
    t1_idxs: Tensor,
    t2_idxs: Tensor,
    t3_idxs: Tensor,
    lineshape: Tensor,
    wegav: Tensor,
    gamma: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Calculates the response functions for the rephasing and nonrephasing pathways from the lineshape function and population times.

    Arguments
    ----------
    time_axis: Tensor
        A tensor containing the time axis for the 2DES data.
    t1_idxs: Tensor
        A tensor containing the indices of the time points along the t1 axis at which to evaluate the response functions.
    t2_idxs: Tensor
        A tensor containing the indices of the time points along the t2 axis at which to evaluate the response functions.
    t3_idxs: Tensor
        A tensor containing the indices of the time points along the t3 axis at which to evaluate the response functions.
    lineshape: Tensor
        A tensor containing the values of the lineshape function at each point in the time axes, shape (num_spectral_densities, num_time_points).
    wegav: Tensor
        A tensor containing the average energy gap value between the ground and excited states.
    gamma: Tensor | None (Default=0.0)
        A tensor containing the inhomogeneous broadening parameter to apply to the response functions.

    Returns
    --------
    tuple[Tensor, Tensor, Tensor, Tensor]
        A tuple containing the response functions for the R1, R2, R3, and R4 pathways. Each response function is a tensor containing the values of the response function at each point in the time axes, shape (num_spectral_densities, num_t1_points, num_t2_points, num_t3_points).
    """
    # Get the conjugate of the linshape
    lineshape_conj = torch.conj(lineshape)
    # Meshgrid the time indices for evaluating the response functions, shape (num_t1_points, num_t2_points, num_t3_points)
    it1, it2, it3 = torch.meshgrid(t1_idxs, t2_idxs, t3_idxs, indexing="ij")
    # Precompute sums that are used in multiple response functions to save computation time, shape (num_t1_points, num_t2_points, num_t3_points)
    it12 = it1 + it2
    it23 = it2 + it3
    it123 = it1 + it2 + it3

    # Get ln(each response function)
    # Rephasing pathways
    R2 = (
        -lineshape_conj[..., it1]
        + lineshape[..., it2]
        - lineshape_conj[..., it3]
        - lineshape_conj[..., it12]
        - lineshape[..., it23]
        + lineshape_conj[..., it123]
    )
    R3 = (
        -lineshape_conj[..., it1]
        + lineshape_conj[..., it2]
        - lineshape[..., it3]
        - lineshape_conj[..., it12]
        - lineshape_conj[..., it23]
        + lineshape_conj[..., it123]
    )
    # Nonrephasing pathways
    R1 = (
        -lineshape[..., it1]
        - lineshape_conj[..., it2]
        - lineshape_conj[..., it3]
        + lineshape[..., it12]
        + lineshape_conj[..., it23]
        - lineshape[..., it123]
    )
    R4 = (
        -lineshape[..., it1]
        - lineshape[..., it2]
        - lineshape[..., it3]
        + lineshape[..., it12]
        + lineshape[..., it23]
        - lineshape[..., it123]
    )

    # Expand wegav to the appropriate shape for broadcasting, shape (*wegav.shape, 1, 1, 1)
    wegav = wegav.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
    # Define rephasing and nonrephasing times
    rp_times = time_axis[it3] - time_axis[it1]
    nr_times = time_axis[it3] + time_axis[it1]

    # Calculate the full response functions, shape (num_spectral_densities, num_t1_points, num_t2_points, num_t3_points)
    # Rephasing pathways
    R2 = torch.exp(-1j * wegav * rp_times + R2 - 0.5 * (gamma * rp_times) ** 2)
    R3 = torch.exp(-1j * wegav * rp_times + R3 - 0.5 * (gamma * rp_times) ** 2)
    # Nonrephasing pathways
    R1 = torch.exp(-1j * wegav * nr_times + R1 - 0.5 * (gamma * nr_times) ** 2)
    R4 = torch.exp(-1j * wegav * nr_times + R4 - 0.5 * (gamma * nr_times) ** 2)

    return R1, R2, R3, R4


def _responseFunctionsSeparate(
    time_axis: Tensor,
    t1_idxs: Tensor,
    t2_idxs: Tensor,
    t3_idxs: Tensor,
    lineshape: Tensor,
    wegav: Tensor,
    gamma: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Calculates the response functions for the rephasing and nonrephasing pathways from the lineshape function and population times.
    Decomposing the response functions into separate real and imaginary components to avoid complex numbers in the computational graph, which can cause issues with torch.compile's AOTAutograd when used in multiple operations. This is a workaround to ensure compatibility with torch.compile while still allowing for the calculation of the response functions.

    Arguments
    ----------
    time_axis: Tensor
        A tensor containing the time axis for the 2DES data.
    t1_idxs: Tensor
        A tensor containing the indices of the time points along the t1 axis at which to evaluate the response functions.
    t2_idxs: Tensor
        A tensor containing the indices of the time points along the t2 axis at which to evaluate the response functions.
    t3_idxs: Tensor
        A tensor containing the indices of the time points along the t3 axis at which to evaluate the response functions.
    lineshape: Tensor
        A tensor containing the values of the lineshape function at each point in the time axes, shape (num_spectral_densities, num_time_points).
    wegav: Tensor
        A tensor containing the average energy gap value between the ground and excited states.
    gamma: Tensor | None (Default=0.0)
        A tensor containing the inhomogeneous broadening parameter to apply to the response functions.

    Returns
    --------
    tuple[Tensor, Tensor, Tensor, Tensor]
        A tuple containing the response functions for the R1, R2, R3, and R4 pathways. Each response function is a tensor containing the values of the response function at each point in the time axes, shape (num_spectral_densities, num_t1_points, num_t2_points, num_t3_points).
    """
    # Decompose lineshape into real/imaginary parts so every tensor in the graph is real.
    ls_re = lineshape.real  # (S, N_t)
    ls_im = lineshape.imag  # (S, N_t)

    # Combined-index tensors
    it12 = t1_idxs[:, None] + t2_idxs[None, :]  # (N_t1, N_t2)
    it23 = t2_idxs[:, None] + t3_idxs[None, :]  # (N_t2, N_t3)
    it123 = it12[:, :, None] + t3_idxs[None, None, :]  # (N_t1, N_t2, N_t3)

    # Gather real and imaginary components at every needed time combination
    re1, im1 = ls_re[..., t1_idxs], ls_im[..., t1_idxs]  # (S, N_t1)
    re2, im2 = ls_re[..., t2_idxs], ls_im[..., t2_idxs]  # (S, N_t2)
    re3, im3 = ls_re[..., t3_idxs], ls_im[..., t3_idxs]  # (S, N_t3)
    re12, im12 = ls_re[..., it12], ls_im[..., it12]  # (S, N_t1, N_t2)
    re23, im23 = ls_re[..., it23], ls_im[..., it23]  # (S, N_t2, N_t3)
    re123, im123 = ls_re[..., it123], ls_im[..., it123]  # (S, N_t1, N_t2, N_t3)

    # Each R is exp(sum of +/-g(t) and +/-g*(t) terms).  In real/imaginary components:
    #   +g(t)  --> re=+re, im=+im      −g(t)  --> re=−re, im=−im
    #   +g*(t) --> re=+re, im=−im      −g*(t) --> re=−re, im=+im
    #
    # R2 = −g*(t1)  +g(t2)  −g*(t3)  −g*(t12)   −g(t23)     +g*(t123)
    # R3 = −g*(t1)  +g*(t2) −g(t3)   −g*(t12)   −g*(t23)    +g*(t123)
    # R1 = −g(t1)   −g*(t2) −g*(t3)  +g(t12)    +g*(t23)    −g(t123)
    # R4 = −g(t1)   −g(t2)  −g(t3)   +g(t12)    +g(t23)     −g(t123)
    #
    # Rephasing (R2, R3) share the same real exponent:
    rep_re = (
        -re1[:, :, None, None]
        + re2[:, None, :, None]
        - re3[:, None, None, :]
        - re12[:, :, :, None]
        - re23[:, None, :, :]
        + re123
    )
    R2_im = (
        +im1[:, :, None, None]
        + im2[:, None, :, None]
        + im3[:, None, None, :]
        + im12[:, :, :, None]
        - im23[:, None, :, :]
        - im123
    )
    R3_im = (
        +im1[:, :, None, None]
        - im2[:, None, :, None]
        - im3[:, None, None, :]
        + im12[:, :, :, None]
        + im23[:, None, :, :]
        - im123
    )

    # Nonrephasing (R1, R4) share the same real exponent:
    nrp_re = (
        -re1[:, :, None, None]
        - re2[:, None, :, None]
        - re3[:, None, None, :]
        + re12[:, :, :, None]
        + re23[:, None, :, :]
        - re123
    )
    R1_im = (
        -im1[:, :, None, None]
        + im2[:, None, :, None]
        + im3[:, None, None, :]
        + im12[:, :, :, None]
        - im23[:, None, :, :]
        - im123
    )
    R4_im = (
        -im1[:, :, None, None]
        - im2[:, None, :, None]
        - im3[:, None, None, :]
        + im12[:, :, :, None]
        + im23[:, None, :, :]
        - im123
    )

    wegav = wegav.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # (S, 1, 1, 1)
    t_t1 = time_axis[t1_idxs]
    t_t3 = time_axis[t3_idxs]
    rp_times = t_t3[None, None, :] - t_t1[:, None, None]  # (N_t1, 1, N_t3)
    nr_times = t_t3[None, None, :] + t_t1[:, None, None]

    # Amplitude: exp(real exponent + inhomogeneous broadening decay)
    amp_rp = torch.exp(rep_re - 0.5 * (gamma * rp_times) ** 2)
    amp_nrp = torch.exp(nrp_re - 0.5 * (gamma * nr_times) ** 2)

    # Phase: imaginary exponent minus energy-gap oscillation
    phi_R2 = R2_im - wegav * rp_times
    phi_R3 = R3_im - wegav * rp_times
    phi_R1 = R1_im - wegav * nr_times
    phi_R4 = R4_im - wegav * nr_times

    # Assemble complex response functions from real operations
    R2 = torch.complex(amp_rp * torch.cos(phi_R2), amp_rp * torch.sin(phi_R2))
    R3 = torch.complex(amp_rp * torch.cos(phi_R3), amp_rp * torch.sin(phi_R3))
    R1 = torch.complex(amp_nrp * torch.cos(phi_R1), amp_nrp * torch.sin(phi_R1))
    R4 = torch.complex(amp_nrp * torch.cos(phi_R4), amp_nrp * torch.sin(phi_R4))

    return R1, R2, R3, R4


@record_function("responseFunctions")
def responseFunctions(
    time_axis: Tensor,
    t1_idxs: Tensor,
    t2_idxs: Tensor,
    t3_idxs: Tensor,
    lineshape: Tensor,
    wegav: Tensor,
    gamma: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Calculates the response functions for the rephasing and nonrephasing pathways from the lineshape function and population times.

    Arguments
    ----------
    time_axis: Tensor
        A tensor containing the time axis for the 2DES data.
    t1_idxs: Tensor
        A tensor containing the indices of the time points along the t1 axis at which to evaluate the response functions.
    t2_idxs: Tensor
        A tensor containing the indices of the time points along the t2 axis at which to evaluate the response functions.
    t3_idxs: Tensor
        A tensor containing the indices of the time points along the t3 axis at which to evaluate the response functions.
    lineshape: Tensor
        A tensor containing the values of the lineshape function at each point in the time axes, shape (num_spectral_densities, num_time_points).
    wegav: Tensor
        A tensor containing the average energy gap value between the ground and excited states.
    gamma: Tensor | None (Default=0.0)
        A tensor containing the inhomogeneous broadening parameter to apply to the response functions.

    Returns
    --------
    tuple[Tensor, Tensor, Tensor, Tensor]
        A tuple containing the response functions for the R1, R2, R3, and R4 pathways. Each response function is a tensor containing the values of the response function at each point in the time axes, shape (num_spectral_densities, num_t1_points, num_t2_points, num_t3_points).
    """

    if lineshape.device.type == "cuda":
        # GPU: real/imag decomposition
        R1, R2, R3, R4 = _responseFunctionsSeparate(
            time_axis=time_axis,
            t1_idxs=t1_idxs,
            t2_idxs=t2_idxs,
            t3_idxs=t3_idxs,
            lineshape=lineshape,
            wegav=wegav,
            gamma=gamma,
        )
    else:
        # CPU: native complex arithmetic is faster
        R1, R2, R3, R4 = _responseFunctionsComplex(
            time_axis=time_axis,
            t1_idxs=t1_idxs,
            t2_idxs=t2_idxs,
            t3_idxs=t3_idxs,
            lineshape=lineshape,
            wegav=wegav,
            gamma=gamma,
        )

    return R1, R2, R3, R4


@record_function("multidimSpectrum")
def multidimSpectrum(
    time_axis: Tensor,
    t1_idxs: Tensor,
    t2_idxs: Tensor,
    t3_idxs: Tensor,
    lineshape: Tensor,
    wegav: Tensor,
    paths: list[int] = [1, 1, 1, 1, 0, 0, 0, 0],
    gamma: float = 0.0,
) -> tuple[list[Tensor], Tensor]:
    """
    Calculates the multidimensional spectrum from the lineshape function and population times.

    Arguments
    ----------
    time_axis: Tensor
        A tensor containing the time axis for the 2DES data.
    t1_idxs: Tensor
        A tensor containing the indices of the time points along the t1 axis at which to evaluate the response functions.
    t2_idxs: Tensor
        A tensor containing the indices of the time points along the t2 axis at which to evaluate the response functions.
    t3_idxs: Tensor
        A tensor containing the indices of the time points along the t3 axis at which to evaluate the response functions.
    lineshape: Tensor
        A tensor containing the values of the lineshape function at each point in the time axes, shape (num_spectral_densities, num_time_points).
    wegav: Tensor
        A tensor containing the average energy gap value between the ground and excited states.
    paths: list[int] (Default=[1, 1, 1, 1, 0, 0, 0, 0])
        A list of integers specifying which Liouville pathways to include in the calculation. The order of the pathways is [R1, R2, R3, R4, R1*, R2*, R3*, R4*].
        Default corresponds to including all rephasing and nonrephasing pathways and excluding all double-quantum pathways, which is a common choice for 2DES data.
    gamma: Tensor | None (Default=0.0)
        A tensor containing the inhomogeneous broadening parameter to apply to the response functions.
    """
    # Calculate the response functions for the specified time points and lineshape function
    R1, R2, R3, R4 = responseFunctions(
        time_axis, t1_idxs, t2_idxs, t3_idxs, lineshape, wegav, gamma
    )
    # Unpack paths
    (
        use_R1,
        use_R2,
        use_R3,
        use_R4,
        use_R1_conj,
        use_R2_conj,
        use_R3_conj,
        use_R4_conj,
    ) = paths
    # Rephasing pathways
    rephasing = use_R2 * R2 + use_R3 * R3
    if use_R2_conj:
        rephasing = rephasing + use_R2_conj * torch.conj(R2)
    if use_R3_conj:
        rephasing = rephasing + use_R3_conj * torch.conj(R3)
    # Nonrephasing pathways
    nonrephasing = use_R1 * R1 + use_R4 * R4
    if use_R1_conj:
        nonrephasing = nonrephasing + use_R1_conj * torch.conj(R1)
    if use_R4_conj:
        nonrephasing = nonrephasing + use_R4_conj * torch.conj(R4)

    # Rephasing is measured in positive t1 while nonrephasing is measured in negative t1, so need to flip and assign nonrephasing to negative t1 values
    nonrephasing = torch.flip(
        nonrephasing[:, 1:, ...], dims=[1]
    )  # Get rid of the t1=0 point to avoid duplication between rephasing and nonrephasing pathways
    # Build full spectrum
    spectrum = torch.cat(
        [nonrephasing, rephasing], dim=1
    )  # Shape (X, num_t1_points, num_t2_points, num_t3_points)
    # Sum over the spectral density dimension -- shape (num_t1_points, num_t2_points, num_t3_points).
    spectrum = torch.sum(spectrum, dim=0)
    # Construct the axes for the spectrum
    t1_axis = torch.cat(
        [-torch.flip(time_axis[t1_idxs][1:], dims=[0]), time_axis[t1_idxs]]
    )  # Shape (num_t1_points,)
    t2_axis = time_axis[t2_idxs]
    t3_axis = time_axis[t3_idxs]
    axes = [t1_axis, t2_axis, t3_axis]
    return axes, spectrum


@record_function("applyPulseProfile")
def applyPulseProfile(
    axes: tuple[Tensor, Tensor, Tensor],
    spectra: Tensor,
    pulse_profile: PulseProfile,
    current_domain: str,
) -> Tensor:
    """
    Applies the pulse profile to the calculated spectrum. This is done by multiplying the spectrum by the pulse profile in the S(w1, t2, w3) domain along the appropriate axes.

    Arguments
    ----------
    spectra: Tensor
        A tensor containing the values of the spectrum, shape is some permutatoin of (num_x_points, num_t2_points, num_y_points).
    pulse_profile: PulseProfile
        A PulseProfile object containing the pulse profile data for the t1/w1 axis.
    current_domain: str
        A string specifying the domain of the spectrum and pulse profile. Options are "ttw" for S(t1, t2, t3) and "wtw" for S(w1, t2, w3). This determines if a Fourier transform is necessary.

    Returns
    -------
    Tensor
        A tensor containing the values of the spectrum after applying the pulse profile, shape is the same as the input spectra.
    """
    # If in S(w1, t2, w3) domain, can directly apply the pulse profile
    if current_domain == "wtw":
        # Apply along w3
        w3 = axes[2] * (1e3 * consts.thz_to_eV)  # Convert w3 axis from eV to THz for interpolation
        profile = pulse_profile.getInterpolatedSpectrum(
            w3
        )  # Interpolate the pulse profile to the w3 axis (after converting from THz to eV)
        profile /= profile.max()  # Normalize the profile to prevent scaling issues
        spectra = spectra * profile.unsqueeze(0).unsqueeze(0)
        # Apply along w1
        w1 = axes[0] * (1e3 * consts.thz_to_eV)  # Convert w1 axis from eV to THz for interpolation
        profile = pulse_profile.getInterpolatedSpectrum(
            w1
        )  # Interpolate the pulse profile to the w1 axis (after converting from THz to eV)
        profile /= profile.max()  # Normalize the profile to prevent scaling issues
        spectra = spectra * profile.unsqueeze(0).unsqueeze(-1)
    elif current_domain == "ttw":
        w1, _, spectra = fourier.ttwToWtw(axes[0], axes[2], spectra, 1)
        # Apply along w3
        w3 = axes[2] * 1e3 * consts.thz_to_eV  # Convert from inverse fs to eV
        profile = pulse_profile.getInterpolatedSpectrum(
            w3
        )  # Interpolate the pulse profile to the w3 axis (after converting from THz to eV)
        profile /= profile.max()  # Normalize the profile to prevent scaling issues
        spectra = spectra * profile.unsqueeze(0).unsqueeze(0)
        # Apply along w1

        profile = pulse_profile.getInterpolatedSpectrum(
            w1
        )  # Interpolate the pulse profile to the w1 axis (after converting from THz to eV)
        profile /= profile.max()  # Normalize the profile to prevent scaling issues
        spectra = spectra * profile.unsqueeze(0).unsqueeze(-1)

        _, spectra = fourier.ifft(w1 / (1e3 * consts.thz_to_eV), spectra, 1)

    return spectra


def reorgEnergy(spectral_density, spectral_density_axis) -> float:
    """
    Calculates the reorganization energy from the spectral density function.

    Arguments
    ----------
    spectral_density: Tensor
        A tensor containing the values of the spectral density function at each point in the spectral_density_axis, shape (num_spectral_density_points).
    spectral_density_axis: Tensor
        A tensor containing the points at which the spectral density function is evaluated, shape (num_spectral_density_points).

    Returns
    --------
    float
        The reorganization energy calculated from the spectral density function.
    """
    integral = torch.trapz(spectral_density[1:] / spectral_density_axis[1:], spectral_density_axis[1:])
    return (integral / (torch.pi * consts.hbar)).item()