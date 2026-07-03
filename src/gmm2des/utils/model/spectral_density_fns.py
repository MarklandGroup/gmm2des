"""
Functions for calculating spectral density functions from model parameters.
"""

import torch
from torch import Tensor
from torch.profiler import record_function


def gaussian(x: Tensor, centers: Tensor, spreads: Tensor, amplitudes: Tensor) -> Tensor:
    """
    Calculates a Gaussian function along given x values.

    Arguments
    ----------
    x: Tensor
        A tensor containing the x values at which to evaluate the Gaussian function, shape (num_x_values, 1, 1).
    centers: Tensor
        A tensor containing the centers of the Gaussian components, shape (1, num_spectral_densities, num_gaussians).
    spreads: Tensor
        A tensor containing the spreads (standard deviations) of the Gaussian components, shape (1, num_spectral_densities, num_gaussians).
    amplitudes: Tensor
        A tensor containing the amplitudes of the Gaussian components, shape (1, num_spectral_densities, num_gaussians).

    Returns
    --------
    Tensor
        A tensor containing the values of the Gaussian function at each x value, shape (num_x_values, num_spectral_densities, num_gaussians).
    """
    # Calculate Gaussian values for each component and sum them up, shape (num_x_values, num_gaussians)
    gaussian_values = amplitudes * torch.exp(-0.5 * ((x - centers) / spreads) ** 2)
    return gaussian_values


def sumGaussians(x: Tensor, centers: Tensor, spreads: Tensor, amplitudes: Tensor) -> Tensor:
    """
    Calculates the sum of Gaussian functions along given x values, allowing an arbitrary number of Gaussian sums.
    This is useful if calculating multiple spctral densities from stacked GMM parameters, where each set of GMM parameters corresponds to a different spectral density.

    Arguments
    ----------
    x: Tensor
        A tensor containing the x values at which to evaluate the sum of Gaussian functions, shape (num_x_values).
    centers: Tensor
        A tensor containing the centers of the Gaussian components, shape (num_spectral_densities, num_gaussians).
    spreads: Tensor
        A tensor containing the spreads (standard deviations) of the Gaussian components, shape (num_spectral_densities, num_gaussians).
    amplitudes: Tensor
        A tensor containing the amplitudes of the Gaussian components, shape (num_spectral_densities, num_gaussians).

    Returns
    --------
    Tensor
        A tensor containing the values of the sum of Gaussian functions at each x value, shape (num_x_values).
    """
    # Calculate Gaussian values for each component and sum them up, shape (num_x_values, num_gaussians, num_spectral_densities)
    x = x.unsqueeze(-1).unsqueeze(-1)  # Shape (num_x_values, 1, 1)
    centers = centers.unsqueeze(0)  # Shape (1, num_spectral_densities, num_gaussians)
    spreads = spreads.unsqueeze(0)  # Shape (1, num_spectral_densities, num_gaussians)
    amplitudes = amplitudes.unsqueeze(0)  # Shape (1, num_spectral_densities, num_gaussians)
    gaussian_values = torch.sum(
        gaussian(x, centers, spreads, amplitudes), dim=-1
    )  # Shape (num_x_values, num_spectral_densities)
    # Swap order of shape such that each row corresponds to a different spectral density, i.e. shape (num_spectral_densities, num_x_values) or (num_x_values) if num_spectral_densities == 0
    return gaussian_values.transpose(0, 1)


@record_function("absoluteGaussianSpectralDensity")
def absoluteGaussianSpectralDensity(
    centers: Tensor,
    spreads: Tensor,
    amplitudes: Tensor,
    spectral_density_axis: Tensor,
    **kwargs,
) -> Tensor:
    """
    Calculates spectral density after converting the GMM parameters to absolute values to ensure that the spectral density is always positive.
    Sums Gaussians on the [0, 1] (inclusive) grid

    Arguments
    ----------
    centers: Tensor
        A tensor containing the centers of the Gaussian components, shape (num_spectral_densities, num_gaussians).
    spreads: Tensor
        A tensor containing the spreads (standard deviations) of the Gaussian components, shape (num_spectral_densities, num_gaussians).
    amplitudes: Tensor
        A tensor containing the amplitudes of the Gaussian components, shape (num_spectral_densities, num_gaussians).
    **kwargs:
        Left for compatibility with other spectral density functions that may require additional arguments. Should not be used for this function.

    Returns
    --------
    Tensor
        A tensor containing the values of the spectral density function at each point in the spectral_density_axis, shape (num_spectral_densities, spectral_density_axis.shape[0]).
    """
    centers = torch.abs(centers)
    spreads = torch.abs(spreads)
    amplitudes = torch.abs(amplitudes)
    spec_axis = torch.linspace(0, 1, spectral_density_axis.shape[0], device=centers.device)
    spectral_density = sumGaussians(spec_axis, centers, spreads, amplitudes)
    return spectral_density