"""
Functions to initialize model parameters (e.g., Gaussian centers, spreads, amplitudes) from config specifications.
"""

import torch
from torch import nn
import numpy as np
from gmm2des.utils.utils import loadFile


def initGaussians(
    model_cfg: dict,
    num_gaussians: int,
    spreads_mean: float,
    spreads_std: float,
    amplitudes_mean: float,
    amplitudes_std: float,
) -> dict:
    """
    Initializes Gaussian parameters (centers, spreads, amplitudes) for a model.

    Arguments
    ----------
    num_gaussians: int
        The number of Gaussian functions to initialize.
    spreads_mean: float
        The mean value for the spreads of the Gaussian functions.
    spreads_std: float
        The standard deviation for the spreads of the Gaussian functions.
    amplitudes_mean: float
        The mean value for the amplitudes of the Gaussian functions.
    amplitudes_std: float
        The standard deviation for the amplitudes of the Gaussian functions.

    Returns
    --------
    model_cfg: dict
        The updated model configuration dictionary with the initialized Gaussian parameters (centers, spreads, amplitudes) added to it.
    """
    # Parse the Gaussian parameters
    centers = model_cfg.get("centers", None)
    spreads = model_cfg.get("spreads", None)
    amplitudes = model_cfg.get("amplitudes", None)
    centers_from_distribution = model_cfg.get("centers_from_distribution", False)

    # If centers_from_distribution is specified, load the probability distribution and sample centers from it, and generate spreads and amplitudes randomly based on the specified means and standard deviations
    if centers_from_distribution:
        assert isinstance(centers_from_distribution, str), (
            "If centers_from_distribution is specified, it must be a string for a file path to load the Gaussian parameters from."
        )
        probability_distribution = loadFile(centers_from_distribution)
        centers = torch.tensor(
            np.random.choice(
                np.linspace(0, 1, len(probability_distribution)),
                size=num_gaussians,
                replace=True,
                p=probability_distribution / np.sum(probability_distribution),
            )
        )
        spreads = torch.normal(
            mean=spreads_mean,
            std=spreads_std,
            size=(num_gaussians,),
        )
        amplitudes = torch.normal(
            mean=amplitudes_mean,
            std=amplitudes_std,
            size=(num_gaussians,),
        )
    # Check to see if Gaussian parameters are provided, and if so, load them and ensure they are consistent
    elif any(param is not None for param in [centers, spreads, amplitudes]):
        # If any of the Gaussian parameters are provided, ensure that all of them are provided and that they have the same length
        assert (centers is not None) and (spreads is not None) and (amplitudes is not None), (
            "If any of the Gaussian parameters (centers, spreads, amplitudes) are provided, all of them must be provided."
        )
        # Load the files
        centers, spreads, amplitudes = [
            torch.tensor(loadFile(param)) for param in [centers, spreads, amplitudes]
        ]
        # Ensure they have the same length
        assert len(centers) == len(spreads) == len(amplitudes), (
            "The Gaussian parameters (centers, spreads, amplitudes) must have the same length."
        )
    # Otherwise, generate the Gaussian parameters
    else:
        num_gaussians = model_cfg.get("num_gaussians", 100)
        assert (num_gaussians is not None) and (num_gaussians > 0), (
            "If Gaussian parameters (centers, spreads, amplitudes) are not provided, num_gaussians must be provided and greater than 0 to generate the Gaussian parameters."
        )
        centers = torch.rand(num_gaussians)
        spreads = torch.normal(
            mean=spreads_mean,
            std=spreads_std,
            size=(num_gaussians,),
        )
        amplitudes = torch.normal(
            mean=amplitudes_mean,
            std=amplitudes_std,
            size=(num_gaussians,),
        )
    # Update the model configuration with the parsed Gaussian parameters
    model_cfg["centers"] = centers
    model_cfg["spreads"] = spreads
    model_cfg["amplitudes"] = amplitudes

    return model_cfg