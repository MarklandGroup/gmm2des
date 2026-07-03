"""
Builds models from configuration dictionaries and optional checkpoints.
"""

from torch import nn, Tensor
from loguru import logger as log
from gmm2des.utils.utils import loadFile
import torch
from omegaconf import DictConfig, OmegaConf
from gmm2des.data.abstract_datasets import SpectrumDataset
from gmm2des.data.system import SystemSpectra
from gmm2des.utils.model.model_map import MODEL_MAP
import gmm2des.utils.spectra.constants as consts
import gmm2des.utils.model.init_model_params as init_params


def validateReference(
    reference_data: SpectrumDataset | None = None,
    reference_type: type[SpectrumDataset] = SystemSpectra,
    failure_message: str = "SystemSpectra reference data is required for this model step, but no reference data was provided or the type is incorrect.",
) -> None:
    """
    Validates that reference data is available when required for a model step.

    Arguments
    ----------
    reference_data: SpectrumDataset | None
        The reference data to validate.
    reference_type: SpectrumDataset (Default=SystemSpectra)
        The expected type of the reference data. Default is SystemSpectra, which is a common type of reference data for models of 2DES spectra.
    failure_message: str (Default="SystemSpectra reference data is required for this model step, but no reference data was provided or the type is incorrect.")
        The error message to raise if the reference data is not available.

    Raises
    -------
    ValueError
        If the reference data is not available and a failure message is provided.
    """
    if (reference_data is None) or (not isinstance(reference_data, reference_type)):
        raise ValueError(failure_message)


def reconstructTimeFromFrequency(
    freqs: torch.Tensor,
) -> torch.Tensor:
    """
    Reconstructs a time axis from a frequency axis using the Fourier transform relationship.
    Expects frequencies start from zero and are equally spaced, and reconstructs a time axis that starts at zero.
    Works best when all data is in high precision (float64) to minimize numerical errors in the Fourier transform.

    Arguments
    ----------
    freqs: torch.Tensor
        A 1D tensor containing the frequency values in eV.

    Returns
    --------
    torch.Tensor
        A 1D tensor containing the reconstructed time values corresponding to the input frequencies in femtoseconds.
    """
    N = len(freqs) * 2
    dw = (
        abs(freqs[1] - freqs[0]) * 1e-3 / consts.thz_to_eV
    )  # Convert from eV to inverse femtoseconds

    max_freq = freqs.max()
    N = int(
        torch.ceil(max_freq / dw) / 2
    )  # Ensure N is large enough to capture the desired frequency range, and is even for symmetry

    time_axis = torch.fft.fftshift(torch.fft.fftfreq(N, d=dw, dtype=torch.float64))  # In fs
    time_axis = time_axis - time_axis.min()  # Shift to start at zero
    return (
        time_axis.float()
    )  # Downcast to float32 for GPU throughput (consumer GPUs run f64 at 1/32x speed)


def buildFullTimeAxis(
    time_axes: list[Tensor],
) -> torch.Tensor:
    """
    Builds a full time axis that covers all necessary time points for evaluating the lineshape function, based on the provided time axes for t1, t2, and t3.

    Arguments
    ----------
    time_axes: list[Tensor]
        A list of three 1D tensors containing the time values for the t1, t2, and t3 axes, respectively.

    Returns
    --------
    torch.Tensor
        A 1D tensor containing the full time values that cover all necessary time points for evaluating the lineshape function, which can be indexed at any combination of t1, t2, and t3 times that may be necessary for calculating the 2DES spectrum.
    """

    # Need to get the full time axis, which allows the lineshape function to be indexed at any t1, t2, or t3 times, in addition to any sum of the three up to max(t1) + max(t2) + max(t3).
    # # This ensures that the lineshape function can be evaluated at any combination of t1, t2, and t3 times that may be necessary for calculating the 2DES spectrum.
    max_time = sum(time_axis.max() for time_axis in time_axes)  # Get the max time
    dt1 = time_axes[0][1] - time_axes[0][0]  # Get the time step for the t1 axis
    t1_extended = torch.arange(
        0, max_time + dt1, dt1
    )  # Extend the t1 axis to cover the full time range
    dt2 = time_axes[1][1] - time_axes[1][0]  # Get the time step for the t2 axis
    t2_extended = torch.arange(
        0, max_time + dt2, dt2
    )  # Extend the t2 axis to cover the full time range
    dt3 = time_axes[2][1] - time_axes[2][0]  # Get the time step for the t3 axis
    t3_extended = torch.arange(
        0, max_time + dt3, dt3
    )  # Extend the t3 axis to cover the full time range
    # Combine the extended time axes and get the unique time points to create the full time axis, which covers all necessary time points for evaluating the lineshape function.
    full_time_axis = torch.unique(torch.cat([t1_extended, t2_extended, t3_extended]))
    return full_time_axis


def parseModelCfg(
    model_cfg: DictConfig,
    reference_data: SpectrumDataset | None = None,
    norm_to_idx: int | None = None,
) -> dict:
    """
    Parses the model configuration dictionary to ensure it contains the required keys and formats.

    Arguments
    ----------
    model_cfg: DictConfig
        A dictionary containing the model configuration. Must contain a "name" key specifying the name of the model to build, and a "model_args" key containing a dictionary of arguments to initialize the model with.
    reference_data: SpectrumDataset | None
        An optional SpectrumDataset containing the reference data for initializing the model.
    norm_to_idx: int | None (Default=None)

    Returns
    --------
    dict
        The parsed model configuration dictionary, with any necessary defaults filled in.
    """
    model_cfg: dict = OmegaConf.to_container(  # ty: ignore
        model_cfg, resolve=True
    )  # Convert to regular dictionary for easier manipulation

    # Initialize spectral density representation parameters
    model_name = model_cfg.get("name").lower()
    if model_name == "gmm":
        model_cfg = init_params.initGaussians(
            model_cfg=model_cfg,
            num_gaussians=model_cfg["num_gaussians"],
            spreads_mean=model_cfg["spreads_mean"],
            spreads_std=model_cfg["spreads_std"],
            amplitudes_mean=model_cfg["amplitudes_mean"],
            amplitudes_std=model_cfg["amplitudes_std"],
        )
    else:
        raise ValueError(
            f"Model name {model_cfg['name']} not recognized for spectral density parameter initialization."
        )

    # Parse spectral density axis
    spectral_density_axis = model_cfg.get("spectral_density_axis", None)
    # Load if a file
    if isinstance(spectral_density_axis, str):
        model_cfg["spectral_density_axis"] = torch.tensor(loadFile(spectral_density_axis))
    elif isinstance(spectral_density_axis, list):  # Check if it's a list and create with linspace
        assert len(spectral_density_axis) == 3, (
            "If spectral_density_axis is provided as a list, it must contain three elements: [start, end, num_points]."
        )
        start, end, num_points = spectral_density_axis
        spectral_density_axis = torch.linspace(start, end, num_points)
        # Input is cm^-1, so convert to inverse time
        model_cfg["spectral_density_axis"] = (
            spectral_density_axis * consts.wn_to_Hz * 1e-15
        )  # To fs^-1
    else:
        raise ValueError(
            "spectral_density_axis must be either a string (path to file) or a list (specifying start, end, num_points for linspace)."
        )
    model_cfg["spectral_density_axis"] = model_cfg["spectral_density_axis"].float()

    # Parse time axes
    time_axes = model_cfg.get("time_axes", None)
    if time_axes is None:
        # Get it from the reference data if not provided
        validateReference(
            reference_data=reference_data,
            reference_type=SystemSpectra,
            failure_message="Time axes are not provided in the model configuration, so reference_data must be provided as an instance of SystemSpectra to extract the time axes from.",
        )
        t1, t2, w3 = reference_data.getOrderedAxes()

        # Get the positive t1 values for the t1 axis, since negative t1 values are not physical and can cause issues with Fourier transforms
        t1_axis = t1[t1 >= 0]
        # If it doesn't start at zero, add points backwards to start at zero
        if t1_axis[0] > 0:
            # Get the average spacing of the t1 axis
            dt1 = torch.mean(torch.diff(t1_axis)).abs()
            # Create points backwards from the first t1 point to zero with the same spacing as the t1 axis
            back_t1 = torch.arange(0, t1_axis[0], dt1)
            # Concatenate the backward points with the original t1 axis to create a new t1 axis that starts at zero
            t1_axis = torch.cat((back_t1, t1_axis))

        # Reconstruct the t2 axis
        # No need to be equally spaced, just use the original t2 axis
        t2_axis = t2

        t3_axis = reconstructTimeFromFrequency(w3)

        model_cfg["time_axes"] = [t1_axis, t2_axis, t3_axis]
    # NOTE: This is for the time axes we use in the paper. Other options are attempts to match input 2DES grid, but were not successful.
    elif time_axes == "even_split":
        time_axis = torch.linspace(0, 1800, 6000)
        time_idxs = torch.arange(len(time_axis) // 3)
        times = time_axis[time_idxs]
        model_cfg["time_axes"] = [times, times, times]

    elif isinstance(time_axes, str):
        model_cfg["time_axes"] = loadFile(time_axes)

    elif isinstance(time_axes, list):
        time_axes = [torch.linspace(*axis) for axis in time_axes]
        model_cfg["time_axes"] = time_axes

    else:
        raise ValueError(
            "time_axes must be either a string (path to file) or a list of lists (specifying start, end, num_points for linspace for each time axis)."
        )
    model_cfg["time_axes"] = [t.float() for t in model_cfg["time_axes"]]
    model_cfg["full_time_axis"] = buildFullTimeAxis(model_cfg["time_axes"])

    # Parse wegav
    wegav = model_cfg.get("wegav", None)
    if isinstance(wegav, (int, float)):
        model_cfg["wegav"] = torch.tensor(wegav)
    elif wegav == "weighted_freqs":
        # Estimate as the weighted average of the referenc linear absorption spectrum
        validateReference(
            reference_data=reference_data,
            reference_type=SystemSpectra,
            failure_message="If wegav is set to 'weighted_freqs', reference_data must be provided as an instance of SystemSpectra to extract the linear absorption spectrum from.",
        )
        lin_freqs, lin_spec = reference_data.getAuxiliarySpectrum("linear_absorption", norm=True)
        # Initialize from weighted average position of reference linear absorption spectrum
        wegav = torch.sum(lin_freqs * lin_spec) / torch.sum(lin_spec)
        # Linear absorption in energy - convert to frequency by dividing by hbar
        model_cfg["wegav"] = wegav / consts.hbar
    else:
        raise ValueError(
            "wegav must be either a number (int or float) or the string 'weighted_freqs' to estimate from the reference linear absorption spectrum."
        )
    model_cfg["wegav"] = model_cfg["wegav"].float()

    # Parse normalization method
    norm_method = model_cfg.get("norm_t2", None)
    if norm_method is None:  # No normalization
        model_cfg["norm_t2"] = None
    # Normalize by the spectrum intensity at the specified index in the reference data
    elif norm_to_idx is not None:
        model_cfg["norm_t2"] = reference_data[norm_to_idx]["axis"]
    # Normalize by spectrum intensity at reference's first population time
    elif norm_method == "first":
        validateReference(
            reference_data=reference_data,
            reference_type=SystemSpectra,
            failure_message="If norm_method is set to 'first', reference_data must be provided as an instance of SystemSpectra to extract the first spectrum for normalization.",
        )
        _, ref_t2, _ = reference_data.getOrderedAxes()
        first_t2 = ref_t2[0]
        # Normalize by the spectrum intensity at the first population time in the reference data
        model_cfg["norm_t2"] = (first_t2.item())
    elif isinstance(norm_method, (float, int)):
        model_cfg["norm_t2"] = norm_method
    else:
        raise ValueError(
            "norm_method must be either None (no normalization) or 'first' (normalize by the spectrum intensity at the first population time in the reference data)."
        )

    return model_cfg


def buildModel(
    model_cfg: DictConfig,
    reference_data: SpectrumDataset | None = None,
    norm_to_idx: int | None = None,
    device: torch.device = torch.device("cpu"),
    **kwargs,
) -> nn.Module:
    """
    Builds a model from the given configuration dictionary and optional checkpoint.

    Arguments
    ----------
    model_cfg: DictConfig
        A dictionary containing the model configuration. Must contain a "name" key specifying the name of the model to build, and a "model_args" key containing a dictionary of arguments to initialize the model with.
    reference_data: SpectrumDataset | None (Default=None)
        An optional SpectrumDataset containing the reference data for initializing the model.
    norm_to_idx: int | None (Default=None)
        An optional integer specifying the index of the spectrum to normalize to, if normalization is required.
        If None,
    device: torch.device (Default=torch.device("cpu"))
        The device on which to initialize the model.
    **kwargs:
        Additional keyword arguments that can be ignored, in case too many are passed in.

    Returns
    --------
    nn.Module
        The built model.
    """
    # Get the model name and arguments
    model_name = model_cfg["name"]
    model_args = parseModelCfg(model_cfg, reference_data=reference_data, norm_to_idx=norm_to_idx)
    # Build the instance
    instance = MODEL_MAP.get(model_name)(device=device, **model_args)  # ty: ignore
    # If there is a specified checkpoint, load it
    load_ckpt = model_cfg.get("load_ckpt", None)
    if load_ckpt is not None:
        log.info(f"Model checkpoint provided. Loading model from checkpoint: {load_ckpt}.")
        ckpt = loadFile(load_ckpt)
        instance = instance.fromDict(ckpt["model_state_dict"])
        log.success("Model loaded from checkpoint.")

    return instance
