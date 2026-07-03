"""Parse training arguments"""

from typing import Any
import torch
from gmm2des.data.multidim import MultidimSpectrum
from gmm2des.data.linear import LinearSpectrum
import gmm2des.utils.spectra.constants as consts
import gmm2des.utils.utils as utils


def parseMultiDimFwdArgs(
    train_components: dict[str, Any],
    reference_data: MultidimSpectrum,
    model: torch.nn.Module,
) -> dict[str, Any]:
    """
    Parses the training_args config and adds necessary arguments for the training loop.

    Arguments
    ----------
    train_components: dict[str, Any]
        A dictionary containing additional components needed for training. This may include things like the loss function, optimizer, and other components that may be needed to determine the appropriate forward functions and other training components.
    reference_data: MultidimSpectrum
        The reference dataset that will be used for training. This dataset may be needed to determine the appropriate forward functions and other training components based on the data structure and characteristics.
    model: torch.nn.Module
        The model that will be trained. This model may be needed to determine the appropriate forward functions and other training components based on the model architecture and requirements.

    Returns
    --------
    dict[str, Any]
        The updated train_components dictionary with the necessary arguments for the training loop.
    """

    # Get reference data we may need
    ref_t1, ref_t2, ref_w3 = reference_data.getOrderedAxes()
    # TODO: Change ref_w3 to inverse fs instead of eV, but for now we do this here
    ref_w3 = ref_w3 / (1e3 * consts.thz_to_eV)

    # Unpack things from the model to avoid setting every time if we don't have to
    model_forward_fn_args = train_components["model_forward_fn_args"]
    model_forward_fn_args["spectral_density_axis"] = model.spectral_density_axis
    model_forward_fn_args["time_axes"] = model.time_axes
    model_forward_fn_args["time_axis"] = model.full_time_axis
    model_forward_fn_args["norm_t2"] = model.norm_t2
    # We want to use the t1 values from the reference if in ttw domain
    if model_forward_fn_args["domain"] == "ttw":
        model_forward_fn_args["t1_values"] = model.full_time_axis[
            utils.indicesFromValues(model.full_time_axis, ref_t1)
        ]
    elif model_forward_fn_args["domain"] == "wtw":
        # We need to also convert ref_t1 (actually ref_w1) to inverse fs for wtw domain
        ref_t1 = ref_t1 / (1e3 * consts.thz_to_eV)  # Convert to inverse fs for wtw domain

    # Use pulse profile if provided
    if "pulse_profile" in reference_data.aux_spectra:
        model_forward_fn_args["pulse_profile"] = reference_data.aux_spectra["pulse_profile"]

    # Run the model's forward function to get additional information we may need
    model_forward_fn = train_components["model_forward_fn"]
    data_forward_fn = train_components["data_forward_fn"]
    data_forward_fn_args = train_components["data_forward_fn_args"]
    with torch.no_grad():  # No need to track gradients for this forward pass, as we are just using it to get the additional information we need for the training loop, and we don't want to backprop through it
        model_forward_fn_args["population_times"] = model.norm_t2.clone()
        data_out = data_forward_fn(
            reference_data[0], **data_forward_fn_args
        )  # Get the data in the format needed for the model forward function
        if (
            model.__class__.__name__ == "ResNet"
        ):  # We need to pass in the reference data to the ResNet
            model_forward_fn_args["2DES"] = data_out["2DES"]

        # Check if linear absorption is in data_out, and if so, get frequencies
        if "linear_absorption" in data_out:
            model_forward_fn_args["linear_absorption_freqs"] = data_out["linear_absorption_freqs"]
        model_out = model.forward(
            forward_fn=model_forward_fn, forward_fn_args=model_forward_fn_args
        )

    # Grab the indices that will allow the reference data and model output to align
    ref_t1 = ref_t1[0] if len(ref_t1.shape) > 1 else ref_t1
    ref_w3 = ref_w3[0] if len(ref_w3.shape) > 1 else ref_w3
    model_t1, _, model_w3 = model_out["axes"]
    t1_idxs = utils.indicesFromValues(model_t1, ref_t1)
    w3_idxs = utils.indicesFromValues(model_w3, ref_w3)
    model_forward_fn_args["t1_align_idxs"] = t1_idxs
    model_forward_fn_args["w3_align_idxs"] = w3_idxs

    # Pre-compute fixed time indices once so the forward pass doesn't call indicesFromValues every step
    time_axis = model_forward_fn_args["time_axis"]
    t1_vals = model_forward_fn_args.get("t1_values", None)
    t3_vals = model_forward_fn_args.get("t3_values", None)
    if t1_vals is not None:
        model_forward_fn_args["t1_idxs_precomp"] = utils.indicesFromValues(time_axis, t1_vals)
    if t3_vals is not None:
        model_forward_fn_args["t3_idxs_precomp"] = utils.indicesFromValues(time_axis, t3_vals)

    train_components["model_forward_fn_args"] = model_forward_fn_args

    return train_components


def parseSpectralDensityFwdArgs(
    train_components: dict[str, Any],
    reference_data: LinearSpectrum,
    model: torch.nn.Module,
) -> dict[str, Any]:
    """
    Parses the training_args config and adds necessary arguments for the training loop for spectral density spectra.

    Arguments
    ----------
    train_components: dict[str, Any]
        A dictionary containing additional components needed for training. This may include things like the loss function, optimizer, and other components that may be needed to determine the appropriate forward functions and other training components.
    reference_data: MultidimSpectrum
        The reference dataset that will be used for training. This dataset may be needed to determine the appropriate forward functions and other training components based on the data structure and characteristics.
    model: torch.nn.Module
        The model that will be trained. This model may be needed to determine the appropriate forward functions and other training components based on the model architecture and requirements.

    Returns
    --------
    dict[str, Any]
        The updated train_components dictionary with the necessary arguments for the training loop for spectral density spectra.
    """

    # Unpack things from the model to avoid setting every time if we don't have to
    model_forward_fn_args = train_components["model_forward_fn_args"]
    model_forward_fn_args["spectral_density_axis"] = model.spectral_density_axis
    model_forward_fn_args["time_axes"] = model.time_axes
    model_forward_fn_args["time_axis"] = model.full_time_axis

    # Grab the indices that will allow the reference data and model output to align
    ref_w = reference_data.getAxis()
    # TODO: Convert reference to inverse fs instead of wavenumbers, but for now we do this here
    ref_w = ref_w * consts.wn_to_Hz * 1e-15
    ref_w = ref_w[0] if len(ref_w.shape) > 1 else ref_w
    model_w = model.spectral_density_axis
    w_idxs = utils.indicesFromValues(model_w, ref_w)

    model_forward_fn_args["w_idxs"] = w_idxs

    train_components["model_forward_fn_args"] = model_forward_fn_args

    return train_components
