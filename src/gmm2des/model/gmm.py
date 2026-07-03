"""
Gaussian Mixture Model (GMM) for 2D Electronic Spectroscopy (2DES) data. This module defines the GMM class, which is a PyTorch module that can be used to fit a Gaussian mixture model to 2DES data.
"""

from typing import Any
from gmm2des.model.abstract_model import AbstractSpectrumModel
import gmm2des.utils.model.spectral_density_fns as spectral_density_fns
import gmm2des.utils.spectra.physical_calculations as spectral_calculations
import torch
from torch import nn
from torch import Tensor
from gmm2des.utils.model.model_map import defineModel
from torch.profiler import record_function
from collections.abc import Callable


@defineModel
class GMM(AbstractSpectrumModel):
    """
    Gaussian Mixture Model (GMM) for 2D Electronic Spectroscopy (2DES) data. This class implements a GMM that can be used to fit 2DES data.
    """

    def __init__(
        self,
        centers: Tensor,
        spreads: Tensor,
        amplitudes: Tensor,
        calculate_spectral_density_fn: str,
        spectral_density_axis: Tensor,
        time_axes: tuple[Tensor, Tensor, Tensor],
        full_time_axis: Tensor,
        wegav: Tensor,
        detach_wegav: bool | None = False,
        phase_parameters: Tensor | None = None,
        norm_t2: float | None = 0.0,
        device: torch.device = torch.device("cpu"),
        precompute_lineshape: bool = False,
        **kwargs,
    ) -> None:
        """
        Initializes the GMM model.

        Arguments
        ----------
        centers: Tensor
            A tensor containing the centers of the Gaussian components, shape (num_spectral_densities,num_gaussians).
        spreads: Tensor
            A tensor containing the spreads (standard deviations) of the Gaussian components, shape (num_spectral_densities,num_gaussians).
        amplitudes: Tensor
            A tensor containing the amplitudes of the Gaussian components, shape (num_spectral_densities,num_gaussians).
        calculate_spectral_density_fn: str
            A string specifying the name of a function that takes the GMM parameters (centers, spreads, amplitudes) and calculates the spectral density function values at the given spectral_density_axis points.
        spectral_density_axis: Tensor
            A tensor containing the spectral density frequency values, shape (num_spectral_density_points).
        time_axes: tuple[Tensor]
            A tuple of tensors containing the time axes for the 2DES data.
        full_time_axis: Tensor
            A tensor containing the full time axis for the 2DES data.
        wegav: Tensor
            A tensor containing the average energy gap value between the ground and excited states.
        detach_wegav: bool | None (Default=False)
            A boolean specifying whether to detach the wegav value during when calculating.
            Options:
                - False: No function, wegav is used as is.
                - True: Uses wegav as a nontrainable parameter in the linear absorption spectrum calculation.
                - Could have other options dependent on forward functions (see the forward function arguments for more details).
        phase_parameters: Tensor | None (Default=None)
            A tensor containing the phase parameters for the 2DES data, shape (num_phase_parameters).
        norm_t2: float | None (Default=0.0)
            A float specifying the value of t2 at which to normalize the spectra, if desired.
        device: torch.device (Default=torch.device("cpu"))
            The device on which to run the model.
        precompute_lineshape: bool (Default=False)
            Whether to precompute the lineshape bases for the spectral density calculation.
            If false, the legacy integrand-based method will be used, which is less efficient but uses less memory.
        **kwargs:
            Keyword arguments for initializing the model. The specific arguments will depend on the model and should be defined by subclasses.
        """
        super().__init__(device=device, **kwargs)
        self.centers = nn.Parameter(centers)
        self.spreads = nn.Parameter(spreads)
        self.amplitudes = nn.Parameter(amplitudes)
        self.calculate_spectral_density_fn = getattr(
            spectral_density_fns, calculate_spectral_density_fn
        )
        self.register_buffer("spectral_density_axis", spectral_density_axis)
        for i, time_axis in enumerate(time_axes):
            self.register_buffer(f"time_axis_{i}", time_axis)
        self.time_axes = tuple(getattr(self, f"time_axis_{i}") for i in range(len(time_axes)))
        self.wegav = nn.Parameter(wegav)
        self.detach_wegav = detach_wegav
        self.phase_parameters = (
            nn.Parameter(phase_parameters) if phase_parameters is not None else None
        )

        norm_t2 = torch.tensor([norm_t2]) if norm_t2 is not None else None  # ty: ignore
        self.register_buffer("norm_t2", norm_t2)  # ty: ignore
        self.register_buffer("full_time_axis", full_time_axis)

        # Precompute the fixed lineshape integration basis.
        # This avoids recomputing trig. functions on a large matrix every forward pass.
        if precompute_lineshape:
            _ls_omega, _ls_base_re, _ls_base_im = spectral_calculations.precomputeLineshapeBase(
                spectral_density_axis, full_time_axis
            )
            # omega is small and needed for the legacy path fallback; keep persistent.
            self.register_buffer("_lineshape_omega", _ls_omega)
            # Legacy integrand base is no longer used; set as plain attribute (not in state_dict).
            self._lineshape_integrand_base = None
            # Matmul bases are recomputed at init from fixed hyperparameters - 
            # Not persistent so they don't make checkpoints too large
            self.register_buffer("_lineshape_matmul_base_re", _ls_base_re, persistent=False)
            self.register_buffer("_lineshape_matmul_base_im", _ls_base_im, persistent=False)
        else:
            self._lineshape_omega = None
            self._lineshape_integrand_base = None
            self._lineshape_matmul_base_re = None
            self._lineshape_matmul_base_im = None

        # Initialize the spectral density and lineshape function based on the initial GMM parameters
        self._updateLineShape = self._predictLineShape
        # No need to track gradients for initialization
        with torch.no_grad():
            self._updateLineShape()

    @record_function("predictLineShape")
    def _predictLineShape(self):
        """
        Updates the line shape function given the current spectral density.
        This function should be called whenever the spectral density is updated, to ensure that the line shape function is consistent with the current spectral density.
        """
        self.spectral_density = self.calculate_spectral_density_fn(
            self.centers, self.spreads, self.amplitudes, self.spectral_density_axis
        )
        self.lineshape = spectral_calculations.lineshapeFromSpectralDensity(
            self.spectral_density,
            self.spectral_density_axis,
            self.full_time_axis,
            _lineshape_omega=self._lineshape_omega,
            _lineshape_integrand_base=self._lineshape_integrand_base,
            _lineshape_matmul_base_re=self._lineshape_matmul_base_re,
            _lineshape_matmul_base_im=self._lineshape_matmul_base_im,
        )

    @record_function("forward")
    def forward(self, forward_fn: Callable, forward_fn_args: dict[str, Any] = dict()) -> Tensor:
        """
        Forward pass of the GMM model. This method should implement the logic for calculating the 2DES spectrum based on the Gaussian mixture model parameters.

        Arguments
        ----------
        forward_fn: Callable
            A function that takes calculates takes the GMM spectral density (and perhaps other relevant information) as input and calculates the predicted spectrum/spectra.
        forward_fn_args: dict[str, Any] (Default=dict())
            A dictionary of additional arguments to pass to the forward_fn, if necessary.

        Returns
        --------
        Tensor
            The calculated 2DES spectrum based on the GMM parameters.
        """
        # Add spectral density to the forward_fn_args, as it is necessary for calculating the spectrum
        self._updateLineShape()  # Ensure that the line shape is updated with the current spectral density before the forward function is called.
        # Add the spectral density and line shape to the forward_fn_args, as they are necessary for calculating the spectrum
        forward_fn_args["spectral_density"] = self.spectral_density
        forward_fn_args["lineshape"] = self.lineshape
        forward_fn_args["wegav"] = self.wegav
        forward_fn_args["detach_wegav"] = self.detach_wegav
        forward_fn_args["t1_values"] = forward_fn_args.get("t1_values", self.time_axes[0])
        forward_fn_args["t3_values"] = self.time_axes[2]
        forward_fn_args["norm_t2"] = self.norm_t2
        forward_fn_args["time_axis"] = self.full_time_axis

        return forward_fn(**forward_fn_args)

    def freeze(self):
        """
        Prevents the lineshape from updating so a custom spectral density can be used without overwriting it.
        Also disables gradient tracking on all model parameters, since a frozen model needs no
        autograd graph on its forward passes (e.g. for post-training evaluation/plotting).
        """
        # Set the _updateLineShape function to a no-op, which prevents the lineshape from updating.
        self._updateLineShape = lambda: None
        for p in self.parameters():
            p.requires_grad_(False)

    def unfreeze(self):
        """
        Allows the lineshape to update again after being frozen, and re-enables gradient tracking
        on all model parameters.
        """
        # Set the _updateLineShape function back to the original function, which allows the lineshape to update again.
        self._updateLineShape = self._predictLineShape
        for p in self.parameters():
            p.requires_grad_(True)

    def toDict(self):
        """
        Converts the GMM model parameters to a dictionary.

        Returns
        --------
        dict
            A dictionary containing the GMM model parameters.
        """
        # Get the state dict, containing all parameters and buffers
        state_dict = self.state_dict()
        # Add any additional attributes that are not part of the state dict, if necessary
        state_dict["additional_attributes"] = {
            "calculate_spectral_density_fn": self.calculate_spectral_density_fn.__name__,
            "detach_wegav": self.detach_wegav,
            "norm_t2": self.norm_t2.item() if self.norm_t2 is not None else None,
        }
        return state_dict

    @classmethod
    def fromDict(cls: Any, state_dict: dict[str, Any]) -> nn.Module:  # ty: ignore
        """
        Creates a GMM model instance from a dictionary of parameters.

        Arguments:
        ----------
        state_dict: dict
            A dictionary containing the GMM model parameters.

        Returns
        --------
        GMM
            An instance of the GMM class initialized with the parameters from the dictionary.
        """
        # Ignore keys can be added to state dict if desired
        ignore_keys = state_dict.pop("ignore_keys", list())

        # Add keys can be added to state dict if desired
        add_keys = state_dict.pop("add_keys", dict())

        # Remove additional attributes if they exist
        if "additional_attributes" in state_dict:
            additional_attributes = state_dict.pop("additional_attributes")
        else:
            additional_attributes = dict()
        # Create an instance of the GMM class with the state dict and additional attributes
        time_axes = tuple(
            state_dict.pop(key) for key in ["time_axis_0", "time_axis_1", "time_axis_2"]
        )
        state_dict["time_axes"] = time_axes

        # Merge state dict and additional attributes, giving precedence to state dict values in case of overlap
        merged_dict = {**additional_attributes, **state_dict}
        # Remove keys in ignore_keys from the merged dictionary
        for key in ignore_keys:
            if key in merged_dict:
                merged_dict.pop(key)

        # Update merged dict with any add_keys, giving precedence to add_keys values in case of overlap
        merged_dict.update(add_keys)

        instance = cls(**merged_dict)
        return instance
