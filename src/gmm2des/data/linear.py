"""
Classes to handle linear data (e.g., linear spectra).
"""

import gmm2des.utils.data.interpolation as interp_fns
from gmm2des.data.abstract_datasets import SpectrumDataset
import torch
from torch import Tensor
import scipy.ndimage as sp_img


class LinearSpectrum(SpectrumDataset):
    """
    Dataset for linear spectra. This class inherits from SpectrumDataset and implements the necessary methods for handling linear spectra.
    """

    def __init__(self, axis: Tensor, spectrum: Tensor, norm: bool = True, **kwargs):
        """
        Initializes the LinearSpectrum dataset.

        Arguments
        ----------
        axis: Tensor
            The axis of the spectrum (e.g., frequencies).
        spectrum: Tensor
            The linear spectrum data corresponding to the axis.
        norm: bool (Optional, default=True)
            Whether to normalize the spectrum data.
        kwargs: dict
            Additional keyword arguments that may be needed for specific datasets.
        """
        super().__init__([axis], spectrum, **kwargs)
        # Abstract has "spectra", but for linear spectra we can also use "spectrum" for clarity
        self.spectrum = spectrum
        # Abstract has "axes", but for linear spectra we can also use "axis" for clarity
        self.axis = axis
        self.norm = norm
        # For linear spectra, we only have one axis, so we can simplify the bounds to just be a single tuple instead of a list of tuples
        self.bounds = self.bounds[0]

    def getAxis(self, bounds: Tensor | None = None) -> Tensor:
        """
        Returns the axis data, optionally filtered by specified bounds.

        Arguments
        ----------
        bounds: tuple[float, float] (Optional, default=None)
            The bounds to consider for the axis data (e.g., (min_freq, max_freq)). Inclusive bounds.
            If None, considers the entire axis data.

        Returns
        --------
        Tensor
            The axis data, optionally filtered by specified bounds.
        """
        axis = self.axis
        bounds = self.bounds if bounds is None else bounds  # type: ignore
        if bounds is not None:
            axis = axis[bounds]

        return axis

    def getSpectrum(self, norm: bool | None = None, bounds: Tensor | None = None) -> Tensor:
        """
        Returns the spectrum data, optionally normalized.

        Arguments
        ----------
        norm: bool (Optional, default=None)
            Whether to normalize the spectrum data.
            If None, uses the default normalization setting of the dataset.
        bounds: tuple[float, float] (Optional, default=None)
            The bounds to consider for the spectrum data (e.g., (min_freq, max_freq)). Inclusive bounds.
            If None, considers the entire spectrum.

        Returns
        --------
        Tensor
            The spectrum data, optionally normalized.
        """
        # If norm is None, use the default normalization setting of the dataset
        if norm is None:
            norm = self.norm

        # If bounds are provided, filter the spectrum data to only include values within the specified bounds
        spectrum = self.spectrum
        bounds = self.bounds if bounds is None else bounds  # type: ignore
        if bounds is not None:
            spectrum = spectrum[bounds]

        return spectrum / spectrum.real.abs().max() if norm else spectrum

    def __len__(self) -> int:
        """
        Returns the length of the dataset, which is the number of spectra in the dataset.

        Returns
        --------
        int
            The number of spectra in the dataset.
        """
        return 1  # For linear spectra, we can consider the entire spectrum as a single item in the dataset

    def __getitem__(self, idx: int) -> dict:
        """
        Returns the item at the given index, which includes the axis and spectrum data for that index.

        Arguments
        ----------
        idx: int
            The index of the item to retrieve.

        Returns
        --------
        dict
            A dictionary containing the axis and spectrum data for the given index.
        """
        return {"axis": self.getAxis(), "spectrum": self.getSpectrum(norm=False)}


class PulseProfile(LinearSpectrum):
    def __init__(
        self,
        axis: Tensor,
        spectrum: Tensor,
        interpolation_fn: str | None = "createInterpolator1d",
        interpolation_fn_args: dict = {"k": 1},
        smooth_fn: str | None = "gaussian_filter1d",
        smooth_fn_args: dict = {"sigma": 10},
        **kwargs,
    ) -> None:
        """
        Initializes the PulseProfile object.

        Arguments
        ----------
        axis: Tensor
            A tensor containing the frequency or time values corresponding to the pulse profile spectrum.
        spectrum: Tensor
            A tensor containing the pulse profile spectrum values.
        interpolation_fn: str | None (Default="createInterpolator1d")
            A string specifying the name of a function to use for interpolating the pulse profile data.
            Default is "createInterpolator1d", which uses the createInterpolator1d function defined in gmm2des.utils.data.interpolation.
        interpolation_fn_args: dict (Default=dict())
            A dictionary containing the keyword arguments to pass to the interpolation function when creating the interpolator.
            Default is an empty dictionary, which will use the default settings of the interpolation function.
        smooth_fn: str | None (Default="gaussian_filter1d")
            A string specifying the name of a function to use for smoothing the pulse profile data.
            Default is "gaussian_filter1d", which uses the gaussian_filter1d function defined in gmm2des.utils.data.smoothing.
        smooth_fn_args: dict (Default={"sigma": 10})
            A dictionary containing the keyword arguments to pass to the smoothing function when creating the smoother.
            Default is {"sigma": 10}, which will use a Gaussian filter with a standard deviation of 10 for smoothing the pulse profile data.
        kwargs: dict
            Additional keyword arguments that may be needed for specific datasets.
        """
        super().__init__(axis, spectrum, **kwargs)

        # TODO: Enforce this upon data, but for now just use a quick fix
        sort_idxs = torch.argsort(axis)
        axis = axis[sort_idxs]
        spectrum = spectrum[sort_idxs]

        self.axis = axis
        if smooth_fn is not None:
            self.smooth_fn = getattr(sp_img, smooth_fn)
            spectrum = torch.tensor(self.smooth_fn(spectrum.numpy(), **smooth_fn_args))
        else:
            self.smooth_fn = None

        self.spectrum = (
            spectrum - spectrum.min()
        )  # Shift the spectrum such that its minimum value is 0 (to ensure non-negativity for interpolation)

        if interpolation_fn is not None:
            interp_fn = getattr(interp_fns, interpolation_fn)
        else:  # If no interpolation function is specified, use a dummy function that just returns the input values (i.e., no interpolation)
            interp_fn = lambda *args, **kwargs: lambda x: x
        self.interpolator = interp_fn(axis, spectrum, interpolator_args=interpolation_fn_args)

    def getInterpolatedSpectrum(self, new_axis: Tensor) -> Tensor:
        """
        Interpolates the pulse profile spectrum onto a new axis using the specified interpolation function.
        This is useful to avoid repeatedly interpolating the pulse profile spectrum onto the same axis during calculations.

        Arguments
        ----------
        new_axis: Tensor
            A tensor containing the new frequency or time values onto which to interpolate the pulse profile spectrum.

        Returns
        --------
        Tensor
            A tensor containing the interpolated pulse profile spectrum values corresponding to the new axis.
        """
        orig_device = new_axis.device
        new_axis = new_axis.cpu()  # Interpolation is done on CPU since scipy's interpolation functions do not support GPU tensors
        interpolated_spectrum = torch.tensor(self.interpolator(new_axis))
        # Normalize the interpolated spectrum such that its maximum value is 1
        norm_interpolated_spectrum = interpolated_spectrum / interpolated_spectrum.real.abs().max()
        return norm_interpolated_spectrum.to(orig_device)
