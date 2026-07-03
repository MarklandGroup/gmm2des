"""
Class to handle multidimensional data (e.g., 2D spectra).
"""

from gmm2des.data.abstract_datasets import SpectrumDataset
from gmm2des.utils import utils
from gmm2des.utils.data.spectra_utils import getNormalization
import torch
from torch import Tensor
import numpy as np
from torch.profiler import record_function


class MultidimSpectrum(SpectrumDataset):
    """
    Dataset for multidimensional spectra. This class inherits from SpectrumDataset and implements the necessary methods for handling multidimensional spectra.
    """

    def __init__(
        self,
        axes: list[Tensor],
        spectra: Tensor,
        select_dim: int = 0,
        norm_method: str | None = "first",
        axes_order: list[int] | None = None,
        bounds: list[tuple[float, float]] | None = None,
        **kwargs,
    ):
        """
        Initializes the MultidimSpectrum dataset.

        Arguments
        ----------
        axes: list[Tensor]
            The axes of the spectra (e.g., frequencies, time delays, etc.). If spectra are shape (N0, N1, ..., Nk), then axes should be a list of length k, with entries of shape (N0,), (N1,), ..., (Nk,).
        spectra: Tensor
            The multidimensional spectra data corresponding to the axes. Should be of shape (N0, N1, ..., Nk).
        select_dim: int (Default=0)
            The dimension along which to select spectra. In 2DES, this typically corresponds to the population time axis.
            Default is 0.
        norm_method: str (Optional, default="first")
            The method to use for normalizing the spectra data.
            Default is "first", which normalizes spectra but the (real) maximum of the first spectra to 1.
            Options:
                - "first": Normalize such that the (real) maximum of the first spectra is 1.
                - None: No normalization.
        axes_order: list[int] (Optional, default=None)
            The order of the axes in the spectra data. If None, assumes the order of axes is ascending (i.e., axes is [t1, t2, ..., tk] for spectra of shape (N0, N1, ..., Nk).
            If provided, should be a list of integers specifying the order of the axes in the spectra data in spectroscopic terms. For example, if spectra is of shape (t2, t3, t1), then axes_order should be [1, 2, 0] to indicate that the first axis of spectra corresponds to t2, the second axis corresponds to t3, and the third axis corresponds to t1.
        bounds: list[tuple[float, float]] (Optional, default=None)
            The bounds for the returns spectral data. Should be a list of tuples, each tuple containing the min and max values for a dimension.
        kwargs: dict
            Additional keyword arguments that may be needed for specific datasets.
        """
        super().__init__(
            axes,
            spectra,
            select_dim=select_dim,
            norm_method=norm_method,
            bounds=bounds,
            **kwargs,
        )
        # The order of the axes in ascending interaction order
        self.axes_order = axes_order
        # Get the axes order without the select_dim
        self.axes_order_select = (
            [axis for i, axis in enumerate(self.axes_order) if i != self.select_dim]
            if self.axes_order is not None
            else None
        )
        # Get permute indices to put axes in spectroscopic order
        self.permute_indices = (
            tuple(np.argsort(self.axes_order_select))
            if self.axes_order_select is not None
            else tuple(range(len(self.axes) - 1))
        )

    @record_function("multidim_getAxis")
    def getAxis(self, bounds: tuple[float, float] | None = None) -> Tensor:
        """
        Returns the axes data of the select_dim, optionally filtered by specified bounds.

        Arguments
        ----------
        bounds: tuple[float, float] (Optional, default=None)
            The bounds to consider for the axes data (e.g., (min_freq, max_freq)). Inclusive bounds.
            If None, considers the entire axes data.

        Returns
        --------
        Tensor
            The axes data, optionally filtered by specified bounds.
        """
        axes = self.axes[self.select_dim]
        if bounds is not None:
            min_freq, max_freq = bounds
            mask = (axes >= min_freq) & (axes <= max_freq)
            axes = axes[mask]

        return axes

    @record_function("multidim_getOrderedAxes")
    def getOrderedAxes(self) -> list[Tensor]:
        """
        Returns the axes data in the order specified by axes_order, which should correspond to the spectroscopic order of the axes (e.g., [t1, t2, t3] for 2DES).

        Returns
        --------
        list[Tensor]
            The axes data in the order specified by axes_order.
        """
        if self.axes_order is None:
            ret_axes = self.axes
            bounds = self.bounds
        else:
            sort_idxs = tuple(np.argsort(self.axes_order))
            ret_axes = [self.axes[i] for i in sort_idxs]
            bounds = [self.bounds[i] for i in sort_idxs]
        ret_axes = [axis[bound] for axis, bound in zip(ret_axes, bounds)]
        return ret_axes

    @record_function("multidim_getSpectrum")
    def getSpectrum(
        self,
        axis_value: float,
        axis_idx: int,
        norm: str | None = None,
        bounds: tuple[float, float] | None = None,
    ) -> Tensor:
        """
        Returns the (N - 1) dim spectra at a specific value along a specific axis from the full N-dimensional spectra.
        Optionally normalizes the spectra data using the specified normalization method.

        Arguments
        ----------
        axis_value: float
            The value along the specified axis.
        axis_idx: int
            The index of the axis along which to find the spectra.
        norm: str (Optional, default=None)
            The normalization method to use for the spectra data.
            If None, uses the default normalization setting of the dataset.
        bounds: tuple[float, float] (Optional, default=None)
            The bounds to consider for the spectra data (e.g., (min_freq, max_freq)). Inclusive bounds.
            If None, uses bounds specified in dataset initialization.

        Returns
        --------
        Tensor
            The spectra data corresponding to the specified axis value.
        """
        # Find the index of the closest value in the specified axis, retaining all other axes
        axis = self.axes[axis_idx]
        idx = torch.argmin(torch.abs(axis - axis_value))
        idx_slice = [slice(None)] * len(self.axes)  # Create a slice for all axes
        # Set the slice for the specified axis to the specified index
        idx_slice[axis_idx] = idx  # ty: ignore

        # Get the spectra data at the specified index
        spectra = torch.tensor(self.spectra[tuple(idx_slice)])

        spectra = spectra / self.norm_value

        # Apply bounds to the spectra data by slicing along the appropriate axes
        if bounds is None:
            use_bounds = [self.bounds[i] for i in range(len(self.axes)) if i != axis_idx]
        else:
            use_bounds = torch.tensor(
                [
                    bounds[i]
                    if bounds[i] is not None
                    else (self.axes[i].min().item(), self.axes[i].max().item())
                    for i in range(len(self.axes))
                    if i != axis_idx
                ]
            )
            use_bounds = [
                utils.indicesFromBounds(self.axes[i], torch.as_tensor(bounds[i]))
                for i in range(len(self.axes))
                if i != axis_idx
            ]

        # Apply slicing to the spectra data based on the bounds for each axis
        for i, bound in enumerate(use_bounds):
            spectra = spectra.index_select(
                i, bound
            )  # Slice the spectra data along the appropriate axis based on the bounds

        # Permute to put axes in spectroscopic order if axes_order is provided
        if self.axes_order is not None:
            # Get only releveant permutation axes by omitting the axis_idx from the axes_order
            if axis_idx == self.select_dim:
                permute_axes = self.permute_indices
            else:
                # Compute the permutation indices for the case where the selected axis is not the select_dim
                axes_order = [
                    i for i in self.axes_order if i != axis_idx
                ]  # Get axes order without the selected axis
                permute_axes = tuple(np.argsort(axes_order))  # Get permutation indices
            spectra = torch.permute(spectra, permute_axes)

        # Ensure output stays in float32/complex64 for speed.
        # TODO: Make this an option using a dtype input argument.
        if spectra.is_complex():
            spectra = spectra.to(torch.complex64)
        else:
            spectra = spectra.float()

        return spectra

    def setNormValue(self, norm_to_idx: int) -> None:
        """
        Sets the normalization value for the dataset based on the specified normalization method.

        Arguments
        ----------
        norm_to_idx: int
            The index along the select_dim to use for determining the normalization value when norm_method is "first". This should correspond to the index of the spectra to use for normalization.
        """
        norm_to_spectrum = self.spectra[norm_to_idx]
        self.norm_t2 = self.axes[self.select_dim][norm_to_idx].item()
        self.norm_value = getNormalization(norm_to_spectrum, method="provided")

    def __len__(self) -> int:
        """
        Returns the length of the dataset, which is the number of spectra in the dataset.
        """
        return self.spectra.shape[self.select_dim]

    def __getitem__(self, idx: int) -> dict:
        """
        Returns the item at the given index, which includes the axes and spectra data for that index.

        Arguments
        ----------
        idx: int
            The index of the item to retrieve. This index corresponds to the value along the selected dimension (e.g., population time) for which to retrieve the spectra.

        Returns
        --------
        dict
            A dictionary containing the axes and spectra data for the given index.
        """
        selected_axis_value = float(self.axes[self.select_dim][idx])
        return {
            "axis": selected_axis_value,
            "axes": self.getOrderedAxes(),
            "spectra": self.getSpectrum(axis_value=selected_axis_value, axis_idx=self.select_dim),
        }
