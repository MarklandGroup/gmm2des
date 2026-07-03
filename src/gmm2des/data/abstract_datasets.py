"""
Abstract datasets for linear and multidimensional spectra. These are meant to be used as the basis for other datasets.
"""

from gmm2des.utils import utils
import torch
from torch import Tensor
from torch.utils.data import Dataset
from gmm2des.utils.data.spectra_utils import getNormalization
from abc import ABC, abstractmethod


class SpectrumDataset(Dataset, ABC):
    """
    Abstract base class for spectrum datasets. This class defines the basic structure and methods that all spectrum datasets should have.
    """

    def __init__(
        self,
        axes: list[Tensor],
        spectra: Tensor,
        select_dim: int = 0,
        norm_method: str | None = None,
        bounds: list[tuple[float, float]] | None = None,
        **kwargs,
    ) -> None:
        """
        Initializes the SpectrumDataset.

        Arguments
        ----------
        axes: list[Tensor]
            The axes of the spectra (e.g., frequencies, time delays, etc.).
            If spectra are shape (N0, N1, ..., Nk), then axes should be a list of length k, with entries of shape (N0,), (N1,), ..., (Nk,).
        spectra: Tensor
            The spectra data corresponding to the axes. Should be of shape (N0, N1, ..., Nk).
        select_dim: int (Default=0)
            The dimension along which to select spectra. In 2DES, this typically corresponds to the population time axis.
        norm_method: str (Optional, default=None)
            The method to use for normalizing the spectra data.
            Default is None, which means no normalization is performed.
        bounds: list[tuple[float, float]] (Optional, default=None)
            The bounds for the returns spectral data. Should be a list of tuples, each tuple containing the min and max values for a dimension.
        kwargs: dict
            Additional keyword arguments that may be needed for specific datasets.
        """
        super().__init__()
        self.axes = axes
        self.spectra = spectra
        self.select_dim = select_dim
        self.norm_method = norm_method

        use_bounds = [None] * len(axes) if bounds is None else bounds
        for i, bound in enumerate(use_bounds):
            use_bounds[i] = (
                bound if bound is not None else (axes[i].min().item(), axes[i].max().item())
            )
        self.bounds = [
            utils.indicesFromBounds(axes[i], torch.as_tensor(use_bounds[i]))
            for i in range(len(axes))
        ]

        self.kwargs = kwargs
        self.norm_method = norm_method
        self.norm_value = getNormalization(spectra, method=norm_method)

    @abstractmethod
    def getAxis(self, bounds: Tensor | None = None) -> Tensor:
        """
        Returns the axes data, optionally filtered by specified bounds. This should be implemented by subclasses.
        If multiple axes, should return the axis corresponding to the select_dim.

        Arguments:
        ----------
        bounds: tuple[float, float] (Optional, default=None)
            The bounds to consider for the axes data (e.g., (min_freq, max_freq)). Inclusive bounds.
            If None, considers the entire axes data.

        Returns
        --------
        Tensor
            The axes data, optionally filtered by specified bounds.
        """
        pass

    @abstractmethod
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
        pass

    @abstractmethod
    def __len__(self) -> int:
        """
        Returns the length of the dataset. This should be implemented by subclasses.
        """
        pass

    @abstractmethod
    def __getitem__(self, idx: int) -> dict:  # ty: ignore[invalid-method-override]
        """
        Returns the item at the given index. This should be implemented by subclasses.

        Arguments:
        ----------
        idx: int
            The index of the item to retrieve.

        Returns
        --------
        dict
            A dictionary containing the axes and spectra data for the given index.
        """
        pass
