"""
Class to handle system data, including linear spectra and other relevant spectroscopic data for the system. This can be used to store and manage data such as linear absorption spectra, which may be relevant for understanding the system's behavior and interpreting multidimensional spectra.
"""

from gmm2des.data.linear import LinearSpectrum
from gmm2des.data.multidim import MultidimSpectrum
from torch import Tensor


class SystemSpectra(MultidimSpectrum):
    """
    Dataset for systems with both multidimensional spectra and linear spectra. This class inherits from MultidimSpectrum and implements the necessary methods for handling both types of spectra.
    """

    def __init__(
        self,
        axes: list[Tensor],
        spectra: Tensor,
        select_dim: int = 0,
        norm_method: str | None = "first",
        axes_order: list[int] | None = None,
        aux_spectra: dict[str, LinearSpectrum] | None = None,
        bounds: list[tuple[float, float]] | None = None,
        **kwargs,
    ):
        """
        Initializes the SystemSpectra dataset.

        Arguments
        ----------
        axes: list[Tensor]
            The axes of the multidimensional spectra (e.g., frequencies, time delays, etc.). If spectra are shape (N0, N1, ..., Nk), then axes should be a list of length k, with entries of shape (N0,), (N1,), ..., (Nk,).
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
            The order of the axes in the multidimensional spectra data. If None, assumes the order of axes is ascending (i.e., axes is [t1, t2, ..., tk] for spectra of shape (N0, N1, ..., Nk).
            If provided, should be a list of integers specifying the order of the axes in the multidimensional spectra data in spectroscopic terms. For example, if spectra is of shape (t2, t3, t1), then axes_order should be [1, 2, 0] to indicate that the first axis of spectra corresponds to t2, the second axis corresponds to t3, and the third axis corresponds to t1.
        aux_spectra: dict[str, LinearSpectrum] (Optional, default=None)
            A dictionary containing other linear spectra data (e.g., linear absorption spectrum) that may be relevant for the system.
            The keys of the dictionary should be descriptive names for the spectra (e.g., "linear_absorption"), and the values should be the corresponding (axes, spectrum) data as tuples of tensors.
        bounds: list[tuple[float, float]] (Optional, default=None)
            The bounds for the multidimensional spectra data. Should be a list of tuples, each tuple containing the min and max values for a dimension.
        kwargs: dict
            Additional keyword arguments that may be needed for specific datasets.
        """
        super().__init__(
            axes,
            spectra,
            select_dim=select_dim,
            norm_method=norm_method,
            axes_order=axes_order,
            bounds=bounds,
            **kwargs,
        )

        self.aux_spectra: dict[str, LinearSpectrum] = (
            aux_spectra if aux_spectra is not None else dict()
        )

    def getAuxiliarySpectrum(
        self,
        key: str,
        norm: bool | None = None,
    ) -> tuple[Tensor, Tensor]:
        """
        Returns the auxiliary spectrum corresponding to the given key, optionally normalized using the specified normalization method.

        Arguments
        ----------
        key: str
            The key corresponding to the desired auxiliary spectrum in the auxiliary_spectra dictionary.
        norm: str (Optional, default=None)
            The normalization method to use for the auxiliary spectrum data.
            If None, uses the default normalization setting of the dataset.

        Returns
        --------
        tuple[Tensor, Tensor]
            A tuple containing the axes and spectrum data for the requested auxiliary spectrum. The first element of the tuple is the axes tensor, and the second element is the spectrum tensor.
        """
        aux_spectrum = self.aux_spectra.get(key, None)
        if aux_spectrum is None:
            raise ValueError(f"Auxiliary spectrum with key '{key}' not found in the dataset.")

        aux_spec = aux_spectrum.getSpectrum(norm=norm)
        aux_axis = aux_spectrum.getAxis()

        return aux_axis, aux_spec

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
            "aux_spectra": {key: self.getAuxiliarySpectrum(key) for key in self.aux_spectra},
        }
