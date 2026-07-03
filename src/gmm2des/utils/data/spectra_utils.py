"""
Utilities for handling spectra data to make common operations easier, such as normalization using different methods.
"""

import torch
import numpy as np
from torch import Tensor


def getNormalization(
    spectrum: Tensor,
    method: str | None = "first",
) -> Tensor:
    """
    Get the value to normalize by based on the specified normalization method.

    Arguments
    ----------
    spectrum: Tensor
        The spectrum data to be normalized.
    method: str (Optional, default="first")
        The method to use for normalizing the spectrum data.
        Default is "first", which normalizes spectra but the (real) maximum of the first spectrum to 1.
        Options:
            - "first": Normalize such that the (real) maximum of the first spectrum is 1.
            - None: No normalization.

    Returns
    --------
    Tensor
        The normalized spectrum data.
    """
    if method == "first":
        # Normalize such that the (real) maximum of the first spectrum is 1
        max_val = np.max(np.abs(np.real(spectrum[0])))
        if max_val != 0:
            return torch.tensor(max_val, dtype=torch.float32)
        else:
            raise ValueError(
                "The maximum value of the first spectrum is zero, cannot normalize by this value."
            )
    elif method == "provided":
        max_val = np.max(np.abs(np.real(spectrum)))
        if max_val != 0:
            return torch.tensor(max_val, dtype=torch.float32)
        else:
            raise ValueError(
                "The maximum value of the provided spectrum is zero, cannot normalize by this value."
            )
    elif method is None:
        return torch.tensor(1.0)  # No normalization, return 1 so that the spectrum is unchanged
    else:
        raise ValueError(f"Normalization method '{method}' not recognized.")
