"""
Util functions for the GMM2DES project. This module contains various utility functions that are used throughout the project.
"""

import os
import numpy as np
from pathlib import Path
import random
import torch
from torch import Tensor
import h5py
from typing import Any


def indicesFromBounds(x: Tensor, bounds: Tensor | None = None) -> Tensor:
    """
    Returns the indices of the input tensor x that fall within the specified bounds.

    Arguments
    ----------
    x: Tensor
        A tensor containing the values for which to find the indices based on the specified bounds.
    bounds: Tensor | None (Default=None)
        A tensor containing the bounds for finding the indices in the input tensor x. 
        The bounds should be specified as a 1D tensor with two elements, where the first element is the lower bound and the second element is the upper bound. 
        If bounds is None, the function will return all indices of the input tensor x.

    Returns
    --------
    Tensor
        A tensor containing the indices of the input tensor x that fall within the specified bounds.
    """
    if bounds is None:
        ret_indices = torch.arange(len(x))  # Return all indices
    else:
        lower_bound, upper_bound = sorted(
            bounds.tolist()
        )  # Sort the bounds to ensure lower_bound is less than upper_bound
        ret_indices = torch.where((x >= lower_bound) & (x <= upper_bound))[
            0
        ]  # Return indices where x falls within the specified bounds
    return ret_indices


def indicesFromValues(x: Tensor, values: Tensor) -> Tensor:
    """
    Returns the indices of the input tensor x that are closest to the specified values.

    Arguments
    ----------
    x: Tensor
        A tensor containing the values for which to find the indices based on the specified values.
    values: Tensor
        A tensor containing the values for which to find the closest indices in the input tensor x.

    Returns
    --------
    Tensor
        A tensor containing the indices of the input tensor x that are closest to the specified values.
    """
    if values is None:
        # Return all indices
        ret_indices = torch.arange(len(x))
    else:
        # Return indices of x that are closest to each value in values
        ret_indices = torch.argmin(
            torch.abs(x.unsqueeze(1) - values.to(x.device).unsqueeze(0)), dim=0
        )
    return ret_indices


def restrictT1Values(model_t1_axis: Tensor, reference_t1_axis: Tensor, domain: str) -> Tensor:
    """
    Restricts a model's t1 time axis down to just what's needed to match a reference
    dataset's own t1 sampling, cutting response-function computation cost.

    In "ttw" domain there's no Fourier transform along t1, so the output is exactly
    the requested t1 values -- match the reference's own (possibly non-uniformly
    spaced) t1 points directly.

    In "wtw" domain, t1 is Fourier transformed to w1, which requires uniformly
    spaced samples. Matching individual reference points (as the ttw case does)
    could break that uniformity, so instead truncate the model's own uniform grid
    to the reference's maximum measured t1. This preserves the model's native dt
    (no aliasing risk) while giving an output w1 resolution matching what the
    reference's own w1 axis was derived at.

    Arguments
    ----------
    model_t1_axis: Tensor
        The model's full, native t1 time axis (e.g. model.time_axes[0]).
    reference_t1_axis: Tensor
        The reference dataset's own raw t1 time axis.
    domain: str
        The domain the spectrum will be computed in, "ttw" or "wtw".

    Returns
    --------
    Tensor
        The restricted t1_values to use for the model forward pass.
    """
    ref_t1_nonneg = reference_t1_axis[reference_t1_axis >= 0]
    if domain == "ttw":
        return model_t1_axis[indicesFromValues(model_t1_axis, ref_t1_nonneg)]
    elif domain == "wtw":
        return model_t1_axis[model_t1_axis <= ref_t1_nonneg.max()]
    return model_t1_axis


def seedAll(seed: int | None = None) -> int:
    """
    Sets the random seed for all relevant libraries to ensure reproducibility.

    Arguments
    ----------
    seed: int | None (Default=None)
        The random seed to set for all relevant libraries. If None, no seed will be set and the results may not be reproducible.

    Returns
    --------
    int
        The seed that was set for all relevant libraries.
    """
    seed = torch.seed() if seed is None else seed
    os.environ["PYTHONHASHSEED"] = str(seed)  # For hash-based operations
    random.seed(seed)  # Python random module
    np.random.seed(seed % 2**32)  # NumPy random module (ensures seed is within valid range)
    torch.manual_seed(seed)  # PyTorch CPU
    torch.cuda.manual_seed_all(seed)  # PyTorch GPU
    return seed


def seedWorker(worker_id: int) -> None:
    """
    Sets the random seed for a worker process in a PyTorch DataLoader to ensure reproducibility.

    Arguments
    ----------
    worker_id: int
        The ID of the worker process for which to set the random seed. This is typically passed as an argument to the worker_init_fn parameter of a PyTorch DataLoader.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def loadFile(filename: str) -> Any:
    """
    Loads data from a file and returns it as a dictionary.

    Arguments
    ----------
    filename: str
        The path to the data file.

    Returns
    --------
    Any
        The data loaded from the file. The type of the data depends on the contents of the file.
    """
    # Cast to Path object for easier path handling
    file_path = Path(filename)
    # Parse extension to determine how to load the file
    ext = file_path.suffix
    if ext in {".pkl", ".pickle", ".npy"}:
        data = np.load(file_path, allow_pickle=True)  # Allows loading of pickle data
    elif ext in {".h5", ".hdf5"}:
        data = h5py.File(file_path, "r")  # Loads the HDF5 file as an h5py File object
    elif ext in {".pt", ".pth"}:
        data = torch.load(
            file_path, weights_only=False
        )  # Loads the PyTorch checkpoint file as a dictionary
    else:
        raise NotImplementedError(f"File extension {ext} not supported for loading data.")
    return data
