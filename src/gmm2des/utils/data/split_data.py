"""
Splits the data into training, validation, and testing sets. This module contains functions for splitting the data based on specified ratios and for creating PyTorch datasets and dataloaders for the training, validation, and testing sets.
"""

import numpy as np
import torch
from torch import Tensor
from gmm2des.data.abstract_datasets import SpectrumDataset


def splitData(
    data: SpectrumDataset,
    generator: torch.Generator,
    splits_filename: str | None = None,
    splits_dict: dict[str, list[float]] | None = None,
    splits: tuple[float, float, float] | None = (0.8, 0.1, 0.1),
    split_on_value: bool = False,
) -> tuple[SpectrumDataset, SpectrumDataset | None, SpectrumDataset | None, int | None]:
    """
    Splits the data into training, validation, and testing sets based on the specified ratios in the training configuration, and creates PyTorch datasets for each set.

    Arguments
    ----------
    data: SpectrumDataset
        The dataset to be split into training, validation, and testing sets.
    generator: torch.Generator
        A PyTorch random number generator to ensure reproducibility when splitting the data.
    splits_filename: str | None (Default=None)
        The filename of the splits to be used for splitting the data. If None, the splits will be generated based on the specified ratios in the training configuration.
        Expected to be load a dictionary with keys "train", "val", and "test" mapping to lists of indices for the respective splits.
        Expected file type is .npy, .pkl, or .pickle.
    splits_dict: dict[str, list[float]] | None (Default=None)
        An optional dictionary containing the splits to be used for splitting the data. If None, the splits will be generated based on the specified ratios in the training configuration. This argument is ignored if splits_filename is provided.
        Expected to have keys "train", "val", and "test" mapping to lists of indices/values for the respective splits.
    splits: tuple[float, float, float] | None (Default=(0.8, 0.1, 0.1))
        A tuple containing the ratios for splitting the data into training, validation, and testing sets, respectively. The ratios should sum to 1.0.
        If splits_filename is provided, this argument will be ignored.
    split_on_value: bool (Default=False)
        Whether to split the data based on values of the dataset rather than the indices. If True, the function will grab the necessary indices from the data and split.
        This is only used when splits_filename is provided, and is useful for specifying population times rather than indices for the splits.

    Returns
    --------
    tuple[SpectrumDataset, SpectrumDataset | None, SpectrumDataset | None]
        A tuple containing the datasets for the training, validation, and testing sets, respectively.
    """
    train_indices: Tensor = torch.tensor([])
    val_indices: Tensor = torch.tensor([])
    test_indices: Tensor = torch.tensor([])
    if splits_filename is not None:
        # Load splits from file
        splits_data = np.load(splits_filename, allow_pickle=True).item()
        train_indices = torch.tensor(splits_data.get("train", list()))
        val_indices = torch.tensor(splits_data.get("val", list()))
        test_indices = torch.tensor(splits_data.get("test", list()))
    elif splits_dict is not None:
        # Load splits from provided dictionary
        train_indices = torch.tensor(splits_dict.get("train", list()))
        val_indices = torch.tensor(splits_dict.get("val", list()))
        test_indices = torch.tensor(splits_dict.get("test", list()))
    else:
        # Generate splits based on specified ratios
        assert splits is not None, "Splits must be provided if splits_filename is not provided."
        assert sum(splits) == 1.0, "Splits must sum to 1.0."
        total_size = len(data)
        indices = torch.randperm(
            total_size, generator=generator
        ).tolist()  # Shuffle indices using the provided generator
        train_end = int(splits[0] * total_size)
        val_end = train_end + int(splits[1] * total_size)
        train_indices = torch.tensor(indices[:train_end])
        val_indices = torch.tensor(indices[train_end:val_end])
        test_indices = torch.tensor(indices[val_end:])
        split_on_value = False  # If we're generating splits based on ratios, we are splitting on indices, not values

    if split_on_value:
        # If splitting on value, grab the select_axis from the dataset and
        split_axis = data.getAxis()
        train_indices = torch.tensor(
            [torch.argmin(torch.abs(split_axis - val)) for val in train_indices]
        )
        val_indices = torch.tensor(
            [torch.argmin(torch.abs(split_axis - val)) for val in val_indices]
        )
        test_indices = torch.tensor(
            [torch.argmin(torch.abs(split_axis - val)) for val in test_indices]
        )

    # Need to override the normalization if "first" to only include those available
    train_min = min(train_indices)
    val_min = min(val_indices) if len(val_indices) > 0 else train_min
    test_min = min(test_indices) if len(test_indices) > 0 else train_min
    min_idx = min(train_min, val_min, test_min)
    if data.norm_method == "first":
        norm_to_idx = min_idx
        data.setNormValue(norm_to_idx=min_idx)
    else:
        norm_to_idx = None

    train_data: SpectrumDataset = torch.utils.data.Subset(data, train_indices)  # ty: ignore
    val_data: SpectrumDataset | None = (  # ty: ignore
        torch.utils.data.Subset(data, val_indices) if len(val_indices) > 0 else None  # ty: ignore
    )
    test_data: SpectrumDataset | None = (  # ty: ignore
        torch.utils.data.Subset(data, test_indices) if len(test_indices) > 0 else None  # ty: ignore
    )

    return train_data, val_data, test_data, norm_to_idx
