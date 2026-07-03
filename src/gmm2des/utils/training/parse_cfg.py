"""
Parses the training configuration grab functions and arguments
"""

import gmm2des.utils.model.forward_fns as model_forward_fns
import gmm2des.utils.data.forward_fns as data_forward_fns
from gmm2des.training.loss_fns import TrainingLossFunction
from gmm2des.training.checkpointer import Checkpointer
import hydra
import torch
from omegaconf import OmegaConf, DictConfig, open_dict
from typing import Any
import gmm2des.utils.training.parse_train_fwd_args as parse_train_fwd_args
from gmm2des.data.abstract_datasets import SpectrumDataset
from gmm2des.utils.utils import loadFile
import numpy as np
from loguru import logger as log
from collections.abc import Callable


def parseTrainConfig(
    train_cfg: DictConfig,
    model: torch.nn.Module,
    reference_data: SpectrumDataset,
    device: torch.device,
) -> dict[str, Any]:
    """
    Parses the training configuration dictionary to extract the necessary components for training, such as the loss function, optimizer, learning rate scheduler, and checkpointer.

    Arguments
    ----------
    train_cfg: DictConfig
        A DictConfig containing the training configuration. Expected to have keys "loss_fn", "optimizer", "lr_scheduler" (optional), and "checkpointer" (optional), each mapping to a dictionary of arguments to instantiate the respective component.
    model: torch.nn.Module
        The model for which to parse training configuration.
    reference_data: SpectrumDataset
        The reference dataset that will be used for training. This dataset may be needed to determine the appropriate forward functions and other training components based on the data structure and characteristics.
    device: torch.device
        The device on which to perform training.

    Returns
    --------
    dict[str, Any]
        A dictionary containing the instantiated training components: "loss_fn", "optimizer", "lr_scheduler" (if specified), and "checkpointer" (if specified),
        model_forward_fn, data_forward_fn.
    """
    # Build training components (loss function, optimizer, etc.)
    checkpointer: Checkpointer = (  # ty: ignore
        hydra.utils.instantiate(train_cfg["checkpointing"])
        if "checkpointing" in train_cfg
        else None
    )
    training_args: DictConfig = train_cfg["training_args"]
    # Make the training_args a dict to pop the custom_lrs if it exists without modifying the original config
    with open_dict(training_args):
        custom_lrs = training_args["optimizer"].pop("custom_lrs", dict())
    if custom_lrs:
        all_named_parameters = dict(model.named_parameters())
        custom_param_groups = dict()
        # Group parameters by their specified learning rates
        for param_name, param_lr in custom_lrs.items():
            parameter = all_named_parameters[param_name]
            custom_param_groups[param_lr] = custom_param_groups.get(param_lr, list()) + [parameter]
        # Create a dictionary for each learning rate with its corresponding parameters
        custom_params = list()
        for lr, params in custom_param_groups.items():
            custom_params.append({"params": params, "lr": lr})
        default_params = {k: v for k, v in all_named_parameters.items() if k not in custom_lrs}
        param_groups = [{"params": list(default_params.values())}, *custom_params]
        optimizer: torch.optim.Optimizer = hydra.utils.instantiate(
            training_args["optimizer"], param_groups
        )  # Note: model parameters will be passed in later when building the optimizer

        log.info(
            f"Using custom learning rates: {custom_lrs}. Optimizer is configured as follows...\n{optimizer}"
        )

    else:
        optimizer: torch.optim.Optimizer = hydra.utils.instantiate(
            training_args["optimizer"], params=model.parameters()
        )  # Note: model parameters will be passed in later when building the optimizer

    # If a ckpt is present, load and load state dict
    if ("load_ckpt" in train_cfg) and (train_cfg["load_ckpt"] is not None):
        ckpt = loadFile(train_cfg["load_ckpt"])
        optimizer_state_dict = ckpt.get("optimizer_state_dict", None)
        if optimizer_state_dict is not None:
            optimizer.load_state_dict(optimizer_state_dict)
            log.success("Optimizer state loaded from checkpoint.")

    lr_scheduler: torch.optim.lr_scheduler._LRScheduler | None = (
        hydra.utils.instantiate(training_args["lr_scheduler"], optimizer=optimizer)
        if "lr_scheduler" in training_args
        else None
    )

    # Build loss function
    # Parse any loss function arguments that may need parsing
    loss_specs: dict[str, Any] = OmegaConf.to_container(train_cfg["loss"], resolve=True)  # ty: ignore
    loss_fn_map = loss_specs.pop("loss_fn_map", dict())
    for loss_metric, (loss_fn, loss_args) in loss_fn_map.items():
        # Customized parsing of arguments
        # TG-FROG for weighting 2D losses
        if "tg_frog" in loss_args:
            tg_frog_path = loss_args["tg_frog"]
            tg_frog_data = loadFile(tg_frog_path)
            tg_x, tg_y, tg_z = tg_frog_data

            # Ensure it's a torch tensor and normalize it, replacing NaN values with zeros
            tg_x, tg_y, tg_z = map(
                lambda arr: torch.tensor(arr, dtype=torch.float32), (tg_x, tg_y, tg_z)
            )
            tg_z = tg_z / torch.max(torch.abs(tg_z))
            tg_z = torch.nan_to_num(tg_z, nan=0.0)

            # Grab indices from reference data to align the TG-FROG with the reference/model data
            axes_order = reference_data.axes_order
            permute_idxs = tuple(
                np.argsort(axes_order)
                if axes_order is not None
                else tuple(range(len(reference_data.axes)))
            )

            it1s, _, it3s = [reference_data.bounds[i] for i in permute_idxs]
            # TG-FROG is shape (w3, t1), so we index it with the t1 and w3 indices we just grabbed to align it with the reference/model data
            tg_z = tg_z[it3s][:, it1s]
            # Permute to (t1, w3) order to match reference/model data axes order
            tg_z = tg_z.permute(1, 0)
            loss_args["tg_frog"] = tg_z
            loss_fn_map[loss_metric] = (loss_fn, loss_args)

    loss_specs["loss_fn_map"] = loss_fn_map

    loss_fn: TrainingLossFunction = TrainingLossFunction(
        batch_size=train_cfg["dataloader_args"]["batch_size"], device=device, **loss_specs
    )

    # Build forward functions
    model_forward_cfg: DictConfig = training_args["model_forward"]
    model_forward_fn: Callable = getattr(model_forward_fns, model_forward_cfg["model_forward_fn"])
    model_forward_args: dict[str, Any] = OmegaConf.to_container(  # ty: ignore
        model_forward_cfg.get("model_forward_args", dict())
    )
    data_forward_cfg: DictConfig = training_args["data_forward"]
    data_forward_fn: Callable = getattr(data_forward_fns, data_forward_cfg["data_forward_fn"])
    data_forward_args: dict[str, Any] = OmegaConf.to_container(  # ty: ignore
        data_forward_cfg.get("data_forward_args", dict())
    )

    train_components = {
        "loss_fn": loss_fn,
        "optimizer": optimizer,
        "lr_scheduler": lr_scheduler,
        "checkpointer": checkpointer,
        "model_forward_fn": model_forward_fn,
        "model_forward_fn_args": model_forward_args,
        "data_forward_fn": data_forward_fn,
        "data_forward_fn_args": data_forward_args,
    }

    # Parse train components
    parse_train_component_fn = getattr(
        parse_train_fwd_args,
        train_cfg.training_args.get("parse_train_component_fn", "parseMultiDimFwdArgs"),
    )

    train_components = parse_train_component_fn(
        train_components=train_components, reference_data=reference_data, model=model
    )

    return train_components
