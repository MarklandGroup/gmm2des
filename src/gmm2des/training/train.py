"""
Functions to train the model and perform batched training if necessary.
"""

import torch
from torch.profiler import profile
from typing import Any
from torch.utils.data import DataLoader
from gmm2des.training.checkpointer import Checkpointer
from gmm2des.training.logger import Logger
from omegaconf import DictConfig
from loguru import logger as log
from collections.abc import Callable


def moveBatchToDevice(batch: dict, device: torch.device) -> dict:
    """
    Moves the tensors in the batch dictionary to the specified device.
    Handles lists of tensors as well, moving each tensor in the list to the device.

    Arguments
    ----------
    batch: dict
        A dictionary containing the batch data, where some values may be torch.Tensor objects that need to be moved to the specified device.
    device: torch.device
        The device to which to move the tensor values in the batch.

    Returns
    --------
    dict
        A new dictionary with the same keys as the input batch, but with all torch.Tensor values moved to the specified device.
    """
    batch_on_device = dict()
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            batch_on_device[key] = value.to(device, non_blocking=True)
        elif isinstance(value, list) and all(isinstance(item, torch.Tensor) for item in value):
            batch_on_device[key] = [item.to(device, non_blocking=True) for item in value]
        else:
            # If not a tensor or list of tensors, keep as is
            batch_on_device[key] = value
    return batch_on_device


class CachedGPULoader:
    """
    Pre-processes all DataLoader batches once (applying data_forward_fn and moving to device),
    stores them on GPU, and serves them from cache on subsequent iterations.
    Eliminates per-batch CPU→GPU transfer and data_forward_fn overhead during training.
    Note: batch order is fixed after construction.
    """

    def __init__(
        self,
        loader: DataLoader,
        data_forward_fn: Callable,
        data_forward_fn_args: dict,
        device: torch.device,
    ) -> None:
        log.info(f"Pre-caching {len(loader)} batches to {device}...")
        self._batches = []
        for batch in loader:
            batch = data_forward_fn(batch, **data_forward_fn_args)
            batch = moveBatchToDevice(batch, device)
            self._batches.append(batch)
        torch.cuda.synchronize(device)
        log.success(f"Cached {len(self._batches)} batches on {device}.")

    def __iter__(self):
        return iter(self._batches)

    def __len__(self) -> int:
        return len(self._batches)


def runEpoch(
    reference_data: DataLoader,
    model: torch.nn.Module,
    model_forward_fn: Callable,
    model_forward_fn_args: dict,
    data_forward_fn: Callable,
    data_forward_fn_args: dict,
    loss_fn: Callable,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler._LRScheduler | None,
    flag: str,
    logger: Logger,
    optimizer_steps: int,
    training_args: DictConfig,
    profiler: profile | None = None,
    device: torch.device = torch.device("cpu"),
) -> tuple[dict[str, float], dict, int]:
    """
    Runs a single epoch of training. Uses the with_grad flag to determine whether to run in training mode (with gradient updates) or evaluation mode (without gradient updates).
    This function is called for each epoch during training, and can also be used for evaluation on validation and test data.

    Arguments
    ----------
    reference_data: DataLoader
        The DataLoader for the reference data, which provides batches of data for this epoch.
    model: torch.nn.Module
        The model to be trained or evaluated.
    model_forward_fn: Callable
        The function to perform the forward pass of the model, which takes the model, input data, and model_forward_fn_args as arguments and returns the model output.
    model_forward_fn_args: dict
        A dictionary of additional arguments to pass to the model_forward_fn during the forward pass.
    data_forward_fn: Callable
        The function to perform the forward pass of the data, which takes the input data and data_forward_fn_args as arguments and returns the target data for training or evaluation.
    data_forward_fn_args: dict
        A dictionary of additional arguments to pass to the data_forward_fn during the forward pass of the data.
    loss_fn: Callable
        The loss function to use for training or evaluation, which takes the model output and target data as arguments and returns the calculated loss.
    lr_scheduler: torch.optim.lr_scheduler._LRScheduler | None
        An optional learning rate scheduler to use for adjusting the learning rate during training. If None, no learning rate scheduling will be performed. This is not used during evaluation.
    optimizer: torch.optim.Optimizer
        The optimizer to use for updating the model parameters during training. This is not used during evaluation.
    flag: str
        A string flag to indicate whether this epoch is for training ("train"), validation ("val"), or testing ("test"). This can be used for logging.
    logger: Callable
        A logger function to log training progress and metrics. If None, no logging will be performed.
    optimizer_steps: int
        The current number of optimizer steps taken during training. This can be used for logging and learning rate scheduling.
    training_args: DictConfig
        The training configuration dictionary, which may contain additional arguments needed for training or evaluation.
    profiler: profile | None
        An optional profiler instance to use for profiling the training process. If None, no profiling will be performed.
    device: torch.device
        The device on which to perform training.

    Returns
    --------
    dict[str, float]
        A dictionary of metrics calculated during this epoch, which can be used for logging and checkpointing. The keys are the metric names and the values are the calculated metric values.
    dict
        A dictionary containing the model state dict after this epoch, which can be used for checkpointing.
    int
        The updated number of optimizer steps taken during training after this epoch.
    """
    # Loop over batches in the reference data
    epoch_losses = dict()  # Dictionary to hold the losses for this epoch, which can be averaged and logged at the end of the epoch
    for batch_idx, batch in enumerate(reference_data):
        batch = data_forward_fn(
            batch, **data_forward_fn_args
        )  # Get the target spectrum from the batch data
        batch = moveBatchToDevice(batch, device)  # Move batch data to the specified device
        if "population_time" in batch:
            # Get the population times from the batch data and remove from batch dict so that it is not passed to the loss function
            model_forward_fn_args["population_times"] = batch.pop("population_time")

        # Forward pass through the model to get the predicted spectrum
        predicted = model.forward(
            forward_fn=model_forward_fn,
            forward_fn_args=model_forward_fn_args,
        )

        loss = loss_fn(predicted, batch)

        total_loss = sum(loss.values())
        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()

        # If last batch, grab model state dict for checkpointing before optimizer step, so that the checkpointed model corresponds to the current losses.
        if batch_idx == len(reference_data) - 1:
            model_state = model.toDict()  # Get the model state dict before the optimizer step

        optimizer.step()
        optimizer_steps += 1

        # Step profiler if provided
        if profiler is not None:
            profiler.step() if hasattr(
                profiler, "step"
            ) else None  # Some profiler implementations may not have a step function

        loss_metrics = {
            f"{flag}/{metric_name}_loss": metric_value for metric_name, metric_value in loss.items()
        }
        if (
            len(epoch_losses) == 0
        ):  # If no losses tracked yet, initialize the epoch_losses dict with the current losses
            epoch_losses = {
                metric_name: metric_value.item()
                for metric_name, metric_value in loss_metrics.items()
            }
        else:  # Otherwise, add the current losses to the epoch_losses dict
            for metric_name, metric_value in loss_metrics.items():
                epoch_losses[metric_name] += metric_value.item()
        # Log the metrics for this batch
        metrics = loss_metrics | {
            "meta/optimizer_steps": optimizer_steps,
            "meta/lr": optimizer.param_groups[0]["lr"],
        }  # Add learning rate and optimizer steps to the logged metrics
        logger.log(metrics, step=optimizer_steps)

    # Average the epoch losses by the number of batches
    num_batches = len(reference_data)
    epoch_losses = {
        metric_name: metric_value / num_batches
        for metric_name, metric_value in epoch_losses.items()
    }
    # Log the epoch losses
    logger.log(epoch_losses, step=optimizer_steps)

    # Step the LR scheduler once per training epoch using epoch average
    # Avoids forcing a per-batch GPU/CPU sync through .step(tensor).
    if lr_scheduler is not None and flag == "train":
        lr_scheduler.step(sum(epoch_losses.values()))

    return epoch_losses, model_state, optimizer_steps


def train(
    train_data: DataLoader | CachedGPULoader,
    val_data: DataLoader | CachedGPULoader | None,
    test_data: DataLoader | CachedGPULoader | None,
    model: torch.nn.Module,
    model_forward_fn: Callable,
    model_forward_fn_args: dict,
    data_forward_fn: Callable,
    data_forward_fn_args: dict,
    loss_fn: Callable,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler._LRScheduler | None,
    num_epochs: int,
    device: torch.device,
    checkpointer: Checkpointer | None,
    logger: Logger,
    training_args: DictConfig,
    profiler: profile | None = None,
) -> None:
    """
    Trains the model using the given training data, and evaluates on the validation and test data if provided.

    Arguments
    ----------
    train_data: DataLoader
        The DataLoader for the training data, which provides batches of training data for each epoch.
    val_data: DataLoader | None (Default=None)
        The DataLoader for the validation data, which provides batches of validation data for evaluation after each epoch. If None, no validation will be performed.
    test_data: DataLoader | None (Default=None)
        The DataLoader for the test data, which provides batches of test data for evaluation after training is complete. If None, no testing will be performed.
    model: torch.nn.Module
        The model to be trained.
    model_forward_fn: Callable
        The function to perform the forward pass of the model, which takes the model, input data, and model_forward_fn_args as arguments and returns the model output.
    model_forward_fn_args: dict
        A dictionary of additional arguments to pass to the model_forward_fn during the forward pass.
    data_forward_fn: Callable
        The function to perform the forward pass of the data, which takes the input data and data_forward_fn_args as arguments and returns the target data for training or evaluation.
    data_forward_fn_args: dict
        A dictionary of additional arguments to pass to the data_forward_fn during the forward pass of the data.
    loss_fn: Callable
        The loss function to use for training, which takes the model output and target data as arguments and returns the calculated loss.
    optimizer: torch.optim.Optimizer
        The optimizer to use for updating the model parameters during training.
    lr_scheduler: torch.optim.lr_scheduler._LRScheduler | None (Default=None)
        An optional learning rate scheduler to use for adjusting the learning rate during training. If None, no learning rate scheduling will be performed.
    num_epochs: int
        The number of epochs to train the model for.
    device: torch.device
        The device on which to perform training (e.g., "cpu" or "cuda").
    checkpointer: Checkpointer | None
        An optional Checkpointer instance to use for saving model checkpoints during training. If None, no checkpointing will be performed.
    logger: Logger
        A logger instance to log training progress and metrics.
    training_args: DictConfig
        The training configuration dictionary, which may contain additional arguments needed for training or evaluation.
    profiler: profile | None (Default=None)
        An optional profiler instance to use for profiling the training process. If None, no profiling will be performed.
    """
    # Move model and data
    model.to(device)

    # Get stopping threshold, if any
    stop_threshold = training_args.get("stop_threshold", {"train/2DES_loss": -torch.inf})

    # Define data needed to run each epoch for simplicity, since same for each epoch
    optimizer_steps: int = 0
    flag: str = "train"
    epoch_args: dict[str, Any] = {
        "reference_data": None,  # This will be set to the appropriate DataLoader for each epoch (train_data, val_data, or test_data)
        "model": model,
        "model_forward_fn": model_forward_fn,
        "model_forward_fn_args": model_forward_fn_args,
        "data_forward_fn": data_forward_fn,
        "data_forward_fn_args": data_forward_fn_args,
        "loss_fn": loss_fn,
        "optimizer": optimizer,
        "lr_scheduler": lr_scheduler,
        "flag": flag,  # This will be set to the appropriate flag for each epoch ("train", "val", or "test")
        "logger": logger,
        "optimizer_steps": optimizer_steps,
        "training_args": training_args,
        "profiler": profiler,
        "device": device,
    }

    # Run training epochs (and validation epochs if val_data provided)
    # To track the losses from the previous epoch for comparison in stopping criteria
    prev_epoch_losses = (None)
    # Save INIT checkpoint
    if checkpointer is not None:
        checkpointer.step(
            metrics={"INIT": 0},  # Dummy metric for INIT checkpoint
            epoch=0,
            model_state=model.toDict(),
            optimizer=optimizer,
        )

    for epoch in range(num_epochs):
        # Run training epoch
        epoch_args["reference_data"] = train_data
        epoch_args["flag"] = "train"
        epoch_losses, model_state, optimizer_steps = runEpoch(**epoch_args)
        # Update optimizer steps
        epoch_args["optimizer_steps"] = optimizer_steps
        # Checkpointing
        if checkpointer is not None:
            checkpointer.step(
                metrics=epoch_losses,
                epoch=epoch,
                model_state=model_state,
                optimizer=optimizer,
            )

        # Validation
        if val_data is not None:
            epoch_args["reference_data"] = val_data
            epoch_args["flag"] = "val"
            with torch.no_grad():
                val_losses, _, _ = runEpoch(**epoch_args)
            # Checkpointing based on validation metrics
            if checkpointer is not None:
                checkpointer.step(
                    metrics=val_losses,
                    epoch=epoch,
                    model_state=model_state,
                    optimizer=optimizer,
                )

        # Check stopping criteria
        stop_training = False
        for metric, threshold in stop_threshold.items():
            if metric in epoch_losses:
                epoch_diff = (
                    epoch_losses[metric] - prev_epoch_losses[metric]
                    if prev_epoch_losses is not None
                    else torch.inf
                )
                if abs(epoch_diff) < threshold:
                    stop_training = True
                    break

        if stop_training:
            log.info(f"Stopping criterion met at epoch {epoch}. Stopping training.")
            break

        # Update previous epoch losses for next epoch's stopping criteria comparison
        prev_epoch_losses = epoch_losses

    # Run testing if test_data provided
    if test_data is not None:
        epoch_args["reference_data"] = test_data
        epoch_args["flag"] = "test"
        with torch.no_grad():
            test_losses, _, _ = runEpoch(**epoch_args)
