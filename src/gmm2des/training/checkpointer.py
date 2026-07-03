"""
Class to checkpoint the models during training.
"""

import torch
import numpy as np
from pathlib import Path
from loguru import logger as log
from collections.abc import Callable


class Checkpointer:
    minimize = lambda self, x, y: x < y
    maximize = lambda self, x, y: x > y
    filename_template = "{metric}_epoch{epoch}.pt"

    def __init__(
        self,
        criteria: dict[str, tuple[str, int]],
        save_dir: str = "./checkpoints",
    ) -> None:
        """
        Checkpointer class to save model checkpoints during training based on specified criteria.

        Arguments
        ----------
        criteria: dict[str, tuple[str, int]]
            A dictionary where keys are metric names and values are tuples containing:
            - A string specifying whether to minimize or maximize the metric ("min" or "max").
            - An int specifying how many top checkpoints to save based on this metric.
        save_dir: str (Default="./checkpoints")
            The directory where checkpoints will be saved.
        """
        self.criteria: dict[str, tuple[Callable, int]] = (
            dict()
        )  # Dictionary of metric: (compare_fn, k) pairs
        self.history = dict()  # Dictionary of metric: k best metric values
        self.filename_history = dict()  # Dictionary of metric: filenames for k best metrics
        for metric, (mode, k) in criteria.items():
            if mode == "min":
                self.criteria[metric] = (self.minimize, k)  # Comparison function, k
                self.history[metric] = list()  # List to hold the best k metric values
                self.filename_history[metric] = (
                    list()
                )  # List to hold the filenames for the best k metric values
            elif mode == "max":
                self.criteria[metric] = (self.maximize, k)  # Comparison function, k
                self.history[metric] = list()  # List to hold the best k metric values
                self.filename_history[metric] = (
                    list()
                )  # List to hold the filenames for the best k metric values
            else:
                log.warning(
                    f"Invalid mode '{mode}' for metric '{metric}'. Use 'min' or 'max'. Defaulting to 'min'."
                )
                self.criteria[metric] = (self.minimize, k)  # Default to min
                self.history[metric] = list()  # List to hold the best k metric values
                self.filename_history[metric] = (
                    list()
                )  # List to hold the filenames for the best k metric values
        # Add RESTART checkpoint
        self.criteria.update({"RESTART": (lambda x, y: True, 1)})  # Always save RESTART
        self.history.update({"RESTART": list()})
        self.filename_history.update({"RESTART": list()})

        # Add INIT checkpoint
        self.criteria.update({"INIT": (lambda x, y: True, 1)})  # Always save INIT
        self.history.update({"INIT": list()})
        self.filename_history.update({"INIT": list()})

        self.save_dir = Path(save_dir)
        if not self.save_dir.exists():
            self.save_dir.mkdir(parents=True, exist_ok=True)

    def _saveCheckpoints(
        self,
        saves_to_make: list[tuple[str, float, int | None]],
        checkpoint: dict,
    ) -> None:
        """
        Saves the checkpoints for the given metrics that met the criteria, and removes old checkpoints if necessary.

        Arguments
        ----------
        saves_to_make: list[tuple[str, float, int | None]]
            A list of tuples containing the metric name, metric value, and index of the old checkpoint to remove (if applicable) for each metric that met the criteria and needs to be saved.
        checkpoint: dict
            The checkpoint dictionary to save, containing the model state dict, optimizer state dict, epoch number, and metric values.
        """
        for metric, value, remove_idx in saves_to_make:
            if remove_idx is not None:
                _, old_filename = (
                    self.history[metric].pop(remove_idx),
                    self.filename_history[metric].pop(remove_idx),
                )
                (self.save_dir / old_filename).unlink(
                    missing_ok=True
                )  # Unlink the old checkpoint file to remove it

            # Save the new checkpoint
            filename = self.filename_template.format(
                metric=metric.replace("/", "_"), epoch=checkpoint["epoch"]
            )
            self.history[metric].append(value)  # Add the new metric value to the history
            self.filename_history[metric].append(filename)  # Add the new filename to the history
            torch.save(checkpoint, self.save_dir / filename)

    def step(
        self,
        metrics: dict[str, float],
        epoch: int,
        model_state: dict,
        optimizer: torch.optim.Optimizer,
    ) -> None:
        """
        Evaluates the given metrics against the checkpointing criteria and saves the model if any of the criteria are met.

        Arguments
        ----------
        metrics: dict[str, float]
            A dictionary of metric values for the current epoch, where keys are metric names and values are the corresponding metric values.
        epoch: int
            The current epoch number, used for naming the checkpoint files.
        model_state: dict
            The model state dict to be checkpointed if the criteria are met.
        optimizer: torch.optim.Optimizer
            The optimizer to be checkpointed if the criteria are met.
        """
        saves = list()  # List to hold the metrics that met the criteria and will be saved (metric, value, remove_idx)
        for metric, value in metrics.items():
            if metric not in self.criteria:
                continue  # Ignore metrics that are not being monitored
            # Get the compare function and k for this metric
            compare_fn, k = self.criteria[metric]
            history = self.history[metric]
            # If len(history) < k, we can save the checkpoint without comparison
            if len(history) < k:
                saves.append((metric, value, None))
                continue  # We will save this checkpoint, but we don't need to remove any old checkpoints since we haven't reached k yet
            # Otherwise, we need to compare against the worst metric in the history
            worst_idx = np.argmin(history) if compare_fn == self.maximize else np.argmax(history)
            worst_value = history[worst_idx]
            if compare_fn(value, worst_value):
                saves.append(
                    (metric, value, worst_idx)
                )  # We will save this checkpoint, and we need to remove the checkpoint corresponding to worst_idx
                continue  # We will save this checkpoint, and we need to remove the checkpoint corresponding to worst_idx

        saves.append(
            ("RESTART", epoch, 0 if len(self.history["RESTART"]) > 0 else None)
        )  # Always save a RESTART checkpoint, and remove the old one if it exists

        if "INIT" in metrics:  # If saving an INIT checkpoint, force save it
            saves.append(
                ("INIT", epoch, 0 if len(self.history["INIT"]) > 0 else None)
            )  # Always save an INIT checkpoint, and remove the old one if it exists

        # Save the checkpoint for all metrics that met the criteria, and remove old checkpoints if necessary
        if len(saves) == 0:
            return  # No metrics met the criteria, so we don't need to save anything

        # Get the checkpoint dict to save
        checkpoint = {
            "metrics": metrics,
            "epoch": epoch,
            "model_state_dict": model_state,
            "optimizer_state_dict": optimizer.state_dict(),
        }
        self._saveCheckpoints(saves, checkpoint)
