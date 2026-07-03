"""
A wrapper class for logging to make it easy to switch between different frameworks.
"""

from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.tensorboard import SummaryWriter
import wandb


class Logger:
    def __init__(self, logger_cfg: DictConfig) -> None:
        """
        Initializes the Logger class.

        Arguments
        ----------
        logger_cfg: DictConfig
            A dictionary containing the configuration for the logger. Must contain a "_target_" key specifying the class of the logger to use, and any additional keys required to initialize the logger.
        """
        self.logger = (
            instantiate(logger_cfg) if (logger_cfg._target_ != "wandb") else WandbLogger(logger_cfg)
        )  # wandb is special case since it uses the module directly instead of a class

        if isinstance(self.logger, SummaryWriter):
            self.log = self.summaryWriterCall
        elif isinstance(self.logger, WandbLogger):
            self.log = self.logger.log
        else:
            raise NotImplementedError(
                f"Logger of type {type(self.logger)} is not supported. Only SummaryWriter is currently supported."
            )

    def summaryWriterCall(self, log_dict: dict, step: int) -> None:
        """
        Logs the given dictionary of metrics to the SummaryWriter.

        Arguments
        ----------
        log_dict: dict
            A dictionary containing the metrics to log. The keys should be the metric names and the values should be the metric values.
        step: int
            The current step or epoch number to log the metrics under.
        """
        for metric_name, metric_value in log_dict.items():
            self.logger.add_scalar(metric_name, metric_value, step)


class WandbLogger:
    def __init__(self, logger_cfg: DictConfig) -> None:
        """
        Initializes the WandbLogger class.

        Arguments
        ----------
        logger_cfg: DictConfig
            A dictionary containing the configuration for the WandbLogger. Must contain a "project" key specifying the name of the Wandb project to log to, and a "save_dir" key specifying the directory where the logs will be saved.
        """
        self.logger = wandb.init(
            project=logger_cfg.project, name=logger_cfg.name, dir=logger_cfg.save_dir
        )

    def log(self, log_dict: dict, step: int) -> None:
        """
        Logs the given dictionary of metrics to Wandb.

        Arguments
        ----------
        log_dict: dict
            A dictionary containing the metrics to log. The keys should be the metric names and the values should be the metric values.
        step: int
            The current step or epoch number to log the metrics under.
        """
        self.logger.log(log_dict, step=step)
