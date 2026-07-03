"""
Abstract model class.
"""

from abc import ABC, abstractmethod
import torch
from torch import Tensor, nn


class AbstractSpectrumModel(ABC, torch.nn.Module):
    """
    Abstract base class for models. This class defines the basic structure and methods that all models should have.
    """

    def __init__(self, device: torch.device = torch.device("cpu"), **kwargs) -> None:
        """
        Initializes the AbstractSpectrumModel.

        Arguments:
        ----------
        device: torch.device (Default=torch.device("cpu"))
            The device on which to run the model.
        **kwargs:
            Keyword arguments for initializing the model. The specific arguments will depend on the model and should be defined by subclasses.
        """
        super().__init__()
        self.kwargs = kwargs
        self.device = device

    @abstractmethod
    def forward(self, *args, **kwargs) -> Tensor:
        """
        Forward pass of the model. This should be implemented by subclasses.

        Arguments:
        ----------
        *args:
            Positional arguments for the forward pass. The specific arguments will depend on the model and should be defined by subclasses.
        **kwargs:
            Keyword arguments for the forward pass. The specific arguments will depend on the model and should be defined by subclasses.

        Returns
        --------
        Tensor
            The output of the model for the given input arguments.
        """
        pass

    @abstractmethod
    def toDict(self) -> dict:
        """
        Converts the model parameters to a dictionary. This should be implemented by subclasses.

        Returns
        --------
        dict
            A dictionary containing the model parameters.
        """
        pass

    @classmethod
    def fromDict(cls, param_dict: dict) -> nn.Module:
        """
        Loads the model parameters from a dictionary. This should be implemented by subclasses.

        Arguments:
        ----------
        param_dict: dict
            A dictionary containing the model parameters to load.
        """
        pass
