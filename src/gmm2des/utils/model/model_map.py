"""
Class to house all models for easy retrieval.
"""
from collections.abc import Callable



MODEL_MAP: dict[str, Callable] = dict()


def defineModel(model_cls: Callable):
    """
    A decorator to register a model class in the MODEL_MAP for easy retrieval.
    """

    def logModel(*args, **kwargs):
        MODEL_MAP[model_cls.__name__] = model_cls
        return model_cls

    return logModel()
