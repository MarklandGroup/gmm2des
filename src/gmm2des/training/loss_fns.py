"""
Houses loss functions.
"""

import torch
from torch import Tensor
import torch.nn as nn
from torch.profiler import record_function


class LossFunction:
    def __init__(self):
        pass

    def __call__(self, *args, **kwargs) -> Tensor:
        raise NotImplementedError(
            "LossFunction is an abstract class. Please implement the __call__ method in a subclass."
        )


class TrainingLossFunction(nn.Module, LossFunction):
    """
    A wrapper for loss functions to return dict of name: loss pairs instead of just the loss value.
    """

    def __init__(
        self,
        loss_fn_map: dict[str, tuple[str, dict]],
        batch_size: int = 1,
        loss_fn_weights: dict[str, float] = dict(),
        include_other_keys: bool = False,
        device: torch.device = torch.device("cpu"),
        **kwargs
    ):
        """
        A wrapper for loss functions to return dict of name: loss pairs instead of just the loss value.

        Arguments
        ----------
        loss_fn_map: dict[str, tuple[str, dict]]
            A dictionary mapping metric names to tuples of (loss function name, loss function arguments).
        batch_size: int (Default=1)
            The batch size to use for the loss functions, if necessary. This is included here because some loss functions (e.g., SSIM) may require a batch size to be specified when they are instantiated.
        loss_fn_weights: dict[str, float] (Default=dict())
            A dictionary mapping metric names to weights for the loss functions.
        include_other_keys: bool (Default=False)
            Whether to include other keys in the loss function calls.
        device: torch.device (Default=torch.device("cpu"))
            The device on which to perform training.
        """
        super().__init__()

        self.loss_fn_map: dict[str, LossFunction] = {
            k: globals()[loss_fn_name](
                **{"batch_size": batch_size, "device": device, **loss_fn_args}
            )
            for k, (loss_fn_name, loss_fn_args) in loss_fn_map.items()
        }  # Dictionary mapping metric names to instantiated loss functions

        self.loss_fn_weights = {
            metric: loss_fn_weights.get(metric, 1.0) for metric in self.loss_fn_map.keys()
        }
        self.include_other_keys = include_other_keys

    @record_function("TrainingLoss_forward")
    def forward(
        self, pred_dict: dict[str, Tensor], true_dict: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        losses = dict()
        for metric, loss_fn in self.loss_fn_map.items():
            losses[metric] = (
                loss_fn(pred_dict[metric], true_dict[metric])
                if not self.include_other_keys
                else loss_fn(pred_dict[metric], true_dict[metric], pred_dict, true_dict)
            )
            # Apply weights to losses
            losses[metric] = losses[metric] * self.loss_fn_weights.get(metric, 1.0)

        return losses


class RootMeanSquaredError(LossFunction):
    def __init__(self, min_zero=False, norm=False, **kwargs):
        super().__init__()
        self.min_zero = min_zero
        self.norm = norm

    def __call__(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        if self.min_zero:
            y_pred = y_pred - y_pred.real.min()
            y_true = y_true - y_true.real.min()

        if self.norm:
            y_pred = y_pred / y_pred.real.abs().max()
            y_true = y_true / y_true.real.abs().max()

        return torch.sqrt(torch.mean(torch.square(y_pred - y_true)))


# Cosine Difference works extraordinarily well on simulated data. Catastrophic on experimental data, though
# Likely due to high penalty for phase shifts
class CosineDifferenceThresh(nn.Module):
    def __init__(self, weights=(1.0, 1.0), eps=1e-12, threshold=5e-3, **kwargs):
        super().__init__()
        self.weights = weights
        self.eps = eps
        self.threshold = threshold

    def getCosineDifference(self, y_pred: Tensor, y_true: Tensor, dim: int) -> Tensor:
        return 1 - nn.functional.cosine_similarity(y_pred, y_true, dim=dim, eps=self.eps)

    def get2DMeanCosineDifference(
        self,
        y_pred: Tensor,
        y_true: Tensor,
        mask: Tensor,
        dim0_weight: float = 1.0,
        dim1_weight: float = 1.0,
    ) -> Tensor:
        # Masked mean along each spatial axis
        def masked_mean(diff, mask_reduced):
            # diff and mask_reduced are (..., remaining_dim)
            return (diff * mask_reduced).sum(-1) / mask_reduced.sum(-1).clamp(min=1)

        dim0_diff = self.getCosineDifference(y_pred, y_true, dim=-2)  # (..., W)
        dim1_diff = self.getCosineDifference(y_pred, y_true, dim=-1)  # (..., H)

        # Reduce mask to match each diff's shape
        mask_for_dim0 = mask.any(dim=-2).float()  # collapse H -> (..., W)
        mask_for_dim1 = mask.any(dim=-1).float()  # collapse W -> (..., H)

        loss = (
            masked_mean(dim0_diff, mask_for_dim0) * dim0_weight
            + masked_mean(dim1_diff, mask_for_dim1) * dim1_weight
        )
        return loss.mean()  # scalar over batch

    def forward(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        dim0_weight, dim1_weight = self.weights
        thresh_mask = torch.abs(y_true) > self.threshold  # (N, H, W) or (H, W)

        if y_pred.is_complex():
            loss_R = self.get2DMeanCosineDifference(
                y_pred.real, y_true.real, thresh_mask, dim0_weight, dim1_weight
            )
            loss_I = self.get2DMeanCosineDifference(
                y_pred.imag, y_true.imag, thresh_mask, dim0_weight, dim1_weight
            )
            return loss_R + loss_I

        return self.get2DMeanCosineDifference(y_pred, y_true, thresh_mask, dim0_weight, dim1_weight)


class SSIM(nn.Module, LossFunction):
    def __init__(
        self,
        window_size=11,
        c1=1e-4,
        c2=9e-4,
        batch_size=1,
        tg_frog=None,
        device=torch.device("cpu"),
        **kwargs,
    ):
        super().__init__()
        self.device = device
        self.window_size = window_size
        self.c1 = c1
        self.c2 = c2
        # Always use a single input channel so each spectrum is compared independently.
        weight = torch.ones(1, 1, window_size, window_size) / (window_size**2)
        self.weight = weight.float().to(self.device)
        if tg_frog is not None:
            self.tg_frog = tg_frog.to(self.device)
        else:
            self.tg_frog = 1.0

    @record_function("SSIM_forward")
    def forward(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        y_pred, y_true = y_pred.float(), y_true.float()
        # Reshape to (N, 1, H, W) so each spectrum is processed independently.
        # Input is (t2, t1, w3); unsqueeze(1) gives (t2, 1, t1, w3).
        if y_pred.dim() == 2:
            y_pred = y_pred.unsqueeze(0).unsqueeze(0)
            y_true = y_true.unsqueeze(0).unsqueeze(0)
        elif y_pred.dim() == 3:
            y_pred = y_pred.unsqueeze(1)
            y_true = y_true.unsqueeze(1)
        elif y_pred.dim() == 4:
            if y_pred.shape[0] == 1 and y_pred.shape[1] > 1:
                y_pred = y_pred.squeeze(0).unsqueeze(1)
                y_true = y_true.squeeze(0).unsqueeze(1)

        mu_pred = nn.functional.conv2d(y_pred, self.weight, padding=self.window_size // 2)
        mu_true = nn.functional.conv2d(y_true, self.weight, padding=self.window_size // 2)

        sigma_pred = (
            nn.functional.conv2d(y_pred**2, self.weight, padding=self.window_size // 2) - mu_pred**2
        )
        sigma_true = (
            nn.functional.conv2d(y_true**2, self.weight, padding=self.window_size // 2) - mu_true**2
        )
        sigma_cross = (
            nn.functional.conv2d((y_pred * y_true), self.weight, padding=self.window_size // 2)
            - mu_pred * mu_true
        )

        ssim_map = ((2 * mu_pred * mu_true + self.c1) * (2 * sigma_cross + self.c2)) / (
            (mu_pred**2 + mu_true**2 + self.c1) * (sigma_pred + sigma_true + self.c2)
        )

        # Apply TG-FROG weighting if provided
        ssim_map = ssim_map * self.tg_frog

        return torch.mean(1 - ssim_map)