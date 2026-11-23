"""Loss functions for the class-imbalance experiments. Owner: Aiman (Step 4).

    make_loss("ce")              plain cross-entropy (the baseline)
    make_loss("ce_weighted")     cross-entropy with class weights (control: is Focal Loss better than reweighting?)
    make_loss("focal")           Focal Loss, gamma = 2 as in paper [8]
    make_loss("focal_weighted")  Focal Loss with class weights

The result is passed to the Trainer:  Trainer(model, loaders, cfg, run_dir, loss_fn=make_loss(...))
Call .to("cuda") on it first: the class weights are stored inside the loss and must be on the same device.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def class_weights_from_counts(counts, power=0.5):
    """Weights for the classes, from the number of TRAIN images per class.

    weight_c is proportional to counts_c ** (-power):
        power = 0   -> all weights 1 (no reweighting)
        power = 1   -> fully balanced (rare classes get a very large weight)
        power = 0.5 -> square root: a gentler middle way
    The weights are scaled so the average weight per training image is exactly 1.
    """
    counts = np.asarray(counts, dtype=np.float64)
    if (counts <= 0).any():
        raise ValueError("every class needs at least one training image")
    w = counts ** (-float(power))
    w = w * counts.sum() / (w * counts).sum()
    return torch.tensor(w, dtype=torch.float32)


class FocalLoss(nn.Module):
    """Focal Loss (Lin et al., 2017):   FL = - alpha_c * (1 - p_t) ** gamma * log(p_t)

    p_t   = probability the model gives to the CORRECT class
    gamma = focusing strength. gamma = 0 gives plain cross-entropy.
            With gamma = 2 an example with p_t = 0.9 counts 100 times less than in cross-entropy.
    alpha = optional weight per class (tensor of length n_classes), e.g. from class_weights_from_counts.
    reduction: "mean" (average over the batch), "sum", or "none" (one value per image).

    Note: "mean" is a plain average over the batch. PyTorch's CrossEntropyLoss(weight=...) divides by the
    sum of the weights instead, so the two losses are the same scale only when no weights are used.
    """

    def __init__(self, gamma=2.0, alpha=None, reduction="mean"):
        super().__init__()
        if gamma < 0:
            raise ValueError("gamma must be 0 or larger")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError("reduction must be 'mean', 'sum' or 'none'")
        self.gamma = float(gamma)
        self.reduction = reduction
        if alpha is not None:
            alpha = torch.as_tensor(alpha, dtype=torch.float32)
        self.register_buffer("alpha", alpha)        # a buffer moves with .to(device) but is not trained

    def forward(self, logits, targets):
        logits = logits.float()                      # mixed precision may give float16: calculate in float32
        log_p = F.log_softmax(logits, dim=1)
        log_pt = log_p.gather(1, targets.view(-1, 1)).squeeze(1)      # log-probability of the correct class
        pt = log_pt.exp()
        # clamp: rounding can push (1 - pt) a tiny bit below 0, and a negative number to a fractional power is nan
        loss = -((1.0 - pt).clamp(min=0.0) ** self.gamma) * log_pt
        if self.alpha is not None:
            loss = loss * self.alpha[targets]
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

    def extra_repr(self):
        return f"gamma={self.gamma}, reduction={self.reduction}, class_weights={self.alpha is not None}"


def make_loss(name, class_counts=None, gamma=2.0, weight_power=0.5):
    """Build a loss by name. class_counts = train images per class (needed for the *_weighted losses)."""
    name = name.lower()
    if name in ("ce", "focal"):
        weights = None
    elif name in ("ce_weighted", "focal_weighted"):
        if class_counts is None:
            raise ValueError(f"{name} needs class_counts (train images per class)")
        weights = class_weights_from_counts(class_counts, weight_power)
    else:
        raise ValueError(f"unknown loss '{name}'. Use ce, ce_weighted, focal or focal_weighted")
    if name.startswith("ce"):
        return nn.CrossEntropyLoss(weight=weights)
    return FocalLoss(gamma=gamma, alpha=weights)
