"""Tests for src/losses.py. Run with:  python -m pytest tests/test_losses.py -q"""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses import FocalLoss, class_weights_from_counts, make_loss


def _batch(n=16, c=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, c, generator=g), torch.randint(0, c, (n,), generator=g)


def test_gamma_zero_equals_cross_entropy():
    logits, y = _batch()
    assert torch.allclose(FocalLoss(gamma=0.0)(logits, y), F.cross_entropy(logits, y), atol=1e-6)


def test_focal_is_never_larger_than_cross_entropy():
    logits, y = _batch()
    focal = FocalLoss(gamma=2.0, reduction="none")(logits, y)
    ce = F.cross_entropy(logits, y, reduction="none")
    assert (focal <= ce + 1e-7).all()


def test_easy_examples_count_less_hard_examples_stay():
    # easy: the model is 99% sure of the right grade. hard: it gives the right grade only about 2%.
    easy = torch.tensor([[6.0, 0.0, 0.0, 0.0, 0.0]])
    hard = torch.tensor([[-2.3, 0.0, 0.0, 0.0, 0.0]])
    y = torch.tensor([0])
    fl = FocalLoss(gamma=2.0, reduction="none")
    ratio_easy = (fl(easy, y) / F.cross_entropy(easy, y, reduction="none")).item()
    ratio_hard = (fl(hard, y) / F.cross_entropy(hard, y, reduction="none")).item()
    assert ratio_easy < 1e-3        # easy example shrinks by more than 1000 times
    assert ratio_hard > 0.5         # hard example is almost unchanged


def test_class_weights_scale_the_loss_of_that_class():
    logits = torch.zeros(2, 2)      # the model is unsure (50/50) for both images
    y = torch.tensor([0, 1])
    loss = FocalLoss(gamma=2.0, alpha=[1.0, 3.0], reduction="none")(logits, y)
    assert abs((loss[1] / loss[0]).item() - 3.0) < 1e-5


def test_float16_input_is_finite_and_gradients_flow():
    logits, y = _batch()
    out16 = FocalLoss()(logits.half(), y)
    assert torch.isfinite(out16)
    logits.requires_grad_(True)
    FocalLoss()(logits, y).backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


def test_reductions_and_bad_arguments():
    logits, y = _batch(n=8)
    none = FocalLoss(reduction="none")(logits, y)
    assert none.shape == (8,)
    assert torch.allclose(FocalLoss(reduction="sum")(logits, y), none.sum())
    assert torch.allclose(FocalLoss(reduction="mean")(logits, y), none.mean())
    with pytest.raises(ValueError):
        FocalLoss(reduction="median")
    with pytest.raises(ValueError):
        FocalLoss(gamma=-1.0)


def test_class_weights_from_counts():
    counts = [1000, 100, 10]
    assert torch.allclose(class_weights_from_counts(counts, power=0.0), torch.ones(3))
    w = class_weights_from_counts(counts, power=0.5)
    assert w[2] > w[1] > w[0]                                   # rarer class, larger weight
    avg = (w.double() * torch.tensor(counts, dtype=torch.float64)).sum() / sum(counts)
    assert abs(avg.item() - 1.0) < 1e-5                         # average weight per training image is 1
    with pytest.raises(ValueError):
        class_weights_from_counts([10, 0, 5])


def test_make_loss_factory():
    counts = [900, 50, 30, 10, 10]
    assert type(make_loss("ce")) is nn.CrossEntropyLoss
    assert type(make_loss("focal", gamma=2.0)) is FocalLoss
    assert isinstance(make_loss("ce_weighted", counts), nn.CrossEntropyLoss) and make_loss("ce_weighted", counts).weight is not None
    fw = make_loss("focal_weighted", counts, gamma=2.0, weight_power=0.5)
    assert fw.alpha is not None and fw.alpha.shape == (5,)
    with pytest.raises(ValueError):
        make_loss("focal_weighted")                             # needs class counts
    with pytest.raises(ValueError):
        make_loss("hinge")


def test_works_like_the_trainer_uses_it():
    # Trainer calls loss_fn(logits, y) and then loss.item(); the class weights must follow .to(device)
    logits, y = _batch()
    loss_fn = make_loss("focal_weighted", [900, 50, 30, 10, 10]).to("cpu")
    out = loss_fn(logits, y)
    assert out.ndim == 0 and out.item() > 0
    assert loss_fn.alpha.device == torch.device("cpu")
