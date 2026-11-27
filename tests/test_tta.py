"""Tests for src/evaluation/tta.py (needs torch)."""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.tta import FLIPS, predict_flip_variants


def _loader(n=10, size=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, size, size, generator=g)
    y = torch.randint(0, 5, (n,), generator=g)
    return DataLoader(TensorDataset(x, y), batch_size=4), x, y


def test_shapes_and_probabilities():
    loader, x, y = _loader()
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 5))
    ys, probs = predict_flip_variants(model, loader, device="cpu", amp=False)
    assert ys.shape == (10,) and probs.shape == (len(FLIPS), 10, 5)
    assert np.allclose(probs.sum(-1), 1, atol=1e-5)
    assert (ys == y.numpy()).all()


def test_each_variant_is_the_flipped_input():
    loader, x, y = _loader()
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 5)).eval()
    _, probs = predict_flip_variants(model, loader, device="cpu", amp=False)
    with torch.no_grad():
        for j, dims in enumerate(FLIPS):
            xv = torch.flip(x, dims=dims) if dims else x
            assert np.allclose(probs[j], torch.softmax(model(xv), 1).numpy(), atol=1e-5)


def test_a_flip_invariant_model_gives_equal_variants():
    loader, x, y = _loader()
    model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 5))
    _, probs = predict_flip_variants(model, loader, device="cpu", amp=False)
    assert np.allclose(probs[0], probs[1], atol=1e-6) and np.allclose(probs[0], probs[3], atol=1e-6)
