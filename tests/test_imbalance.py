"""Tests for src/imbalance.py (numpy and imbalanced-learn only)."""
import numpy as np
import pytest

from src.imbalance import smote_oversample, smote_targets


def _data(counts=(400, 60, 120, 20, 15), dim=12, seed=0):
    rng = np.random.default_rng(seed)
    X = np.concatenate([rng.normal(c * 1.5, 1.0, (n, dim)) for c, n in enumerate(counts)]).astype(np.float32)
    y = np.repeat(np.arange(len(counts)), counts)
    return X, y


def test_targets_full_half_and_none():
    counts = [100, 40, 20, 10, 10]
    assert smote_targets(counts, 1.0) == {0: 100, 1: 100, 2: 100, 3: 100, 4: 100}
    assert smote_targets(counts, 0.5) == {0: 100, 1: 70, 2: 60, 3: 55, 4: 55}
    assert smote_targets(counts, 0.0) == {0: 100, 1: 40, 2: 20, 3: 10, 4: 10}


def test_originals_stay_first_and_only_rare_classes_grow():
    X, y = _data()
    Xr, yr = smote_oversample(X, y, ratio=1.0, k_neighbors=5, seed=1)
    n = len(X)
    assert np.array_equal(Xr[:n], X) and np.array_equal(yr[:n], y)
    counts = np.bincount(yr, minlength=5)
    assert counts.tolist() == [400, 400, 400, 400, 400]
    assert np.bincount(y[:n]).tolist() == [400, 60, 120, 20, 15]
    assert (yr[n:] != 0).all()                       # the biggest class gets no artificial points


def test_artificial_points_lie_inside_their_class():
    X, y = _data()
    Xr, yr = smote_oversample(X, y, ratio=1.0, k_neighbors=5, seed=2)
    n = len(X)
    for c in range(1, 5):
        real = X[y == c]
        art = Xr[n:][yr[n:] == c]
        assert len(art) > 0
        assert (art >= real.min(0) - 1e-5).all() and (art <= real.max(0) + 1e-5).all()    # on lines between real points


def test_ratio_zero_changes_nothing_and_seed_is_repeatable():
    X, y = _data()
    X0, y0 = smote_oversample(X, y, ratio=0.0)
    assert len(X0) == len(X)
    a = smote_oversample(X, y, ratio=0.5, seed=7)[0]
    b = smote_oversample(X, y, ratio=0.5, seed=7)[0]
    c = smote_oversample(X, y, ratio=0.5, seed=8)[0]
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_too_few_images_in_a_class_is_an_error():
    X, y = _data(counts=(100, 50, 40, 30, 4))
    with pytest.raises(ValueError):
        smote_oversample(X, y, ratio=1.0, k_neighbors=5)
