"""Oversampling for the class-imbalance study: SMOTE on embeddings. Owner: Aiman (Step 4).

SMOTE makes a new artificial point of a rare class on the line between a real point of that class and one of
its k nearest neighbours of the SAME class. Use it on TRAIN data only, never on validation or test data.
"""
import numpy as np


def smote_targets(counts, ratio=1.0):
    """Number of images wanted per class. ratio = 1: every class is raised to the size of the biggest class.
    ratio = 0.5: halfway between its own size and the biggest. ratio = 0: nothing changes."""
    counts = np.asarray(counts, dtype=np.int64)
    n_max = int(counts.max())
    return {int(c): int(n + round(ratio * (n_max - n))) for c, n in enumerate(counts)}


def smote_oversample(X, y, ratio=1.0, k_neighbors=5, seed=42, n_classes=5):
    """SMOTE on the rows of X (one row per image). Returns (X_res, y_res).
    The first len(X) rows are the original rows, unchanged; the rows after them are the artificial ones."""
    from imblearn.over_sampling import SMOTE
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    counts = np.bincount(y, minlength=n_classes)
    targets = {c: t for c, t in smote_targets(counts, ratio).items() if t > counts[c]}
    if not targets:
        return X, y
    smallest = min(counts[c] for c in targets)
    if smallest <= k_neighbors:
        raise ValueError(f"a class has only {smallest} images, SMOTE needs more than k_neighbors = {k_neighbors}")
    sm = SMOTE(sampling_strategy=targets, k_neighbors=k_neighbors, random_state=seed)
    X_res, y_res = sm.fit_resample(X, y)
    n = len(X)
    assert np.array_equal(X_res[:n], X) and np.array_equal(y_res[:n], y), "original rows must stay first and unchanged"
    return X_res.astype(np.float32), y_res.astype(np.int64)
