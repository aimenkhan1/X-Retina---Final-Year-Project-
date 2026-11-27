"""How to turn the 5 probabilities of the model into a grade. Numpy only. Owner: Aiman.

Plain rule      : take the most likely grade (argmax).
Expected grade  : score = 0*p0 + 1*p1 + 2*p2 + 3*p3 + 4*p4, then cut the score into grades with 4 cut points.
                  The usual cut points 0.5, 1.5, 2.5, 3.5 simply round the score.
Tuned cut points: the 4 cut points are searched on VALIDATION data to give the best QWK. Never tune on test data.
"""
import numpy as np

from src.evaluation.stats import confusion, metrics_from_cm

DEFAULT_CUTS = (0.5, 1.5, 2.5, 3.5)


def expected_grade(probs):
    """Average grade of each image from its probabilities (last axis = grades)."""
    probs = np.asarray(probs, dtype=np.float64)
    return probs @ np.arange(probs.shape[-1])


def apply_cuts(score, cuts=DEFAULT_CUTS):
    """Grade = number of cut points at or below the score."""
    cuts = np.sort(np.asarray(cuts, dtype=np.float64))
    return np.searchsorted(cuts, np.asarray(score, dtype=np.float64), side="right")


def mean_qwk(score_by_set, y_by_set, cuts, k=5):
    """Average QWK over several sets (for example APTOS validation and EyePACS validation).
    Every set counts the same, so a small set is not drowned by a big one."""
    return float(np.mean([metrics_from_cm(confusion(y_by_set[s], apply_cuts(score_by_set[s], cuts), k))[0]
                          for s in y_by_set]))


def tune_cuts(score_by_set, y_by_set, init=DEFAULT_CUTS, passes=3, span=0.6, steps=49, min_gap=0.05, k=5):
    """Search the cut points one by one (a few passes) to maximise mean_qwk on the given data.
    The cut points stay in increasing order. Returns (cuts, best mean QWK)."""
    cuts = np.array(sorted(init), dtype=np.float64)
    best = mean_qwk(score_by_set, y_by_set, cuts, k)
    for _ in range(passes):
        changed = False
        for i in range(len(cuts)):
            lo = cuts[i - 1] + min_gap if i > 0 else -0.5
            hi = cuts[i + 1] - min_gap if i < len(cuts) - 1 else k - 0.5
            a, b = max(lo, cuts[i] - span), min(hi, cuts[i] + span)
            if a > b:
                continue
            for c in np.linspace(a, b, steps):
                trial = cuts.copy()
                trial[i] = c
                q = mean_qwk(score_by_set, y_by_set, trial, k)
                if q > best + 1e-12:
                    best, cuts, changed = q, trial, True
        if not changed:
            break
    return cuts, best
