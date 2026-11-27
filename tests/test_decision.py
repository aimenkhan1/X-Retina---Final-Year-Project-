"""Tests for src/evaluation/stats.py and decision.py (numpy only)."""
import numpy as np

from src.evaluation.decision import DEFAULT_CUTS, apply_cuts, expected_grade, mean_qwk, tune_cuts
from src.evaluation.stats import bootstrap_rows, confusion, metrics_from_cm, paired_bootstrap, verdict_of

NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]


def test_perfect_prediction_scores_one():
    y = np.array([0, 1, 2, 3, 4, 4])
    cm = confusion(y, y)
    assert cm.shape == (5, 5) and cm.trace() == 6
    q, f1, rec = metrics_from_cm(cm)
    assert abs(q - 1) < 1e-12 and abs(f1 - 1) < 1e-12 and np.allclose(rec, 1)


def test_constant_prediction_has_zero_qwk():
    y = np.array([0, 1, 2, 3, 4, 0, 1, 2])
    assert abs(metrics_from_cm(confusion(y, np.zeros_like(y)))[0]) < 1e-12


def test_qwk_punishes_big_mistakes_more():
    y = np.array([0, 1, 2, 3, 4] * 20)
    small = y.copy(); small[0] = 1            # one small mistake
    big = y.copy(); big[0] = 4                # one big mistake
    assert metrics_from_cm(confusion(y, small))[0] > metrics_from_cm(confusion(y, big))[0]


def test_expected_grade_and_cuts():
    probs = np.array([[1, 0, 0, 0, 0], [0, 0, 0, 0, 1], [0.5, 0, 0.5, 0, 0]], dtype=float)
    assert np.allclose(expected_grade(probs), [0, 4, 1])
    s = np.array([0.2, 0.5, 1.49, 1.5, 3.6])
    assert apply_cuts(s).tolist() == [0, 1, 1, 2, 4]
    assert apply_cuts(s, (3.5, 0.5, 2.5, 1.5)).tolist() == [0, 1, 1, 2, 4]     # cut points are sorted first


def test_tuning_is_never_worse_and_keeps_order():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 800)
    score = y + rng.normal(0, 0.6, 800)
    s, t = {"a": score[:400], "b": score[400:]}, {"a": y[:400], "b": y[400:]}
    start = mean_qwk(s, t, DEFAULT_CUTS)
    cuts, best = tune_cuts(s, t)
    assert best >= start - 1e-12
    assert np.all(np.diff(cuts) > 0)
    assert abs(best - mean_qwk(s, t, cuts)) < 1e-12


def test_tuning_repairs_a_shifted_score():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 5, 2000)
    score = y + 0.8 + rng.normal(0, 0.3, 2000)          # the scores are systematically 0.8 too high
    s, t = {"v": score}, {"v": y}
    default = mean_qwk(s, t, DEFAULT_CUTS)
    cuts, best = tune_cuts(s, t, span=1.0)
    assert best > default + 0.03


def test_mean_qwk_gives_every_set_the_same_weight():
    rng = np.random.default_rng(2)
    ya = rng.integers(0, 5, 1000); sa = ya + rng.normal(0, 0.5, 1000)
    yb = rng.integers(0, 5, 12);   sb = yb + rng.normal(0, 0.5, 12)
    qa = metrics_from_cm(confusion(ya, apply_cuts(sa)))[0]
    qb = metrics_from_cm(confusion(yb, apply_cuts(sb)))[0]
    got = mean_qwk({"a": sa, "b": sb}, {"a": ya, "b": yb}, DEFAULT_CUTS)
    assert abs(got - (qa + qb) / 2) < 1e-12


def test_bootstrap_identical_models_and_a_better_model():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 5, 1500)
    p0 = np.where(rng.random(1500) < 0.5, rng.integers(0, 5, 1500), y)
    obs, (dq, df, dr) = paired_bootstrap(y, p0, p0.copy(), n_boot=100)
    assert abs(obs[0]) < 1e-12 and np.allclose(dq, 0) and np.allclose(df, 0)
    p1 = np.where(rng.random(1500) < 0.2, rng.integers(0, 5, 1500), y)
    rows = bootstrap_rows(y, p0, p1, "r", "better", "ds", NAMES, n_boot=200)
    qwk_row = [r for r in rows if r["metric"] == "QWK"][0]
    assert qwk_row["ci_low"] > 0 and qwk_row["verdict"].startswith("REAL")
    assert len(rows) == 7                               # QWK, macro F1 and 5 recalls
    assert verdict_of(-0.1, 0.1).startswith("not clear") and verdict_of(-0.2, -0.1).startswith("REAL: lower")
