"""Statistics helpers: metrics from a confusion matrix, and the paired bootstrap. Numpy only. Owner: Aiman."""
import numpy as np


def confusion(y, p, k=5):
    """Confusion matrix: rows = true grade, columns = predicted grade."""
    y, p = np.asarray(y, dtype=np.int64), np.asarray(p, dtype=np.int64)
    return np.bincount(y * k + p, minlength=k * k).reshape(k, k)


def metrics_from_cm(cm):
    """(QWK, macro F1, recall per grade) from a confusion matrix.
    Same definitions as scikit-learn: quadratic weighted kappa, and macro F1 with zero for an absent grade."""
    cm = cm.astype(np.float64)
    k, n = cm.shape[0], cm.sum()
    i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    w = (i - j) ** 2 / (k - 1) ** 2
    expected = np.outer(cm.sum(1), cm.sum(0)) / n
    qwk = 1 - (w * cm).sum() / (w * expected).sum()
    tp, row, col = np.diag(cm), cm.sum(1), cm.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(row > 0, tp / row, np.nan)
        precision = np.where(col > 0, tp / col, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    return qwk, np.nanmean(f1), recall


def paired_bootstrap(y, p_ref, p_new, n_boot=1000, seed=0, k=5):
    """Difference (new - reference) in QWK, macro F1 and recall per grade.
    Returns the observed difference and the bootstrapped differences. Both models are scored on the SAME
    resampled images, so the comparison is paired."""
    y, p_ref, p_new = (np.asarray(a, dtype=np.int64) for a in (y, p_ref, p_new))
    q0, f0, r0 = metrics_from_cm(confusion(y, p_ref, k))
    q1, f1, r1 = metrics_from_cm(confusion(y, p_new, k))
    obs = (q1 - q0, f1 - f0, r1 - r0)
    rng = np.random.default_rng(seed)
    d_qwk, d_f1, d_rec = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yb = y[idx]
        qb, fb, rb = metrics_from_cm(confusion(yb, p_ref[idx], k))
        qn, fn, rn = metrics_from_cm(confusion(yb, p_new[idx], k))
        d_qwk.append(qn - qb); d_f1.append(fn - fb); d_rec.append(rn - rb)
    return obs, (np.array(d_qwk), np.array(d_f1), np.array(d_rec))


def verdict_of(lo, hi):
    """Plain-words reading of a 95% interval of a difference."""
    if lo > 0:
        return "REAL: higher"
    if hi < 0:
        return "REAL: lower"
    return "not clear (could be luck)"


def bootstrap_rows(y, p_ref, p_new, run, method, ds, class_names, n_boot=1000):
    """One table row per metric: QWK, macro F1 and recall of every grade, with the 95% interval and a verdict."""
    obs, (d_qwk, d_f1, d_rec) = paired_bootstrap(y, p_ref, p_new, n_boot=n_boot, k=len(class_names))
    rows = []

    def add(metric, observed, d):
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        rows.append(dict(run=run, method=method, test_set=ds, metric=metric, diff=float(observed),
                         ci_low=float(lo), ci_high=float(hi), verdict=verdict_of(lo, hi)))

    add("QWK", obs[0], d_qwk)
    add("macro F1", obs[1], d_f1)
    for c, name in enumerate(class_names):
        add(f"recall {c} {name}", obs[2][c], d_rec[:, c])
    return rows
