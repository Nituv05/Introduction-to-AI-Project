"""Metrics, significance tests and the model-vs-human confusion analysis (RQ3).

Everything works on plain numpy arrays of integer labels so it can be used
both inside training and on saved ``predictions.npz`` files.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy import stats


# ---------------------------------------------------------------- classification

def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Counts ``cm[i, j]`` = number of samples with true class i predicted as j."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def per_class_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """F1 = 2TP / (2TP + FP + FN) per class; 0 when the class never occurs or is predicted."""
    cm = confusion_matrix(y_true, y_pred, num_classes)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """Unweighted mean of per-class F1. Rare classes (contempt, disgust) count fully,
    which is why we report it next to accuracy on the imbalanced FERPlus."""
    return float(per_class_f1(y_true, y_pred, num_classes).mean())


def summarize(y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str]) -> dict:
    """Headline metrics as a JSON-serialisable dict."""
    k = len(class_names)
    f1 = per_class_f1(y_true, y_pred, k)
    present = np.unique(np.asarray(y_true))
    return {
        "n": int(len(y_true)),
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": float(f1.mean()),
        # External sets (RAF-DB, JAFFE) have no "contempt"; average only over classes that occur.
        "macro_f1_present": float(f1[present].mean()) if len(present) else float("nan"),
        "per_class_f1": {name: float(v) for name, v in zip(class_names, f1)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, k).tolist(),
    }


# ---------------------------------------------------------------- significance

def mcnemar(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """McNemar's test: do models A and B make errors on different samples?

    Uses the exact binomial test when fewer than 25 samples are discordant,
    otherwise the chi-squared approximation with continuity correction.
    """
    y_true = np.asarray(y_true)
    a_ok = np.asarray(pred_a) == y_true
    b_ok = np.asarray(pred_b) == y_true
    b = int(np.sum(a_ok & ~b_ok))  # A right, B wrong
    c = int(np.sum(~a_ok & b_ok))  # A wrong, B right
    n = b + c
    if n == 0:
        return {"a_only_correct": b, "b_only_correct": c, "statistic": 0.0, "p_value": 1.0}
    if n < 25:
        p = stats.binomtest(b, n, 0.5).pvalue
        stat = float(min(b, c))
    else:
        stat = (abs(b - c) - 1) ** 2 / n
        p = stats.chi2.sf(stat, df=1)
    return {"a_only_correct": b, "b_only_correct": c, "statistic": float(stat), "p_value": float(p)}


def paired_bootstrap(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float] = accuracy,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Bootstrap the difference ``metric(A) - metric(B)`` over resampled test sets.

    Returns the observed difference, a (1 - alpha) percentile CI, and a
    two-sided p-value for "no difference".
    """
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    observed = metric(y_true, pred_a) - metric(y_true, pred_b)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas[i] = metric(y_true[idx], pred_a[idx]) - metric(y_true[idx], pred_b[idx])
    lo, hi = np.quantile(deltas, [alpha / 2, 1 - alpha / 2])
    p = 2 * min(np.mean(deltas <= 0), np.mean(deltas >= 0))
    return {"delta": float(observed), "ci_low": float(lo), "ci_high": float(hi), "p_value": float(min(1.0, p))}


# ---------------------------------------------------------------- RQ3: model vs human

def row_normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    totals = matrix.sum(axis=1, keepdims=True)
    return np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals > 0)


def human_confusion(votes: np.ndarray, labels: np.ndarray, num_classes: int) -> np.ndarray:
    """Average annotator vote distribution per (majority) label.

    ``H[i, j]`` is the mean share of votes for emotion j among images whose
    final label is i. Off-diagonal mass is how often *people* "confuse" i
    with j, directly comparable to the model's row-normalised confusion matrix.
    """
    dist = row_normalize(votes)
    labels = np.asarray(labels)
    out = np.zeros((num_classes, num_classes))
    for i in range(num_classes):
        mask = labels == i
        if mask.any():
            out[i] = dist[mask].mean(axis=0)
    return out


def confusion_similarity(model_cm: np.ndarray, human_cm: np.ndarray) -> dict:
    """Spearman correlation between off-diagonal entries of two row-normalised
    confusion matrices: do the model's mistakes rank like human disagreements?"""
    a, b = row_normalize(model_cm), row_normalize(human_cm)
    off = ~np.eye(a.shape[0], dtype=bool)
    rho, p = stats.spearmanr(a[off], b[off])
    return {"spearman_rho": float(rho), "p_value": float(p), "n_pairs": int(off.sum())}


def accuracy_by_agreement(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    agreement: np.ndarray,
    bins: Sequence[float] = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0001),
) -> list[dict]:
    """Accuracy within bins of annotator agreement (share of the top emotion).

    Hypothesis for RQ3: models are most accurate where humans agree.
    """
    y_true, y_pred, agreement = map(np.asarray, (y_true, y_pred, agreement))
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (agreement >= lo) & (agreement < hi)
        rows.append({
            "agreement_low": float(lo),
            "agreement_high": float(min(hi, 1.0)),
            "n": int(mask.sum()),
            "accuracy": accuracy(y_true[mask], y_pred[mask]) if mask.any() else float("nan"),
        })
    return rows
