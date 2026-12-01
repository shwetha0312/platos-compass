"""Linear probes (L2 logistic & mass-mean), zero-shot cross-model transfer, and bootstrap CIs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.alignment import AlignmentMap


@dataclass
class LinearProbe:
    """Binary linear probe supporting L2 logistic regression and mass-mean directions."""

    kind: str  # "logistic" or "mass_mean"
    weight: np.ndarray  # [d] in raw activation space
    bias: float
    c_param: float | None = None

    def score(self, x: np.ndarray) -> np.ndarray:
        """Compute continuous linear scores (higher = class 1)."""
        x64 = np.asarray(x, dtype=np.float64)
        return x64 @ self.weight + self.bias


def fit_mass_mean_probe(x_train: np.ndarray, y_train: np.ndarray) -> LinearProbe:
    """Marks & Tegmark (2023) difference-in-means probe: w = mu_+ - mu_-."""
    x64 = np.asarray(x_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=int)
    pos = x64[y == 1]
    neg = x64[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("Both classes must be present to fit a mass-mean probe.")
    mu_pos = pos.mean(axis=0)
    mu_neg = neg.mean(axis=0)
    diff = mu_pos - mu_neg
    norm = float(np.linalg.norm(diff))
    w = diff / norm if norm > 1e-12 else diff
    midpoint = 0.5 * (mu_pos + mu_neg)
    bias = -float(midpoint @ w)
    return LinearProbe(kind="mass_mean", weight=w, bias=bias)


def fit_logistic_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_dev: np.ndarray | None = None,
    y_dev: np.ndarray | None = None,
    c_grid: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0),
) -> LinearProbe:
    """Fit StandardScaler + L2 LogisticRegression; fold scaler into raw-space (w, b)."""
    x_tr = np.asarray(x_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=int)

    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_dev_s = scaler.transform(np.asarray(x_dev, dtype=np.float64)) if x_dev is not None else None

    best_clf = None
    best_c = float(c_grid[0])
    best_auc = -1.0

    for c in c_grid:
        clf = LogisticRegression(C=float(c), max_iter=1000, solver="lbfgs")
        clf.fit(x_tr_s, y_tr)
        if x_dev_s is not None and y_dev is not None and len(np.unique(y_dev)) == 2:
            auc = float(roc_auc_score(y_dev, clf.decision_function(x_dev_s)))
        else:
            auc = float(roc_auc_score(y_tr, clf.decision_function(x_tr_s)))
        if auc > best_auc:
            best_auc = auc
            best_c = float(c)
            best_clf = clf

    assert best_clf is not None
    # Fold StandardScaler into raw-space linear parameters: w_raw = w_s / scale
    scale = np.where(scaler.scale_ > 1e-12, scaler.scale_, 1.0)
    w_s = best_clf.coef_[0]
    w_raw = w_s / scale
    b_raw = float(best_clf.intercept_[0] - np.dot(scaler.mean_ / scale, w_s))
    return LinearProbe(kind="logistic", weight=w_raw, bias=b_raw, c_param=best_c)


def transfer_probe_to_target(
    probe_a: LinearProbe,
    map_b_to_a: AlignmentMap,
) -> LinearProbe:
    """Exact algebraic pushback of Model A's probe into Model B's native coordinate space.

    Since h_hat_a = mu_dst + (h_b - mu_src) @ M_{B->A}, we have:
      h_hat_a @ w_a + b_a = h_b @ (M_{B->A} w_a) + [b_a + (mu_dst - mu_src @ M_{B->A}) @ w_a]

    Works identically for orthogonal, whitened, low-rank, and unequal-dimension maps
    without any matrix inversion.
    """
    w_b = map_b_to_a.matrix @ probe_a.weight
    shift = map_b_to_a.mu_dst - (map_b_to_a.mu_src @ map_b_to_a.matrix)
    b_b = float(probe_a.bias + np.dot(probe_a.weight, shift))
    return LinearProbe(
        kind=f"transferred_{probe_a.kind}",
        weight=w_b,
        bias=b_b,
        c_param=probe_a.c_param,
    )


def conservative_recall_at_fpr(
    y_true: np.ndarray,
    scores: np.ndarray,
    max_fpr: float = 0.05,
    calib_neg_scores: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Compute recall at a strict <= max_fpr threshold.

    Uses np.quantile(..., 1 - max_fpr, method='higher') with strict `score > threshold`.
    If calib_neg_scores is None, computes the conservative operating point on test negatives.
    Returns (recall, empirical_fpr, threshold).
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    neg_ref = (
        np.asarray(calib_neg_scores, dtype=np.float64)
        if calib_neg_scores is not None
        else s[y == 0]
    )
    if len(neg_ref) == 0 or np.sum(y == 1) == 0:
        return 0.0, 0.0, float("inf")

    threshold = float(np.quantile(neg_ref, 1.0 - max_fpr, method="higher"))
    preds = s > threshold
    recall = float(np.mean(preds[y == 1]))
    emp_fpr = float(np.mean(preds[y == 0])) if np.any(y == 0) else 0.0
    return recall, emp_fpr, threshold


def paired_bootstrap_auroc_diff(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    group_ids: Sequence[str] | None = None,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Group-clustered paired bootstrap for AUROC(scores_a) - AUROC(scores_b)."""
    y = np.asarray(y_true, dtype=int)
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)

    obs_a = float(roc_auc_score(y, sa))
    obs_b = float(roc_auc_score(y, sb))
    obs_diff = obs_a - obs_b

    if group_ids is None:
        groups = [np.array([i]) for i in range(len(y))]
    else:
        by_g: dict[str, list[int]] = {}
        for i, g in enumerate(group_ids):
            by_g.setdefault(g, []).append(i)
        groups = [np.array(idxs) for idxs in by_g.values()]

    rng = np.random.default_rng(seed)
    n_groups = len(groups)
    diffs: list[float] = []

    for _ in range(n_resamples):
        sampled = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([groups[g] for g in sampled])
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        diffs.append(float(roc_auc_score(yb, sa[idx]) - roc_auc_score(yb, sb[idx])))

    arr = np.asarray(diffs, dtype=np.float64)
    ci_low, ci_high = (
        (float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975)))
        if len(arr) > 0
        else (obs_diff, obs_diff)
    )
    return {
        "auroc_a": obs_a,
        "auroc_b": obs_b,
        "delta": obs_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def evaluate_probe_transfer(
    probe_a: LinearProbe,
    map_b_to_a: AlignmentMap,
    x_b_test: np.ndarray,
    y_b_test: np.ndarray,
    calib_scores_a_neg: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate a zero-shot transferred probe on Model B's test activations."""
    transferred = transfer_probe_to_target(probe_a, map_b_to_a)
    scores = transferred.score(x_b_test)
    auroc = float(roc_auc_score(y_b_test, scores))
    rec5, fpr5, _ = conservative_recall_at_fpr(
        y_b_test, scores, max_fpr=0.05, calib_neg_scores=calib_scores_a_neg
    )
    return {
        "auroc": auroc,
        "recall_at_5pct_fpr": rec5,
        "empirical_fpr": fpr5,
    }
