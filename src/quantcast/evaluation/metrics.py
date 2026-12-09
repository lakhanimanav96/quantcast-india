"""Metrics for probabilistic forecasts."""
from __future__ import annotations

import numpy as np
import pandas as pd


def qcol(q: float) -> str:
    return f"q{int(round(q * 100))}"


def pinball_loss(y: np.ndarray, q_pred: np.ndarray, quantiles) -> float:
    """Average quantile (pinball) loss. Lower is better.
    Penalises under-prediction by q and over-prediction by (1-q), so minimising
    it makes each column converge to the true q-th quantile."""
    q = np.asarray(quantiles)[None, :]
    diff = np.asarray(y)[:, None] - np.asarray(q_pred)
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def interval_coverage(y, lo, hi) -> float:
    """Fraction of true values that fall inside [lo, hi]."""
    y, lo, hi = map(np.asarray, (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi)))


def directional_accuracy(y, median_pred) -> float:
    y, m = np.asarray(y), np.asarray(median_pred)
    return float(np.mean(np.sign(y) == np.sign(m)))


def calibration(y, q_pred, quantiles) -> pd.Series:
    """Empirical share of outcomes below each predicted quantile.
    A calibrated model gives ~0.1 for q10, ~0.5 for q50, ~0.9 for q90."""
    y = np.asarray(y)[:, None]
    return pd.Series(np.mean(y <= np.asarray(q_pred), axis=0), index=[qcol(q) for q in quantiles])


def score_predictions(preds: pd.DataFrame, quantiles) -> dict:
    """preds needs columns: y, q10, q50, q90 (named via qcol)."""
    cols = [qcol(q) for q in quantiles]
    y, qp = preds["y"].to_numpy(), preds[cols].to_numpy()
    lo, hi = qp[:, 0], qp[:, -1]
    nominal = quantiles[-1] - quantiles[0]
    mid = qp[:, len(quantiles) // 2]
    return {
        "pinball": pinball_loss(y, qp, quantiles),
        "coverage": interval_coverage(y, lo, hi),
        "nominal_coverage": nominal,
        "coverage_gap": interval_coverage(y, lo, hi) - nominal,
        "avg_width": float(np.mean(hi - lo)),
        "dir_acc": directional_accuracy(y, mid),
        "up_rate": float(np.mean(y > 0)),   # accuracy of 'always predict up'
        "n": len(preds),
    }
