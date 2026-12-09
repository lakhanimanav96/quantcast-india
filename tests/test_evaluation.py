import numpy as np
import pandas as pd
import pytest

from quantcast.evaluation.metrics import (
    calibration, directional_accuracy, interval_coverage, pinball_loss, score_predictions)
from quantcast.evaluation.walkforward import make_folds, run_walk_forward
from quantcast.features.build import TARGET_COL
from quantcast.models.baseline import HistoricalQuantiles, VolScaledQuantiles

Q = (0.1, 0.5, 0.9)


# ---------------- metrics ----------------
def test_pinball_known_value():
    # y=1, pred=0 for q=0.9 -> loss = 0.9 * (1-0) = 0.9 ; for q=0.1 -> 0.1
    assert np.isclose(pinball_loss(np.array([1.0]), np.array([[0.0]]), [0.9]), 0.9)
    assert np.isclose(pinball_loss(np.array([1.0]), np.array([[0.0]]), [0.1]), 0.1)
    # perfect prediction -> zero loss
    assert pinball_loss(np.array([2.0]), np.array([[2.0, 2.0, 2.0]]), Q) == 0


def test_coverage_and_direction():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    assert interval_coverage(y, y - 0.5, y + 0.5) == 1.0
    assert interval_coverage(y, y + 0.5, y + 1.0) == 0.0
    assert directional_accuracy(np.array([1, -1, 1]), np.array([2, -2, -1])) == pytest.approx(2 / 3)


# ---------------- walk-forward splits ----------------
def test_folds_have_no_overlap_and_respect_purge():
    dates = pd.bdate_range("2015-01-01", periods=2000)
    h = 5
    folds = make_folds(dates, min_train_days=500, test_days=100, horizon=h)
    assert len(folds) > 5
    pos = {d: i for i, d in enumerate(dates)}
    for f in folds:
        # train strictly before test, with at least `h` days between them
        assert pos[f.test_start] - pos[f.train_end] > h
        assert f.train_end < f.test_start
    # test windows are contiguous and never overlap each other
    for a, b in zip(folds, folds[1:]):
        assert pos[b.test_start] == pos[a.test_end] + 1
    # training window expands
    sizes = [pos[f.train_end] for f in folds]
    assert sizes == sorted(sizes)


# ---------------- models + runner ----------------
def make_panel(n_days=1800, tickers=("A.NS", "B.NS"), seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=n_days, name="Date")
    frames = []
    for t in tickers:
        vol = 0.01 * np.exp(0.5 * np.sin(np.arange(n_days) / 60))   # slowly varying vol
        y = rng.normal(0, 1, n_days) * vol * np.sqrt(5)
        frames.append(pd.DataFrame({"ticker": t, "vol_20d": vol, "ret_1d": rng.normal(0, .01, n_days),
                                    TARGET_COL: y}, index=idx))
    return pd.concat(frames).sort_index()


def test_baselines_are_calibrated_and_ordered():
    panel = make_panel()
    feats = ["vol_20d", "ret_1d"]
    folds = make_folds(panel.index, 500, 150, 5)
    scores = {}
    for name, fac in {"hist": lambda: HistoricalQuantiles(Q), "vol": lambda: VolScaledQuantiles(5, Q)}.items():
        preds = run_walk_forward(panel, fac, feats, folds, Q)
        assert len(preds) > 0 and preds["q10"].le(preds["q50"]).all() and preds["q50"].le(preds["q90"]).all()
        scores[name] = score_predictions(preds, Q)
        assert abs(scores[name]["coverage_gap"]) < 0.05        # ~80% coverage
    # data has volatility clustering, so the vol-scaled baseline must score better
    assert scores["vol"]["pinball"] < scores["hist"]["pinball"]


def test_walk_forward_uses_only_past_data():
    panel = make_panel()
    seen = {}

    class Spy(HistoricalQuantiles):
        def fit(self, X, y):
            seen["max_train"] = X.index.max()
            return super().fit(X, y)

    folds = make_folds(panel.index, 500, 150, 5)
    preds = run_walk_forward(panel, lambda: Spy(Q), ["vol_20d"], folds[:1], Q)
    assert seen["max_train"] < preds.index.min()
