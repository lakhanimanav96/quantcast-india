import numpy as np
import pandas as pd

from quantcast.evaluation.metrics import score_predictions
from quantcast.evaluation.walkforward import make_folds, run_walk_forward
from quantcast.evaluation.walkforward_seq import run_walk_forward_seq
from quantcast.features.build import TARGET_COL
from quantcast.features.sequences import make_sequences
from quantcast.models.baseline import HistoricalQuantiles
from quantcast.models.lstm_model import make_lstm

Q = (0.1, 0.5, 0.9)
CFG = dict(hidden=16, epochs=10, patience=3, epoch_frac=0.5, batch_size=256, lr=3e-3)


def make_signal_panel(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=n, name="Date")
    frames = []
    for t in ("A.NS", "B.NS", "C.NS"):
        vol = 0.01 * np.exp(0.5 * np.sin(np.arange(n) / 50))
        signal = rng.normal(0, 1, n)
        y = 0.012 * signal + rng.normal(0, 1, n) * vol * np.sqrt(5)
        frames.append(pd.DataFrame({"ticker": t, "vol_20d": vol, "signal": signal,
                                    "junk": rng.normal(0, 1, n), TARGET_COL: y}, index=idx))
    return pd.concat(frames).sort_index()


def test_lstm_learns_signal_and_is_calibrated():
    panel, feats = make_signal_panel(), ["vol_20d", "signal", "junk"]
    folds = make_folds(panel.index, 600, 250, 5)[:2]
    data = make_sequences(panel, feats, 10)

    preds = run_walk_forward_seq(data, lambda: make_lstm(5, Q, **CFG), folds, Q)
    base = run_walk_forward(panel, lambda: HistoricalQuantiles(Q), feats, folds, Q)

    s_lstm, s_base = score_predictions(preds, Q), score_predictions(base, Q)
    assert np.isfinite(preds[["q10", "q50", "q90"]].to_numpy()).all()
    assert (np.diff(preds[["q10", "q50", "q90"]].to_numpy(), axis=1) >= 0).all()
    assert abs(s_lstm["coverage_gap"]) < 0.08
    assert s_lstm["pinball"] < s_base["pinball"]          # a real signal exists
    assert len(preds) == len(base)                         # same test rows as the other models


def test_validation_block_is_after_fit_block_with_purge_gap():
    panel, feats = make_signal_panel(), ["vol_20d", "signal", "junk"]
    data = make_sequences(panel, feats, 10)
    dates = data.meta["Date"].to_numpy()
    train_idx = np.where(dates <= np.datetime64(panel.index.unique()[800]))[0]
    m = make_lstm(5, Q, **CFG).fit(data, train_idx)
    last_fit, val_start = m.split_info_
    all_dates = pd.DatetimeIndex(sorted(set(dates)))
    gap = all_dates.get_loc(pd.Timestamp(val_start)) - all_dates.get_loc(pd.Timestamp(last_fit))
    assert gap > 5                                          # label windows cannot overlap
