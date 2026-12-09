import numpy as np
import pandas as pd

from quantcast.features.build import TARGET_COL
from quantcast.features.sequences import make_sequences


def make_panel(n=60):
    idx = pd.bdate_range("2020-01-01", periods=n, name="Date")
    frames = []
    for k, t in enumerate(["A.NS", "B.NS"]):
        base = 1000.0 * k                       # ticker B values are always >= 1000
        frames.append(pd.DataFrame({
            "ticker": t, "f1": base + np.arange(n, dtype=float), "f2": base - np.arange(n, dtype=float),
            "vol_20d": 0.01, TARGET_COL: np.arange(n) / 1000.0}, index=idx))
    return pd.concat(frames).sort_index()


def test_window_content_and_counts():
    panel, L = make_panel(), 5
    data = make_sequences(panel, ["f1", "f2"], L)
    assert len(data) == 2 * (60 - L + 1)
    # first sample of ticker A: rows 0..4 of f1
    first_a = np.where((data.meta["ticker"] == "A.NS").to_numpy())[0][0]
    np.testing.assert_array_equal(data.batch(np.array([first_a]))[0, :, 0], np.arange(5))
    # label belongs to the window's LAST day
    assert np.isclose(data.y[first_a], 4 / 1000.0)


def test_windows_never_mix_tickers():
    data = make_sequences(make_panel(), ["f1", "f2"], 8)
    X = data.batch(np.arange(len(data)))
    is_b = (data.meta["ticker"] == "B.NS").to_numpy()
    assert (X[is_b, :, 0] >= 1000).all() and (X[~is_b, :, 0] < 1000).all()


def test_sequences_have_no_lookahead():
    """Changing rows AFTER a cutoff date must not change windows ending on/before it."""
    panel, L = make_panel(), 5
    cutoff = panel.index.unique()[40]
    altered = panel.copy()
    altered.loc[altered.index > cutoff, ["f1", "f2"]] *= -7.0

    a, b = make_sequences(panel, ["f1", "f2"], L), make_sequences(altered, ["f1", "f2"], L)
    keep = np.where((a.meta["Date"] <= cutoff).to_numpy())[0]
    np.testing.assert_array_equal(a.batch(keep), b.batch(keep))
