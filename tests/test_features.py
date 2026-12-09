import numpy as np
import pandas as pd

from quantcast.features import build
from quantcast.features.build import TARGET_COL, make_features, build_dataset, rsi


def make_prices(n=400, seed=0):
    idx = pd.bdate_range("2020-01-01", periods=n, name="Date")
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame({
        "Open": close, "High": close * 1.01, "Low": close * 0.99,
        "Close": close, "Volume": rng.integers(100_000, 1_000_000, n).astype(float),
    }, index=idx)


def test_features_have_no_lookahead():
    """Changing the FUTURE must not change any feature in the PAST."""
    df = make_prices()
    k = 250
    altered = df.copy()
    rng = np.random.default_rng(1)
    altered.iloc[k + 1:] = altered.iloc[k + 1:] * rng.uniform(0.5, 2.0, size=(len(df) - k - 1, 5))

    a = make_features(df).iloc[: k + 1]
    b = make_features(altered).iloc[: k + 1]
    pd.testing.assert_frame_equal(a, b)


def test_target_is_forward_log_return():
    df = make_prices()
    ds = build_dataset(df, "T.NS", horizon=5)
    t = ds.index[10]
    pos = df.index.get_loc(t)
    expected = np.log(df["Close"].iloc[pos + 5] / df["Close"].iloc[pos])
    assert np.isclose(ds.loc[t, TARGET_COL], expected)


def test_training_set_drops_unlabeled_tail_and_warmup():
    df = make_prices()
    ds = build_dataset(df, "T.NS", horizon=5)
    assert ds.index.max() == df.index[-6]          # last 5 rows have no label
    assert ds.index.min() > df.index[40]           # indicator warm-up removed
    assert not ds.drop(columns="ticker").isna().any().any()


def test_inference_keeps_latest_row():
    df = make_prices()
    ds = build_dataset(df, "T.NS", horizon=5, drop_unlabeled=False)
    assert ds.index.max() == df.index[-1]
    assert np.isnan(ds[TARGET_COL].iloc[-1])


def test_rsi_bounds():
    r = rsi(make_prices()["Close"]).dropna()
    assert ((r >= 0) & (r <= 100)).all()
