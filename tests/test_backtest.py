import numpy as np
import pandas as pd

from quantcast.evaluation.backtest import (
    exposure_reference, perf_metrics, rebalance_dates, run_backtest, sharpe_diff_ci, sigma_hat)


def make_preds(n_days=400, n_stocks=3, width=0.04, y=0.0, seed=0, width_fn=None):
    idx = pd.bdate_range("2020-01-01", periods=n_days, name="Date")
    rng = np.random.default_rng(seed)
    frames = []
    for k in range(n_stocks):
        w = np.full(n_days, width) if width_fn is None else width_fn(n_days)
        yy = y if np.isscalar(y) else y
        frames.append(pd.DataFrame({
            "ticker": f"S{k}", "y": np.full(n_days, yy) if np.isscalar(yy) else yy,
            "q10": -w, "q50": 0.0, "q90": w, "fold": 0}, index=idx))
    return pd.concat(frames).sort_index()


def test_rebalance_dates_do_not_overlap():
    p = make_preds()
    d = rebalance_dates(p.index, 5, 0)
    gaps = np.diff(pd.DatetimeIndex(sorted(p.index.unique())).get_indexer(d))
    assert (gaps >= 5).all()


def test_equal_weight_with_zero_returns_only_pays_entry_cost():
    p = make_preds(y=0.0)
    bt = run_backtest(p, "equal", cost_rt=0.0005)
    assert np.allclose(bt["exposure"], 1.0)
    assert np.isclose(bt["turnover"].iloc[0], 1.0)            # buying the initial basket
    assert np.allclose(bt["turnover"].iloc[1:], 0.0)          # nothing to trade afterwards
    assert np.isclose(bt["cost"].iloc[0], 0.0005 / 2)
    assert (bt["net"].iloc[1:] == 0).all()


def test_higher_cost_lowers_net_return():
    p = make_preds(y=0.01)
    lo = run_backtest(p, "equal", 0.0005)["net"].sum()
    hi = run_backtest(p, "equal", 0.005)["net"].sum()
    assert hi < lo


def test_risk_sizing_cuts_exposure_when_predicted_risk_rises():
    ramp = lambda n: np.where(np.arange(n) < 200, 0.04, 0.12)           # risk triples at day 200
    p = make_preds(width_fn=ramp)
    bt = run_backtest(p, "risk", 0.0)
    early, late = bt.loc[bt.index < p.index.unique()[200], "exposure"], bt.loc[bt.index >= p.index.unique()[250], "exposure"]
    assert np.allclose(early.iloc[3:], 1.0)                              # normal risk -> fully invested
    assert late.max() < 1.0 and late.iloc[-1] < 0.9                      # high risk -> reduced


def test_sizing_uses_no_future_information():
    ramp = lambda n: np.where(np.arange(n) < 300, 0.04, 0.12)
    p1 = make_preds(width_fn=ramp)
    p2 = p1.copy()
    cut = p1.index.unique()[250]
    later = p2.index > cut
    p2.loc[later, "q10"], p2.loc[later, "q90"] = -0.5, 0.5               # wildly different future forecasts
    a, b = run_backtest(p1, "risk", 0.0), run_backtest(p2, "risk", 0.0)
    pd.testing.assert_series_equal(a.loc[a.index <= cut, "exposure"], b.loc[b.index <= cut, "exposure"])


def test_perf_metrics_known_drawdown():
    df = pd.DataFrame({"net": [0.10, -0.20, 0.05], "exposure": 1.0, "turnover": 0.0, "cost": 0.0})
    m = perf_metrics(df)
    assert np.isclose(m["max_drawdown"], 0.88 / 1.10 - 1)


def test_sharpe_diff_ci_behaves():
    rng = np.random.default_rng(0)
    a = rng.normal(0.004, 0.02, 500)
    d0, lo0, hi0 = sharpe_diff_ci(a, a, 50.4)
    assert abs(d0) < 1e-9 and lo0 <= 0 <= hi0
    b = a - 0.006                                                          # clearly worse
    d, lo, hi = sharpe_diff_ci(a, b, 50.4)
    assert lo > 0
