import numpy as np
import pandas as pd

from quantcast.evaluation.metrics import score_predictions
from quantcast.evaluation.walkforward import make_folds, run_walk_forward
from quantcast.features.build import TARGET_COL
from quantcast.models.baseline import HistoricalQuantiles
from quantcast.models.xgb_model import XGBQuantile

Q = (0.1, 0.5, 0.9)


def make_signal_panel(n=1800, seed=0):
    """Target genuinely depends on 'signal' (shifts the mean) and 'vol_20d' (scale)."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=n, name="Date")
    frames = []
    for t in ("A.NS", "B.NS", "C.NS"):
        vol = 0.01 * np.exp(0.5 * np.sin(np.arange(n) / 50))
        signal = rng.normal(0, 1, n)
        noise = rng.normal(0, 1, n)
        y = 0.01 * signal + noise * vol * np.sqrt(5)
        frames.append(pd.DataFrame({"ticker": t, "vol_20d": vol, "signal": signal,
                                    "junk": rng.normal(0, 1, n), TARGET_COL: y}, index=idx))
    return pd.concat(frames).sort_index()


def test_xgb_beats_baseline_when_signal_exists_and_is_calibrated():
    panel = make_signal_panel()
    feats = ["vol_20d", "signal", "junk"]
    folds = make_folds(panel.index, 500, 200, 5)[:4]
    res = {}
    for name, fac in {"hist": lambda: HistoricalQuantiles(Q),
                      "xgb": lambda: XGBQuantile(5, Q, vol_scaled=True, n_estimators=150)}.items():
        preds = run_walk_forward(panel, fac, feats, folds, Q)
        res[name] = score_predictions(preds, Q)
        assert abs(res[name]["coverage_gap"]) < 0.06
    assert res["xgb"]["pinball"] < res["hist"]["pinball"]


def test_predictions_are_ordered_quantiles():
    panel = make_signal_panel(900)
    m = XGBQuantile(5, Q, n_estimators=50).fit(panel[["vol_20d", "signal"]], panel[TARGET_COL])
    p = m.predict(panel[["vol_20d", "signal"]])
    assert p.shape == (len(panel), 3) and (np.diff(p, axis=1) >= 0).all()


def test_shap_is_additive_and_finds_the_real_feature():
    panel = make_signal_panel(1200)
    X = panel[["signal", "junk"]]
    m = XGBQuantile(5, Q, n_estimators=100).fit(X, panel[TARGET_COL])
    sv = m.shap_values(X, quantile=0.5)
    pred_median = m.predict(X)[:, 1]
    # SHAP additivity: sum of contributions + bias == raw model output
    raw_median = m.model_.predict(X)[:, 1]
    np.testing.assert_allclose(sv.sum(axis=1).to_numpy(), raw_median, rtol=1e-3, atol=1e-4)
    imp = sv.drop(columns="bias").abs().mean()
    assert imp["signal"] > imp["junk"]
