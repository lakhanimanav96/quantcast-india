import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quantcast.features.build import TARGET_COL, build_dataset
from quantcast.models.xgb_model import XGBQuantile
from quantcast.serving.app import create_app
from quantcast.serving.build_artifacts import build_artifacts
from quantcast.serving.service import ForecastService

Q, H = (0.1, 0.5, 0.9), 5


def make_raw(n=800, seed=0):
    idx = pd.bdate_range("2021-01-04", periods=n, name="Date")
    rng = np.random.default_rng(seed)
    vol = 0.012 * np.exp(0.5 * np.sin(np.arange(n) / 60))
    c = 100 * np.exp(np.cumsum(rng.normal(0.0003, 1, n) * vol))
    return pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c,
                         "Volume": rng.integers(100_000, 1_000_000, n).astype(float)}, index=idx)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("serving")
    raw, reports, art, art_bare = root / "raw", root / "reports", root / "art", root / "art_bare"
    raw.mkdir(); reports.mkdir()
    tickers = ["AAA.NS", "BBB.NS", "M&M.NS"]
    raws = {t: make_raw(seed=i) for i, t in enumerate(tickers)}
    for t, df in raws.items():
        df.to_parquet(raw / f"{t}.parquet")
    panel = pd.concat([build_dataset(df, t, H) for t, df in raws.items()]).sort_index()

    preds = panel[["ticker", TARGET_COL]].rename(columns={TARGET_COL: "y"}).tail(300).assign(
        q10=-0.03, q50=0.0, q90=0.03, fold=0)
    preds.to_parquet(root / "preds.parquet")
    pd.DataFrame({"pinball": [0.01], "skill_vs_hist": [0.018], "coverage": [0.8], "n": [100]},
                 index=pd.Index(["xgb_vol_scaled"], name="model")).to_csv(reports / "model_comparison.csv")
    pd.DataFrame({"skill_%": [1.0]}, index=pd.Index(["xgb_raw"], name="model")).to_csv(reports / "significance.csv")
    pd.DataFrame({"sharpe": [0.5]}, index=pd.Index(["bench"], name="label")).to_csv(reports / "backtest_summary.csv")
    pd.DataFrame({"bench": [1.0, 1.01]}, index=pd.Index(["2025-01-01", "2025-01-08"], name="date")).to_csv(reports / "backtest_equity.csv")

    meta = build_artifacts(panel, raw, art, H, Q, reports_dir=reports, preds_path=root / "preds.parquet")
    build_artifacts(panel, raw, art_bare, H, Q)                      # no reports, no preds
    return {"art": art, "bare": art_bare, "meta": meta, "raws": raws, "panel": panel}


@pytest.fixture(scope="module")
def client(env):
    return TestClient(create_app(env["art"]))


def test_artifacts_are_complete(env):
    names = {p.name for p in env["art"].iterdir()}
    assert {"xgb_final.json", "prices.parquet", "preds_recent.parquet", "meta.json",
            "model_comparison.csv", "backtest_equity.csv"} <= names
    assert env["meta"]["horizon"] == H and env["meta"]["n_tickers"] == 3
    assert env["meta"]["walk_forward"]["skill_vs_hist"] == pytest.approx(0.018)


def test_saved_model_reproduces_predictions(env):
    X = env["panel"][env["meta"]["feature_cols"]].tail(50)
    fresh = XGBQuantile(H, Q, vol_scaled=True).fit(env["panel"][env["meta"]["feature_cols"]], env["panel"][TARGET_COL])
    loaded = XGBQuantile.load(env["art"] / "xgb_final.json", H, Q, vol_scaled=True)
    np.testing.assert_allclose(fresh.predict(X), loaded.predict(X), rtol=1e-5, atol=1e-6)


def test_health_and_meta(client):
    assert client.get("/health").json() == {"status": "ok", "tickers": 3}
    m = client.get("/meta").json()
    assert m["model"] == "xgb_vol_scaled" and "not investment advice" in m["disclaimer"].lower()


def test_forecast_is_well_formed(client):
    r = client.get("/forecast/aaa")                         # lower-case, no suffix: normalised
    assert r.status_code == 200
    f = r.json()
    q = f["return_quantiles"]
    assert f["ticker"] == "AAA.NS" and f["horizon_days"] == 5
    assert q["q10"] <= q["q50"] <= q["q90"]
    for k in q:                                             # price = last close * (1 + simple return)
        assert f["price_quantiles"][k] == pytest.approx(f["last_close"] * (1 + q[k]), rel=1e-6)
    assert f["predicted_risk"] > 0 and f["risk_vs_typical"] > 0
    assert len(f["history"]) == 120 and 0 < len(f["band_history"]) <= 60
    assert {"date", "q10", "q50", "q90", "realized"} <= set(f["band_history"][0])


def test_served_forecast_matches_research_pipeline(env, client):
    """Train/serve consistency: serving must reproduce what the research code computes."""
    df = env["raws"]["BBB.NS"]
    row = build_dataset(df, "BBB.NS", H, drop_unlabeled=False).iloc[[-1]]
    model = XGBQuantile.load(env["art"] / "xgb_final.json", H, Q, vol_scaled=True)
    expected = np.expm1(model.predict(row[env["meta"]["feature_cols"]])[0])
    got = client.get("/forecast/BBB.NS").json()["return_quantiles"]
    np.testing.assert_allclose([got["q10"], got["q50"], got["q90"]], expected, rtol=1e-6)


def test_unknown_ticker_is_404(client):
    assert client.get("/forecast/NOPE").status_code == 404
    assert client.get("/explain/NOPE").status_code == 404


def test_special_characters_in_ticker(client):
    assert client.get("/forecast/M%26M.NS").status_code == 200      # "M&M" must be URL-encoded


def test_tickers_table(client):
    rows = client.get("/tickers").json()["forecasts"]
    assert len(rows) == 3 and all(r["q10"] <= r["q50"] <= r["q90"] for r in rows)


def test_explanation_adds_up_to_the_forecast(env, client):
    svc = ForecastService(env["art"])
    e = svc.explain("AAA.NS", top=100)
    f = svc.forecast("AAA.NS")
    # SHAP additivity (in return units): base + sum of contributions = median log-return forecast
    total = e["base_value"] + sum(x["contribution"] for x in e["features"])
    assert total == pytest.approx(np.log1p(f["return_quantiles"]["q50"]), abs=1e-4)
    api = client.get("/explain/AAA.NS").json()
    assert len(api["features"]) == 8
    mags = [abs(x["contribution"]) for x in api["features"]]
    assert mags == sorted(mags, reverse=True)


def test_reports_endpoints(client):
    b = client.get("/backtest").json()
    assert set(b) == {"summary", "equity"} and b["equity"]["series"]["bench"] == [1.0, 1.01]
    assert client.get("/metrics").json()["model_comparison"][0]["model"] == "xgb_vol_scaled"


def test_missing_reports_give_clear_404(env):
    c = TestClient(create_app(env["bare"]))
    assert c.get("/backtest").status_code == 404 and c.get("/metrics").status_code == 404
    assert c.get("/forecast/AAA.NS").json()["band_history"] == []      # still works without extras


def test_cors_allows_the_dashboard_origin(client):
    r = client.get("/health", headers={"Origin": "https://example.github.io"})
    assert r.headers.get("access-control-allow-origin") == "*"


def test_refresh_prices_updates_dates_and_never_drops_a_ticker(env, tmp_path):
    import shutil
    from quantcast.serving.build_artifacts import refresh_prices
    art = tmp_path / "art"
    shutil.copytree(env["art"], art)
    before = ForecastService(art).forecast("AAA.NS")["as_of"]

    newraw = tmp_path / "raw"; newraw.mkdir()
    make_raw(n=810, seed=0).to_parquet(newraw / "AAA.NS.parquet")      # only ONE ticker re-downloaded
    meta = refresh_prices(newraw, art)

    svc = ForecastService(art)
    assert svc.tickers() == ["AAA.NS", "BBB.NS", "M&M.NS"]             # others kept their old snapshot
    assert svc.forecast("AAA.NS")["as_of"] > before
    assert meta["price_data_through"] >= svc.forecast("AAA.NS")["as_of"] and "refreshed" in meta
