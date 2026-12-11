"""Forecast service: loads artifacts once, answers questions about them.

The latest forecast is computed from the price snapshot with the SAME feature code
used in research (features.build), so serving cannot drift from training.
All returns in API responses are simple returns (0.01 = +1%), not log-returns.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from quantcast.features.build import build_dataset
from quantcast.models.xgb_model import XGBQuantile

Z90 = NormalDist().inv_cdf(0.9)


def _f(x) -> float:
    return float(x)


class ForecastService:
    def __init__(self, art_dir: str | Path):
        self.dir = Path(art_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.q = tuple(self.meta["quantiles"])
        self.h = int(self.meta["horizon"])
        self.cols = self.meta["feature_cols"]
        self.model = XGBQuantile.load(self.dir / "xgb_final.json", self.h, self.q, vol_scaled=True)

        px = pd.read_parquet(self.dir / "prices.parquet")
        self.prices = {t: g.drop(columns="ticker").sort_index() for t, g in px.groupby("ticker")}

        bands = self.dir / "preds_recent.parquet"
        self.bands = pd.read_parquet(bands) if bands.exists() else None
        self.reports = {p.stem: pd.read_csv(p, index_col=0) for p in self.dir.glob("*.csv")}
        self._cache: dict[str, dict] = {}

    # ---------------------------------------------------------------- helpers
    def normalize(self, ticker: str) -> str:
        t = ticker.strip().upper()
        t = t if "." in t else f"{t}.NS"
        if t not in self.prices:
            raise KeyError(ticker)
        return t

    def tickers(self) -> list[str]:
        return sorted(self.prices)

    def _latest_row(self, t: str):
        df = self.prices[t]
        ds = build_dataset(df, t, self.h, drop_unlabeled=False)
        row = ds.iloc[[-1]]
        return row[self.cols], float(df["Close"].loc[row.index[0]]), row.index[0], df

    def _band_sigma(self, t: str) -> pd.Series | None:
        if self.bands is None:
            return None
        b = self.bands[self.bands["ticker"] == t]
        return None if b.empty else (b["q90"] - b["q10"]) / (2 * Z90)

    # --------------------------------------------------------------- forecast
    def forecast(self, ticker: str) -> dict:
        t = self.normalize(ticker)
        if t in self._cache:
            return self._cache[t]
        X, last_close, as_of, df = self._latest_row(t)
        lq = self.model.predict(X)[0]                       # log-return quantiles
        names = [f"q{int(round(q * 100))}" for q in self.q]
        ret = {n: _f(np.expm1(v)) for n, v in zip(names, lq)}
        price = {n: _f(last_close * np.exp(v)) for n, v in zip(names, lq)}
        sigma = _f((lq[-1] - lq[0]) / (2 * Z90))

        hist_sigma = self._band_sigma(t)
        ratio = _f(sigma / hist_sigma.median()) if hist_sigma is not None and len(hist_sigma) else None

        hist = df["Close"].tail(120)
        band_hist = []
        if self.bands is not None:
            b = self.bands[self.bands["ticker"] == t].sort_index().tail(60)
            band_hist = [{"date": d.date().isoformat(), "q10": _f(np.expm1(r.q10)), "q50": _f(np.expm1(r.q50)),
                          "q90": _f(np.expm1(r.q90)), "realized": _f(np.expm1(r.y))} for d, r in b.iterrows()]

        out = {
            "ticker": t, "as_of": as_of.date().isoformat(), "horizon_days": self.h,
            "last_close": last_close, "interval": f"{names[0]}-{names[-1]}",
            "interval_nominal_coverage": round(self.q[-1] - self.q[0], 2),
            "return_quantiles": ret, "price_quantiles": price,
            "predicted_risk": sigma, "risk_vs_typical": ratio,
            "history": [{"date": d.date().isoformat(), "close": _f(v)} for d, v in hist.items()],
            "band_history": band_hist,
        }
        self._cache[t] = out
        return out

    def forecast_table(self) -> list[dict]:
        rows = []
        for t in self.tickers():
            f = self.forecast(t)
            rows.append({"ticker": t, "as_of": f["as_of"], "last_close": f["last_close"],
                         "q10": f["return_quantiles"]["q10"], "q50": f["return_quantiles"]["q50"],
                         "q90": f["return_quantiles"]["q90"], "predicted_risk": f["predicted_risk"],
                         "risk_vs_typical": f["risk_vs_typical"]})
        return rows

    # ---------------------------------------------------------------- explain
    def explain(self, ticker: str, top: int = 8) -> dict:
        t = self.normalize(ticker)
        X, _, as_of, _ = self._latest_row(t)
        sv = self.model.shap_values(X, quantile=0.5).iloc[0]
        scale = float(X["vol_20d"].iloc[0] * np.sqrt(self.h))      # model works in volatility units
        contrib = (sv.drop("bias") * scale).sort_values(key=np.abs, ascending=False)
        base = float(sv["bias"] * scale)
        return {
            "ticker": t, "as_of": as_of.date().isoformat(), "quantile": "q50",
            "units": "contribution to the median 5-day LOG-return forecast",
            "base_value": base, "prediction": base + float(contrib.sum()),
            "features": [{"feature": f, "value": float(X[f].iloc[0]), "contribution": float(c),
                          "effect": "raises forecast" if c > 0 else "lowers forecast"}
                         for f, c in contrib.head(top).items()],
            "note": "Shows what the model used, not what causes returns. Correlated features share credit.",
        }

    # ---------------------------------------------------------------- reports
    def table(self, name: str) -> list[dict] | None:
        df = self.reports.get(name)
        return None if df is None else df.reset_index().to_dict(orient="records")

    def backtest(self) -> dict | None:
        eq, summ = self.reports.get("backtest_equity"), self.reports.get("backtest_summary")
        if eq is None or summ is None:
            return None
        return {"summary": summ.reset_index().to_dict(orient="records"),
                "equity": {"dates": [str(d)[:10] for d in eq.index],
                           "series": {c: [float(v) for v in eq[c]] for c in eq.columns}}}
