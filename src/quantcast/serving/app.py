"""FastAPI application.

Run locally:   uvicorn quantcast.serving.app:create_app --factory --port 8000
Interactive docs:  http://localhost:8000/docs
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from quantcast.config import PROJECT_ROOT
from quantcast.serving.service import ForecastService

DISCLAIMER = "Educational research project. Not investment advice."


def create_app(art_dir: str | Path | None = None) -> FastAPI:
    art = Path(art_dir or os.environ.get("QUANTCAST_ARTIFACTS", PROJECT_ROOT / "artifacts"))
    svc = ForecastService(art)

    app = FastAPI(
        title="QuantCast India API", version=svc.meta.get("version", "0.1.0"),
        description="Probabilistic 5-day return forecasts for NIFTY 50 stocks. " + DISCLAIMER,
    )
    # The dashboard is hosted on a different origin (static hosting), and we only expose GET.
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])
    app.state.service = svc

    def guard(fn, ticker: str):
        try:
            return fn(ticker)
        except KeyError:
            raise HTTPException(404, f"Unknown ticker '{ticker}'. See /tickers for valid symbols.")

    @app.get("/health")
    def health():
        return {"status": "ok", "tickers": len(svc.tickers())}

    @app.get("/meta")
    def meta():
        return {**svc.meta, "disclaimer": DISCLAIMER}

    @app.get("/tickers")
    def tickers():
        """Latest forecast for every stock (10th / 50th / 90th percentile of the next 5-day return)."""
        return {"as_of_note": "per-row as_of dates", "forecasts": svc.forecast_table()}

    @app.get("/forecast/{ticker}")
    def forecast(ticker: str):
        return guard(svc.forecast, ticker)

    @app.get("/explain/{ticker}")
    def explain(ticker: str):
        return guard(svc.explain, ticker)

    @app.get("/backtest")
    def backtest():
        out = svc.backtest()
        if out is None:
            raise HTTPException(404, "Backtest results are not available in this deployment.")
        return out

    @app.get("/metrics")
    def metrics():
        comp, sig = svc.table("model_comparison"), svc.table("significance")
        if comp is None:
            raise HTTPException(404, "Model comparison is not available in this deployment.")
        return {"model_comparison": comp, "significance": sig}

    return app
