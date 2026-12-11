"""Offline step: train the final model and package everything the API needs into artifacts/.

    artifacts/xgb_final.json     trained XGBoost quantile model
    artifacts/prices.parquet     recent OHLCV per ticker (enough history for 252-day features)
    artifacts/preds_recent.parquet  recent OUT-OF-SAMPLE walk-forward forecasts (for the band chart)
    artifacts/*.csv              report tables shown in the dashboard
    artifacts/meta.json          what was trained, on which data, and how it performed

Run:  python -m quantcast.serving.build_artifacts
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from quantcast.config import PROJECT_ROOT, load_config
from quantcast.features.build import TARGET_COL
from quantcast.models.xgb_model import XGBQuantile

SERVED_MODEL = "xgb_vol_scaled"
REPORT_FILES = ["model_comparison.csv", "significance.csv", "backtest_summary.csv",
                "backtest_equity.csv", "xgb_feature_importance.csv"]


def build_artifacts(panel: pd.DataFrame, raw_dir: Path, out_dir: Path, horizon: int, quantiles,
                    reports_dir: Path | None = None, preds_path: Path | None = None,
                    keep_rows: int = 420, keep_pred_dates: int = 260) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    feature_cols = [c for c in panel.columns if c not in ("ticker", TARGET_COL)]

    # 1) final model: trained on ALL labelled data (walk-forward already estimated how it performs)
    model = XGBQuantile(horizon, quantiles, vol_scaled=True).fit(panel[feature_cols], panel[TARGET_COL])
    model.save(out_dir / "xgb_final.json")

    # 2) recent prices per ticker
    frames = []
    for f in sorted(Path(raw_dir).glob("*.parquet")):
        frames.append(pd.read_parquet(f).tail(keep_rows).assign(ticker=f.stem))
    prices = pd.concat(frames)
    prices.to_parquet(out_dir / "prices.parquet")

    # 3) recent out-of-sample forecasts (what the model actually predicted back then)
    if preds_path and Path(preds_path).exists():
        p = pd.read_parquet(preds_path)
        keep = sorted(p.index.unique())[-keep_pred_dates:]
        p[p.index.isin(keep)].to_parquet(out_dir / "preds_recent.parquet")

    # 4) report tables
    copied = []
    for name in REPORT_FILES:
        if reports_dir and (Path(reports_dir) / name).exists():
            shutil.copy(Path(reports_dir) / name, out_dir / name)
            copied.append(name)

    # 5) metadata
    meta = {
        "version": "0.1.0", "model": SERVED_MODEL, "vol_scaled": True,
        "horizon": horizon, "quantiles": list(quantiles), "feature_cols": feature_cols,
        "trained_rows": int(len(panel)), "trained_through": str(panel.index.max().date()),
        "price_data_through": str(prices.index.max().date()), "n_tickers": int(prices["ticker"].nunique()),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "reports": copied,
    }
    if reports_dir and (Path(reports_dir) / "model_comparison.csv").exists():
        mc = pd.read_csv(Path(reports_dir) / "model_comparison.csv", index_col=0)
        if SERVED_MODEL in mc.index:
            r = mc.loc[SERVED_MODEL]
            meta["walk_forward"] = {"skill_vs_hist": float(r["skill_vs_hist"]),
                                    "coverage": float(r["coverage"]), "n_predictions": int(r["n"])}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def refresh_prices(raw_dir: Path, out_dir: Path, keep_rows: int = 420) -> dict:
    """Daily job: update the price snapshot and its dates WITHOUT retraining the model.
    A ticker whose fresh download is missing keeps its previous snapshot (it never vanishes)."""
    out_dir = Path(out_dir)
    new = {f.stem: pd.read_parquet(f).tail(keep_rows) for f in sorted(Path(raw_dir).glob("*.parquet"))}
    old = {}
    if (out_dir / "prices.parquet").exists():
        px = pd.read_parquet(out_dir / "prices.parquet")
        old = {t: g.drop(columns="ticker") for t, g in px.groupby("ticker")}
    merged = {**old, **new}
    prices = pd.concat([df.assign(ticker=t) for t, df in sorted(merged.items())])
    prices.to_parquet(out_dir / "prices.parquet")
    meta = json.loads((out_dir / "meta.json").read_text())
    meta.update(price_data_through=str(prices.index.max().date()), n_tickers=len(merged),
                refreshed=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prices-only", action="store_true", help="refresh prices, keep the trained model")
    cfg = load_config()
    if ap.parse_args().prices_only:
        print(json.dumps(refresh_prices(PROJECT_ROOT / cfg["data"]["raw_dir"], PROJECT_ROOT / "artifacts"), indent=2))
        return
    proc = PROJECT_ROOT / cfg["features"]["processed_dir"]
    panel = pd.read_parquet(proc / "panel.parquet")
    meta = build_artifacts(
        panel, PROJECT_ROOT / cfg["data"]["raw_dir"], PROJECT_ROOT / "artifacts",
        cfg["features"]["horizon"], tuple(cfg["evaluation"]["quantiles"]),
        reports_dir=PROJECT_ROOT / cfg["evaluation"]["reports_dir"],
        preds_path=proc / f"preds_{SERVED_MODEL}.parquet",
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
