"""Stage 2: turn raw OHLCV into model-ready features and a forecasting target.

Golden rule: a feature at date t may only use data from dates <= t.
The target is the ONLY thing allowed to look forward.

Run:
    python -m quantcast.features.build
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from quantcast.config import PROJECT_ROOT, load_config

log = logging.getLogger(__name__)

TARGET_COL = "target_ret"


# --------------------------------------------------------------------------
# Indicators (all causal: value at t depends only on data up to t)
# --------------------------------------------------------------------------
def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder smoothing), scaled 0-100."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.mask((avg_loss == 0) & avg_gain.notna(), 100.0)


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute scale-free features from OHLCV.

    Every feature is a return, ratio or z-score, never a raw price. That makes
    them comparable across stocks (Rs 100 vs Rs 10,000), so one model can be
    trained on all tickers together.
    """
    close, volume = df["Close"], df["Volume"]
    log_close = np.log(close)
    ret1 = log_close.diff()
    f = pd.DataFrame(index=df.index)

    # Momentum: past log-returns over several windows
    for k in (1, 5, 10, 20):
        f[f"ret_{k}d"] = log_close.diff(k)

    # Volatility: rolling std of daily returns, and short/long ratio
    f["vol_5d"] = ret1.rolling(5).std()
    f["vol_20d"] = ret1.rolling(20).std()
    f["vol_ratio"] = f["vol_5d"] / f["vol_20d"]
    # Longer-run volatility: lets a model blend short-term and long-run risk levels
    f["vol_60d"] = ret1.rolling(60).std()
    f["vol_252d"] = ret1.rolling(252).std()
    f["vol_ratio_long"] = f["vol_20d"] / f["vol_252d"]

    # RSI scaled to 0-1
    f["rsi_14"] = rsi(close) / 100

    # MACD histogram, normalised by price
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    f["macd_hist"] = (macd - signal) / close

    # Bollinger Bands: %B (position inside the band) and relative width
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    f["bb_pctb"] = (close - (sma20 - 2 * std20)) / (4 * std20)
    f["bb_width"] = 4 * std20 / sma20

    # Trend: distance from moving averages
    f["close_sma20"] = close / sma20 - 1
    f["close_sma50"] = close / close.rolling(50).mean() - 1

    # Intraday range and volume surprise
    f["hl_range"] = (df["High"] - df["Low"]) / close
    log_vol = np.log1p(volume)
    f["vol_z20"] = (log_vol - log_vol.rolling(20).mean()) / log_vol.rolling(20).std()

    return f.replace([np.inf, -np.inf], np.nan)


def add_target(df: pd.DataFrame, horizon: int) -> pd.Series:
    """Forward log-return over `horizon` trading days: log(P[t+h] / P[t]).

    This deliberately uses the future. It is the label, never a feature.
    """
    return np.log(df["Close"].shift(-horizon) / df["Close"]).rename(TARGET_COL)


def build_dataset(
    df: pd.DataFrame, ticker: str, horizon: int, drop_unlabeled: bool = True
) -> pd.DataFrame:
    """Features + target for one ticker.

    drop_unlabeled=True  -> training/evaluation (last `horizon` rows have no target)
    drop_unlabeled=False -> keeps the latest rows, needed for live inference
    """
    out = make_features(df)
    out[TARGET_COL] = add_target(df, horizon)
    out = out.dropna(subset=[c for c in out.columns if c != TARGET_COL])  # warm-up rows
    if drop_unlabeled:
        out = out.dropna(subset=[TARGET_COL])
    out.insert(0, "ticker", ticker)
    return out


def run(horizon: int | None = None) -> pd.DataFrame:
    cfg = load_config()
    horizon = horizon or cfg["features"]["horizon"]
    raw_dir = PROJECT_ROOT / cfg["data"]["raw_dir"]
    out_dir = PROJECT_ROOT / cfg["features"]["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for path in sorted(raw_dir.glob("*.parquet")):
        ticker = path.stem
        ds = build_dataset(pd.read_parquet(path), ticker, horizon)
        log.info("%-16s rows=%-5d %s -> %s", ticker, len(ds), ds.index.min().date(), ds.index.max().date())
        frames.append(ds)

    if not frames:
        raise SystemExit("No raw data found. Run: python -m quantcast.data.ingest")

    panel = pd.concat(frames).sort_index()
    panel.to_parquet(out_dir / "panel.parquet")
    log.info("Saved panel: %d rows, %d tickers, %d features",
             len(panel), panel["ticker"].nunique(), panel.shape[1] - 2)
    return panel


def main() -> None:
    argparse.ArgumentParser(description="Build features and targets").parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    panel = run()
    print("\n", panel.describe().T[["count", "mean", "std", "min", "max"]].round(4))


if __name__ == "__main__":
    main()
