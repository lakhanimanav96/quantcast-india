"""Stage 1 of the pipeline: download, clean, validate and store OHLCV data.

Run:
    python -m quantcast.data.ingest                 # dev tickers (fast)
    python -m quantcast.data.ingest --all           # all NIFTY 50
    python -m quantcast.data.ingest --full-refresh  # ignore existing files
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

from quantcast.config import PROJECT_ROOT, load_config
from quantcast.data.tickers import NIFTY50_TICKERS

log = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
PRICE_COLUMNS = ["Open", "High", "Low", "Close"]


# --------------------------------------------------------------------------
# 1. Download
# --------------------------------------------------------------------------
def download_ticker(ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
    """Download daily OHLCV for one ticker. Returns an empty frame on failure."""
    try:
        df = yf.download(
            ticker, start=start, end=end, interval="1d",
            auto_adjust=True,   # prices adjusted for splits and dividends
            progress=False,
        )
    except Exception as exc:  # network errors, rate limits, etc.
        log.warning("Download failed for %s: %s", ticker, exc)
        return pd.DataFrame(columns=REQUIRED_COLUMNS)

    if df is None or df.empty:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)

    # Newer yfinance versions return MultiIndex columns even for one ticker.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[REQUIRED_COLUMNS].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "Date"
    return df


# --------------------------------------------------------------------------
# 2. Clean
# --------------------------------------------------------------------------
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix problems we can fix safely. Anything suspicious is left to validate()."""
    if df.empty:
        return df
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["Close"])
    df = df[(df[PRICE_COLUMNS] > 0).all(axis=1)]
    return df


# --------------------------------------------------------------------------
# 3. Validate
# --------------------------------------------------------------------------
@dataclass
class ValidationReport:
    ticker: str
    n_rows: int
    start: str | None = None
    end: str | None = None
    issues: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues


def validate(
    df: pd.DataFrame,
    ticker: str,
    min_rows: int = 250,
    max_gap_days: int = 10,
    extreme_return: float = 0.25,
) -> ValidationReport:
    """Data-quality checks. We report problems rather than silently 'fix' them."""
    report = ValidationReport(ticker=ticker, n_rows=len(df))
    if df.empty:
        report.issues.append("no data returned")
        return report

    report.start = str(df.index.min().date())
    report.end = str(df.index.max().date())

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        report.issues.append(f"missing columns: {missing_cols}")
        return report

    if len(df) < min_rows:
        report.issues.append(f"only {len(df)} rows (< {min_rows})")
    if df.index.has_duplicates:
        report.issues.append("duplicate dates")
    if not df.index.is_monotonic_increasing:
        report.issues.append("index not sorted")

    n_bad_hl = int((df["High"] < df["Low"]).sum())
    if n_bad_hl:
        report.issues.append(f"{n_bad_hl} rows where High < Low")

    nan_ratio = float(df[REQUIRED_COLUMNS].isna().mean().max())
    if nan_ratio > 0.01:
        report.issues.append(f"{nan_ratio:.1%} missing values in a column")

    max_gap = df.index.to_series().diff().dt.days.max()
    if pd.notna(max_gap) and max_gap > max_gap_days:
        report.issues.append(f"gap of {int(max_gap)} days in data")

    # A daily move > 25% on a large-cap is usually a data error or an
    # unadjusted corporate action (split/bonus), not a real price move.
    n_extreme = int((df["Close"].pct_change().abs() > extreme_return).sum())
    if n_extreme:
        report.issues.append(f"{n_extreme} daily moves > {extreme_return:.0%}")

    return report


# --------------------------------------------------------------------------
# 4. Store (incremental)
# --------------------------------------------------------------------------
def update_ticker(
    ticker: str,
    raw_dir: Path,
    start: str,
    overlap_days: int = 5,
    full_refresh: bool = False,
) -> ValidationReport:
    """Download -> clean -> validate -> save as Parquet. Incremental by default."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{ticker}.parquet"

    if path.exists() and not full_refresh:
        old = pd.read_parquet(path)
        fetch_from = (old.index.max() - timedelta(days=overlap_days)).date().isoformat()
        new = download_ticker(ticker, fetch_from)
        df = pd.concat([old, new])
    else:
        df = download_ticker(ticker, start)

    df = clean(df)  # keep="last" => fresh rows override the overlapping old ones
    report = validate(df, ticker)

    if not df.empty:
        df.to_parquet(path)
    return report


def run(tickers: list[str], full_refresh: bool = False, start: str | None = None) -> pd.DataFrame:
    cfg = load_config()["data"]
    raw_dir = PROJECT_ROOT / cfg["raw_dir"]
    rows = []
    for t in tickers:
        report = update_ticker(
            t, raw_dir, start or cfg["start_date"], cfg["overlap_days"], full_refresh
        )
        status = "OK" if report.ok else "ISSUES"
        log.info("%-16s %-6s rows=%-5d %s", t, status, report.n_rows, report.issues or "")
        rows.append({
            "ticker": t, "rows": report.n_rows, "start": report.start,
            "end": report.end, "ok": report.ok, "issues": "; ".join(report.issues),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest NSE stock data")
    parser.add_argument("--all", action="store_true", help="all NIFTY 50 tickers")
    parser.add_argument("--tickers", nargs="+", help="explicit ticker list")
    parser.add_argument("--full-refresh", action="store_true")
    parser.add_argument("--start", help="override start date, e.g. 2023-01-01")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.tickers:
        tickers = args.tickers
    elif args.all:
        tickers = NIFTY50_TICKERS
    else:
        tickers = load_config()["data"]["dev_tickers"]

    summary = run(tickers, full_refresh=args.full_refresh, start=args.start)
    print("\n" + summary.to_string(index=False))


if __name__ == "__main__":
    main()
