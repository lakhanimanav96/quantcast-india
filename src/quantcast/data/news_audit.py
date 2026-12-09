"""Audit news datasets BEFORE building on them: do they cover enough time and
enough companies to be a useful sentiment feature?

Run:
  python -m quantcast.data.news_audit --zenodo data/external/news/<file> [--hf data/external/news/<file>]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from quantcast.config import PROJECT_ROOT
from quantcast.data.news_aliases import ALIASES


def load_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(p)
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(p)        # needs: pip install openpyxl
    if ext == ".parquet":
        return pd.read_parquet(p)
    if ext in (".json", ".jsonl"):
        return pd.read_json(p, lines=(ext == ".jsonl"))
    raise ValueError(f"Unsupported file type: {ext}")


def _compile(alias: str) -> re.Pattern:
    if alias.startswith("re:"):
        return re.compile(alias[3:])
    pat = r"(?<!\w)" + re.escape(alias) + r"(?!\w)"
    return re.compile(pat) if alias.isupper() else re.compile(pat, re.IGNORECASE)


COMPILED = {sym: [_compile(a) for a in aliases] for sym, aliases in ALIASES.items()}


def match_tickers(text: str) -> list[str]:
    return [sym for sym, pats in COMPILED.items() if any(p.search(text) for p in pats)]


def tag_articles(df: pd.DataFrame, date_col: str, text_cols: list[str]) -> pd.DataFrame:
    """Long table: one row per (article, ticker) match."""
    text = df[text_cols].fillna("").astype(str).agg(" ".join, axis=1)
    rows = []
    for idx, (t, d) in enumerate(zip(text, df[date_col])):
        for sym in match_tickers(t):
            rows.append((idx, d, f"{sym}.NS"))
    return pd.DataFrame(rows, columns=["article", "date", "ticker"])


def audit_dated_news(path: str, use_content: bool = False) -> None:
    df = load_table(path)
    print(f"\n=== Dated news file: {path}")
    print("shape:", df.shape, "| columns:", df.columns.tolist())

    df["_date"] = pd.to_datetime(df["Date"], errors="coerce")
    print("unparseable dates:", int(df["_date"].isna().sum()))
    df = df.dropna(subset=["_date"])
    d0, d1 = df["_date"].min(), df["_date"].max()
    print(f"date range: {d0.date()} -> {d1.date()}  ({(d1 - d0).days} days)")

    print("\narticles per year:\n", df.groupby(df["_date"].dt.year).size().to_string())
    monthly = df.groupby(df["_date"].dt.to_period("M")).size()
    print("\narticles per month  min/median/max:", monthly.min(), "/", int(monthly.median()), "/", monthly.max())

    cols = [c for c in ["Title", "Keywords", "Description"] + (["Content"] if use_content else []) if c in df.columns]
    tags = tag_articles(df, "_date", cols)
    mapped = tags["article"].nunique()
    print(f"\nmatched text columns: {cols}")
    print(f"articles mentioning >=1 NIFTY 50 company: {mapped} of {len(df)} ({mapped / len(df):.1%})")

    trading_days = max(len(pd.bdate_range(d0, d1)), 1)
    tags["date"] = tags["date"].dt.normalize()
    tags = tags[tags["date"].dt.dayofweek < 5]      # weekdays only, to match the denominator
    per = tags.groupby("ticker").agg(
        articles=("article", "nunique"),
        days_with_news=("date", "nunique"),
    )
    all_tickers = [f"{s}.NS" for s in ALIASES]
    per = per.reindex(all_tickers).fillna(0).astype(int)
    per["day_coverage"] = (per["days_with_news"] / trading_days).round(3)
    per = per.sort_values("articles", ascending=False)
    print(f"\nper-ticker coverage (trading days in range ~ {trading_days}):\n", per.to_string())

    out = PROJECT_ROOT / "reports"
    out.mkdir(exist_ok=True)
    per.to_csv(out / "news_audit_per_ticker.csv")
    print(f"\nmedian day_coverage across tickers: {per['day_coverage'].median():.1%}")
    print("tickers with <5% day coverage:", int((per["day_coverage"] < 0.05).sum()), "of", len(per))


def audit_undated_news(path: str) -> None:
    df = load_table(path)
    print(f"\n=== Possibly undated news file: {path}")
    print("shape:", df.shape, "| columns:", df.columns.tolist())
    date_like = [c for c in df.columns if re.search(r"(^|[^a-z])(date|time|publish)", c, re.I)]
    print("date-like columns:", date_like or "NONE")
    if "Sentiment" in df.columns:
        print("\nlabel distribution:\n", df["Sentiment"].value_counts().to_string())
    if "URL" in df.columns:
        sep = df["URL"].astype(str).str.contains(r"(?:20\d{2})[-/](?:\d{2})[-/](?:\d{2})")
        compact = df["URL"].astype(str).str.contains(r"(?<!\d)20\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?!\d)")
        print(f"\nURLs containing a recoverable date: {(sep | compact).mean():.1%}")
        print("top domains:\n", df["URL"].astype(str).str.extract(r"https?://([^/]+)")[0].value_counts().head(5).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zenodo", help="dated news file (needs a 'Date' column)")
    ap.add_argument("--hf", help="second news file (checked for dates and labels)")
    ap.add_argument("--use-content", action="store_true", help="also match company names in article body")
    a = ap.parse_args()
    if not (a.zenodo or a.hf):
        ap.error("give --zenodo and/or --hf")
    if a.zenodo:
        audit_dated_news(a.zenodo, a.use_content)
    if a.hf:
        audit_undated_news(a.hf)


if __name__ == "__main__":
    main()
