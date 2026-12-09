import numpy as np
import pandas as pd
import pytest

from quantcast.data import ingest


def make_prices(n=400, start="2020-01-01"):
    idx = pd.bdate_range(start, periods=n, name="Date")
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame({
        "Open": close, "High": close * 1.01, "Low": close * 0.99,
        "Close": close, "Volume": rng.integers(1e5, 1e6, n),
    }, index=idx)


def test_validate_clean_data_passes():
    assert ingest.validate(make_prices(), "TEST.NS").ok


def test_validate_flags_high_below_low():
    df = make_prices()
    df.iloc[10, df.columns.get_loc("High")] = df["Low"].iloc[10] - 1
    report = ingest.validate(df, "TEST.NS")
    assert not report.ok
    assert any("High < Low" in i for i in report.issues)


def test_validate_flags_extreme_move_and_short_history():
    df = make_prices(n=100)
    df.iloc[50:, df.columns.get_loc("Close")] *= 2  # fake unadjusted split
    issues = " ".join(ingest.validate(df, "TEST.NS").issues)
    assert "daily moves" in issues and "rows" in issues


def test_validate_empty():
    assert "no data" in ingest.validate(pd.DataFrame(), "X.NS").issues[0]


def test_clean_removes_duplicates_nans_and_sorts():
    df = make_prices(20)
    dup = pd.concat([df, df.iloc[[3]]]).sort_index(ascending=False)
    dup.iloc[0, dup.columns.get_loc("Close")] = np.nan
    out = ingest.clean(dup)
    assert out.index.is_monotonic_increasing
    assert not out.index.has_duplicates
    assert out["Close"].notna().all()


def test_update_is_incremental_and_overwrites_overlap(tmp_path, monkeypatch):
    full = make_prices(400)
    calls = []

    def fake_download(ticker, start, end=None):
        calls.append(start)
        return full.loc[start:].copy()

    monkeypatch.setattr(ingest, "download_ticker", fake_download)

    # First run: only first 300 rows exist "so far"
    first = full.iloc[:300]
    monkeypatch.setattr(ingest, "download_ticker", lambda t, s, e=None: first.loc[s:].copy())
    ingest.update_ticker("T.NS", tmp_path, "2020-01-01")
    assert len(pd.read_parquet(tmp_path / "T.NS.parquet")) == 300

    # Second run: all 400 rows available; only the tail should be fetched
    monkeypatch.setattr(ingest, "download_ticker", fake_download)
    ingest.update_ticker("T.NS", tmp_path, "2020-01-01", overlap_days=5)
    stored = pd.read_parquet(tmp_path / "T.NS.parquet")
    assert len(stored) == 400
    assert not stored.index.has_duplicates
    assert pd.Timestamp(calls[-1]) > pd.Timestamp("2020-06-01")  # not a full re-download
