"""Score every saved preds_*.parquet on EXACTLY the same rows.

Models can predict slightly different rows (e.g. sequence models need `lookback`
days of history before their first prediction). Comparing models on different
rows is unfair, so we keep only (Date, ticker) rows that every model has, and
report what was dropped and where.

Run:  python -m quantcast.evaluation.summary
"""
from __future__ import annotations

import pandas as pd

from quantcast.config import PROJECT_ROOT, load_config
from quantcast.evaluation.io import data_fingerprint, find_stale
from quantcast.evaluation.metrics import score_predictions


def _keys(p: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays([p.index, p["ticker"]], names=["Date", "ticker"])


def align_predictions(preds: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Restrict all models to common folds, then to common (Date, ticker) rows.
    Returns (aligned preds, dropped-rows report)."""
    common_folds = set.intersection(*[set(p["fold"].unique()) for p in preds.values()])
    preds = {n: p[p["fold"].isin(common_folds)] for n, p in preds.items()}

    common = None
    for p in preds.values():
        k = _keys(p)
        common = k if common is None else common.intersection(k)

    aligned, report = {}, []
    for name, p in preds.items():
        k = _keys(p)
        keep = k.isin(common)
        aligned[name] = p[keep]
        dropped = p[~keep]
        report.append({
            "model": name, "rows": len(p), "dropped": int(len(dropped)),
            "dropped_tickers": int(dropped["ticker"].nunique()),
            "first_dropped": dropped.index.min() if len(dropped) else pd.NaT,
        })
    return aligned, pd.DataFrame(report).set_index("model")


def load_aligned() -> tuple[dict, pd.DataFrame, dict]:
    """Stale-file guard + load + align. Returns (aligned preds, dropped report, raw preds)."""
    cfg = load_config()
    proc = PROJECT_ROOT / cfg["features"]["processed_dir"]
    stale = find_stale(proc, data_fingerprint())
    if stale:
        raise SystemExit(
            f"Stale or untracked predictions for: {stale}\n"
            "They were made from different data/settings than the current panel.parquet.\n"
            "Delete them (data/processed/preds_*) and re-run:\n"
            "  python -m quantcast.evaluation.compare\n"
            "  python -m quantcast.evaluation.run_dl --model lstm"
        )
    raw = {f.stem.removeprefix("preds_"): pd.read_parquet(f) for f in sorted(proc.glob("preds_*.parquet"))}
    aligned, report = align_predictions(raw)
    return aligned, report, raw


def summarize(save: bool = True) -> pd.DataFrame:
    cfg = load_config()
    q = tuple(cfg["evaluation"]["quantiles"])
    preds, report, raw = load_aligned()

    if report["dropped"].sum():
        print("\nRows removed so every model is scored on the same data:")
        print(report.to_string())
        worst = report["dropped"].idxmax()
        miss = raw[worst]
        miss = miss[~_keys(miss).isin(_keys(next(iter(preds.values()))))]
        by_t = miss.groupby("ticker").size().sort_values(ascending=False).head(8)
        print(f"\nTickers with most rows dropped for '{worst}':\n{by_t.to_string()}")

    rows = [{"model": n, **score_predictions(p, q)} for n, p in preds.items()]
    t = pd.DataFrame(rows).set_index("model")
    t["skill_vs_hist"] = 1 - t["pinball"] / t.loc["historical_quantiles", "pinball"]
    if "xgb_vol_scaled" in t.index:
        t["skill_vs_xgb"] = 1 - t["pinball"] / t.loc["xgb_vol_scaled", "pinball"]
    if save:
        out = PROJECT_ROOT / cfg["evaluation"]["reports_dir"]
        out.mkdir(exist_ok=True)
        t.to_csv(out / "model_comparison.csv")

    n_folds = len(set(next(iter(preds.values()))["fold"]))
    print(f"\nScored on {n_folds} common folds, {int(t['n'].iloc[0])} identical rows per model\n")
    cols = [c for c in ["pinball", "skill_vs_hist", "skill_vs_xgb", "coverage", "avg_width", "dir_acc", "up_rate"] if c in t]
    print(t[cols].round(5).to_string())
    return t


if __name__ == "__main__":
    summarize()
