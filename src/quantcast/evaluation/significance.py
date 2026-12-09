"""Is a model's improvement real, or could it be luck?

Two checks, both on identical rows:
  1. Fold wins: in how many walk-forward folds does the model beat the reference?
  2. Diebold-Mariano test on the DAILY loss difference, with a Newey-West
     (HAC) variance.

Why daily, and why HAC? Stocks on the same day share market moves, so rows are
not independent; averaging across tickers per date removes that dependence.
Our 5-day targets also overlap, so neighbouring days' losses are correlated
(up to ~4 days). A plain t-test would ignore that and be over-confident, and the
HAC variance corrects for it.

Run:  python -m quantcast.evaluation.significance
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

from quantcast.config import PROJECT_ROOT, load_config
from quantcast.evaluation.metrics import qcol
from quantcast.evaluation.summary import load_aligned


def row_pinball(p: pd.DataFrame, quantiles) -> np.ndarray:
    """Pinball loss per row (averaged over the quantiles)."""
    q = np.asarray(quantiles)[None, :]
    diff = p["y"].to_numpy()[:, None] - p[[qcol(x) for x in quantiles]].to_numpy()
    return np.maximum(q * diff, (q - 1) * diff).mean(axis=1)


def daily_loss(p: pd.DataFrame, quantiles) -> pd.Series:
    return pd.Series(row_pinball(p, quantiles), index=p.index).groupby(level=0).mean()


def dm_test(d: np.ndarray, lag: int) -> tuple[float, float, float]:
    """H0: mean(d) = 0. Returns (mean, t-stat, two-sided p). Bartlett-kernel HAC variance."""
    d = np.asarray(d, dtype=float)
    T, e = len(d), d - d.mean()
    var = float(e @ e) / T
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * float(e[k:] @ e[:-k]) / T
    t = d.mean() / np.sqrt(max(var, 1e-18) / T)
    return float(d.mean()), float(t), float(2 * (1 - NormalDist().cdf(abs(t))))


def fold_wins(model: pd.DataFrame, ref: pd.DataFrame, quantiles) -> tuple[int, int]:
    """Number of folds where the model's mean loss is lower than the reference's."""
    key = lambda p: pd.Series(row_pinball(p, quantiles)).groupby(p["fold"].to_numpy()).mean()
    a, b = key(model), key(ref)
    return int((a < b).sum()), len(a)


def compare_to(ref_name: str, preds: dict, quantiles, lag: int) -> pd.DataFrame:
    ref = preds[ref_name]
    ref_daily = daily_loss(ref, quantiles)
    rows = []
    for name, p in preds.items():
        if name == ref_name:
            continue
        d = (ref_daily - daily_loss(p, quantiles).reindex(ref_daily.index)).dropna().to_numpy()
        mean_d, t, pval = dm_test(d, lag)
        wins, n = fold_wins(p, ref, quantiles)
        rows.append({"model": name, "skill_%": 100 * mean_d / ref_daily.mean(),
                     "DM_t": t, "p_value": pval, "folds_won": f"{wins}/{n}"})
    return pd.DataFrame(rows).set_index("model").sort_values("skill_%", ascending=False)


def main() -> None:
    cfg = load_config()
    q = tuple(cfg["evaluation"]["quantiles"])
    lag = 2 * cfg["features"]["horizon"]          # generous: overlap is ~4 days
    preds, _, _ = load_aligned()

    out = []
    for ref in ("historical_quantiles", "xgb_vol_scaled"):
        if ref not in preds:
            continue
        t = compare_to(ref, preds, q, lag)
        print(f"\n=== Reference: {ref}  (positive skill_% = better than the reference)")
        print(t.round(4).to_string())
        out.append(t.assign(reference=ref))
    d = PROJECT_ROOT / cfg["evaluation"]["reports_dir"]
    d.mkdir(exist_ok=True)
    pd.concat(out).to_csv(d / "significance.csv")
    print(f"\nHAC lag = {lag} days. p < 0.05 suggests the difference is unlikely to be luck;")
    print("even then, remember the folds and models were chosen on the same data.")


if __name__ == "__main__":
    main()
