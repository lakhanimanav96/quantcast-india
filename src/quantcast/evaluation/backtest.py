"""Risk-aware sizing backtest.

Every `step` (=5) trading days we hold an equal-weight basket of the stocks that have
forecasts, but shrink each stock's weight when its predicted band is wider than usual:

    weight_i = (1/N) * min(1, typical_risk / predicted_risk_i)

  predicted_risk_i : band width converted to a standard deviation, (q90 - q10) / (2 * 1.2816)
  typical_risk     : EXPANDING median of past predicted risk (no future information, no tuning knob)

No leverage, leftover capital sits in cash earning 0%. Periods are non-overlapping 5-day
holding periods using the realised 5-day return already stored in the predictions.
Costs are charged on turnover (including weight drift). Everything is averaged over the
5 possible rebalance phases so results do not depend on which weekday we start on.

Run:  python -m quantcast.evaluation.backtest [--cost 0.0005]
"""
from __future__ import annotations

import argparse
from statistics import NormalDist

import numpy as np
import pandas as pd

from quantcast.config import PROJECT_ROOT, load_config
from quantcast.evaluation.summary import load_aligned

Z90 = NormalDist().inv_cdf(0.9)          # 1.2816
STEP = 5


def sigma_hat(p: pd.DataFrame) -> pd.Series:
    """Predicted 5-day risk implied by the 10-90 band (normal-equivalent std)."""
    return ((p["q90"] - p["q10"]) / (2 * Z90)).clip(lower=1e-6)


def exposure_reference(p: pd.DataFrame, min_periods: int = 60) -> pd.Series:
    """'Typical' predicted risk at each date = expanding median of the daily cross-sectional
    median of sigma_hat. Uses only data up to and including that date."""
    daily = sigma_hat(p).groupby(level=0).median()
    return daily.expanding(min_periods=min_periods).median()


def rebalance_dates(index: pd.DatetimeIndex, step: int = STEP, offset: int = 0) -> pd.DatetimeIndex:
    d = pd.DatetimeIndex(sorted(index.unique()))
    return d[offset::step]


def prepare(p: pd.DataFrame):
    """Work that does not depend on phase or cost: sorted preds, exposure reference, per-date groups."""
    p = p.sort_index()
    groups = {d: g for d, g in p.assign(_sig=sigma_hat(p)).groupby(level=0)}
    return p, exposure_reference(p), groups


def run_backtest(p: pd.DataFrame, mode: str, cost_rt: float, step: int = STEP, offset: int = 0,
                 prep=None) -> pd.DataFrame:
    """mode: 'equal' (benchmark, 100% invested) or 'risk' (risk-aware sizing).
    cost_rt: round-trip cost, e.g. 0.0005 = 0.05%; we charge half of it per unit traded."""
    p, ref, groups = prep if prep is not None else prepare(p)
    side = cost_rt / 2.0

    state = pd.Series(dtype=float)               # weights after drift from last period
    rows = []
    for d in rebalance_dates(p.index, step, offset):
        g = groups[d]
        tickers = g["ticker"].to_numpy()
        base = 1.0 / len(g)
        if mode == "equal" or np.isnan(ref.loc[d]):
            w = pd.Series(base, index=tickers)
        else:
            w = pd.Series(base * np.minimum(1.0, ref.loc[d] / g["_sig"].to_numpy()), index=tickers)
        r = pd.Series(np.expm1(g["y"].to_numpy()), index=tickers)

        union = w.index.union(state.index)
        turnover = float((w.reindex(union, fill_value=0.0) - state.reindex(union, fill_value=0.0)).abs().sum())
        gross = float((w * r).sum())
        cost = side * turnover
        rows.append((d, gross, cost, gross - cost, float(w.sum()), turnover))
        state = w * (1 + r) / (1 + gross)
    return pd.DataFrame(rows, columns=["date", "gross", "cost", "net", "exposure", "turnover"]).set_index("date")


def perf_metrics(df: pd.DataFrame, step: int = STEP) -> dict:
    ppy = 252 / step
    r = df["net"].to_numpy()
    eq = np.cumprod(1 + r)
    years = len(r) / ppy
    sd = r.std(ddof=1)
    peak = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    return {
        "ann_return": eq[-1] ** (1 / years) - 1,
        "ann_vol": sd * np.sqrt(ppy),
        "sharpe": r.mean() / sd * np.sqrt(ppy) if sd > 0 else np.nan,
        "max_drawdown": float((eq / peak - 1).min()),
        "avg_exposure": float(df["exposure"].mean()),
        "turnover": float(df["turnover"].mean()),
        "cost_drag_pa": float(df["cost"].sum() / years),
    }


def sharpe_diff_ci(a: np.ndarray, b: np.ndarray, ppy: float, block: int = 10,
                   n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Paired moving-block bootstrap of Sharpe(a) - Sharpe(b). Returns (diff, lo95, hi95)."""
    a, b, T = np.asarray(a, float), np.asarray(b, float), len(a)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / block))
    starts = rng.integers(0, T - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :T]
    A, B = a[idx], b[idx]
    sa = A.mean(1) / np.maximum(A.std(1, ddof=1), 1e-12)
    sb = B.mean(1) / np.maximum(B.std(1, ddof=1), 1e-12)
    diff = (sa - sb) * np.sqrt(ppy)
    point = (a.mean() / a.std(ddof=1) - b.mean() / b.std(ddof=1)) * np.sqrt(ppy)
    return float(point), float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))


def evaluate(preds: dict, cost_rt: float, step: int = STEP, preps: dict | None = None):
    """Returns (metrics table averaged over rebalance phases, equity curves for phase 0, net returns for phase 0)."""
    preps = preps if preps is not None else {}
    sized = [m for m in ("vol_scaled_quantiles", "xgb_raw", "xgb_vol_scaled", "lstm") if m in preds]
    strategies = {"equal_weight (benchmark)": ("historical_quantiles", "equal")}
    strategies.update({f"risk_sized: {m}": (m, "risk") for m in sized})

    metrics, curves, nets = {}, {}, {}
    for label, (model, mode) in strategies.items():
        per_phase = []
        for off in range(step):
            if model not in preps:
                preps[model] = prepare(preds[model])
            bt = run_backtest(preds[model], mode, cost_rt, step, off, prep=preps[model])
            per_phase.append(perf_metrics(bt, step))
            if off == 0:
                curves[label], nets[label] = (1 + bt["net"]).cumprod(), bt["net"].to_numpy()
        metrics[label] = pd.DataFrame(per_phase).mean().to_dict()
    return pd.DataFrame(metrics).T, pd.DataFrame(curves), nets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost", type=float, default=0.0005, help="round-trip cost, 0.0005 = 0.05%%")
    args = ap.parse_args()

    cfg = load_config()
    preds, _, _ = load_aligned()
    preps: dict = {}
    table, curves, nets = evaluate(preds, args.cost, preps=preps)
    ppy = 252 / STEP

    fmt = table.copy()
    for c in ("ann_return", "ann_vol", "max_drawdown", "avg_exposure", "cost_drag_pa"):
        fmt[c] = (100 * fmt[c]).round(2)
    fmt["sharpe"], fmt["turnover"] = fmt["sharpe"].round(3), fmt["turnover"].round(3)
    print(f"\nRound-trip cost {args.cost:.2%} | rebalance every {STEP} days | averaged over {STEP} start phases")
    print("(returns, vol, drawdown, exposure, cost drag in %; Sharpe uses a 0% risk-free rate)\n")
    print(fmt.to_string())

    bench = nets["equal_weight (benchmark)"]
    print("\nSharpe difference vs equal-weight benchmark (phase 0, 95% block-bootstrap interval):")
    for label, r in nets.items():
        if label.startswith("risk_sized"):
            d, lo, hi = sharpe_diff_ci(r, bench, ppy)
            print(f"  {label:<34} {d:+.3f}  [{lo:+.3f}, {hi:+.3f}]  {'excludes 0' if lo > 0 or hi < 0 else 'includes 0'}")

    if "xgb_vol_scaled" in preds and "vol_scaled_quantiles" in preds:
        print("\nDoes a trained model beat plain volatility targeting? (Sharpe difference vs vol_scaled_quantiles)")
        base = nets["risk_sized: vol_scaled_quantiles"]
        for label, r in nets.items():
            if label.startswith("risk_sized") and "vol_scaled_quantiles" not in label:
                d, lo, hi = sharpe_diff_ci(r, base, ppy)
                print(f"  {label:<34} {d:+.3f}  [{lo:+.3f}, {hi:+.3f}]  {'excludes 0' if lo > 0 or hi < 0 else 'includes 0'}")

    sens = {}
    for c in (0.0005, 0.001, 0.002):
        t, _, _ = evaluate(preds, c, preps=preps)
        sens[f"{c:.2%}"] = t["sharpe"].round(3)
    print("\nSharpe by round-trip cost (sensitivity):")
    print(pd.DataFrame(sens).to_string())

    out = PROJECT_ROOT / cfg["evaluation"]["reports_dir"]
    out.mkdir(exist_ok=True)
    table.to_csv(out / "backtest_summary.csv")
    curves.to_csv(out / "backtest_equity.csv")
    print(f"\nSaved reports/backtest_summary.csv and reports/backtest_equity.csv")
    print("Not investment advice. Costs here exclude taxes, slippage and market impact.")


if __name__ == "__main__":
    main()
