"""Conditional-coverage diagnostic: is the 80% band right in calm AND volatile periods?

Run from the project root (after compare + run_dl):
    python scripts/diagnose_coverage.py
"""
import pandas as pd

p = pd.read_parquet("data/processed/panel.parquet")

# 1) Does volatility clustering exist in this data?
scale = p["vol_20d"] * 5 ** 0.5
print("Spearman corr(|5d return|, 20d vol):",
      round(p["target_ret"].abs().corr(scale, method="spearman"), 3))

# 2) Coverage of the 10th-90th percentile band, split by volatility regime
for name in ["historical_quantiles", "vol_scaled_quantiles", "xgb_vol_scaled", "lstm"]:
    try:
        d = pd.read_parquet(f"data/processed/preds_{name}.parquet").reset_index()
    except FileNotFoundError:
        continue
    d = d.merge(p.reset_index()[["Date", "ticker", "vol_20d"]], on=["Date", "ticker"])
    d["vol_bucket"] = pd.qcut(d["vol_20d"], 3, labels=["low", "mid", "high"])
    d["covered"] = (d["y"] >= d["q10"]) & (d["y"] <= d["q90"])
    print("\n" + name)
    print(d.groupby("vol_bucket", observed=True)["covered"].mean().round(3).to_string())
