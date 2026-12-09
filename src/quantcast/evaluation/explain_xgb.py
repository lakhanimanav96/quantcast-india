"""Which features drive the XGBoost forecasts? (mean |SHAP| on the median quantile)

Run:  python -m quantcast.evaluation.explain_xgb
"""
from __future__ import annotations

import pandas as pd

from quantcast.config import PROJECT_ROOT, load_config
from quantcast.evaluation.walkforward import make_folds
from quantcast.features.build import TARGET_COL
from quantcast.models.xgb_model import XGBQuantile


def main() -> None:
    cfg = load_config()
    ev, horizon = cfg["evaluation"], cfg["features"]["horizon"]
    q = tuple(ev["quantiles"])
    panel = pd.read_parquet(PROJECT_ROOT / cfg["features"]["processed_dir"] / "panel.parquet")
    feats = [c for c in panel.columns if c not in ("ticker", TARGET_COL)]

    last = make_folds(panel.index, ev["min_train_days"], ev["test_days"], horizon)[-1]
    train = panel.loc[last.train_start:last.train_end]
    test = panel.loc[last.test_start:last.test_end]

    model = XGBQuantile(horizon, q, vol_scaled=True).fit(train[feats], train[TARGET_COL])
    sv = model.shap_values(test[feats], quantile=0.5).drop(columns="bias")
    imp = sv.abs().mean().sort_values(ascending=False)
    out = PROJECT_ROOT / ev["reports_dir"]
    out.mkdir(exist_ok=True)
    imp.rename("mean_abs_shap").to_csv(out / "xgb_feature_importance.csv")
    print("\nMean |SHAP| on the last test window (median quantile):\n")
    print((imp / imp.sum()).rename("share").round(3).to_string())


if __name__ == "__main__":
    main()
