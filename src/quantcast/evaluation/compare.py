"""Run every model through identical walk-forward validation and compare.

Run:  python -m quantcast.evaluation.compare
"""
from __future__ import annotations

import logging

import pandas as pd

from quantcast.config import PROJECT_ROOT, load_config
from quantcast.evaluation.io import save_preds
from quantcast.evaluation.metrics import score_predictions
from quantcast.evaluation.walkforward import make_folds, run_walk_forward
from quantcast.features.build import TARGET_COL
from quantcast.models.baseline import HistoricalQuantiles, VolScaledQuantiles
from quantcast.models.xgb_model import XGBQuantile

log = logging.getLogger(__name__)


def model_registry(horizon: int, q: tuple) -> dict:
    """Add new models here (LSTM, Transformer later) and they get evaluated automatically."""
    return {
        "historical_quantiles": lambda: HistoricalQuantiles(q),
        "vol_scaled_quantiles": lambda: VolScaledQuantiles(horizon, q),
        "xgb_raw": lambda: XGBQuantile(horizon, q, vol_scaled=False),
        "xgb_vol_scaled": lambda: XGBQuantile(horizon, q, vol_scaled=True),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    ev, horizon = cfg["evaluation"], cfg["features"]["horizon"]
    q = tuple(ev["quantiles"])
    proc = PROJECT_ROOT / cfg["features"]["processed_dir"]

    panel = pd.read_parquet(proc / "panel.parquet")
    feature_cols = [c for c in panel.columns if c not in ("ticker", TARGET_COL)]
    folds = make_folds(panel.index, ev["min_train_days"], ev["test_days"], horizon)

    rows = []
    for name, factory in model_registry(horizon, q).items():
        log.info("Evaluating %s ...", name)
        preds = run_walk_forward(panel, factory, feature_cols, folds, q)
        save_preds(preds, name)
        rows.append({"model": name, **score_predictions(preds, q)})

    table = pd.DataFrame(rows).set_index("model")
    # Skill score: 1 - loss/loss_of_baseline. >0 means better than the baseline.
    base = table.loc["historical_quantiles", "pinball"]
    table["skill_vs_hist"] = 1 - table["pinball"] / base
    base_v = table.loc["vol_scaled_quantiles", "pinball"]
    table["skill_vs_vol"] = 1 - table["pinball"] / base_v

    out = PROJECT_ROOT / ev["reports_dir"]
    out.mkdir(exist_ok=True)
    table.to_csv(out / "model_comparison.csv")
    show = ["pinball", "skill_vs_hist", "skill_vs_vol", "coverage", "avg_width", "dir_acc", "up_rate"]
    print("\n", table[show].round(5).to_string())


if __name__ == "__main__":
    main()
