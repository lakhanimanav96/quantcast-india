"""Evaluate the baselines with walk-forward validation.

Run:  python -m quantcast.evaluation.run_baselines
"""
from __future__ import annotations

import logging

import pandas as pd

from quantcast.config import PROJECT_ROOT, load_config
from quantcast.evaluation.metrics import score_predictions
from quantcast.evaluation.walkforward import make_folds, run_walk_forward
from quantcast.features.build import TARGET_COL
from quantcast.models.baseline import HistoricalQuantiles, VolScaledQuantiles

log = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    ev, horizon = cfg["evaluation"], cfg["features"]["horizon"]
    quantiles = tuple(ev["quantiles"])

    panel = pd.read_parquet(PROJECT_ROOT / cfg["features"]["processed_dir"] / "panel.parquet")
    feature_cols = [c for c in panel.columns if c not in ("ticker", TARGET_COL)]
    folds = make_folds(panel.index, ev["min_train_days"], ev["test_days"], horizon)
    log.info("%d folds | first test %s | last test %s", len(folds), folds[0].test_start.date(), folds[-1].test_end.date())

    models = {
        "historical_quantiles": lambda: HistoricalQuantiles(quantiles),
        "vol_scaled_quantiles": lambda: VolScaledQuantiles(horizon, quantiles),
    }

    rows, reports = [], PROJECT_ROOT / ev["reports_dir"]
    reports.mkdir(exist_ok=True)
    for name, factory in models.items():
        preds = run_walk_forward(panel, factory, feature_cols, folds, quantiles)
        preds.to_parquet(PROJECT_ROOT / cfg["features"]["processed_dir"] / f"preds_{name}.parquet")
        rows.append({"model": name, **score_predictions(preds, quantiles)})

    table = pd.DataFrame(rows).set_index("model")
    table.to_csv(reports / "baseline_metrics.csv")
    print("\n", table.round(4).to_string())


if __name__ == "__main__":
    main()
