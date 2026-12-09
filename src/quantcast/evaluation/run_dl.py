"""Walk-forward evaluation of the deep models.

Run:
  python -m quantcast.evaluation.run_dl --model lstm
  python -m quantcast.evaluation.run_dl --model lstm --last-folds 6    # quick trial
"""
from __future__ import annotations

import argparse
import logging

import pandas as pd

from quantcast.config import PROJECT_ROOT, load_config
from quantcast.evaluation.io import save_preds
from quantcast.evaluation.summary import summarize
from quantcast.evaluation.walkforward import make_folds
from quantcast.evaluation.walkforward_seq import run_walk_forward_seq
from quantcast.features.build import TARGET_COL
from quantcast.features.sequences import make_sequences
from quantcast.models.lstm_model import make_lstm

MODELS = {"lstm": make_lstm}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default="lstm")
    ap.add_argument("--last-folds", type=int, default=None, help="only evaluate the last N folds (fast trial)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config()
    ev, deep, horizon = cfg["evaluation"], cfg["deep"], cfg["features"]["horizon"]
    q = tuple(ev["quantiles"])
    proc = PROJECT_ROOT / cfg["features"]["processed_dir"]

    panel = pd.read_parquet(proc / "panel.parquet")
    feats = [c for c in panel.columns if c not in ("ticker", TARGET_COL)]
    data = make_sequences(panel, feats, deep["lookback"])
    folds = make_folds(panel.index, ev["min_train_days"], ev["test_days"], horizon)
    if args.last_folds:
        folds = folds[-args.last_folds:]
    logging.info("%d windows | %d features | %d folds", len(data), len(feats), len(folds))

    preds = run_walk_forward_seq(data, lambda: MODELS[args.model](horizon, q, deep), folds, q)
    save_preds(preds, args.model)
    summarize()


if __name__ == "__main__":
    main()
