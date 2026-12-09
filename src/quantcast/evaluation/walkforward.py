"""Walk-forward (expanding-window) validation with a purge gap.

    |------ train ------|-purge-|--- test ---|
    |-------- train ----------|-purge-|--- test ---|
    |------------- train ---------------|-purge-|--- test ---|

Why not a random train/test split? Random splits put future days in the
training set, so the model "remembers" the market regime it is tested on.
Walk-forward always trains on the past and tests on the future, like production.

Why a purge gap? The label at day t uses prices up to t+h. A training row near
the end of the training window therefore overlaps the first test days. Leaving
`horizon` days between train and test removes that contamination.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from quantcast.evaluation.metrics import qcol
from quantcast.features.build import TARGET_COL


@dataclass(frozen=True)
class Fold:
    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def make_folds(
    dates: pd.DatetimeIndex,
    min_train_days: int,
    test_days: int,
    horizon: int,
    step_days: int | None = None,
) -> list[Fold]:
    """Build expanding-window folds over the sorted unique trading dates."""
    d = pd.DatetimeIndex(sorted(set(dates)))
    n, step = len(d), step_days or test_days
    folds, train_end_idx = [], min_train_days  # train_end_idx is exclusive
    while True:
        test_start_idx = train_end_idx + horizon          # <- purge gap
        if test_start_idx >= n:
            break
        test_end_idx = min(test_start_idx + test_days, n)
        folds.append(Fold(
            fold=len(folds),
            train_start=d[0], train_end=d[train_end_idx - 1],
            test_start=d[test_start_idx], test_end=d[test_end_idx - 1],
        ))
        train_end_idx += step
    return folds


def run_walk_forward(
    panel: pd.DataFrame,
    model_factory: Callable[[], "QuantileModel"],
    feature_cols: list[str],
    folds: list[Fold],
    quantiles,
) -> pd.DataFrame:
    """Fit a fresh model on each fold's training data, predict its test window.
    Returns one row per (date, ticker) with y and the predicted quantiles."""
    out = []
    for f in folds:
        train = panel.loc[f.train_start:f.train_end]
        test = panel.loc[f.test_start:f.test_end]
        model = model_factory()
        model.fit(train[feature_cols], train[TARGET_COL])
        qp = model.predict(test[feature_cols])
        res = pd.DataFrame(qp, index=test.index, columns=[qcol(q) for q in quantiles])
        res.insert(0, "y", test[TARGET_COL].to_numpy())
        res.insert(0, "ticker", test["ticker"].to_numpy())
        res["fold"] = f.fold
        out.append(res)
    return pd.concat(out)
