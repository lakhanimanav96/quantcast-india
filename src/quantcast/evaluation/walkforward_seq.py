"""Walk-forward evaluation for sequence models, using the SAME folds as every other model."""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from quantcast.evaluation.metrics import qcol
from quantcast.features.sequences import SequenceData

log = logging.getLogger(__name__)


def run_walk_forward_seq(data: SequenceData, model_factory, folds, quantiles) -> pd.DataFrame:
    dates = data.meta["Date"].to_numpy()
    tickers = data.meta["ticker"].to_numpy()
    out = []
    for f in folds:
        t0 = time.time()
        tr = np.where((dates >= np.datetime64(f.train_start)) & (dates <= np.datetime64(f.train_end)))[0]
        te = np.where((dates >= np.datetime64(f.test_start)) & (dates <= np.datetime64(f.test_end)))[0]
        model = model_factory()
        model.fit(data, tr)
        qp = model.predict(data, te)
        res = pd.DataFrame(qp, index=pd.DatetimeIndex(dates[te], name="Date"),
                           columns=[qcol(q) for q in quantiles])
        res.insert(0, "y", data.y[te])
        res.insert(0, "ticker", tickers[te])
        res["fold"] = f.fold
        out.append(res.sort_index())
        log.info("fold %2d | test %s..%s | n=%d | best_epoch=%d/%d | %.0fs", f.fold,
                 f.test_start.date(), f.test_end.date(), len(te), model.best_epoch_ + 1,
                 len(model.history_), time.time() - t0)
    return pd.concat(out)
