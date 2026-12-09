import numpy as np
import pandas as pd

from quantcast.evaluation.summary import align_predictions


def make_preds(drop_first_n=0):
    idx = pd.bdate_range("2020-01-01", periods=10, name="Date")
    rows = []
    for t in ("A.NS", "B.NS"):
        d = pd.DataFrame({"ticker": t, "y": 0.0, "q10": -1.0, "q50": 0.0, "q90": 1.0, "fold": 0}, index=idx)
        rows.append(d.iloc[drop_first_n:] if t == "B.NS" else d)
    return pd.concat(rows).sort_index()


def test_align_keeps_only_rows_every_model_has():
    full, short = make_preds(0), make_preds(3)          # 'short' lacks B.NS's first 3 days
    aligned, report = align_predictions({"full": full, "short": short})
    assert len(aligned["full"]) == len(aligned["short"]) == 17
    assert report.loc["full", "dropped"] == 3 and report.loc["short", "dropped"] == 0
    keys = lambda p: set(zip(p.index, p["ticker"]))     # row ORDER does not matter, the SET does
    assert keys(aligned["full"]) == keys(aligned["short"])


def test_align_restricts_to_common_folds():
    a, b = make_preds(), make_preds()
    b["fold"] = 1
    b2 = make_preds(); b2["fold"] = 0
    aligned, _ = align_predictions({"a": pd.concat([a, b]), "b": b2})
    assert set(aligned["a"]["fold"]) == {0}
