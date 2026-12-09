"""Turn the (date x ticker) feature panel into sliding windows for LSTM / Transformer.

Sample (ticker, t) = the last `lookback` days of features up to and including t,
and the label is the same forward return used everywhere else.

Memory: instead of materialising an (N, lookback, F) array (hundreds of MB), we
keep one (rows, F) array and gather windows on demand with row indices.

Leakage: a window ending at t only contains rows <= t of the SAME ticker.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantcast.features.build import TARGET_COL


@dataclass
class SequenceData:
    feats: np.ndarray          # (R, F) float32, ticker-major, date-ordered inside each ticker
    end_rows: np.ndarray       # (N,) row of each window's last day
    y: np.ndarray              # (N,) forward return label
    meta: pd.DataFrame         # N rows: Date, ticker, vol_20d (raw, unscaled)
    lookback: int
    feature_cols: list[str]

    def __post_init__(self):
        self._offsets = np.arange(-self.lookback + 1, 1)

    def batch(self, idx: np.ndarray, feats: np.ndarray | None = None) -> np.ndarray:
        """Windows for sample indices `idx` -> array (len(idx), lookback, F)."""
        src = self.feats if feats is None else feats
        rows = self.end_rows[idx][:, None] + self._offsets[None, :]
        return src[rows]

    def __len__(self) -> int:
        return len(self.end_rows)


def make_sequences(panel: pd.DataFrame, feature_cols: list[str], lookback: int) -> SequenceData:
    feats, end_rows, ys, metas = [], [], [], []
    base = 0
    for ticker, g in panel.groupby("ticker", sort=False):
        g = g.sort_index()
        n = len(g)
        feats.append(g[feature_cols].to_numpy(np.float32))
        if n >= lookback:
            ends = np.arange(lookback - 1, n)
            end_rows.append(base + ends)
            ys.append(g[TARGET_COL].to_numpy(np.float32)[ends])
            metas.append(pd.DataFrame({
                "Date": g.index[ends], "ticker": ticker,
                "vol_20d": g["vol_20d"].to_numpy(np.float32)[ends],
            }))
        base += n
    return SequenceData(
        feats=np.concatenate(feats), end_rows=np.concatenate(end_rows),
        y=np.concatenate(ys), meta=pd.concat(metas, ignore_index=True),
        lookback=lookback, feature_cols=list(feature_cols),
    )
