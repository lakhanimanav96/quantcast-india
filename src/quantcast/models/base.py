"""Common interface so every model (baseline, XGBoost, LSTM, Transformer)
can be evaluated by exactly the same walk-forward code."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class QuantileModel(ABC):
    def __init__(self, quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)):
        self.quantiles = tuple(quantiles)

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "QuantileModel":
        ...

    @abstractmethod
    def _predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return array of shape (n_samples, n_quantiles)."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        # Independently trained quantiles can "cross" (q90 < q50). Sorting along
        # the quantile axis is the standard simple fix (monotone rearrangement).
        return np.sort(self._predict(X), axis=1)
