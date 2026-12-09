"""Baselines. Any real model must beat these, otherwise it adds no value."""
from __future__ import annotations

import numpy as np
import pandas as pd

from quantcast.models.base import QuantileModel


class HistoricalQuantiles(QuantileModel):
    """Always predicts the unconditional quantiles of past training returns.
    'Tomorrow looks like the average of history.' The simplest honest baseline."""

    def fit(self, X, y):
        self.q_ = np.quantile(y.to_numpy(), self.quantiles)
        return self

    def _predict(self, X):
        return np.tile(self.q_, (len(X), 1))


class VolScaledQuantiles(QuantileModel):
    """Stronger baseline: the spread of forecasts follows recent volatility.

    Learn the quantiles of the standardised return z = y / (vol_20d * sqrt(h))
    on training data, then rescale by each day's current volatility. This
    captures volatility clustering, the main predictable thing in returns.
    """

    def __init__(self, horizon: int = 5, quantiles=(0.1, 0.5, 0.9)):
        super().__init__(quantiles)
        self.horizon = horizon

    def _scale(self, X: pd.DataFrame) -> np.ndarray:
        return (X["vol_20d"].to_numpy() * np.sqrt(self.horizon))[:, None]

    def fit(self, X, y):
        z = y.to_numpy()[:, None] / self._scale(X)
        self.zq_ = np.quantile(z[np.isfinite(z)], self.quantiles)
        return self

    def _predict(self, X):
        return self._scale(X) * self.zq_[None, :]
