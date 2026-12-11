"""XGBoost quantile regression (gradient-boosted trees).

One model predicts all quantiles at once (objective 'reg:quantileerror',
requires xgboost >= 2.0).

vol_scaled=True trains on z = y / (vol_20d * sqrt(h)) instead of raw y, then
multiplies predictions back. This removes the obvious 'volatile periods have
bigger returns' effect, so the trees can focus on what is left.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from quantcast.models.base import QuantileModel

DEFAULT_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.03,
    max_depth=3,            # shallow trees: financial data is very noisy
    min_child_weight=50,    # each leaf must be supported by many samples
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=5.0,
    tree_method="hist",
    random_state=42,
    n_jobs=-1,
)


class XGBQuantile(QuantileModel):
    def __init__(self, horizon: int = 5, quantiles=(0.1, 0.5, 0.9),
                 vol_scaled: bool = False, **params):
        super().__init__(quantiles)
        self.horizon, self.vol_scaled = horizon, vol_scaled
        self.params = {**DEFAULT_PARAMS, **params}

    def _scale(self, X: pd.DataFrame) -> np.ndarray:
        if not self.vol_scaled:
            return np.ones((len(X), 1))
        return (X["vol_20d"].to_numpy() * np.sqrt(self.horizon))[:, None]

    def fit(self, X: pd.DataFrame, y: pd.Series):
        target = y.to_numpy() / self._scale(X).ravel()
        self.model_ = xgb.XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=np.asarray(self.quantiles),
            **self.params,
        )
        self.model_.fit(X, target)
        return self

    def _predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X) * self._scale(X)

    def save(self, path) -> None:
        """Persist the trained booster (XGBoost's portable JSON format)."""
        self.model_.save_model(str(path))

    @classmethod
    def load(cls, path, horizon: int, quantiles, vol_scaled: bool) -> "XGBQuantile":
        m = cls(horizon, quantiles, vol_scaled=vol_scaled)
        m.model_ = xgb.XGBRegressor()
        m.model_.load_model(str(path))
        return m

    def shap_values(self, X: pd.DataFrame, quantile: float = 0.5) -> pd.DataFrame:
        """Exact TreeSHAP values from XGBoost itself (no extra 'shap' package).
        Each row: how much every feature pushed this prediction up/down vs the
        average. Returned in the units the model was trained in."""
        contribs = self.model_.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
        qi = self.quantiles.index(quantile)
        contribs = contribs[:, qi, :] if contribs.ndim == 3 else contribs
        return pd.DataFrame(contribs, index=X.index, columns=[*X.columns, "bias"])
