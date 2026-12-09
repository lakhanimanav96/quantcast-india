"""LSTM quantile forecaster: last-timestep hidden state -> one output per quantile."""
from __future__ import annotations

from torch import nn

from quantcast.models.seq_base import SeqQuantileModel


class LSTMNet(nn.Module):
    def __init__(self, n_feat: int, hidden: int, layers: int, dropout: float, n_q: int):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, n_q))

    def forward(self, x):                      # x: (batch, time, features)
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


def lstm_builder(hidden: int = 32, layers: int = 1, dropout: float = 0.2):
    return lambda n_feat, n_q: LSTMNet(n_feat, hidden, layers, dropout, n_q)


def make_lstm(horizon: int, quantiles, deep_cfg: dict | None = None, **overrides) -> SeqQuantileModel:
    c = {**(deep_cfg or {}), **overrides}
    return SeqQuantileModel(
        lstm_builder(c.get("hidden", 32), c.get("layers", 1), c.get("dropout", 0.2)),
        horizon=horizon, quantiles=quantiles,
        epochs=c.get("epochs", 25), patience=c.get("patience", 4),
        batch_size=c.get("batch_size", 512), lr=c.get("lr", 2e-3),
        epoch_frac=c.get("epoch_frac", 0.33), val_frac=c.get("val_frac", 0.15),
        seed=c.get("seed", 42),
    )
