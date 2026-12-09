"""Shared training loop for sequence models (LSTM now, Transformer next).

Design choices worth being able to explain:
  * Pinball (quantile) loss, same as every other model.
  * Feature scaling is fitted on training rows only (no leakage), then clipped to +-5 sd.
  * vol_scaled: the net predicts z = y / (vol_20d * sqrt(h)); output is rescaled back.
  * Early stopping on a held-out block of the LAST training dates, separated from
    the fit data by a purge gap of `horizon` days (same overlap issue as in walk-forward).
  * Each epoch uses a random subset of windows: consecutive windows overlap heavily,
    so this speeds training a lot at almost no cost.
"""
from __future__ import annotations

import copy
import logging
from typing import Callable

import numpy as np
import torch
from torch import nn

from quantcast.features.sequences import SequenceData

log = logging.getLogger(__name__)


def pinball_torch(pred: torch.Tensor, y: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    diff = y.unsqueeze(1) - pred
    return torch.maximum(q * diff, (q - 1) * diff).mean()


class SeqQuantileModel:
    def __init__(self, net_builder: Callable[[int, int], nn.Module], horizon: int = 5,
                 quantiles=(0.1, 0.5, 0.9), epochs: int = 25, patience: int = 4,
                 batch_size: int = 512, lr: float = 2e-3, weight_decay: float = 1e-4,
                 epoch_frac: float = 0.33, val_frac: float = 0.15, seed: int = 42,
                 vol_scaled: bool = True, clip: float = 5.0):
        self.net_builder, self.horizon, self.quantiles = net_builder, horizon, tuple(quantiles)
        self.epochs, self.patience, self.batch_size = epochs, patience, batch_size
        self.lr, self.weight_decay = lr, weight_decay
        self.epoch_frac, self.val_frac, self.seed = epoch_frac, val_frac, seed
        self.vol_scaled, self.clip = vol_scaled, clip

    # ---------------------------------------------------------------- helpers
    def _scale_all(self, data: SequenceData) -> np.ndarray:
        if not self.vol_scaled:
            return np.ones(len(data), dtype=np.float32)
        vol = np.maximum(data.meta["vol_20d"].to_numpy(np.float32), 1e-4)
        return vol * np.float32(np.sqrt(self.horizon))

    def _val_loss(self, net, Xs, data, idx, yz, qt) -> float:
        net.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(idx), 4096):
                b = idx[i:i + 4096]
                pred = net(torch.from_numpy(data.batch(b, Xs)))
                total += pinball_torch(pred, torch.from_numpy(yz[b]), qt).item() * len(b)
                n += len(b)
        return total / max(n, 1)

    # -------------------------------------------------------------------- fit
    def fit(self, data: SequenceData, train_idx: np.ndarray) -> "SeqQuantileModel":
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        # time-ordered split: fit | purge gap | validation (the most recent dates)
        dates = data.meta["Date"].to_numpy()[train_idx]
        ud = np.unique(dates)
        n_val = max(int(len(ud) * self.val_frac), 1)
        last_fit_pos = len(ud) - n_val - self.horizon - 1
        if last_fit_pos < 1:
            raise ValueError("Not enough training dates for the validation split")
        fit_idx = train_idx[dates <= ud[last_fit_pos]]
        val_idx = train_idx[dates >= ud[-n_val]]
        self.split_info_ = (ud[last_fit_pos], ud[-n_val])

        # scaling statistics from fit rows only
        fit_feats = data.feats[data.end_rows[fit_idx]]
        self.mu_, self.sd_ = fit_feats.mean(0), fit_feats.std(0) + 1e-8
        self.scaled_ = np.clip((data.feats - self.mu_) / self.sd_, -self.clip, self.clip).astype(np.float32)
        self.scale_all_ = self._scale_all(data)
        yz = (data.y / self.scale_all_).astype(np.float32)

        qt = torch.tensor(self.quantiles, dtype=torch.float32)
        net = self.net_builder(data.feats.shape[1], len(self.quantiles))
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        best, best_state, bad, self.history_ = float("inf"), None, 0, []
        n_use = min(len(fit_idx), max(int(len(fit_idx) * self.epoch_frac), self.batch_size))
        for epoch in range(self.epochs):
            net.train()
            perm = rng.choice(fit_idx, size=n_use, replace=False)
            run, cnt = 0.0, 0
            for i in range(0, len(perm), self.batch_size):
                b = perm[i:i + self.batch_size]
                xb = torch.from_numpy(data.batch(b, self.scaled_))
                loss = pinball_torch(net(xb), torch.from_numpy(yz[b]), qt)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                run, cnt = run + loss.item() * len(b), cnt + len(b)
            val = self._val_loss(net, self.scaled_, data, val_idx, yz, qt)
            self.history_.append((epoch, run / cnt, val))
            if val < best - 1e-6:
                best, best_state, bad = val, copy.deepcopy(net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        net.load_state_dict(best_state)
        self.net_ = net.eval()
        self.best_epoch_ = int(np.argmin([h[2] for h in self.history_]))
        return self

    # ---------------------------------------------------------------- predict
    def predict(self, data: SequenceData, idx: np.ndarray) -> np.ndarray:
        out = []
        with torch.no_grad():
            for i in range(0, len(idx), 4096):
                b = idx[i:i + 4096]
                out.append(self.net_(torch.from_numpy(data.batch(b, self.scaled_))).numpy())
        pred = np.concatenate(out) * self.scale_all_[idx][:, None]
        return np.sort(pred, axis=1)          # fix quantile crossing
