"""Saving prediction files together with a fingerprint of how they were made.

Problem this solves: if you rebuild the features but forget to re-run one of the
models, its old predictions would silently be compared with new ones. Every
preds_<model>.parquet now has a preds_<model>.meta.json holding a fingerprint of
(panel.parquet + fold settings). summary.py refuses to compare mismatches.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from quantcast.config import PROJECT_ROOT, load_config


def processed_dir() -> Path:
    return PROJECT_ROOT / load_config()["features"]["processed_dir"]


def data_fingerprint() -> str:
    """Changes whenever the panel data or the walk-forward settings change."""
    cfg = load_config()
    h = hashlib.sha1()
    h.update((processed_dir() / "panel.parquet").read_bytes())
    settings = {
        "horizon": cfg["features"]["horizon"],
        **{k: cfg["evaluation"][k] for k in ("quantiles", "min_train_days", "test_days")},
    }
    h.update(json.dumps(settings, sort_keys=True).encode())
    return h.hexdigest()[:16]


def save_preds(preds: pd.DataFrame, name: str) -> None:
    proc = processed_dir()
    preds.to_parquet(proc / f"preds_{name}.parquet")
    meta = {"fingerprint": data_fingerprint(), "rows": int(len(preds)),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (proc / f"preds_{name}.meta.json").write_text(json.dumps(meta, indent=2))


def find_stale(proc: Path, fingerprint: str) -> list[str]:
    """Models whose predictions are missing a fingerprint or were made from different data."""
    stale = []
    for f in sorted(proc.glob("preds_*.parquet")):
        name = f.stem.removeprefix("preds_")
        meta = proc / f"preds_{name}.meta.json"
        if not meta.exists() or json.loads(meta.read_text()).get("fingerprint") != fingerprint:
            stale.append(name)
    return stale
