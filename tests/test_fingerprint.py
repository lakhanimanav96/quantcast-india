import json

import pandas as pd

from quantcast.evaluation import io


def test_fingerprint_changes_when_panel_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(io, "PROJECT_ROOT", tmp_path)
    proc = tmp_path / "data" / "processed"
    proc.mkdir(parents=True)
    pd.DataFrame({"a": [1, 2, 3]}).to_parquet(proc / "panel.parquet")
    fp1 = io.data_fingerprint()
    assert fp1 == io.data_fingerprint()                        # stable
    pd.DataFrame({"a": [1, 2, 4]}).to_parquet(proc / "panel.parquet")
    assert io.data_fingerprint() != fp1                        # data changed


def test_find_stale_flags_missing_and_mismatched(tmp_path):
    for name in ("good", "old", "untracked"):
        pd.DataFrame({"a": [1]}).to_parquet(tmp_path / f"preds_{name}.parquet")
    (tmp_path / "preds_good.meta.json").write_text(json.dumps({"fingerprint": "abc"}))
    (tmp_path / "preds_old.meta.json").write_text(json.dumps({"fingerprint": "zzz"}))
    assert sorted(io.find_stale(tmp_path, "abc")) == ["old", "untracked"]
