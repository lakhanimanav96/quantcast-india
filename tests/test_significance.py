import numpy as np
import pandas as pd

from quantcast.evaluation.significance import compare_to, dm_test, fold_wins, row_pinball

Q = (0.1, 0.5, 0.9)


def test_dm_detects_a_real_mean_shift_and_ignores_noise():
    rng = np.random.default_rng(0)
    _, t_noise, p_noise = dm_test(rng.normal(0, 1, 2000), lag=10)
    _, t_real, p_real = dm_test(rng.normal(0.2, 1, 2000), lag=10)
    assert p_noise > 0.01 and abs(t_noise) < 3
    assert t_real > 4 and p_real < 1e-4


def test_hac_is_more_conservative_than_naive_for_autocorrelated_losses():
    rng = np.random.default_rng(1)
    e = rng.normal(0, 1, 3000)
    d = np.convolve(e, np.ones(5) / 5, mode="valid") + 0.02      # overlapping-window style MA(4)
    _, t_naive, _ = dm_test(d, lag=0)
    _, t_hac, _ = dm_test(d, lag=10)
    assert abs(t_hac) < abs(t_naive)


def make_preds(width, n_days=300, n_folds=3, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n_days, name="Date")
    y = rng.normal(0, 0.02, n_days)
    return pd.DataFrame({"ticker": "A.NS", "y": y, "q10": -width, "q50": 0.0, "q90": width,
                         "fold": np.repeat(np.arange(n_folds), n_days // n_folds)}, index=idx)


def test_pinball_is_lowest_for_correctly_sized_band():
    good, too_narrow = make_preds(0.026), make_preds(0.002)
    assert row_pinball(good, Q).mean() < row_pinball(too_narrow, Q).mean()


def test_fold_wins_and_compare_to_rank_correctly():
    good, bad = make_preds(0.026), make_preds(0.002)
    assert fold_wins(good, bad, Q) == (3, 3)
    t = compare_to("bad", {"bad": bad, "good": good}, Q, lag=10)
    assert t.loc["good", "skill_%"] > 0 and t.loc["good", "p_value"] < 0.05
    assert t.loc["good", "folds_won"] == "3/3"
