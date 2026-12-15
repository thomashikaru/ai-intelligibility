import numpy as np
import pandas as pd

from ai_intelligibility import stats as ST


def _frame(rng, n, shift=0.0):
    return pd.DataFrame({"cluster": np.repeat(np.arange(n), 3),
                         "k": rng.poisson(5 + shift, 3 * n), "e": 100})


def test_rate_and_bootstrap():
    rng = np.random.default_rng(0)
    g = _frame(rng, 40)
    v = ST.rate_per_1k("k", "e")
    assert np.isclose(v(g), g["k"].sum() / g["e"].sum() * 1000)
    lo, hi = ST.interval(ST.boot_pooled(g, v, ST.rng_for("t"), "cluster", None, n_boot=500))
    assert lo < v(g) < hi


def test_difference_test_detects_shift_and_not_noise():
    rng = np.random.default_rng(1)
    o = _frame(rng, 60)
    same = o.copy()
    v = ST.rate_per_1k("k", "e")
    r0 = ST.difference_test(o, same, v, "cluster", None, ST.rng_for("a"), n_boot=200)
    assert r0["diff"] == 0
    shifted = o.assign(k=o["k"] + 3)
    r1 = ST.difference_test(o, shifted, v, "cluster", None, ST.rng_for("b"), n_boot=200)
    assert r1["diff"] > 0 and r1["df"] == 59


def test_perplexity_and_bh():
    g = pd.DataFrame({"s": [10.0, 20.0], "n": [5, 5]})
    assert np.isclose(ST.perplexity("s", "n")(g), 2 ** 3)
    q = ST.bh(pd.Series([0.01, 0.04, 0.03, np.nan]))
    assert np.allclose(q.dropna().to_numpy(), [0.03, 0.04, 0.04])
