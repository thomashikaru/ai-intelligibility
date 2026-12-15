"""Pooled values, cluster-bootstrap intervals and paired round-trip tests (paper B.4).

Every measure is a **pooled** value: a sum of numerators over a sum of denominators
across the rows of a group (documents or sentences), optionally transformed at the end
(x 1,000 for a rate per thousand, 2 ** x for a perplexity), or several such ratios
combined with fixed weights (the direct standardization of dependency length). Pooling
rather than averaging per-document rates is what makes a 600-word reply count for more
than a 6-word one.

Intervals resample whole **clusters** (conversations, or essays) with replacement,
within strata if given (essays within their prompt), and re-pool: a 95% percentile
interval from 2,000 draws. A round-trip difference is tested with a stratified
delete-one-cluster jackknife over the same clusters, referred to Student's t with
(clusters - strata) degrees of freedom, two-sided.
"""
from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

N_BOOT = 2000
CI = 0.95
BOOT_SEED = 20260926


class Pooled:
    """A pooled value built from per-row numerators and denominators."""

    def __init__(self, num: Callable[[pd.DataFrame], np.ndarray],
                 den: Callable[[pd.DataFrame], np.ndarray],
                 post: Callable[[np.ndarray], np.ndarray] = lambda x: x,
                 weights: np.ndarray | None = None):
        self.num, self.den, self.post = num, den, post
        self.weights = None if weights is None else np.asarray(weights, dtype=float)

    def parts(self, g: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        n = np.asarray(self.num(g), dtype=float)
        d = np.asarray(self.den(g), dtype=float)
        return (n[:, None], d[:, None]) if n.ndim == 1 else (n, d)

    def finish(self, num, den):
        num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.where(den > 0, num / den, np.nan)
        if self.weights is None:
            return self.post(ratio[..., 0])
        return self.post((ratio * self.weights).sum(axis=-1))

    def __call__(self, g: pd.DataFrame) -> float:
        n, d = self.parts(g)
        return float(self.finish(n.sum(axis=0), d.sum(axis=0)))


def _col(name: str) -> Callable[[pd.DataFrame], np.ndarray]:
    return lambda g: g[name].to_numpy(dtype=float)


def rate_per_1k(count: str, exposure: str) -> Pooled:
    return Pooled(lambda g: 1000.0 * g[count].to_numpy(dtype=float), _col(exposure))


def perplexity(sum_bits: str, slots: str) -> Pooled:
    return Pooled(_col(sum_bits), _col(slots), post=lambda x: 2.0 ** x)


def standardized(num_cols: list[str], den_cols: list[str], weights) -> Pooled:
    return Pooled(lambda g: g[num_cols].to_numpy(dtype=float),
                  lambda g: g[den_cols].to_numpy(dtype=float), weights=weights)


def rng_for(*key: str) -> np.random.Generator:
    """One generator per cell, keyed by what the cell is, so an interval does not move
    when other cells are added or computed first."""
    return np.random.default_rng([BOOT_SEED, zlib.crc32("|".join(key).encode())])


def _cluster_sums(g: pd.DataFrame, value: Pooled, cluster: str,
                  strata: str | None) -> tuple[pd.DataFrame, int]:
    num, den = value.parts(g)
    k = num.shape[1]
    frame = pd.DataFrame(np.hstack([num, den]),
                         columns=[f"n{i}" for i in range(k)] + [f"d{i}" for i in range(k)])
    frame["_cluster"] = g[cluster].to_numpy()
    frame["_stratum"] = g[strata].to_numpy() if strata else 0
    u = frame.groupby(["_stratum", "_cluster"], sort=True).sum()
    return u, k


def boot_pooled(g: pd.DataFrame, value: Pooled, rng: np.random.Generator, cluster: str,
                strata: str | None = None, n_boot: int = N_BOOT) -> np.ndarray:
    u, k = _cluster_sums(g, value, cluster, strata)
    u = u.reset_index()
    tot_n, tot_d = np.zeros((n_boot, k)), np.zeros((n_boot, k))
    for _, s in u.groupby("_stratum", sort=True):
        idx = rng.integers(0, len(s), size=(n_boot, len(s)))
        tot_n += s[[f"n{i}" for i in range(k)]].to_numpy()[idx].sum(axis=1)
        tot_d += s[[f"d{i}" for i in range(k)]].to_numpy()[idx].sum(axis=1)
    return value.finish(tot_n, tot_d)


def interval(draws: np.ndarray, ci: float = CI) -> tuple[float, float]:
    if not np.isfinite(draws).any():
        return float("nan"), float("nan")
    lo, hi = np.nanpercentile(draws, [50 * (1 - ci), 50 * (1 + ci)])
    return float(lo), float(hi)


def difference_test(orig: pd.DataFrame, rt: pd.DataFrame, value: Pooled, cluster: str,
                    strata: str | None, rng: np.random.Generator,
                    n_boot: int = N_BOOT) -> dict:
    """Round trip minus original, both pooled over the same clusters.

    SE: stratified delete-one-cluster jackknife of the difference (each replicate drops
    one cluster from both versions, keeping the pairing). p: two-sided, Student's t with
    clusters - strata degrees of freedom. Also the paired percentile-bootstrap interval
    of the difference."""
    from scipy import stats as sps

    uo, k = _cluster_sums(orig, value, cluster, strata)
    ur, _ = _cluster_sums(rt, value, cluster, strata)
    idx = uo.index.intersection(ur.index)
    if not (len(idx) == len(uo) == len(ur)):
        raise ValueError("the original and the round trip have different clusters")
    o, r = uo.loc[idx].to_numpy(), ur.loc[idx].to_numpy()

    def pooled(a):
        return value.finish(a[..., :k], a[..., k:])
    diff = float(pooled(r.sum(axis=0)) - pooled(o.sum(axis=0)))
    stratum = idx.get_level_values(0).to_numpy()
    var = 0.0
    for h in pd.unique(stratum):
        m = stratum == h
        n_h = int(m.sum())
        rep = pooled(r.sum(axis=0) - r[m]) - pooled(o.sum(axis=0) - o[m])
        var += (n_h - 1) / n_h * float(((rep - rep.mean()) ** 2).sum())
    df = len(idx) - len(pd.unique(stratum))
    se = float(np.sqrt(var))
    p = float(2 * sps.t.sf(abs(diff) / se, df)) if np.isfinite(se) and se > 0 and df > 0 \
        else float("nan")
    draws_o, draws_r = np.zeros((n_boot, 2 * k)), np.zeros((n_boot, 2 * k))
    for h in pd.unique(stratum):
        pos = np.flatnonzero(stratum == h)
        pick = pos[rng.integers(0, len(pos), size=(n_boot, len(pos)))]
        draws_o += o[pick].sum(axis=1)
        draws_r += r[pick].sum(axis=1)
    lo, hi = interval(pooled(draws_r) - pooled(draws_o))
    return {"diff": diff, "se_jackknife": se, "df": df, "p": p, "n_clusters": len(idx),
            "boot_diff_lo": lo, "boot_diff_hi": hi}


def unit_values(g: pd.DataFrame, value: Pooled, cluster: str,
                strata: str | None) -> pd.Series:
    """The measure per cluster, indexed by stratum; undefined clusters dropped."""
    u, k = _cluster_sums(g, value, cluster, strata)
    a = u.to_numpy()
    v = pd.Series(np.asarray(value.finish(a[:, :k], a[:, k:]), dtype=float),
                  index=u.index.get_level_values(0))
    return v[np.isfinite(v)]


@dataclass
class PooledSD:
    """SD pooled over groups: sqrt(sum of squared deviations from each group's mean /
    sum of (n - 1))."""
    ss: float = 0.0
    df: int = 0

    def add(self, v: pd.Series) -> None:
        for _, x in v.groupby(level=0):
            if len(x) > 1:
                self.ss += float(((x - x.mean()) ** 2).sum())
                self.df += len(x) - 1

    @property
    def sd(self) -> float:
        return float(np.sqrt(self.ss / self.df)) if self.df else float("nan")


def bh(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjusted p-values over the non-missing p given."""
    q = pd.Series(np.nan, index=p.index)
    v = p.dropna()
    if len(v):
        order = v.sort_values()
        m = len(order)
        adj = (order * m / np.arange(1, m + 1))[::-1].cummin()[::-1].clip(upper=1.0)
        q.loc[adj.index] = adj
    return q
