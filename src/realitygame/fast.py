"""Compiled (numba) kernels for long runs.

Two simulators that record the market inefficiency r_t = D(q_t || p_t), the
expected log-return of an infinitesimal rational player (paper, Sec. 5):

* ``finite_inefficiency``     the actual game with N fixed-strategy agents
  (the paper's Figure 5 uses N = 3000). Cost O(N) per toss.

* ``continuum_inefficiency``  the N -> infinity limit with strategies spread
  uniformly over [0, 1] and equal initial wealth. After t tosses with h heads,
  wealth over strategies is proportional to s^h (1 - s)^(t - h), a Beta(h+1, t-h+1)
  density, so the total wager is Laplace's rule of succession

      p_t = (h + 1) / (t + 2).

  The game then reduces to a generalised Polya urn (Hill, Lane & Sudderth 1980):
  an urn that starts with one red and one black ball, and at each step adds a red
  ball with probability q(fraction red). Cost O(1) per toss, so we can run
  millions of tosses.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from .maps import RealityMap, q_scalar


@njit(cache=True)
def _kl(q, p):
    r = 0.0
    if q > 0.0:
        r += q * np.log(q / p)
    if q < 1.0:
        r += (1.0 - q) * np.log((1.0 - q) / (1.0 - p))
    return r


@njit(parallel=True)  # no cache: it would not see edits to maps.q_scalar
def _finite_kernel(kind, theta, s, w0, n_rounds, rec_t, seeds):
    n_runs = seeds.size
    n_rec = rec_t.size
    n = s.size
    r_out = np.empty((n_rec, n_runs))
    p_out = np.empty((n_rec, n_runs))
    for run in prange(n_runs):
        np.random.seed(seeds[run])
        w = w0.copy()
        k = 0
        for t in range(n_rounds):
            p = 0.0
            for i in range(n):
                p += s[i] * w[i]
            q = q_scalar(kind, theta, p)
            if k < n_rec and rec_t[k] == t:
                r_out[k, run] = _kl(q, p)
                p_out[k, run] = p
                k += 1
            if np.random.random() < q:
                inv = 1.0 / p
                for i in range(n):
                    w[i] *= s[i] * inv
                    if w[i] < 1e-280:  # avoid slow denormal arithmetic
                        w[i] = 0.0
            else:
                inv = 1.0 / (1.0 - p)
                for i in range(n):
                    w[i] *= (1.0 - s[i]) * inv
                    if w[i] < 1e-280:
                        w[i] = 0.0
    return r_out, p_out


@njit(parallel=True)  # no cache: it would not see edits to maps.q_scalar
def _continuum_kernel(kind, theta, n_rounds, rec_t, seeds):
    n_runs = seeds.size
    n_rec = rec_t.size
    r_out = np.empty((n_rec, n_runs))
    p_out = np.empty((n_rec, n_runs))
    for run in prange(n_runs):
        np.random.seed(seeds[run])
        h = 0
        k = 0
        for t in range(n_rounds):
            p = (h + 1.0) / (t + 2.0)
            q = q_scalar(kind, theta, p)
            if k < n_rec and rec_t[k] == t:
                r_out[k, run] = _kl(q, p)
                p_out[k, run] = p
                k += 1
            if np.random.random() < q:
                h += 1
    return r_out, p_out


def log_times(n_rounds: int, per_decade: int = 20) -> np.ndarray:
    """Roughly log-spaced, unique recording times in [1, n_rounds)."""
    t = np.unique(np.logspace(0, np.log10(n_rounds - 1), int(per_decade * np.log10(n_rounds)) + 1).astype(np.int64))
    return t[(t >= 1) & (t < n_rounds)]


def _seeds(seed: int, n_runs: int) -> np.ndarray:
    return np.random.SeedSequence(seed).generate_state(n_runs).astype(np.int64)


def finite_inefficiency(
    reality_map: RealityMap,
    strategies: np.ndarray,
    n_rounds: int,
    n_runs: int,
    seed: int = 0,
    wealth0: np.ndarray | None = None,
    rec_t: np.ndarray | None = None,
):
    """Run the N-agent game; return (times, r[time, run], p[time, run])."""
    s = np.ascontiguousarray(strategies, dtype=np.float64)
    w0 = np.full(s.size, 1.0 / s.size) if wealth0 is None else np.asarray(wealth0, float) / np.sum(wealth0)
    rec_t = log_times(n_rounds) if rec_t is None else np.asarray(rec_t, np.int64)
    r, p = _finite_kernel(reality_map.kind, float(reality_map.theta), s, w0, n_rounds, rec_t, _seeds(seed, n_runs))
    return rec_t, r, p


def continuum_inefficiency(
    reality_map: RealityMap,
    n_rounds: int,
    n_runs: int,
    seed: int = 0,
    rec_t: np.ndarray | None = None,
):
    """Run the continuum (urn) limit; return (times, r[time, run], p[time, run])."""
    rec_t = log_times(n_rounds) if rec_t is None else np.asarray(rec_t, np.int64)
    r, p = _continuum_kernel(reality_map.kind, float(reality_map.theta), n_rounds, rec_t, _seeds(seed, n_runs))
    return rec_t, r, p


def fit_power_law(t, r, t_min, t_max):
    """Least-squares slope of log r vs log t on [t_min, t_max]. Returns gamma = -slope."""
    t = np.asarray(t, float)
    r = np.asarray(r, float)
    m = (t >= t_min) & (t <= t_max) & (r > 0)
    slope, _ = np.polyfit(np.log(t[m]), np.log(r[m]), 1)
    return -slope
