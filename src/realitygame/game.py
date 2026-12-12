"""Reference (pure NumPy) simulation of the binary reality game.

N agents bet on a coin toss. Agent i always bets a fixed fraction s_i of its
wealth on heads and 1 - s_i on tails. The total wager on heads is

    p = sum_i s_i w_i            (wealth is normalised so sum_i w_i = 1)

The coin lands heads with probability q(p), where q is the reality map. Betting
is pari-mutuel with no house take, so the winners split the whole pot in
proportion to what they put on the winning side:

    heads:  w_i <- s_i w_i / p
    tails:  w_i <- (1 - s_i) w_i / (1 - p)

This module simulates many independent runs at once (vectorised over runs).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .maps import RealityMap


def uniform_strategies(n: int) -> np.ndarray:
    """n strategies evenly spaced on (0, 1): s_k = k / (n + 1). The paper uses n = 29."""
    return np.arange(1, n + 1) / (n + 1)


@dataclass
class Trajectory:
    """Output of :func:`play`. Arrays are indexed [round, run]."""

    p: np.ndarray | None  # total wager on heads before each toss (None if keep_path=False)
    q: np.ndarray | None  # probability of heads used for each toss
    heads: np.ndarray | None  # outcome of each toss
    n_heads: np.ndarray  # number of heads in each run, shape (n_runs,)
    wealth: np.ndarray  # final wealth, shape (n_runs, n_strategies)
    wealth_history: np.ndarray | None = None  # (n_rounds + 1, n_runs, n_strategies)


def play(
    reality_map: RealityMap,
    strategies: np.ndarray,
    n_rounds: int,
    n_runs: int = 1,
    wealth0: np.ndarray | None = None,
    seed: int | None = None,
    record_wealth: bool = False,
    keep_path: bool = True,
) -> Trajectory:
    """Simulate ``n_runs`` independent games of ``n_rounds`` tosses each.

    Toss t is heads with probability q(p_t), where p_t is the wager placed on
    toss t (the paper's convention).

    ``keep_path=False`` skips storing p, q and the outcomes for every round
    (only the head counts and final wealth are returned), to save memory on
    runs with many tosses.
    """
    s = np.asarray(strategies, dtype=float)
    n = s.size
    if wealth0 is None:
        wealth0 = np.full(n, 1.0 / n)
    w = np.tile(np.asarray(wealth0, dtype=float) / np.sum(wealth0), (n_runs, 1))
    rng = np.random.default_rng(seed)

    P = np.empty((n_rounds, n_runs)) if keep_path else None
    Q = np.empty((n_rounds, n_runs)) if keep_path else None
    H = np.empty((n_rounds, n_runs), dtype=bool) if keep_path else None
    n_heads = np.zeros(n_runs, dtype=np.int64)
    hist = np.empty((n_rounds + 1, n_runs, n)) if record_wealth else None
    if record_wealth:
        hist[0] = w

    for t in range(n_rounds):
        p = w @ s
        q = reality_map(p)
        heads = rng.random(n_runs) < q

        # Pari-mutuel payout: winners share the pot in proportion to their bets.
        w *= np.where(heads[:, None], s, 1.0 - s)
        w /= np.where(heads, p, 1.0 - p)[:, None]

        n_heads += heads
        if keep_path:
            P[t], Q[t], H[t] = p, q, heads
        if record_wealth:
            hist[t + 1] = w

    return Trajectory(p=P, q=Q, heads=H, n_heads=n_heads, wealth=w, wealth_history=hist)


def kl_bernoulli(q, p):
    """KL divergence D(q || p) between Bernoulli(q) and Bernoulli(p), in nats.

    This is the expected log-return of an infinitesimally small rational player
    (eq. 23 of the paper evaluated at its optimum s = q), i.e. the paper's
    measure of how inefficient the market is.
    """
    q = np.asarray(q, dtype=float)
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(q > 0, q * np.log(q / p), 0.0)
        b = np.where(q < 1, (1 - q) * np.log((1 - q) / (1 - p)), 0.0)
    return a + b
