"""The L-outcome generalisation (a die instead of a coin).

Each agent spreads its wealth over L outcomes with a fixed vector s_i
(entries sum to 1). The total wager on outcome l is p_l = sum_i s_il w_i, the
die shows l with probability q_l(p), and if l comes up

    w_i <- s_il w_i / p_l.

The dice idea and these strategies come from Tyler's blog post Recreating the
Reality Game (tylerb23.github.io). The default strategies are
all 6! = 720 orderings of (1, ..., 6) / 21: every agent bets on every face, no
two agents bet the same way, and the market as a whole starts out uniform.
"""

from __future__ import annotations

import itertools

import numpy as np


def permutation_strategies(n_outcomes: int = 6) -> np.ndarray:
    """All orderings of (1, ..., L) normalised to sum to 1. Shape (L!, L)."""
    base = np.arange(1, n_outcomes + 1)
    return np.array(list(itertools.permutations(base)), dtype=float) / base.sum()


def self_defeating(p: np.ndarray) -> np.ndarray:
    """q_l = (1 - p_l) / (L - 1): the more is bet on a face, the less likely it is."""
    L = p.shape[-1]
    return (1.0 - p) / (L - 1)


def subjective(p: np.ndarray) -> np.ndarray:
    """q = p: each face comes up with exactly the probability the market assigns it."""
    return p.copy()


def play_multi(reality_map, strategies: np.ndarray, n_rounds: int, n_runs: int = 1, seed: int | None = None):
    """Simulate the L-outcome game. Returns (p, q, wealth_final).

    p and q have shape (n_rounds, n_runs, L); wealth_final has shape (n_runs, N).
    """
    S = np.asarray(strategies, dtype=float)
    n, L = S.shape
    rng = np.random.default_rng(seed)
    w = np.full((n_runs, n), 1.0 / n)
    runs = np.arange(n_runs)

    P = np.empty((n_rounds, n_runs, L))
    Q = np.empty((n_rounds, n_runs, L))
    for t in range(n_rounds):
        p = w @ S  # (runs, L): total wager on each face
        q = reality_map(p)
        u = rng.random(n_runs)
        face = np.minimum((np.cumsum(q, axis=1) < u[:, None]).sum(axis=1), L - 1)
        w *= S[:, face].T / p[runs, face][:, None]
        P[t], Q[t] = p, q
    return P, Q, w
