"""The rational (log-utility) player of Section 4 of the paper.

A rational player with wealth w bets a fraction s on heads against everyone
else. If she wins, her wealth is multiplied by s / p (heads) or (1-s)/(1-p)
(tails), so her expected one-step log-return is (eq. 23)

    r(s) = q log(s / p) + (1 - q) log((1 - s) / (1 - p)),

where p includes her own bet. Here she plays against a single fixed player
with wealth 1 - w who always bets s_other on heads, as in Figure 4.
"""

from __future__ import annotations

import numpy as np

from .maps import RealityMap


def log_return(s, w: float, reality_map: RealityMap, s_other: float = 0.5):
    """Expected one-step log-return r(s) of a rational player with wealth w."""
    s = np.asarray(s, dtype=float)
    p = w * s + (1.0 - w) * s_other
    q = reality_map(p)
    return q * np.log(s / p) + (1.0 - q) * np.log((1.0 - s) / (1.0 - p))


def curvature_at_equilibrium(w: float, q: float, mu: float) -> float:
    """d^2 r / ds^2 at an equilibrium s = q = p, eq. (25):

        (1 - w) / (s (1 - s)) * (2 w mu - (1 + w)),   mu = q'(p).

    Negative means the equilibrium is a local maximum of r, so the rational
    player has no incentive to move away from it.
    """
    return (1.0 - w) / (q * (1.0 - q)) * (2.0 * w * mu - (1.0 + w))


def critical_wealth(mu: float) -> float:
    """Wealth above which a rational player can break a fixed point of slope mu > 1.

    Setting 2 w mu - (1 + w) = 0 gives w* = 1 / (2 mu - 1). For alpha = 2 at
    p = 1/2 (mu = 2) this is 1/3, as in the paper.
    """
    if mu <= 1.0:
        return np.inf
    return 1.0 / (2.0 * mu - 1.0)


def best_response(w: float, reality_map: RealityMap, s_other: float = 0.5, n_grid: int = 20001):
    """Grid search for the s that maximises r(s). Returns (s*, r(s*))."""
    s = np.linspace(0.0, 1.0, n_grid)[1:-1]
    r = log_return(s, w, reality_map, s_other)
    k = int(np.nanargmax(r))
    return s[k], r[k]
