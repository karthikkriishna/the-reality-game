"""Reality maps for the binary (coin-toss) game.

A reality map q(p) gives the probability that the coin lands heads when a
fraction p of all wealth has been wagered on heads.

* objective        q(p) = c                (bets do not matter)
* self-defeating   q(p) = 1 - p            (betting on heads makes heads less likely)
* arctan family    q_a(p), eq. (5) of the paper, slope a at p = 1/2
* subjective       q(p) = p                (reality is whatever the market believes)
* multimodal       q(p) = k p mod 1        (several fixed points + discontinuities)

Every map is evaluated by a single numba-compiled scalar function, ``q_scalar``.
The fast simulation kernels call it directly; ``RealityMap.__call__`` wraps it as a
NumPy ufunc. That keeps exactly one definition of each formula in the codebase.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import float64, int64, njit, vectorize

# Integer codes so that numba kernels can dispatch on the map type.
OBJECTIVE = 0
SELF_DEFEATING = 1
ARCTAN = 2
SUBJECTIVE = 3
MULTIMODAL = 4
LINEAR = 5
PROPORTIONAL = 6


@njit(cache=True)
def q_scalar(kind, theta, p):
    """Probability of heads for map ``kind`` with parameter ``theta`` at wager ``p``."""
    if kind == OBJECTIVE:
        return theta
    if kind == SELF_DEFEATING:
        return 1.0 - p
    if kind == ARCTAN:
        # q_a(p) = 1/2 + arctan( pi a (p - 1/2) / (1 - (2p - 1)^2) ) / pi
        d = 1.0 - (2.0 * p - 1.0) ** 2
        if d <= 0.0:  # p = 0 or 1: take the limit of the formula
            if theta == 0.0:
                return 0.5
            return p if theta > 0.0 else 1.0 - p
        return 0.5 + np.arctan(np.pi * theta * (p - 0.5) / d) / np.pi
    if kind == SUBJECTIVE:
        return p
    if kind == MULTIMODAL:
        return (theta * p) % 1.0
    if kind == LINEAR:
        return 0.5 + theta * (p - 0.5)
    if kind == PROPORTIONAL:
        return theta * p
    return np.nan


@vectorize([float64(int64, float64, float64)], cache=True)
def _q_ufunc(kind, theta, p):
    return q_scalar(kind, theta, p)


@dataclass(frozen=True)
class RealityMap:
    """A reality map q(p). Call it on a float or an array of wagers."""

    kind: int
    theta: float
    label: str

    def __call__(self, p):
        return _q_ufunc(self.kind, float(self.theta), np.asarray(p, dtype=float))

    def slope(self, p, h: float = 1e-7):
        """Numerical derivative q'(p) (one-sided near the endpoints)."""
        p = np.asarray(p, dtype=float)
        lo = np.clip(p - h, 0.0, 1.0)
        hi = np.clip(p + h, 0.0, 1.0)
        return (self(hi) - self(lo)) / (hi - lo)


def objective(c: float = 0.5) -> RealityMap:
    return RealityMap(OBJECTIVE, c, f"objective, q = {c:g}")


def self_defeating() -> RealityMap:
    return RealityMap(SELF_DEFEATING, 0.0, "self-defeating, q = 1 - p")


def arctan_map(alpha: float) -> RealityMap:
    return RealityMap(ARCTAN, alpha, f"arctan, alpha = {alpha:g}")


def subjective() -> RealityMap:
    return RealityMap(SUBJECTIVE, 0.0, "purely subjective, q = p")


def multimodal(k: int = 3) -> RealityMap:
    return RealityMap(MULTIMODAL, float(k), f"multimodal, q = {k}p mod 1")


def linear(mu: float) -> RealityMap:
    """q = 1/2 + mu (p - 1/2): one interior fixed point at 1/2 with slope mu, nothing else.

    Not in the paper. Used to test the convergence exponents without the
    nonlinear effects of the arctan family. Needs |mu| <= 1 to stay in [0, 1].
    """
    return RealityMap(LINEAR, mu, f"linear, mu = {mu:g}")


def proportional(mu: float) -> RealityMap:
    """q = mu p with 0 < mu < 1: a single attracting fixed point at the endpoint p = 0.

    Not in the paper. The endpoint analogue of :func:`linear`.
    """
    return RealityMap(PROPORTIONAL, mu, f"proportional, mu = {mu:g}")


def arctan_endpoint_slope(alpha: float) -> float:
    """Slope of q_alpha at p = 0 (and p = 1): mu = 8 / (pi^2 alpha).

    Near p = 0 the arctan argument is about -pi alpha / (8 p) -> -inf, and
    arctan(x) = -pi/2 - 1/x + O(x^-3), so q_alpha(p) ~ 8 p / (pi^2 alpha).
    """
    return 8.0 / (np.pi**2 * alpha)


# The five maps of Figure 1 / Figure 2 in the paper.
FIGURE_1_MAPS = {
    "a": self_defeating(),
    "b": arctan_map(0.5),
    "c": subjective(),
    "d": arctan_map(1.5),
    "e": multimodal(3),
}
