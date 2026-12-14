"""Predicted power-law exponents for the decay of the inefficiency r_t ~ t^(-gamma).

Near a fixed point p* = q(p*) with slope mu = q'(p*) < 1, the wager follows the
stochastic-approximation recursion (paper, eq. 15)

    y_{t+1} = y_t - (1 - mu) y_t / t + xi_t / t,     y = p - p*,

with xi_t a zero-mean coin-toss noise of variance sigma^2 = p*(1 - p*).

Two predictions are implemented:

``gamma_paper``  -- Section 7.3 of Cherkashin, Farmer & Lloyd (2009), resting on the fluctuation estimate in Section 5.5, eq. (22):
    interior p*: gamma = 1 if mu < 0, else 1 - mu
    endpoint p*: gamma = (1 - mu) / 2

``gamma_sa``     -- solving the recursion for E[y^2] directly:
    E[y_{t+1}^2] = (1 - (1-mu)/t)^2 E[y_t^2] + sigma^2 / t^2
    which gives E[y^2] ~ t^-1 if mu < 1/2 and ~ t^(-2(1-mu)) if mu > 1/2
    (log t / t at mu = 1/2). Since r ~ y^2 at an interior point,
    interior p*: gamma = min(1, 2 (1 - mu))
    At an endpoint r ~ y (the expansion is linear) and the mean drift
    dE[y]/dt = -(1-mu) E[y]/t dominates, so
    endpoint p*: gamma = 1 - mu
    This is the classical rate for Robbins-Monro stochastic approximation and
    for generalised Polya urns (see e.g. the survey by Pemantle 2007).

The two agree for mu <= 0 and differ by a factor of 2 elsewhere. The
experiments in ``experiments/fig5_inefficiency.py`` measure gamma to compare.
"""

from __future__ import annotations

import numpy as np


def gamma_paper(mu: float, endpoint: bool) -> float:
    if endpoint:
        return (1.0 - mu) / 2.0
    return 1.0 if mu < 0 else 1.0 - mu


def gamma_sa(mu: float, endpoint: bool) -> float:
    if endpoint:
        return 1.0 - mu
    return min(1.0, 2.0 * (1.0 - mu))


def interior_prefactor(mu: float) -> float:
    """For mu < 1/2 at an interior point, r_t ~ A / t with A = (1-mu)^2 / (2 (1 - 2 mu)).

    From r ~ (1/2)(1-mu)^2 y^2 / (p*(1-p*)) and E[y^2] ~ p*(1-p*) / ((1 - 2 mu) t).
    E.g. A = 1/2 for an objective coin, A = 2/3 for q = 1 - p.
    """
    return (1.0 - mu) ** 2 / (2.0 * (1.0 - 2.0 * mu))


def _variance_recursion(mu: float, t_max: int, sigma2: float = 0.25, t0: int = 1):
    """Iterate the linearised variance recursion exactly (used in tests)."""
    v = np.empty(t_max)
    v[0] = sigma2 / t0
    for t in range(1, t_max):
        tt = t + t0
        v[t] = (1 - (1 - mu) / tt) ** 2 * v[t - 1] + sigma2 / tt**2
    return v
