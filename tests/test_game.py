import numpy as np
import pytest
from scipy.stats import binom

from realitygame import (
    FIGURE_1_MAPS,
    arctan_endpoint_slope,
    arctan_map,
    kl_bernoulli,
    linear,
    objective,
    play,
    proportional,
    self_defeating,
    subjective,
    uniform_strategies,
)
from realitygame.fast import continuum_inefficiency, finite_inefficiency, fit_power_law
from realitygame.multi import permutation_strategies, play_multi
from realitygame.multi import self_defeating as sd_multi
from realitygame.multi import subjective as subj_multi
from realitygame.rational import critical_wealth, curvature_at_equilibrium, log_return
from realitygame.theory import _variance_recursion, gamma_sa, interior_prefactor

# ---------------------------------------------------------------- reality maps


@pytest.mark.parametrize("key", list(FIGURE_1_MAPS))
def test_maps_stay_in_unit_interval(key):
    p = np.linspace(0, 1, 1001)
    q = FIGURE_1_MAPS[key](p)
    assert np.all((q >= 0) & (q <= 1))


@pytest.mark.parametrize("alpha", [0.5, 0.75, 1.5, 2.0])
def test_arctan_slopes(alpha):
    m = arctan_map(alpha)
    assert m(0.5) == pytest.approx(0.5)
    assert m.slope(0.5) == pytest.approx(alpha, rel=1e-5)
    # slope at the endpoint: q ~ 8p / (pi^2 alpha)
    assert m(1e-6) / 1e-6 == pytest.approx(arctan_endpoint_slope(alpha), rel=1e-3)


def test_simple_maps():
    p = np.array([0.1, 0.4, 0.8])
    np.testing.assert_allclose(self_defeating()(p), 1 - p)
    np.testing.assert_allclose(subjective()(p), p)
    np.testing.assert_allclose(objective(0.3)(p), 0.3)
    np.testing.assert_allclose(linear(0.5)(p), 0.5 + 0.5 * (p - 0.5))
    np.testing.assert_allclose(proportional(0.5)(p), 0.5 * p)


# ---------------------------------------------------------------- the game


def test_wealth_is_conserved_and_positive():
    traj = play(arctan_map(1.5), uniform_strategies(29), 500, n_runs=8, seed=0, record_wealth=True)
    sums = traj.wealth_history.sum(axis=2)
    np.testing.assert_allclose(sums, 1.0, atol=1e-12)
    assert np.all(traj.wealth_history >= 0)


def test_one_toss_by_hand():
    # Two agents: s = (0.25, 0.75), equal wealth -> p = 0.5. If heads, wealth -> (0.25, 0.75).
    traj = play(objective(1.0), [0.25, 0.75], 1, seed=0)  # q = 1: always heads
    assert traj.p[0, 0] == pytest.approx(0.5)
    np.testing.assert_allclose(traj.wealth[0], [0.25, 0.75])


def test_objective_game_rewards_the_true_probability():
    # q = 0.3 regardless of bets: the agent betting closest to 0.3 should take over (Kelly).
    s = uniform_strategies(29)
    traj = play(objective(0.3), s, 5000, n_runs=4, seed=1)
    winners = s[traj.wealth.argmax(axis=1)]
    np.testing.assert_allclose(winners, 0.3, atol=1 / 30 + 1e-9)




# ------------------------------------------------- purely subjective = Bayes


def test_subjective_game_is_a_mixture_of_binomials():
    s = uniform_strategies(9)
    t, n = 200, 20_000
    traj = play(subjective(), s, t, n_runs=n, seed=4, keep_path=False)
    m = np.arange(t + 1)
    exact = binom.pmf(m[None, :], t, s[:, None]).mean(axis=0)
    emp = np.bincount(traj.n_heads, minlength=t + 1) / n
    # compare in 10-wide bins
    edges = np.arange(0, t + 2, 10)
    tv = 0.5 * np.abs(np.add.reduceat(emp, edges[:-1]) - np.add.reduceat(exact, edges[:-1])).sum()
    assert tv < 0.03


def test_subjective_winner_probability_equals_initial_wealth():
    s = np.array([0.2, 0.5, 0.8])
    w0 = np.array([0.6, 0.3, 0.1])
    traj = play(subjective(), s, 1500, n_runs=6000, wealth0=w0, seed=5, keep_path=False)
    freq = np.bincount(traj.wealth.argmax(axis=1), minlength=3) / 6000
    np.testing.assert_allclose(freq, w0, atol=0.025)


# ------------------------------------------------------- compiled kernels


def test_finite_kernel_agrees_with_numpy_reference():
    s = uniform_strategies(29)
    m = arctan_map(0.5)
    T, R = 400, 3000
    traj = play(m, s, T, n_runs=R, seed=6)
    r_np = kl_bernoulli(traj.q, traj.p).mean(axis=1)
    t, r_nb, _ = finite_inefficiency(m, s, T, R, seed=6, rec_t=np.array([10, 100, 399]))
    np.testing.assert_allclose(r_nb.mean(axis=1), r_np[[10, 100, 399]], rtol=0.15)


def test_continuum_limit_matches_large_n():
    # Laplace's rule: with many uniform strategies, p_t = (h+1)/(t+2).
    s = uniform_strategies(20_000)
    traj = play(subjective(), s, 60, seed=7, keep_path=True)
    h = np.concatenate([[0], np.cumsum(traj.heads[:, 0])[:-1]])
    t = np.arange(60)
    np.testing.assert_allclose(traj.p[:, 0], (h + 1) / (t + 2), atol=1e-3)


def test_kernels_are_reproducible():
    a = continuum_inefficiency(arctan_map(2.0), 5000, 16, seed=9)[1]
    b = continuum_inefficiency(arctan_map(2.0), 5000, 16, seed=9)[1]
    np.testing.assert_array_equal(a, b)


# ----------------------------------------------------------------- theory


def test_objective_inefficiency_prefactor():
    # q = 1/2: r_t ~ 1 / (2 t)
    t, r, _ = continuum_inefficiency(objective(0.5), 20_000, 4000, seed=10)
    assert (r.mean(1)[-1] * t[-1]) == pytest.approx(interior_prefactor(0.0), rel=0.1)


@pytest.mark.parametrize("mu", [0.0, 0.25, 0.75])
def test_variance_recursion_exponent(mu):
    v = _variance_recursion(mu, 200_000)
    t = np.arange(1, v.size + 1)
    g = fit_power_law(t, v, 2e4, 2e5)
    assert g == pytest.approx(gamma_sa(mu, endpoint=False), abs=0.03)


def test_linear_map_exponent_simulated():
    # The quick version of fig6: mu = 0.75 should give gamma = 2(1 - mu) = 0.5, not 0.25.
    t, r, _ = continuum_inefficiency(linear(0.75), 100_000, 600, seed=11)
    g = fit_power_law(t, r.mean(1), 1e3, 1e5)
    assert g == pytest.approx(0.5, abs=0.08)


# -------------------------------------------------------- rational player


def test_curvature_formula_matches_finite_differences():
    m = arctan_map(2.0)
    for w in [0.1, 0.25, 0.45, 0.6]:
        h = 1e-4
        r = log_return(np.array([0.5 - h, 0.5, 0.5 + h]), w, m)
        fd = (r[0] - 2 * r[1] + r[2]) / h**2
        assert fd == pytest.approx(curvature_at_equilibrium(w, 0.5, 2.0), rel=1e-3, abs=1e-6)


def test_critical_wealth_is_one_third_for_alpha_2():
    assert critical_wealth(2.0) == pytest.approx(1 / 3)
    assert curvature_at_equilibrium(1 / 3, 0.5, 2.0) == pytest.approx(0.0, abs=1e-12)


# ----------------------------------------------------------- dice extension


def test_permutation_strategies():
    S = permutation_strategies(6)
    assert S.shape == (720, 6)
    np.testing.assert_allclose(S.sum(axis=1), 1.0)
    np.testing.assert_allclose(S.mean(axis=0), 1 / 6)  # the market starts out uniform


@pytest.mark.parametrize("rmap", [sd_multi, subj_multi])
def test_multi_wealth_conserved(rmap):
    P, Q, W = play_multi(rmap, permutation_strategies(4), 300, n_runs=3, seed=12)
    np.testing.assert_allclose(W.sum(axis=1), 1.0, atol=1e-10)
    np.testing.assert_allclose(Q.sum(axis=2), 1.0, atol=1e-10)
