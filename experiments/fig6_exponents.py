"""Extension: testing the paper's convergence exponents on maps where theory is clean.

The arctan maps mix the local behaviour near the attractor with global,
nonlinear effects (see fig7). To test the local prediction on its own we use

  * linear maps        q = 1/2 + mu (p - 1/2)   (interior fixed point, slope mu)
  * proportional maps  q = mu p                 (fixed point at the endpoint 0)

and measure gamma from the ensemble mean of r_t in the continuum limit over
t in [10^4, 10^6]. Each point is compared with

  * the paper's prediction  gamma = 1 - mu (interior, mu >= 0), (1 - mu)/2 (endpoint)
  * the stochastic-approximation prediction  min(1, 2(1 - mu)) (interior), 1 - mu (endpoint)
  * the same SA theory iterated exactly at finite t (the second-moment recursion
    for the linear map, the first-moment recursion for the proportional map),
    fitted over the same window. This captures the log correction at mu = 1/2.
"""

import numpy as np
from common import BLUE, INK, INK_2, ORANGE, RES_DIR, quick_flag, save

import matplotlib.pyplot as plt
from realitygame import linear, proportional
from realitygame.fast import continuum_inefficiency, fit_power_law, log_times
from realitygame.theory import gamma_paper, gamma_sa

INTERIOR_MU = [-0.5, -0.25, 0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9]
ENDPOINT_MU = [0.1, 0.25, 0.5, 0.75, 0.9]


def recursion_gamma(mu, endpoint, T, t_min):
    """Exact moment recursion of the linearised continuum game, fitted like the data.

    With p_t = (h+1)/(t+2), one toss changes p by (X - p)/(t+3), X ~ Bernoulli(q(p)).
      linear map, y = p - 1/2:  E[y'^2] = E[y^2] ((1 - (1-mu)/(t+3))^2 - mu^2/(t+3)^2) + 1/(4 (t+3)^2)
      proportional map:         E[p'] = E[p] (1 - (1-mu)/(t+3))
    r is ~ y^2 (interior) or ~ p (endpoint) to leading order.
    """
    t = np.arange(T, dtype=float)
    k = t + 3.0
    if endpoint:
        m = np.empty(T)
        m[0] = 0.5
        m[1:] = 0.5 * np.cumprod(1 - (1 - mu) / k[:-1])
        r = m
    else:
        v = np.empty(T)
        v[0] = 0.0
        a = (1 - (1 - mu) / k) ** 2 - mu**2 / k**2
        b = 1 / (4 * k**2)
        for i in range(1, T):
            v[i] = v[i - 1] * a[i - 1] + b[i - 1]
        r = v
    tt = log_times(T)
    return fit_power_law(tt, r[tt], t_min, T)


def measure(maps, T, R, seed0):
    out = []
    for k, m in enumerate(maps):
        t, r, _ = continuum_inefficiency(m, T, R, seed=seed0 + k)
        g = fit_power_law(t, r.mean(1), T / 100, T)
        rng = np.random.default_rng(k)
        boots = [fit_power_law(t, r[:, rng.integers(0, R, R)].mean(1), T / 100, T) for _ in range(200)]
        out.append((g, float(np.std(boots))))
        print(f"  {m.label:24s} gamma = {g:.3f} ± {np.std(boots):.3f}", flush=True)
    return out


def load_results():
    """Read the measured exponents back from results/exponents.md (for redrawing without rerunning)."""
    rows = {False: {}, True: {}}
    for line in (RES_DIR / "exponents.md").read_text().splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 6 and cells[0] in ("linear", "proportional"):
            g, e = (float(x) for x in cells[2].split("±"))
            rows[cells[0] == "proportional"][float(cells[1])] = ((g, e), float(cells[4]))
    interior = [rows[False][mu][0] for mu in INTERIOR_MU]
    endpoint = [rows[True][mu][0] for mu in ENDPOINT_MU]
    rec = {False: [rows[False][mu][1] for mu in INTERIOR_MU], True: [rows[True][mu][1] for mu in ENDPOINT_MU]}
    return interior, endpoint, rec


def main(quick=False, from_results=False):
    T, R = (100_000, 300) if quick else (1_000_000, 1500)
    if from_results:
        interior, endpoint, rec = load_results()
    else:
        interior = measure([linear(mu) for mu in INTERIOR_MU], T, R, 300)
        endpoint = measure([proportional(mu) for mu in ENDPOINT_MU], T, R, 400)
        rec = {ep: [recursion_gamma(m, ep, T, T / 100) for m in mus] for ep, mus in ((False, INTERIOR_MU), (True, ENDPOINT_MU))}

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    for ax, mus, data, ep, title in (
        (axes[0], INTERIOR_MU, interior, False, "(a) interior fixed point:  q = ½ + μ(p − ½)"),
        (axes[1], ENDPOINT_MU, endpoint, True, "(b) endpoint fixed point:  q = μp"),
    ):
        lo = -0.6 if not ep else 0.0
        grid = np.linspace(lo, 0.999, 400)
        ax.plot(grid, [gamma_sa(m, ep) for m in grid], color=BLUE, lw=2, label="stochastic approximation")
        ax.plot(grid, [gamma_paper(m, ep) for m in grid], color=ORANGE, lw=2, ls="--", label="paper, Sec. 7.3")
        g_rec = rec[ep]
        ax.plot(mus, g_rec, ls="none", marker="o", ms=10, mfc="none", mec=INK_2, mew=1.0, label="SA recursion at finite t")
        g, e = np.array(data).T
        ax.errorbar(mus, g, yerr=2 * e, fmt="o", ms=5, color=INK, capsize=2, lw=1, label="simulation (±2 s.e.)")
        ax.set_title(title)
        ax.set_xlabel("slope μ = q'(p*) at the attracting fixed point")
        ax.set_ylim(0, 1.15)
    axes[0].set_ylabel("decay exponent γ  ($r_t \\sim t^{-γ}$)")
    axes[0].legend(loc="lower left")
    fig.tight_layout()
    save(fig, "fig6_exponents.png")
    if from_results:
        return

    with open(RES_DIR / "exponents.md", "w") as f:
        f.write(f"Continuum limit, {R} runs, gamma fitted on t in [{T // 100:,}, {T:,}].\n\n")
        f.write("| map | μ | γ simulated | γ SA theory | γ SA recursion (finite t) | γ paper |\n|---|---|---|---|---|---|\n")
        for mus, data, ep, name in ((INTERIOR_MU, interior, False, "linear"), (ENDPOINT_MU, endpoint, True, "proportional")):
            for mu, (g, e), gr in zip(mus, data, rec[ep]):
                f.write(f"| {name} | {mu:+.2f} | {g:.3f} ± {e:.3f} | {gamma_sa(mu, ep):.3f} | {gr:.3f} | {gamma_paper(mu, ep):.3f} |\n")


if __name__ == "__main__":
    import sys
    redraw = "--from-results" in sys.argv  # redraw the figure from results/exponents.md without rerunning
    if redraw:
        sys.argv.remove("--from-results")
    main(quick_flag(), from_results=redraw)
