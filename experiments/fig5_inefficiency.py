"""Figure 5 and Table 1 of the paper: how fast does the inefficiency decay?

The inefficiency r_t = D(q_t || p_t) is the expected log-return available to an
infinitesimal rational player. Averaged over runs it decays like t^(-gamma).

Two simulations per map:
  * the paper's setting: N = 3000 agents, strategies i/3001, equal wealth;
  * the continuum limit (N -> infinity), which is a generalised Polya urn and
    lets us go to 10^6 tosses cheaply.

Output: figures/fig5_inefficiency.png, results/table1.md, results/table1.csv
"""

import numpy as np
from common import RES_DIR, SERIES, quick_flag, save

import matplotlib.pyplot as plt
from realitygame import arctan_endpoint_slope, arctan_map, objective, self_defeating, uniform_strategies
from realitygame.fast import continuum_inefficiency, finite_inefficiency, fit_power_law
from realitygame.theory import gamma_paper, gamma_sa

# label, map, slope mu at the attracting fixed point, endpoint?, gamma observed in the paper's Table 1
TABLE_1 = [
    ("q = 1/2", objective(0.5), 0.0, False, 0.99),
    ("q = 1 − p", self_defeating(), -1.0, False, 1.03),
    ("α = 0.5", arctan_map(0.5), 0.5, False, 0.49),
    ("α = 0.75", arctan_map(0.75), 0.75, False, 0.13),
    ("α = 1.5", arctan_map(1.5), arctan_endpoint_slope(1.5), True, 0.20),
    ("α = 2", arctan_map(2.0), arctan_endpoint_slope(2.0), True, 0.42),
]


def bootstrap_gamma(t, r, t_min, t_max, n_boot=200, seed=0):
    """gamma from the ensemble mean, with a bootstrap (over runs) standard error."""
    rng = np.random.default_rng(seed)
    g = fit_power_law(t, r.mean(axis=1), t_min, t_max)
    n = r.shape[1]
    boots = [fit_power_law(t, r[:, rng.integers(0, n, n)].mean(axis=1), t_min, t_max) for _ in range(n_boot)]
    return g, float(np.std(boots))


def main(quick=False):
    T_fin, R_fin = (10_000, 16) if quick else (100_000, 200)
    T_con, R_con = (100_000, 200) if quick else (1_000_000, 2000)
    win_fin = (T_fin / 100, T_fin)
    win_con = (T_con / 100, T_con)
    s = uniform_strategies(3000)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    rows, curves = [], {}
    for k, (label, m, mu, endpoint, g_obs) in enumerate(TABLE_1):
        t1, r1, _ = finite_inefficiency(m, s, T_fin, R_fin, seed=10 + k)
        t2, r2, _ = continuum_inefficiency(m, T_con, R_con, seed=20 + k)
        g1, e1 = bootstrap_gamma(t1, r1, *win_fin)
        g2, e2 = bootstrap_gamma(t2, r2, *win_con)
        rows.append((label, mu, endpoint, gamma_paper(mu, endpoint), g_obs, g1, e1, g2, e2, gamma_sa(mu, endpoint)))
        curves[label] = (t1, r1.mean(1), t2, r2.mean(1))
        axes[0].loglog(t1, r1.mean(1), color=SERIES[k], label=label)
        axes[1].loglog(t2, r2.mean(1), color=SERIES[k], label=label)
        print(f"  {label:10s} mu={mu:+.3f}  N=3000: {g1:.3f}±{e1:.3f}   continuum: {g2:.3f}±{e2:.3f}", flush=True)

    axes[0].set_title(f"(a) N = 3000 agents, mean of {R_fin} runs")
    axes[1].set_title(f"(b) continuum limit (N → ∞), mean of {R_con} runs")
    for ax in axes:
        ax.set_xlabel("toss t")
    axes[0].set_ylabel("inefficiency  $E[\\,D(q_t\\,\\|\\,p_t)\\,]$  (nats)")
    axes[1].legend(loc="lower left", ncol=2)
    fig.tight_layout()
    save(fig, "fig5_inefficiency.png")

    # Table 1
    hdr = (
        "| map | μ at attractor | γ predicted (paper) | γ observed (paper) "
        f"| γ, N = 3000, t ∈ [10^{np.log10(win_fin[0]):.0f}, 10^{np.log10(win_fin[1]):.0f}] "
        f"| γ, continuum, t ∈ [10^{np.log10(win_con[0]):.0f}, 10^{np.log10(win_con[1]):.0f}] "
        "| γ from linearised SA theory |\n|---|---|---|---|---|---|---|\n"
    )
    with open(RES_DIR / "table1.md", "w") as f:
        f.write(hdr)
        for label, mu, ep, gp, go, g1, e1, g2, e2, gs in rows:
            where = "endpoint" if ep else "interior"
            f.write(f"| {label} | {mu:+.2f} ({where}) | {gp:.2f} | {go:.2f} | {g1:.2f} ± {e1:.2f} | {g2:.2f} ± {e2:.2f} | {gs:.2f} |\n")
    with open(RES_DIR / "table1.csv", "w") as f:
        f.write("map,mu,endpoint,gamma_paper_pred,gamma_paper_obs,gamma_N3000,se_N3000,gamma_continuum,se_continuum,gamma_sa\n")
        for row in rows:
            f.write(",".join(str(x) if not isinstance(x, float) else f"{x:.4f}" for x in row) + "\n")
    # The plotted curves, as a table (one column per map).
    for name, i_t, i_r in (("finite_N3000", 0, 1), ("continuum", 2, 3)):
        labels = list(curves)
        t = curves[labels[0]][i_t]
        data = np.column_stack([t] + [curves[l][i_r] for l in labels])
        np.savetxt(RES_DIR / f"fig5_curves_{name}.csv", data, delimiter=",", header="t," + ",".join(labels), comments="", fmt="%.6g")


if __name__ == "__main__":
    main(quick_flag())
