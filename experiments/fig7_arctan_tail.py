"""Extension: why the arctan maps show smaller exponents than any local theory.

(a) The effective slope (q(p) - 1/2) / (p - 1/2) of the arctan maps. Close to
    p = 1/2 it equals alpha, but it creeps up to 1 near the edges because
    q(0) = 0 and q(1) = 1 are fixed points too. Where it is close to 1 the
    restoring drift (q - p)/t is almost zero: a run that wanders out there early
    comes back very slowly.

(b) alpha = 0.75 in the continuum limit. The median run decays roughly like the
    local theory says, but the mean is dominated by the few runs that made big
    early excursions, and decays far more slowly over any window we can simulate.
    The linear map with the same slope at 1/2 is shown for comparison.
"""

import numpy as np
from common import BLUE, INK_2, ORANGE, AQUA, RES_DIR, SERIES, quick_flag, save

import matplotlib.pyplot as plt
from realitygame import arctan_map, linear
from realitygame.fast import continuum_inefficiency, fit_power_law


def main(quick=False):
    T, R = (100_000, 300) if quick else (1_000_000, 2000)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

    ax = axes[0]
    p = np.linspace(0.001, 0.499, 500)
    for k, a in enumerate([0.5, 0.75, 1.5, 2.0]):
        m = arctan_map(a)
        ax.plot(p, (m(p) - 0.5) / (p - 0.5), color=SERIES[k], label=f"α = {a:g}")
    ax.axhline(1, color=INK_2, lw=0.8, ls=":")
    ax.text(0.49, 1.03, "slope 1: no restoring drift", ha="right", va="bottom", color=INK_2, fontsize=8.5)
    ax.set_xlim(0, 0.5)
    ax.set_xlabel("wager p  (the map is symmetric about ½)")
    ax.set_ylabel("effective slope  (q(p) − ½) / (p − ½)")
    ax.set_title("(a) arctan maps flatten toward q = p at the edges")
    ax.legend(loc="upper left", ncol=2)

    ax = axes[1]
    t, r, pp = continuum_inefficiency(arctan_map(0.75), T, R, seed=77)
    tl, rl, _ = continuum_inefficiency(linear(0.75), T, R, seed=78)
    mean, med = r.mean(1), np.median(r, 1)
    ax.loglog(t, mean, color=BLUE, label="arctan α = 0.75, mean over runs")
    ax.loglog(t, med, color=ORANGE, label="arctan α = 0.75, median run")
    ax.loglog(tl, rl.mean(1), color=AQUA, label="linear μ = 0.75, mean over runs")
    ax.set_xlabel("toss t")
    ax.set_ylabel("inefficiency  $D(q_t\\,\\|\\,p_t)$  (nats)")
    ax.set_title("(b) the mean is carried by a few slow runs")
    ax.legend(loc="lower left")
    fig.tight_layout()
    save(fig, "fig7_arctan_tail.png")

    last = r[-1]
    top = np.argsort(last)[::-1][: max(1, R // 20)]
    early = t <= 1000
    excursion = np.abs(pp[early] - 0.5).max(axis=0)
    lines = [
        f"arctan alpha = 0.75, continuum limit, {R} runs, t = {t[-1]:,}",
        f"gamma of mean   on [{T // 100:,}, {T:,}]: {fit_power_law(t, mean, T / 100, T):.3f}",
        f"gamma of median on [{T // 100:,}, {T:,}]: {fit_power_law(t, med, T / 100, T):.3f}",
        f"gamma of linear mu = 0.75 mean: {fit_power_law(tl, rl.mean(1), T / 100, T):.3f}",
        f"share of the mean inefficiency carried by the top 5% of runs: {last[top].sum() / last.sum():.2f}",
        f"largest |p - 1/2| reached by t = 1000, median over top-5% runs: {np.median(excursion[top]):.3f} "
        f"(all runs: {np.median(excursion):.3f})",
    ]
    (RES_DIR / "arctan_tail.txt").write_text("\n".join(lines) + "\n")
    print("\n".join("  " + x for x in lines))


if __name__ == "__main__":
    main(quick_flag())
