"""Figure 3 of the paper, plus an exact formula for it.

In the purely subjective game (q = p) the wealth update is Bayes' rule and the
chance of heads is the posterior mean, so the coin behaves exactly like this:
pick one strategy s_i at random with probability w_i(0), then toss an ordinary
coin with bias s_i forever. Hence

    P(m heads after t tosses) = sum_i w_i(0) * Binomial(m; t, s_i),

and strategy i ends up with all the wealth with probability w_i(0).

(a) t = 1000: Monte Carlo histogram vs the exact mixture.
(b) t = 100 000: the exact mixture (the paper's Fig. 3b).
(c) Unequal initial wealth: how often each strategy ends up on top vs w_i(0).
"""

import numpy as np
from common import BLUE, INK, ORANGE, quick_flag, save
from scipy.stats import binom

import matplotlib.pyplot as plt
from realitygame import play, subjective, uniform_strategies


def exact_mixture(t, s, w0):
    m = np.arange(t + 1)
    return m, (w0[:, None] * binom.pmf(m[None, :], t, s[:, None])).sum(axis=0)


def main(quick=False):
    s = uniform_strategies(29)
    w0 = np.full(29, 1 / 29)
    n_runs = 2_000 if quick else 40_000
    rows = []

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.4), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})

    # (a) Monte Carlo vs exact at t = 1000
    t = 1000
    traj = play(subjective(), s, t, n_runs=n_runs, seed=7, keep_path=False)
    m, exact = exact_mixture(t, s, w0)
    bins = np.arange(-0.5, t + 10.5, 10)
    hist, _ = np.histogram(traj.n_heads, bins=bins)
    centers = 0.5 * (bins[1:] + bins[:-1])
    ax = axes[0]
    ax.bar(centers, hist / n_runs / 10, width=8, color=BLUE, alpha=0.45, label=f"simulation ({n_runs:,} runs)")
    ax.plot(m, exact, color=INK, lw=1.0, label="exact mixture of binomials")
    ax.set_title("(a) heads after t = 1,000 tosses")
    ax.set_xlabel("number of heads m")
    ax.set_ylabel("$P_m^{(t)}$")
    ax.legend(loc="upper center")
    ax.set_ylim(0, exact.max() * 1.35)
    tv = 0.5 * np.abs(hist / n_runs - np.add.reduceat(exact, np.arange(0, t + 1, 10))).sum()
    rows.append(("total-variation distance, histogram vs exact (t=1000, 10-wide bins)", f"{tv:.4f}"))

    # (b) exact at t = 100 000 (the paper's Fig. 3b)
    t = 100_000
    m, exact = exact_mixture(t, s, w0)
    ax = axes[1]
    ax.plot(m / t, exact * t, color=BLUE, lw=1.0)
    ax.set_title("(b) exact, t = 100,000 tosses")
    ax.set_xlabel("fraction of heads m / t")
    ax.set_ylabel("$t \\cdot P_m^{(t)}$")
    ax.set_xlim(0, 1)

    # (c) who wins? unequal initial wealth
    s5 = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    w5 = np.array([0.05, 0.10, 0.15, 0.30, 0.40])
    traj = play(subjective(), s5, 1000 if quick else 3000, n_runs=n_runs // 4, wealth0=w5, seed=8, keep_path=False)
    winner = traj.wealth.argmax(axis=1)
    freq = np.bincount(winner, minlength=5) / winner.size
    se = np.sqrt(w5 * (1 - w5) / winner.size)
    x = np.arange(5)
    ax = axes[2]
    ax.bar(x - 0.18, w5, width=0.34, color=BLUE, label="initial wealth $w_i(0)$")
    ax.bar(x + 0.18, freq, width=0.34, color=ORANGE, label="fraction of runs won")
    ax.errorbar(x + 0.18, freq, yerr=2 * se, fmt="none", ecolor=INK, lw=0.8, capsize=2)
    ax.set_xticks(x, [f"s = {v:g}" for v in s5])
    ax.set_title("(c) who ends up with all the wealth")
    ax.set_ylabel("probability")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    for i in range(5):
        rows.append((f"strategy s={s5[i]:g}: initial wealth vs win frequency", f"{w5[i]:.3f} vs {freq[i]:.3f} (±{2*se[i]:.3f})"))

    fig.tight_layout()
    save(fig, "fig3_subjective_game.png")
    from common import RES_DIR

    with open(RES_DIR / "fig3_checks.md", "w") as f:
        f.write("| check | value |\n|---|---|\n")
        for a, b in rows:
            f.write(f"| {a} | {b} |\n")
    for a, b in rows:
        print(f"  {a}: {b}")


if __name__ == "__main__":
    main(quick_flag())
