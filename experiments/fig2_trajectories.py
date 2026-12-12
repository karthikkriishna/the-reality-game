"""Figure 2 of the paper: q_t over time for the five maps of Figure 1.

29 agents with strategies s = 1/30, ..., 29/30 and equal initial wealth;
2000 tosses; each thin line is one independent run.

For the multimodal map (e) q jumps between ~0 and ~1 almost every round, so a
plot of q is unreadable. Panel (e) therefore shows the total wager p_t, which
locks onto one of the discontinuities at 1/3 or 2/3.
"""

import numpy as np
from common import BLUE, INK_2, quick_flag, save

import matplotlib.pyplot as plt
from realitygame import FIGURE_1_MAPS, play, uniform_strategies

TITLES = {
    "a": "(a) self-defeating",
    "b": "(b) arctan, α = 0.5",
    "c": "(c) purely subjective",
    "d": "(d) arctan, α = 1.5",
    "e": "(e) multimodal: wager p",
}


def main(quick=False):
    n_rounds = 300 if quick else 2000
    n_runs = 12
    s = uniform_strategies(29)
    t = np.arange(1, n_rounds + 1)

    fig, axes = plt.subplots(1, 5, figsize=(14, 3.0), sharey=True)
    for k, (ax, (key, m)) in enumerate(zip(axes, FIGURE_1_MAPS.items())):
        traj = play(m, s, n_rounds, n_runs=n_runs, seed=100 + k)
        y = traj.p if key == "e" else traj.q
        ax.plot(t, y, color=BLUE, lw=0.8, alpha=0.55)
        if key == "e":
            for level in (1 / 3, 2 / 3):
                ax.axhline(level, color=INK_2, lw=0.8, ls=":")
        ax.set_title(TITLES[key], fontsize=9.5)
        ax.set_xscale("log")
        ax.set_xlim(1, n_rounds)
        ax.set_ylim(0, 1)
        ax.set_xlabel("toss t")
    axes[0].set_ylabel("$q_t$  (prob. of heads)")
    fig.tight_layout()
    save(fig, "fig2_trajectories.png")


if __name__ == "__main__":
    main(quick_flag())
