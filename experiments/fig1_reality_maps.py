"""Figure 1 of the paper: the five reality maps q(p)."""

import numpy as np
from common import BLUE, INK_2, save

import matplotlib.pyplot as plt
from realitygame import FIGURE_1_MAPS

TITLES = {
    "a": "(a) self-defeating, q = 1 − p",
    "b": "(b) arctan, α = 0.5",
    "c": "(c) purely subjective, q = p",
    "d": "(d) arctan, α = 1.5",
    "e": "(e) multimodal, q = 3p mod 1",
}


def main():
    p = np.linspace(0.0005, 0.9995, 2000)
    fig, axes = plt.subplots(1, 5, figsize=(13, 2.9), sharey=True)
    for ax, (key, m) in zip(axes, FIGURE_1_MAPS.items()):
        q = m(p)
        if key == "e":  # break the line at the discontinuities
            q = q.copy()
            q[np.abs(np.diff(q, prepend=q[0])) > 0.5] = np.nan
        ax.plot([0, 1], [0, 1], color=INK_2, lw=0.8, ls=":", label="q = p")
        ax.plot(p, q, color=BLUE)
        ax.set_title(TITLES[key], fontsize=9.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("p  (wager on heads)")
    axes[0].set_ylabel("q(p)  (prob. of heads)")
    axes[0].legend(loc="upper right", handlelength=1.2)
    fig.tight_layout()
    save(fig, "fig1_reality_maps.png")


if __name__ == "__main__":
    main()
