"""Extension: a six-sided die instead of a coin (the idea is from Tyler's blog post, Recreating the Reality Game).

720 agents, each betting a different ordering of (1, ..., 6)/21 on the six
faces, equal initial wealth. Two reality maps:
  * self-defeating   q_l = (1 - p_l) / 5
  * purely subjective q = p

Static figure: probability of each face over time (one run per map).
Animation: the same, as bar charts (figures/dice.gif).
"""

import numpy as np
from common import FIG_DIR, INK_2, SERIES, quick_flag, save

import matplotlib.pyplot as plt
from matplotlib import animation
from realitygame.multi import permutation_strategies, play_multi, self_defeating, subjective


def main(quick=False):
    T = 300 if quick else 2000
    S = permutation_strategies(6)
    runs = {
        "self-defeating,  q = (1 − p) / 5": play_multi(self_defeating, S, T, seed=1),
        "purely subjective,  q = p": play_multi(subjective, S, T, seed=2),
    }
    t = np.arange(1, T + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), sharey=True)
    for ax, (title, (P, Q, W)) in zip(axes, runs.items()):
        for face in range(6):
            ax.plot(t, Q[:, 0, face], color=SERIES[face], lw=1.2, label=f"face {face + 1}")
        ax.axhline(1 / 6, color=INK_2, lw=0.8, ls=":")
        top = W[0].max()
        ax.set_title(f"{title}\nrichest agent holds {top:.0%} of wealth after {T:,} rolls", fontsize=10)
        ax.set_xscale("log")
        ax.set_xlim(1, T)
        ax.set_xlabel("roll t")
    axes[0].set_ylabel("$q_l$  (prob. of face l)")
    axes[0].legend(loc="lower left", ncol=3, fontsize=8.5)
    fig.tight_layout()
    save(fig, "ext_dice.png")

    # Animated bar chart, frames at roughly log-spaced times.
    frames = np.unique(np.geomspace(1, T, 30 if quick else 140).astype(int)) - 1
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    bars = []
    for ax, (title, (P, Q, W)) in zip(axes, runs.items()):
        b = ax.bar(np.arange(1, 7), Q[0, 0], color=SERIES[:6])
        ax.axhline(1 / 6, color=INK_2, lw=0.8, ls=":")
        ax.set_title(title.split(",")[0], fontsize=10)
        ax.set_xticks(range(1, 7))
        ax.set_xlabel("face")
        ax.grid(axis="x", visible=False)
        bars.append(b)
    axes[0].set_ylabel("probability")
    axes[0].set_ylim(0, 0.5)
    label = fig.text(0.5, 0.01, "", ha="center", color=INK_2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    def draw(i):
        for b, (P, Q, W) in zip(bars, runs.values()):
            for rect, h in zip(b, Q[i, 0]):
                rect.set_height(h)
        label.set_text(f"roll {i + 1:,}")
        return [r for b in bars for r in b] + [label]

    anim = animation.FuncAnimation(fig, draw, frames=frames, blit=False)
    anim.save(FIG_DIR / "dice.gif", writer=animation.PillowWriter(fps=12), dpi=80)
    plt.close(fig)
    print("wrote figures/dice.gif")


if __name__ == "__main__":
    main(quick_flag())
