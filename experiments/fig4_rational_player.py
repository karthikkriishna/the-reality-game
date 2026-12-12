"""Figure 4 of the paper: when can a rational player move the market?

Map q_alpha with alpha = 2 (strongly self-reinforcing). A rational log-utility
player with wealth w plays against a fixed player (wealth 1 - w) who always bets
1/2 on heads. Curves show her expected one-step log-return r(s) for each
strategy s. Below w* = 1/(2 alpha - 1) = 1/3 the market fixed point s = 1/2 is a
local maximum (no incentive to deviate); above it, betting away from 1/2 pushes
reality her way and earns a positive return at the fixed player's expense.
"""

import numpy as np
from common import INK_2, RES_DIR, SERIES, save

import matplotlib.pyplot as plt
from realitygame import arctan_map
from realitygame.rational import best_response, critical_wealth, curvature_at_equilibrium, log_return


def main():
    m = arctan_map(2.0)
    w_star = critical_wealth(2.0)
    wealths = [0.1, 0.25, 1 / 3, 0.45, 0.6]
    s = np.linspace(0.01, 0.99, 1500)

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.axhline(0, color=INK_2, lw=0.8)
    rows = []
    for w, c in zip(wealths, SERIES):
        r = log_return(s, w, m)
        lab = "w = 1/3 (critical)" if np.isclose(w, w_star) else f"w = {w:g}"
        ax.plot(s, r, color=c, lw=1.8, label=lab)
        s_best, r_best = best_response(w, m)
        rows.append((w, curvature_at_equilibrium(w, 0.5, 2.0), s_best, r_best))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.12, 0.12)
    ax.set_xlabel("rational player's strategy s  (fraction bet on heads)")
    ax.set_ylabel("expected log-return r(s)")
    ax.set_title("Rational player vs. a fixed s = 1/2 player, α = 2")
    ax.legend(loc="upper center", ncol=3)
    fig.tight_layout()
    save(fig, "fig4_rational_player.png")

    with open(RES_DIR / "fig4_rational_player.md", "w") as f:
        f.write("| wealth w | d²r/ds² at s = 1/2 (eq. 25) | best response s* | r(s*) |\n|---|---|---|---|\n")
        for w, curv, sb, rb in rows:
            f.write(f"| {w:.3f} | {curv:+.3f} | {sb:.3f} | {rb:.4f} |\n")
    for row in rows:
        print("  w=%.3f curvature=%+.3f best s=%.3f r=%.4f" % row)


if __name__ == "__main__":
    main()
