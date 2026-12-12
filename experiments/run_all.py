"""Regenerate every figure and table. Full run: roughly 10 minutes on a 2-core laptop.

    python experiments/run_all.py           # full run (writes figures/ and results/)
    python experiments/run_all.py --quick   # tiny run sizes, ~1 minute, for smoke tests
"""

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    "fig1_reality_maps.py",
    "fig2_trajectories.py",
    "fig3_subjective_game.py",
    "fig4_rational_player.py",
    "fig5_inefficiency.py",
    "fig6_exponents.py",
    "fig7_arctan_tail.py",
    "ext_dice.py",
]

if __name__ == "__main__":
    quick = "--quick" in sys.argv
    takes_quick = {"fig2_trajectories.py", "fig3_subjective_game.py", "fig5_inefficiency.py",
                   "fig6_exponents.py", "fig7_arctan_tail.py", "ext_dice.py"}
    for name in SCRIPTS:
        t0 = time.time()
        args = [sys.executable, str(HERE / name)] + (["--quick"] if quick and name in takes_quick else [])
        print(f"== {name}", flush=True)
        subprocess.run(args, check=True, cwd=HERE)
        print(f"   ({time.time() - t0:.0f} s)", flush=True)
