#!/usr/bin/env python3
"""Render every figure of the paper into paper/figures/out/ (PDF + 300-dpi PNG), one script at a time.

    python paper/figures/make_all.py                 # all main and SI figures
    python paper/figures/make_all.py fig3 si_fig07   # only the scripts whose names start with these prefixes
    python paper/figures/make_all.py --list          # list the scripts

Each figure script runs in its own Python process, sequentially (CPU only, no simulation; a few seconds to a minute
each, well under 2 GB of memory). The scripts read only the repository data: data/, designs/,
experiments/printed/results/ and analysis/morphology/results/.
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = (["fig1_framework", "fig2_certification", "fig3_direction", "fig4_experiments", "fig5_motifs",
            "fig6_mechanisms"] + sorted(p.stem for p in HERE.glob("si_fig*.py")))


def main(argv):
    if "--list" in argv:
        print("\n".join(SCRIPTS))
        return 0
    todo = [s for s in SCRIPTS if not argv or any(s.startswith(a) for a in argv)]
    failed = []
    for name in todo:
        t0 = time.time()
        r = subprocess.run([sys.executable, str(HERE / f"{name}.py")], cwd=HERE)
        print(f"{name}: {'ok' if r.returncode == 0 else 'FAILED'} ({time.time() - t0:.0f} s)", flush=True)
        if r.returncode:
            failed.append(name)
    if failed:
        print("failed:", ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
