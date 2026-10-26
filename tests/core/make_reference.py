#!/usr/bin/env python3
"""Regenerate ``reference/<case>.npz`` from the original solver.

Usage (CPU, one process)::

    CRAX_ORIGINAL_CODE=/path/to/original/checkout JAX_PLATFORMS=cpu python tests/core/make_reference.py [case ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from regression_support import REFERENCE_DIR, load_original  # noqa: E402
from core_cases import CASES  # noqa: E402


def main(argv):
    orig, mods = load_original()
    if orig is None:
        raise SystemExit("set CRAX_ORIGINAL_CODE to the original solver checkout")
    REFERENCE_DIR.mkdir(exist_ok=True)
    for case in (argv or sorted(CASES)):
        out = CASES[case][1](orig, mods)
        np.savez_compressed(REFERENCE_DIR / f"{case}.npz", **{k: np.asarray(v) for k, v in out.items()})
        print(f"wrote {case}: {len(out)} arrays", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
