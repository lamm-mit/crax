"""Fixtures of the command-line tests: tiny designs (12 x 12 elements, and a 12 x 20 rectangular cell) and tiny
protocols, so that every command runs on the CPU in seconds."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import crax  # noqa: E402

from cli_support import grid_design  # noqa: E402


@pytest.fixture(scope="session")
def tiny_designs(tmp_path_factory):
    root = tmp_path_factory.mktemp("designs")
    stripes = np.zeros((12, 12))
    stripes[2:5, :] = 1.0
    stripes[8:11, :] = 1.0
    stripes[:, 5:7] = 1.0
    paths = {
        "grid": crax.save_design(crax.Design(grid_design(), 1024.0, "grid"), root / "grid"),
        "stripes": crax.save_design(crax.Design(stripes, 1024.0, "stripes"), root / "stripes"),
        "rect": crax.save_design(crax.Design(grid_design(20, 12, (3, 9, 15)), 1024.0, "rect"), root / "rect"),
    }
    return {k: str(v) for k, v in paths.items()}
