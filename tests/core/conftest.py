"""Fixtures of the core regression tests.

The tests run on the CPU. Each regression case is compared with the stored outputs of the original solver in
``reference/`` and, when the environment variable ``CRAX_ORIGINAL_CODE`` points to a checkout of the original
single-file solver and its evaluation scripts, with a live run of that code on identical inputs.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pytest  # noqa: E402

from regression_support import load_original  # noqa: E402


@pytest.fixture(scope="session")
def original():
    orig, mods = load_original()
    if orig is None:
        pytest.skip("CRAX_ORIGINAL_CODE not set: live comparison with the original solver skipped")
    return orig, mods
