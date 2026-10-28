"""The package reproduces the original solver: forward solves, gradients, optimizer, certification, specimens.

Tolerances. Live comparison with the original code (same machine, same JAX): relative difference at most ``1e-12``
(in practice the outputs are bitwise identical). Stored references (possibly another machine or JAX build): forward
quantities ``1e-9`` relative, optimizer designs ``1e-8`` absolute. A relative difference is
``max|new - ref| / max|ref|`` over the array.
"""

from __future__ import annotations

import numpy as np
import pytest

from core_cases import CASES
from regression_support import REFERENCE_DIR

LIVE_RTOL = 1e-12
STORED_RTOL = 1e-9
STORED_ATOL_DESIGN = 1e-8

_cache: dict = {}


def run_new(case):
    if case not in _cache:
        _cache[case] = CASES[case][0]()
    return _cache[case]


def compare(new: dict, ref: dict, rtol: float, design_atol: float = 0.0):
    assert set(new) == set(ref), sorted(set(new) ^ set(ref))
    for key in sorted(ref):
        a, b = np.asarray(new[key]), np.asarray(ref[key])
        if a.dtype.kind in "US":
            assert np.array_equal(a, b), (key, a, b)
            continue
        assert a.shape == b.shape, (key, a.shape, b.shape)
        scale = float(np.max(np.abs(b))) if b.size else 0.0
        diff = float(np.max(np.abs(a - b))) if b.size else 0.0
        tol = max(rtol * scale, design_atol if key == "x" else 0.0)
        assert diff <= tol, f"{key}: max abs diff {diff:.3e} > {tol:.3e} (scale {scale:.3e})"


@pytest.mark.parametrize("case", sorted(CASES))
def test_against_stored_reference(case):
    path = REFERENCE_DIR / f"{case}.npz"
    if not path.exists():
        pytest.skip(f"no stored reference for {case} (run tests/core/make_reference.py)")
    with np.load(path, allow_pickle=False) as data:
        ref = {k: data[k] for k in data.files}
    compare(run_new(case), ref, STORED_RTOL, STORED_ATOL_DESIGN)


@pytest.mark.parametrize("case", sorted(CASES))
def test_against_original_code(case, original):
    orig, mods = original
    ref = CASES[case][1](orig, mods)
    compare(run_new(case), ref, LIVE_RTOL)


def test_gradient_check_finite_differences():
    """The exact adjoint agrees with central finite differences of the forward map (SI Section S7.3 protocol)."""
    out = run_new("gradient_check")
    for name in ("exact_grad", "random"):
        fd = np.median(out[f"fd_{name}"])
        scale = abs(np.median(out["fd_exact_grad"]))
        assert abs(out[f"pred_{name}"] - fd) <= 0.02 * scale, (name, out[f"pred_{name}"], out[f"fd_{name}"])


def test_sequential_batch_equals_vectorized_batch():
    """Differentiating the realizations one at a time gives the vectorized batch CVaR and gradient.

    Mathematically identical; rounding differences are amplified by the CG stopping tolerance (1e-8) to a few 1e-9
    (the original code shows the same differences between its two paths), so the tolerance is 1e-8 relative."""
    out = run_new("sequential_batch")
    for tag in ("st", "ex"):
        for mode in ("fixed", "random_angle"):
            ls, lj = out[f"{tag}_{mode}_seq_loss"], out[f"{tag}_{mode}_joint_loss"]
            gs, gj = out[f"{tag}_{mode}_seq_grad"], out[f"{tag}_{mode}_joint_grad"]
            assert abs(ls - lj) <= 1e-8 * abs(lj), (tag, mode, ls, lj)
            assert np.linalg.norm(gs - gj) <= 1e-8 * np.linalg.norm(gj), (tag, mode)
            assert np.linalg.norm(gj) > 1e-8
