#!/usr/bin/env python3
"""Sensitivity of the optimization objective to the density on one optimization batch.

Produces: the map of main-text Fig. 1d.

Method: on the batch of Fig. 1a-c (the CRAX-WΩ physical density at iteration 200 with its four disorder realizations
and random load directions), the exact adjoint (``Problem(differentiation="exact-adjoint")``, complementarity polish
with 4 sweeps) gives the gradient of each realization's absorbed work W_n with respect to the physical density of
every element, dW_n/drho, under the optimization protocol (resolution 100, l = 0.025, 20 load steps x 2 sweeps to
2 %). The objective CVaR_0.5 is the mean work of the worst two of the four realizations, so its gradient is the mean of
their two gradients. The density enters without filter or projection, as in the forward solves of Fig. 1a-c.

Inputs: ``data/optimization/crax_womega_batch_iteration200.npz`` (density, strength and toughness multipliers in
element order, load angles, works) and the recipe ``configs/optimization/crax_womega.json``. Output
(``reproduce/results/batch_sensitivity/``): ``crax_womega_batch_iteration200_sensitivity.npz`` (the layout of
``data/optimization/crax_womega_batch_iteration200_sensitivity.npz``; gradients on the ``(nely, nelx)`` grid).

Cost: four forward solves and adjoint passes, about 75 s on an RTX 4000 Ada, about 3 GB of GPU memory.

Quick mode: the density and multipliers subsampled to 25 x 25, 4 x 1 load steps, one realization.

Example::

    python reproduce/batch_sensitivity.py
"""

from __future__ import annotations

import dataclasses
import time

import jax
import jax.numpy as jnp
import numpy as np

import common
import crax
from crax.solver import trapz_from_zero

BATCH = common.DATA / "optimization" / "crax_womega_batch_iteration200.npz"


def subsample_elements(values, n_full, factor):
    """Element-order vectors (``nely * ix + iy``) of an ``n_full`` grid, subsampled by ``factor`` per direction."""
    grid = np.asarray(values).reshape(-1, n_full, n_full).transpose(0, 2, 1)[:, ::factor, ::factor]
    return np.ascontiguousarray(grid.transpose(0, 2, 1).reshape(grid.shape[0], -1))


def main():
    args = common.base_parser(__doc__).parse_args()
    out = args.out or common.output_dir("batch_sensitivity", args.quick)
    out.mkdir(parents=True, exist_ok=True)
    batch = np.load(BATCH)
    rho, ms, mg = np.asarray(batch["rho"], float), np.asarray(batch["strength"]), np.asarray(batch["toughness"])
    angles = np.asarray(batch["angles_deg"], float)
    recipe = common.recipe_from_config(common.CONFIGS / "optimization" / "crax_womega.json")
    loading, samples = recipe.loading, range(len(angles))
    if args.quick:
        factor = rho.shape[0] // 25
        rho, ms, mg = rho[::factor, ::factor], subsample_elements(ms, 100, factor), subsample_elements(mg, 100, factor)
        loading, samples = dataclasses.replace(loading, steps=4, sweeps=1), range(1)
    nely, nelx = rho.shape
    problem = dataclasses.replace(recipe.problem, nelx=nelx, nely=nely, differentiation="exact-adjoint",
                                  adjoint_polish_sweeps=4)
    works, grads, seconds = [], [], []
    for k in samples:
        # one solver per realization: each is loaded in uniaxial strain along its own direction
        solver = crax.make_solver(problem, dataclasses.replace(loading, direction=crax.load_direction(angles[k])))
        s_k, t_k = jnp.asarray(ms[k]), jnp.asarray(mg[k])

        def work(r):
            strain, reaction, _, _ = solver.forward_from_density(r, s_k, t_k)
            return trapz_from_zero(jnp.abs(reaction), strain)

        t0 = time.time()
        w, g = jax.jit(jax.value_and_grad(work))(jnp.asarray(rho))
        works.append(float(w))
        grads.append(np.asarray(g))
        seconds.append(time.time() - t0)
        common.log(f"realization {k + 1}: W {works[-1]:.6e}, {seconds[-1]:.0f} s")
    works, grads = np.array(works), np.array(grads)
    worst = np.argsort(works)[: max(1, len(works) // 2)]           # CVaR_0.5: the worst half of the batch
    np.savez(out / "crax_womega_batch_iteration200_sensitivity.npz", work=works, grad_work=grads, worst=worst,
             grad_cvar=grads[worst].mean(axis=0), angles_deg=angles[: len(works)], seconds=np.array(seconds),
             protocol=f"{loading.steps}x{loading.sweeps}", differentiation="exact-adjoint, polish 4 sweeps")
    common.log(f"worst two {worst + 1}; wrote {out}")


if __name__ == "__main__":
    main()
