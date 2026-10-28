#!/usr/bin/env python3
"""Exact adjoint against finite differences, and the fidelity of the straight-through gradient of the optimization.

Produces: the inset of main-text Fig. 1d and SI Tables S10 (discrepancy of the exact adjoint from central finite
differences, with and without the complementarity polish) and S11 (straight-through gradient against the exact
adjoint).

Method (SI Section S7.3): J(x) is the batch-mean absorbed work of the design variables x over four periodic
realizations (seed 424242) under the run's optimization protocol (resolution 100, l = 0.025, 20 load steps x 2
sweeps to 2 %), at five states: S1 CRAX-WU-LV final (raw variables at beta 129.7, load along x), S2 / S3 CRAX-WΩ final
(beta 194.6, along x / y), S4 the CRAX-WΩ variables projected at beta 16 (non-binary stand-in), S5 uniform density
0.35 plus noise of standard deviation 0.02 (``default_rng(7)``) at beta 1 (early stand-in). g_ex: exact adjoint
(``Problem(differentiation="exact-adjoint")``: projected damage update, complementarity polish with 4 sweeps, implicit
adjoint on the inactive set, active set frozen; ``--no-polish``: 0 sweeps); g_st: the straight-through gradient used in
optimization (``differentiation="straight-through"``). Along a unit direction v (g_ex, g_st normalized, and a random
direction from ``default_rng(11)``), Delta(v) = median over h in {1e-2, 1e-3, 1e-4} of the central difference of the
exact forward map, and delta(v) = |g_ex . v - Delta(v)| / |Delta(g_ex / |g_ex|)|. Table S11: cosine and relative l2
error of g_st against g_ex, sign agreement weighted by |g_ex| and over the 10 % largest |g_ex|, and the slope ratio
(g_st . v_st) / Delta(v_st).

Inputs: ``designs/crax_wu_lv/unbinarized_variables.npy``, ``designs/crax_womega/unbinarized_variables.npy`` and their
recipes in ``configs/optimization/``. Outputs (``reproduce/results/gradient_check[_without_polish]/``):
``S1.json`` ... ``S5.json`` (the layout of ``data/gradient_checks/exact_adjoint/``) and ``tables.md``.

Cost (SI Table S10): backward passes of 24-114 s per state on a V100S and 4 realizations x 2 gradients plus
3 directions x 3 steps x 2 x 4 forward solves; about 15 min per state, under 2 GPU-hours for all ten (with and without
polish). Peak GPU memory about 10 GB (the straight-through backward pass stores the unrolled Newton iterations of one
realization at a time).

Quick mode: states S5 and S2 on the design subsampled to 25 x 25, 4 x 1 load steps, two realizations, h = 1e-3 only.

Examples::

    python reproduce/gradient_check.py                        # Table S10 polish columns and Table S11
    python reproduce/gradient_check.py --no-polish            # Table S10 "no polish" columns
    python reproduce/gradient_check.py --states S5
"""

from __future__ import annotations

import dataclasses
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

import common
import crax

# id: (label, design, beta (None = the design's final beta), load direction)
STATES = {
    "S1": ("CRAX-WU-LV final, x load", "crax_wu_lv", None, (1.0, 0.0, 0.0)),
    "S2": ("CRAX-WΩ final, x load", "crax_womega", None, (1.0, 0.0, 0.0)),
    "S3": ("CRAX-WΩ final, y load", "crax_womega", None, (0.0, 1.0, 0.0)),
    "S4": ("non-binary stand-in (CRAX-WΩ final variables at beta 16), x load", "crax_womega", 16.0, (1.0, 0.0, 0.0)),
    "S5": ("early stand-in (0.35 + 0.02 noise, beta 1), x load", None, 1.0, (1.0, 0.0, 0.0)),
}
STEPS_H = (1e-2, 1e-3, 1e-4)


def state_design(key, beta_override, n):
    if key is None:
        x = np.clip(0.35 + 0.02 * np.random.default_rng(7).standard_normal((100, 100)), 0.0, 1.0)
        recipe_key = "crax_womega"
        beta = float(beta_override)
    else:
        folder = common.DESIGNS / key
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        x = np.load(folder / "unbinarized_variables.npy")
        beta = float(beta_override if beta_override is not None else meta["binarization"]["final_beta"])
        recipe_key = key
    factor = 100 // n
    return np.ascontiguousarray(x[::factor, ::factor]), beta, recipe_key


def work_functions(problem, loading, MS, MG, beta, direction):
    solver = crax.make_solver(problem, loading)
    b = jnp.asarray(beta)
    mv = jnp.asarray(direction)

    def J1(x, ms, mg):
        return solver.forward_sample(x, ms, mg, beta=b, eta=0.5, macro_voigt=mv)["absorbed_work"]

    vg = jax.jit(jax.value_and_grad(J1))
    f1 = jax.jit(J1)

    def value_and_grad(x):
        vals, g = [], 0.0
        for n in range(MS.shape[0]):
            v, gn = vg(x, MS[n], MG[n])
            vals.append(float(v))
            g = g + np.asarray(gn)
        return float(np.mean(vals)), g / MS.shape[0], vals

    def value(x):
        return float(np.mean([float(f1(x, MS[n], MG[n])) for n in range(MS.shape[0])]))

    return value_and_grad, value


def compare(g_t, g_e):
    gt, ge = g_t.ravel(), g_e.ravel()
    w = np.abs(ge)
    top = w >= np.quantile(w, 0.9)
    return {"norm_straight_through": float(np.linalg.norm(gt)), "norm_exact": float(np.linalg.norm(ge)),
            "cosine": float(gt @ ge / (np.linalg.norm(gt) * np.linalg.norm(ge) + 1e-300)),
            "rel_l2_error": float(np.linalg.norm(gt - ge) / (np.linalg.norm(ge) + 1e-300)),
            "sign_agree_weighted": float(np.sum(w * (np.sign(gt) == np.sign(ge))) / (np.sum(w) + 1e-300)),
            "sign_agree_top10pct": float(np.mean(np.sign(gt[top]) == np.sign(ge[top])))}


def summarize(res):
    """delta of Table S10 per direction and the slope ratio of Table S11."""
    fd = {}
    for row in res["fd"]:
        fd.setdefault(row["direction"], []).append(row)
    med = {d: float(np.median([r["fd_exact_forward"] for r in rows])) for d, rows in fd.items()}
    pred = {d: rows[0]["pred_exact_grad"] for d, rows in fd.items()}
    scale = abs(med["exact_grad"])
    res["discrepancy"] = {d: abs(pred[d] - med[d]) / scale for d in med}
    st = "straight_through_grad"
    res["slope_ratio_straight_through"] = fd[st][0]["pred_straight_through_grad"] / med[st]
    return res


def main():
    ap = common.base_parser(__doc__)
    ap.add_argument("--states", nargs="+", default=None, choices=list(STATES))
    ap.add_argument("--no-polish", action="store_true", help="exact adjoint without the complementarity polish")
    ap.add_argument("--samples", type=int, default=4)
    args = ap.parse_args()
    states = args.states or list(STATES)
    n, steps_h, n_samples = 100, STEPS_H, args.samples
    if args.quick:
        states = args.states or ["S5", "S2"]
        n, steps_h, n_samples = 25, (1e-3,), 2
    name = "gradient_check" + ("_without_polish" if args.no_polish else "")
    out = args.out or common.output_dir(name, args.quick)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["State | design | beta | delta g_ex | delta g_st | delta random | cosine | rel. l2 | sign (w / top 10 %) | "
             "slope ratio | backward s (st / ex)", "---|---|---|---|---|---|---|---|---|---|---"]
    for sid in states:
        label, key, beta_o, direction = STATES[sid]
        x_np, beta, recipe_key = state_design(key, beta_o, n)
        recipe = common.recipe_from_config(common.CONFIGS / "optimization" / f"{recipe_key}.json")
        loading = recipe.loading if not args.quick else dataclasses.replace(recipe.loading, steps=4, sweeps=1)
        p_st = dataclasses.replace(recipe.problem, nelx=n, nely=n)
        p_exact = dataclasses.replace(p_st, differentiation="exact-adjoint",
                                      adjoint_polish_sweeps=0 if args.no_polish else 4)
        fields = crax.realizations(p_exact, seed=424242, n_samples=n_samples, disorder=recipe.disorder)
        MS, MG = fields["strength_multiplier"], fields["toughness_multiplier"]
        vg_t, _ = work_functions(p_st, loading, MS, MG, beta, direction)
        vg_e, J_e = work_functions(p_exact, loading, MS, MG, beta, direction)
        x = jnp.asarray(x_np)
        t0 = time.time()
        Jt, g_t, vals_t = vg_t(x)
        t1 = time.time()
        Je, g_e, vals_e = vg_e(x)
        t2 = time.time()
        res = {"id": sid, "label": label, "design": key, "recipe": f"configs/optimization/{recipe_key}.json",
               "protocol": f"{loading.steps}x{loading.sweeps}", "beta": beta, "load": list(direction),
               "n_samples": n_samples, "polish_sweeps": p_exact.adjoint_polish_sweeps,
               "J_straight_through": Jt, "J_exact": Je, "work_per_sample_straight_through": vals_t,
               "work_per_sample_exact": vals_e, "grad_seconds": [t1 - t0, t2 - t1],
               **compare(g_t, g_e), "fd": []}
        vr = np.random.default_rng(11).standard_normal(x_np.shape)
        dirs = {"exact_grad": g_e / np.linalg.norm(g_e), "straight_through_grad": g_t / np.linalg.norm(g_t),
                "random": vr / np.linalg.norm(vr)}
        for dn, v in dirs.items():
            vj = jnp.asarray(v)
            for h in steps_h:
                fd = (J_e(x + h * vj) - J_e(x - h * vj)) / (2 * h)
                res["fd"].append({"direction": dn, "h": h, "fd_exact_forward": fd,
                                  "pred_exact_grad": float(np.sum(g_e * v)),
                                  "pred_straight_through_grad": float(np.sum(g_t * v))})
        summarize(res)
        res["wall_seconds"] = time.time() - t0
        common.write_json(out / f"{sid}.json", res)
        d = res["discrepancy"]
        lines.append(f"{sid} | {label} | {beta:.3g} | {100 * d['exact_grad']:.2f} % | "
                     f"{100 * d['straight_through_grad']:.2f} % | "
                     f"{100 * d['random']:.2f} % | {res['cosine']:.3f} | {res['rel_l2_error']:.2f} | "
                     f"{res['sign_agree_weighted']:.3f} / {res['sign_agree_top10pct']:.3f} | "
                     f"{res['slope_ratio_straight_through']:.2f} | "
                     f"{res['grad_seconds'][0]:.0f} / {res['grad_seconds'][1]:.0f}")
        common.log(f"{sid}: J {Je:.6e}, delta {d}, cosine {res['cosine']:.3f}")
    text = "\n".join(lines) + "\n"
    (out / "tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
