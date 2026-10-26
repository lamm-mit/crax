"""Reference cases of the regression tests: each case runs the package and, optionally, the original solver.

``new_<case>()`` returns a dict of NumPy arrays computed with ``crax``; ``original_<case>(orig)`` computes the same
quantities with the original single-file solver (module object ``orig``, plus its evaluation scripts) on identical
inputs. ``make_reference.py`` stores the original outputs in ``reference/<case>.npz`` so the comparison also runs
where the original code is not available (continuous integration).

All cases are tiny (12-64 elements per side, a few load steps) and run on the CPU in seconds.
"""

from __future__ import annotations

import logging
import math
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import crax
from crax import disorder as D
from crax import objectives as O

ORIGINAL_SOLVER_MODULE = "top_jax_weakform_stochastic_ceramic_topopt_debug"

N = 12              # cell resolution of the optimization and gradient cases
L_SMALL = 2.5 / N   # phase-field length = 2.5 elements at this resolution


def stripes(nx=20, ny=20):
    """A connected test cell: two horizontal walls joined by a vertical strut (volume about 0.4)."""
    x = np.zeros((ny, nx))
    x[2:6, :] = 1.0
    x[ny // 2 + 2:ny // 2 + 6, :] = 1.0
    x[:, nx // 3:nx // 3 + 4] = 1.0
    return x


def random_design(n=N, seed=1):
    rng = np.random.default_rng(seed)
    return np.clip(0.35 + 0.3 * rng.standard_normal((n, n)), 0.001, 1.0)


def _arrays(response, keys):
    return {k: np.asarray(jax.device_get(response[k])) for k in keys}


FORWARD_KEYS = ("reactions", "displacements", "absorbed_work", "final_damage", "final_displacement",
                "material_weighted_mean_damage", "von_mises_history", "drive_history")


# ---------------------------------------------------------------------------------------------------------------
# 1. periodic-cell forward solve (straight-through and exact-adjoint forward), fixed and explicit directions
# ---------------------------------------------------------------------------------------------------------------
def _original_cell(orig, n, steps, sweeps, damage_solve_mode="projected", gradient="straight-through",
                   macro_strain="uniaxial_x", l=None):
    p = orig.make_debug_problem(
        n, n, steps, sweeps, 0.35, max_uy=0.02, e_min_ratio=1e-9, damage_kres=1e-9, strength_min_ratio=0.02,
        l_frac=(2.5 / n if l is None else l), rmin=2.5, damage_gradient_mode=gradient, damage_solve_mode=damage_solve_mode,
        local_volume_radius=6.0, problem_class=orig.PeriodicCellTopOpt,
        problem_kwargs={"macro_strain": macro_strain, "cell_seed_amplitude": 0.5})
    orig.configure_benchmark_problem(p, "periodic_cell", 2)
    return p


def new_forward_cell():
    out = {}
    x = jnp.asarray(random_design(16, seed=0))
    for diff, tag in (("straight-through", "st"), ("exact-adjoint", "ex")):
        solver = crax.make_solver(crax.Problem(nelx=16, phase_field_length=2.5 / 16, differentiation=diff),
                                  crax.Loading(amplitude=0.02, steps=6, sweeps=2))
        samples = D.sample(solver, 2, jax.random.PRNGKey(5), crax.Disorder())
        out[f"{tag}_fields"] = np.asarray(samples["strength_multiplier"])
        for beta in (1.0, 8.0):
            r = solver.forward_sample(x, samples["strength_multiplier"][0], samples["toughness_multiplier"][0],
                                      beta=jnp.asarray(beta), eta=0.5)
            out.update({f"{tag}_b{int(beta)}_{k}": v for k, v in _arrays(r, FORWARD_KEYS).items()})
        r = solver.forward_sample(x, samples["strength_multiplier"][1], samples["toughness_multiplier"][1],
                                  beta=jnp.asarray(4.0), eta=0.5, macro_voigt=jnp.asarray(crax.load_direction(37.0)))
        out.update({f"{tag}_dir_{k}": v for k, v in _arrays(r, FORWARD_KEYS).items()})
    return out


def original_forward_cell(orig, mods):
    out = {}
    x = jnp.asarray(random_design(16, seed=0))
    for mode, grad, tag in (("projected", "straight-through", "st"), ("projected_adjoint", "hard", "ex")):
        p = _original_cell(orig, 16, 6, 2, mode, grad)
        basis = orig.build_periodic_kl_lognormal_basis(p, 0.15)
        samples = orig.make_random_field_samples(p, n_samples=2, key=jax.random.PRNGKey(5),
                                                 sample_model="kl_lognormal_periodic", kl_basis=basis)
        out[f"{tag}_fields"] = np.asarray(samples["strength_multiplier"])
        for beta in (1.0, 8.0):
            r = p.forward_sample(x, samples["strength_multiplier"][0], samples["toughness_multiplier"][0],
                                 beta=jnp.asarray(beta), eta=0.5)
            out.update({f"{tag}_b{int(beta)}_{k}": v for k, v in _arrays(r, FORWARD_KEYS).items()})
        t = math.radians(37.0)
        voigt = jnp.asarray([math.cos(t) ** 2, math.sin(t) ** 2, 2 * math.sin(t) * math.cos(t)])
        r = p.forward_sample(x, samples["strength_multiplier"][1], samples["toughness_multiplier"][1],
                             beta=jnp.asarray(4.0), eta=0.5, macro_voigt=voigt)
        out.update({f"{tag}_dir_{k}": v for k, v in _arrays(r, FORWARD_KEYS).items()})
    return out


# ---------------------------------------------------------------------------------------------------------------
# 2. batch loss and design gradient (straight-through and exact adjoint; fixed and random load directions)
# ---------------------------------------------------------------------------------------------------------------
def new_gradients():
    out = {}
    x = jnp.asarray(random_design(N, seed=1))
    for diff, tag in (("straight-through", "st"), ("exact-adjoint", "ex")):
        solver = crax.make_solver(crax.Problem(nelx=N, phase_field_length=L_SMALL, differentiation=diff),
                                  crax.Loading(amplitude=0.02, steps=4, sweeps=1))
        basis = D.basis_for(solver, crax.Disorder())
        for mode in ("fixed", "random_angle"):
            settings = O.LossSettings(objective="work", objective_scale=1e-5, local_volume_min=0.15, load_mode=mode)
            fn = O.make_resampled_batch_loss(solver, settings, crax.Disorder(), 2, basis, stiffness_gate=False)
            (loss, aux), grad = fn(x, jax.random.PRNGKey(3), jnp.asarray(4.0))
            out[f"{tag}_{mode}_loss"] = np.asarray(loss)
            out[f"{tag}_{mode}_grad"] = np.asarray(grad)
            out[f"{tag}_{mode}_work"] = np.asarray(aux["sample_work"])
    return out


def original_gradients(orig, mods):
    out = {}
    x = jnp.asarray(random_design(N, seed=1))
    for mode_d, grad_mode, tag in (("projected", "straight-through", "st"), ("projected_adjoint", "hard", "ex")):
        p = _original_cell(orig, N, 4, 1, mode_d, grad_mode)
        basis = orig.build_periodic_kl_lognormal_basis(p, 0.15)
        for mode in ("fixed", "random_angle"):
            fn = p.make_random_value_and_grad(
                batch_size=2, objective_scale=1e-5, damage_weight=0.0, risk_weight=0.0, robust_projection=False,
                gray_weight=0.04, local_volume_min=0.15, local_volume_pnorm=16.0, local_volume_weight=20.0,
                sample_model="kl_lognormal_periodic", kl_basis=basis, objective_mode="work",
                sample_aggregation="cvar", cvar_tail_fraction=0.5, macro_load_mode=mode, stiffness_ref=0.0,
                stiffness_target=0.0, stiffness_feasibility_tol=1e30)
            (loss, aux), grad = fn(x, jax.random.PRNGKey(3), jnp.asarray(4.0))
            out[f"{tag}_{mode}_loss"] = np.asarray(loss)
            out[f"{tag}_{mode}_grad"] = np.asarray(grad)
            out[f"{tag}_{mode}_work"] = np.asarray(aux["sample_work"])
    return out


# ---------------------------------------------------------------------------------------------------------------
# 2b. sequential batch CVaR (realizations differentiated one at a time) and the vectorized batch, batch of 4
# ---------------------------------------------------------------------------------------------------------------
def new_sequential_batch():
    out = {}
    x = jnp.asarray(random_design(N, seed=4))
    for diff, tag in (("straight-through", "st"), ("exact-adjoint", "ex")):
        solver = crax.make_solver(crax.Problem(nelx=N, phase_field_length=L_SMALL, differentiation=diff),
                                  crax.Loading(amplitude=0.02, steps=4, sweeps=1))
        basis = D.basis_for(solver, crax.Disorder())
        for mode in ("fixed", "random_angle"):
            settings = O.LossSettings(objective="work", objective_scale=1e-5, local_volume_min=0.15, load_mode=mode)
            for seq, name in ((True, "seq"), (False, "joint")):
                fn = O.make_resampled_batch_loss(solver, settings, crax.Disorder(), 4, basis, stiffness_gate=False,
                                                 sequential=seq)
                (loss, aux), grad = fn(x, jax.random.PRNGKey(7), jnp.asarray(4.0))
                out[f"{tag}_{mode}_{name}_loss"] = np.asarray(loss)
                out[f"{tag}_{mode}_{name}_grad"] = np.asarray(grad)
    return out


def original_sequential_batch(orig, mods):
    out = {}
    x = jnp.asarray(random_design(N, seed=4))
    for mode_d, grad_mode, tag in (("projected", "straight-through", "st"), ("projected_adjoint", "hard", "ex")):
        p = _original_cell(orig, N, 4, 1, mode_d, grad_mode)
        basis = orig.build_periodic_kl_lognormal_basis(p, 0.15)
        for mode in ("fixed", "random_angle"):
            for seq, name in ((True, "seq"), (False, "joint")):
                fn = p.make_random_value_and_grad(
                    batch_size=4, objective_scale=1e-5, damage_weight=0.0, risk_weight=0.0, robust_projection=False,
                    gray_weight=0.04, local_volume_min=0.15, local_volume_pnorm=16.0, local_volume_weight=20.0,
                    sample_model="kl_lognormal_periodic", kl_basis=basis, objective_mode="work",
                    sample_aggregation="cvar", cvar_tail_fraction=0.5, macro_load_mode=mode, stiffness_ref=0.0,
                    stiffness_target=0.0, stiffness_feasibility_tol=1e30, cvar_sequential=seq)
                (loss, aux), grad = fn(x, jax.random.PRNGKey(7), jnp.asarray(4.0))
                out[f"{tag}_{mode}_{name}_loss"] = np.asarray(loss)
                out[f"{tag}_{mode}_{name}_grad"] = np.asarray(grad)
    return out


# ---------------------------------------------------------------------------------------------------------------
# 3. gradient check: exact adjoint against central finite differences of the forward map
# ---------------------------------------------------------------------------------------------------------------
FD_STEPS = (1e-3, 1e-4)


def _fd_directions(n, grad):
    rng = np.random.default_rng(11)
    v = rng.standard_normal((n, n))
    return {"exact_grad": np.asarray(grad) / np.linalg.norm(grad), "random": v / np.linalg.norm(v)}


def new_gradient_check():
    solver = crax.make_solver(crax.Problem(nelx=N, phase_field_length=L_SMALL, differentiation="exact-adjoint"),
                              crax.Loading(amplitude=0.02, steps=4, sweeps=2))
    samples = D.sample(solver, 2, jax.random.PRNGKey(424242), crax.Disorder())
    beta = jnp.asarray(4.0)

    def J(x):
        return sum(solver.forward_sample(x, samples["strength_multiplier"][i], samples["toughness_multiplier"][i],
                                         beta=beta, eta=0.5)["absorbed_work"] for i in range(2)) / 2.0

    x = jnp.asarray(random_design(N, seed=2))
    value, grad = jax.value_and_grad(J)(x)
    out = {"value": np.asarray(value), "grad": np.asarray(grad)}
    J_jit = jax.jit(J)
    for name, v in _fd_directions(N, grad).items():
        vj = jnp.asarray(v)
        out[f"pred_{name}"] = np.asarray(jnp.sum(grad * vj))
        out[f"fd_{name}"] = np.asarray([(J_jit(x + h * vj) - J_jit(x - h * vj)) / (2 * h) for h in FD_STEPS])
    return out


def original_gradient_check(orig, mods):
    p = _original_cell(orig, N, 4, 2, "projected_adjoint", "hard")
    samples = orig.make_periodic_kl_lognormal_samples(p, n_samples=2, key=jax.random.PRNGKey(424242),
                                                      correlation_length=0.15)
    beta = jnp.asarray(4.0)

    def J(x):
        return sum(p.forward_sample(x, samples["strength_multiplier"][i], samples["toughness_multiplier"][i],
                                    beta=beta, eta=0.5)["absorbed_work"] for i in range(2)) / 2.0

    x = jnp.asarray(random_design(N, seed=2))
    value, grad = jax.value_and_grad(J)(x)
    out = {"value": np.asarray(value), "grad": np.asarray(grad)}
    J_jit = jax.jit(J)
    for name, v in _fd_directions(N, grad).items():
        vj = jnp.asarray(v)
        out[f"pred_{name}"] = np.asarray(jnp.sum(grad * vj))
        out[f"fd_{name}"] = np.asarray([(J_jit(x + h * vj) - J_jit(x - h * vj)) / (2 * h) for h in FD_STEPS])
    return out


# ---------------------------------------------------------------------------------------------------------------
# 4. optimizer iterations (four recipes)
# ---------------------------------------------------------------------------------------------------------------
OPT_ITERATIONS = 5
OPT_STEPS, OPT_SWEEPS = 4, 1
OPT_RECIPES = {
    # CRAX-WOmega-like: random load direction per realization
    "random_direction": dict(load_mode="random_angle"),
    # CRAX-WU-LV-like with a local-volume bound the design cannot meet (exercises the gate and its preview)
    "local_volume": dict(local_volume_min=0.34, gate_change_tol=0.05),
    # SIMP-KOmega-like: worst-case stiffness over four load cases, fixed monitor realization
    "stiffness_worst_case": dict(objective="stiffness", load_mode="preset_worst",
                                 load_cases=("uniaxial_x", "uniaxial_y", "shear", "biaxial"), resample=False,
                                 monitor_samples=1, validation_every=1, disorder=crax.Disorder(periodic=False)),
    # fixed-interval continuation (the extensions of two CRAX-WU-LV seed runs)
    "interval_schedule": dict(beta_schedule="interval", beta_interval=2, local_volume_min=0.15),
    # CRAX-WOmega recipe with the exact adjoint (the SI re-optimization) and with the sequential batch
    "exact_adjoint": dict(load_mode="random_angle",
                          problem=crax.Problem(nelx=N, phase_field_length=L_SMALL, differentiation="exact-adjoint")),
    "sequential_batch": dict(load_mode="random_angle", sequential_batch=True),
    # fracture twin of a finite specimen: peak objective, stiffness floor, connectivity, warm start, open fields
    "finite_twin": dict(objective="peak_load", connectivity_weight=0.05, stiffness_target=0.25,
                        disorder=crax.Disorder(periodic=False), gate_change_tol=0.2),
}
_OPT_COMMON = dict(batch_size=2, validation_every=2, max_iterations=OPT_ITERATIONS, gate_min_iterations=1,
                   gate_max_iterations=2, gate_change_tol=1.0, convergence_change_tol=0.5,
                   convergence_min_iterations=2, convergence_gray_tol=1.0)


def _warm_design():
    rng = np.random.default_rng(3)
    return np.clip(0.35 + 0.2 * rng.standard_normal((8, N)), 0.0, 1.0)


def _new_recipe(case, workdir):
    kw = dict(_OPT_COMMON)
    kw.update(OPT_RECIPES[case])
    if case == "finite_twin":
        path = Path(workdir) / "warm.npy"
        np.save(path, _warm_design())
        problem = crax.Problem(nelx=N, nely=8, specimen="cantilever_bottom", phase_field_length=L_SMALL,
                               grip_elements=2, material=crax.Material(ft_min_ratio=0.15))
        loading = crax.Loading(amplitude=0.006, steps=OPT_STEPS, sweeps=OPT_SWEEPS)
        kw["initial_design"] = str(path)
    else:
        problem = kw.pop("problem", crax.Problem(nelx=N, phase_field_length=L_SMALL))
        loading = crax.Loading(amplitude=0.02, steps=OPT_STEPS, sweeps=OPT_SWEEPS)
    return crax.Recipe(problem=problem, loading=loading, **kw)


def new_optimizer(case):
    with tempfile.TemporaryDirectory() as workdir:
        result = crax.optimize(_new_recipe(case, workdir))
    return {"x": result.x, "beta": np.asarray(result.beta), "optimized_beta": np.asarray(result.optimized_beta),
            "betas": np.asarray([r["beta"] for r in result.history]),
            "mma_lambda": np.asarray([r["mma_lambda"] for r in result.history]),
            "actions": np.asarray([r["beta_action"] for r in result.history])}


def _original_cli(case, workdir):
    nely = 8 if case == "finite_twin" else N
    cli = ["--mode", "optimize", "--benchmark", "periodic_cell", "--macro-strain", "uniaxial_x",
           "--nelx", str(N), "--nely", str(nely), "--steps", str(OPT_STEPS), "--stagger-iters", str(OPT_SWEEPS),
           "--samples", "4", "--seed", "7", "--maxit", str(OPT_ITERATIONS), "--volfrac", "0.35",
           "--max-strain", "0.02", "--move", "0.03", "--step-size", "0.012", "--optimizer", "mma",
           "--sample-model", "kl_lognormal_periodic", "--sample-aggregation", "cvar", "--cvar-tail-fraction", "0.5",
           "--random-batch-size", "2", "--validation-every", "2", "--rng-seed", "12345", "--beta-schedule", "gated",
           "--beta-factor", "1.5", "--beta-max", "1024", "--beta-gated-min-iterations", "1",
           "--beta-gated-max-iterations", "2", "--beta-gated-change-tol", "1.0", "--beta-gated-gray-target", "0.0",
           "--slope-tiny-cap", "0.5", "--final-projection-beta", "64", "--convergence-stop",
           "--convergence-density-change-tol", "0.5", "--convergence-patience", "8",
           "--convergence-min-iterations", "2", "--convergence-gray-tol", "1.0", "--no-convergence-require-beta-max",
           "--gray-weight", "0.04", "--connectivity-weight", "0", "--stiffness-target", "0", "--e-min-ratio", "1e-9",
           "--damage-kres", "1e-9", "--strength-min-ratio", "0.02", "--rmin", "2.5", "--l-frac", str(L_SMALL),
           "--damage-gradient-mode", "straight-through", "--damage-solve-mode", "projected",
           "--no-robust-projection", "--physical-volume-weight", "0", "--local-volume-radius", "6",
           "--local-volume-weight", "20", "--no-render-latest", "--density-strip-every", "0",
           "--checkpoint-every", "0", "--no-render-diagnostics-gif", "--damage-weight", "0",
           "--objective-mode", "work", "--cell-seed-amplitude", "0.5", "--local-volume-min", "0",
           "--macro-load-mode", "fixed"]
    # command-line flags of the original solver, verbatim (its "--fixed-training-samples" = Recipe(resample=False))
    extra = {
        "random_direction": ["--macro-load-mode", "random_angle"],
        "local_volume": ["--local-volume-min", "0.34", "--beta-gated-change-tol", "0.05"],
        "interval_schedule": ["--beta-schedule", "interval", "--beta-interval", "2", "--local-volume-min", "0.15"],
        "exact_adjoint": ["--macro-load-mode", "random_angle", "--damage-solve-mode", "projected_adjoint",
                          "--damage-gradient-mode", "hard"],
        "sequential_batch": ["--macro-load-mode", "random_angle", "--cvar-sequential"],
        "stiffness_worst_case": ["--macro-load-mode", "preset_worst", "--macro-load-cases",
                                 "uniaxial_x uniaxial_y shear biaxial", "--objective-mode", "stiffness",
                                 "--fixed-training-samples", "--samples", "1", "--validation-every", "1",
                                 "--sample-model", "kl_lognormal"],
    }.get(case, [])
    if case == "finite_twin":
        path = Path(workdir) / "warm.npy"
        np.save(path, _warm_design())
        cli[cli.index("periodic_cell")] = "cantilever_bot"
        cli[cli.index("--max-strain") + 1] = "0"
        extra = ["--max-uy", "0.006", "--grip-elements", "2", "--sample-model", "kl_lognormal",
                 "--connectivity-weight", "0.05", "--stiffness-target", "0.25", "--strength-min-ratio", "0.15",
                 "--objective-mode", "peak_load", "--initial-design-path", str(path),
                 "--beta-gated-change-tol", "0.2"]
    return cli + extra, nely


def original_optimizer(orig, mods, case):
    with tempfile.TemporaryDirectory() as workdir:
        cli, nely = _original_cli(case, workdir)
        args = orig.parse_args(cli)
        logger = logging.getLogger("crax-regression")
        logger.addHandler(logging.NullHandler())
        logger.propagate = False
        problem = orig.make_problem_from_args(args, N, nely, OPT_STEPS, OPT_SWEEPS)
        solid, void = orig.make_benchmark_masks(problem, args.benchmark, 2)
        samples = orig.make_samples_from_args(problem, args)
        result = orig.optimize_stochastic_debug(problem, samples, solid, void, Path(workdir) / "run", logger,
                                                **orig.optimize_kwargs_from_args(args))
    return {"x": np.asarray(result["x_final"]), "beta": np.asarray(result["final_beta"]),
            "optimized_beta": np.asarray(result["optimized_beta"]),
            "betas": np.asarray([r["beta"] for r in result["log"]]),
            "mma_lambda": np.asarray([r["mma_lambda"] for r in result["log"]]),
            "actions": np.asarray([r["beta_action"] for r in result["log"]])}


# ---------------------------------------------------------------------------------------------------------------
# 5. certification protocol (square cell along x and at 30 degrees; rectangular cell)
# ---------------------------------------------------------------------------------------------------------------
CERT_REF, CERT_STEPS, CERT_SWEEPS = 80, 6, 2
CERT_KEYS = (("work", "work"), ("peak_load", "peak_stress"), ("final_max_damage", "final_max_damage"),
             ("damage_onset_displacement", "damage_onset_strain"))


def _cert_protocol(seed, samples):
    return crax.CertificationProtocol(loading=crax.Loading(amplitude=0.02, steps=CERT_STEPS, sweeps=CERT_SWEEPS),
                                      seeds=(seed,), samples=samples, reference_grid=CERT_REF)


def new_certification():
    out = {}
    for angle in (0, 30):
        res = crax.certify(crax.Design(stripes(20, 20), 1024.0, "stripes"), _cert_protocol(424242, 3), angles=(angle,))
        for _, key in CERT_KEYS:
            out[f"square{angle}_{key}"] = res.values("stripes", key)
    res = crax.certify(crax.Design(stripes(20, 34), 1024.0, "rect"), _cert_protocol(424243, 2))
    for _, key in CERT_KEYS:
        out[f"rect_{key}"] = res.values("rect", key)
    return out


def original_certification(orig, mods):
    """Certification rows computed with the original evaluation scripts (benchmark_fixed_fields,
    benchmark_rect_fields, mesh_convergence_check) from a run folder holding the production run summary."""
    bff, brf, mcc = mods["benchmark_fixed_fields"], mods["benchmark_rect_fields"], mods["mesh_convergence_check"]
    bff.REF_N = CERT_REF
    brf.REF_NX = CERT_REF
    out = {}
    with tempfile.TemporaryDirectory() as workdir:
        def make_cell(nx, ny):
            d = Path(workdir) / f"vol_0p35/periodic_cell_{nx}x{ny}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "summary.json").write_text(mods["production_summary"])
            return d

        cell = make_cell(20, 20)
        x = stripes(20, 20)
        for angle in (0, 30):
            ms = None
            if angle:
                th = math.radians(angle)
                c, s = math.cos(th), math.sin(th)
                ms = f"{c * c:.6f},{s * s:.6f},{2 * s * c:.6f}"
            ref_problem, _ = mcc.build_problem(cell, CERT_REF, CERT_REF, 0.02, CERT_STEPS, CERT_SWEEPS)
            _, pa = mcc.build_problem(cell, 40, 40, 0.02, CERT_STEPS, CERT_SWEEPS, macro_strain=ms)
            pa.e_min_ratio, pa.strength_min_ratio, pa.damage_kres = 1e-9, 0.02, 1e-9
            prob = orig.make_problem_from_args(pa, 40, 40, CERT_STEPS, CERT_SWEEPS)
            coeffs = bff.reference_coloured_spectrum(424242, 3, 0.15, 0.99, 256, ref_problem)
            S, G = bff.fields_at_resolution(coeffs, 40, 0.25, 0.25, 0.75)
            nat, _ = mcc.build_problem(cell, 20, 20, 0.02, CERT_STEPS, CERT_SWEEPS)
            rho = np.asarray(jax.device_get(nat.physical_density(jnp.asarray(x), beta=jnp.asarray(1024.0),
                                                                 eta=nat.eta_intermediate)))
            rho = mcc.upsample_block(rho, 2)
            rows = [mcc.forward_from_rho(prob, rho, bff.grid_to_elem(prob, S[i]), bff.grid_to_elem(prob, G[i]),
                                         0.02, CERT_STEPS, CERT_SWEEPS) for i in range(3)]
            for k, key in CERT_KEYS:
                out[f"square{angle}_{key}"] = np.asarray([r[k] for r in rows])
        cell = make_cell(20, 34)
        x = stripes(20, 34)
        ref_nx, ref_ny = CERT_REF, int(round(CERT_REF * 34 / 20))
        ref_problem, _ = mcc.build_problem(cell, ref_nx, ref_ny, 0.02, CERT_STEPS, CERT_SWEEPS)
        _, pa = mcc.build_problem(cell, 40, 68, 0.02, CERT_STEPS, CERT_SWEEPS)
        pa.e_min_ratio, pa.strength_min_ratio, pa.damage_kres = 1e-9, 0.02, 1e-9
        prob = orig.make_problem_from_args(pa, 40, 68, CERT_STEPS, CERT_SWEEPS)
        nat, _ = mcc.build_problem(cell, 20, 34, 0.02, CERT_STEPS, CERT_SWEEPS)
        rho = mcc.upsample_block(np.asarray(jax.device_get(nat.physical_density(
            jnp.asarray(x), beta=jnp.asarray(1024.0), eta=nat.eta_intermediate))), 2)
        coeffs = brf.reference_coloured_spectrum(424243, 2, 0.15, 0.99, 256, ref_problem, ref_nx, ref_ny)
        S, G = brf.fields_at_resolution(coeffs, 40, 68, ref_nx, ref_ny, 0.25, 0.25, 0.75)
        rows = [mcc.forward_from_rho(prob, rho, brf.grid_to_elem(S[i]), brf.grid_to_elem(G[i]), 0.02, CERT_STEPS,
                                     CERT_SWEEPS) for i in range(2)]
        for k, key in CERT_KEYS:
            out[f"rect_{key}"] = np.asarray([r[k] for r in rows])
    return out


# ---------------------------------------------------------------------------------------------------------------
# 6. finite specimens: SENT block of rotated cells, periodic supercell, compact tension, standard problems
# ---------------------------------------------------------------------------------------------------------------
SPEC_STEPS, SPEC_SWEEPS = 5, 2


def new_specimens():
    out = {}
    cell = stripes(10, 10)
    problem = crax.Problem(phase_field_length=0.025)
    loading = crax.Loading(amplitude=0.02, steps=SPEC_STEPS, sweeps=SPEC_SWEEPS)
    # SENT: 3 x 2 cells rotated by 30 degrees, 3-row grips, crack a/W = 0.45
    sent = crax.make_specimen("sent", cell, beta=1024.0, problem=replace_grid(problem, 10),
                              loading=crax.Loading(amplitude=0.01, steps=SPEC_STEPS, sweeps=SPEC_SWEEPS),
                              tiling=(3, 2), angle=30.0, grip_elements=3)
    fields = sent.realizations(424242, 2)
    r = sent.simulate(fields["strength_multiplier"][1], fields["toughness_multiplier"][1])
    out.update({f"sent_{k}": v for k, v in _arrays(r, ("reactions", "final_damage", "absorbed_work")).items()})
    out["sent_x"] = np.asarray(sent.x)
    # periodic 2 x 1 supercell on fresh fields
    sc = crax.make_specimen("supercell", cell, beta=1024.0, problem=replace_grid(problem, 10), loading=loading,
                            tiling=(2, 1))
    fields = sc.realizations(424242, 2)
    r = sc.simulate(fields["strength_multiplier"][0], fields["toughness_multiplier"][0])
    out.update({f"supercell_{k}": v for k, v in _arrays(r, ("reactions", "final_damage", "absorbed_work")).items()})
    # standard problems on a physical density (refined-mesh evaluation of the twins / literature plates)
    for name, kind, nelx, nely, width, material in STANDARD_CASES:
        p = crax.Problem(nelx=nelx, nely=nely, width=width, specimen=kind, phase_field_length=2.5 * width / nelx,
                         material=material)
        rho = _standard_density(nely, nelx)
        res = crax.simulate_density(rho, p, crax.Loading(amplitude=STANDARD_AMPLITUDE[kind], steps=SPEC_STEPS,
                                                         sweeps=SPEC_SWEEPS))
        out[f"{name}_reaction"] = res.reaction
        out[f"{name}_max_damage"] = res.max_damage
    return out


def replace_grid(problem, nelx):
    from dataclasses import replace
    return replace(problem, nelx=nelx)


WU_MATERIAL = crax.Material(E=210.0, nu=0.3, Gc=2.7e-3, ft=2.44542)
STANDARD_CASES = (
    ("notched_bending", "notched_bending", 32, 8, 4.0, crax.Material()),
    ("cantilever_precracked", "cantilever_precracked", 24, 12, 1.0, crax.Material()),
    ("sent_mixed", "sent_mixed", 16, 16, 1.0, crax.Material()),
    ("wu_sent_tension", "wu_sent_tension", 20, 20, 1.0, WU_MATERIAL),
)
STANDARD_AMPLITUDE = {"notched_bending": 0.02, "cantilever_precracked": 0.006, "sent_mixed": 0.01,
                      "wu_sent_tension": 0.006}
ORIGINAL_BENCHMARK = {"notched_bending": "notched_tpb_canon", "cantilever_precracked": "cantilever_precracked",
                      "sent_mixed": "precracked_mixed_canon", "wu_sent_tension": "sent_miehe"}


def _standard_density(nely, nelx):
    rng = np.random.default_rng(nelx)
    return np.clip(0.7 + 0.3 * rng.random((nely, nelx)), 0.0, 1.0)


def _original_args(orig, extra=()):
    return orig.parse_args(["--e-min-ratio", "1e-9", "--damage-kres", "1e-9", "--strength-min-ratio", "0.02",
                            "--rmin", "2.5", "--damage-gradient-mode", "straight-through",
                            "--damage-solve-mode", "projected", "--sample-model", "kl_lognormal_periodic",
                            "--local-volume-radius", "6", *extra])


def original_specimens(orig, mods):
    efs, ess = mods["evaluate_finite_specimens"], mods["evaluate_supercell_scaling"]
    out = {}
    cell = stripes(10, 10)
    # SENT
    args = _original_args(orig, ["--l-frac", "0.025"])
    args.nelx, args.nely, args.samples, args.seed = 10, 10, 2, 424242
    args.steps, args.stagger_iters, args.recipe, args.benchmark = SPEC_STEPS, SPEC_SWEEPS, "robust", "precracked_tension"
    args.grip_elements, args.max_strain, args.max_uy = 3, 0.0, 0.01
    args.kl_max_modes = int(max(256, 256 * math.ceil(3.0 * 2.0)))
    problem = efs.build_finite_problem(args, 3, 2, 10, 10, SPEC_STEPS)
    solid, _ = orig.make_benchmark_masks(problem, "precracked_tension", 3)
    x = jnp.asarray(np.where(np.asarray(solid), 1.0, efs.rotated_tiling(cell, 3, 2, 30.0)))
    samples = orig.make_samples_from_args(problem, args)
    r = problem.forward_sample(x, samples["strength_multiplier"][1], samples["toughness_multiplier"][1],
                               beta=jnp.asarray(1024.0), eta=jnp.asarray(problem.eta_intermediate))
    out.update({f"sent_{k}": v for k, v in _arrays(r, ("reactions", "final_damage", "absorbed_work")).items()})
    out["sent_x"] = np.asarray(x)
    # supercell
    args = _original_args(orig, ["--l-frac", "0.025", "--benchmark", "periodic_cell"])
    args.nelx, args.nely, args.samples, args.seed = 10, 10, 2, 424242
    args.max_uy = args.max_strain = 0.02
    args.steps, args.stagger_iters, args.recipe = SPEC_STEPS, SPEC_SWEEPS, "robust"
    args.kl_max_modes = int(max(256, 256 * 2))
    problem = ess.build_supercell_problem(args, 2, 1, SPEC_STEPS)
    samples = orig.make_samples_from_args(problem, args)
    r = problem.forward_sample(jnp.asarray(np.tile(cell, (1, 2))), samples["strength_multiplier"][0],
                               samples["toughness_multiplier"][0], beta=jnp.asarray(1024.0),
                               eta=jnp.asarray(problem.eta_intermediate))
    out.update({f"supercell_{k}": v for k, v in _arrays(r, ("reactions", "final_damage", "absorbed_work")).items()})
    # standard problems
    for name, kind, nelx, nely, width, material in STANDARD_CASES:
        p = orig.make_debug_problem(nelx, nely, SPEC_STEPS, SPEC_SWEEPS, 0.35, max_uy=STANDARD_AMPLITUDE[kind],
                                    e_min_ratio=1e-9, damage_kres=1e-9, strength_min_ratio=0.02,
                                    l_frac=2.5 * width / nelx, rmin=2.5, damage_gradient_mode="straight-through",
                                    problem_kwargs={"L": width})
        p.E0, p.nu, p.Gc0, p.strength0 = material.E, material.nu, material.Gc, material.ft
        p.Emin, p.Gcmin, p.strength_min = p.E0 * 1e-9, p.Gc0 * 0.05, p.strength0 * 0.02
        p.psi_full_unit, _ = orig.make_elastic_with_split(1.0, p.nu, positive_tau=p.damage_ste_tau,
                                                          positive_mode=p.drive_gradient_mode())
        p.unit_gp_stiffness = p._build_unit_gp_stiffness()
        orig.configure_benchmark_problem(p, ORIGINAL_BENCHMARK[kind], grip_elements=2)
        rho = _standard_density(nely, nelx)
        res = _forward_rho_original(orig, p, rho, SPEC_STEPS, SPEC_SWEEPS)
        out[f"{name}_reaction"], out[f"{name}_max_damage"] = res
    return out


def _forward_rho_original(orig, problem, rho_physical, steps, stagger_iters):
    """benchmark_geometry_eval.forward_from_rho_bc, returning the reaction history and per-step maximum damage."""
    rho_e = jnp.asarray(rho_physical, dtype=orig.dtype).T.ravel()
    Ee = problem.Emin + (problem.E0 - problem.Emin) * rho_e ** problem.penal_E
    Gce = problem.Gcmin + (problem.Gc0 - problem.Gcmin) * rho_e ** problem.penal_Gc
    strength_e = problem.strength_min + (problem.strength0 - problem.strength_min) * rho_e ** problem.penal_strength
    Gce = Gce * jnp.ones_like(Gce)
    strength_e = strength_e * jnp.ones_like(strength_e)

    def step(carry, load_index):
        U, H, d = carry
        uy = problem.max_uy * load_index / steps
        prescribed = jnp.zeros(problem.ndof, dtype=orig.dtype).at[problem.load_dofs].set(uy * problem.load_factors)
        u_fixed_vals = prescribed[problem.fixed_u]

        def stagger_body(_, inner):
            U, H, d = inner
            U = problem.u_solve(d, Ee, Gce, strength_e, u_fixed_vals)
            H = problem.update_history(U, H, Ee)
            d = problem.d_solve(H, d, Gce, strength_e, Ee)
            return U, H, d

        U, H, d = jax.lax.fori_loop(0, stagger_iters, stagger_body, (U, H, d))
        return (U, H, d), (problem.reaction(U, d, Ee, Gce, strength_e), jnp.max(d))

    _, (reactions, max_damage) = jax.lax.scan(step, (problem.U0, problem.H0, problem.d0),
                                              jnp.arange(1, steps + 1, dtype=orig.dtype))
    return np.asarray(reactions), np.asarray(max_damage)


# ---------------------------------------------------------------------------------------------------------------
# 7. compact tension with the multigrid displacement solver
# ---------------------------------------------------------------------------------------------------------------
CT_GEOMETRY = {"W": 2.5, "hole_radius": 0.35, "hole_x": 1.0, "hole_y": [1.2, 2.8], "crack_plane_y": 2.0,
               "notch_tip_x": 1.6}


def ct_mask():
    n, base = 64, 16
    h = 1.0 / base
    xe = (np.arange(n) + 0.5) * h
    X, Y = np.meshgrid(xe, xe)
    g = CT_GEOMETRY
    mask = (X < 3.5) & (Y > 0.2) & (Y < 3.8)
    for hy in g["hole_y"]:
        mask &= (X - g["hole_x"]) ** 2 + (Y - hy) ** 2 > g["hole_radius"] ** 2
    mask &= ~((np.abs(Y - g["crack_plane_y"]) < 0.06) & (X < g["notch_tip_x"]))
    return mask


def new_compact_tension():
    cell = np.zeros((16, 16))
    spec = crax.make_specimen("ct", cell, beta=1024.0, problem=crax.Problem(phase_field_length=0.025),
                              loading=crax.Loading(amplitude=0.004, steps=4, sweeps=2), mask=ct_mask(),
                              ct_geometry=CT_GEOMETRY, ct_options={"a_over_w": 0.5, "arc_deg": 60.0})
    fields = spec.realizations(424242, 1)
    r = spec.simulate(fields["strength_multiplier"][0], fields["toughness_multiplier"][0])
    return _arrays(r, ("reactions", "final_damage", "absorbed_work", "cg_iterations"))


def original_compact_tension(orig, mods):
    efs, cfs = mods["evaluate_finite_specimens"], mods["ct_fast_solver"]
    mask = ct_mask()
    args = _original_args(orig, ["--l-frac", "0.025"])
    args.nelx, args.nely, args.samples, args.seed = 16, 16, 1, 424242
    args.steps, args.stagger_iters, args.recipe, args.benchmark = 4, 2, "robust", "grip_tension"
    args.grip_elements, args.max_strain, args.max_uy = 50, 0.0, 0.004
    area = (64 / 16) * (64 / 16)
    args.kl_max_modes = int(max(256, 256 * math.ceil(area)))
    problem = efs.build_finite_problem_px(args, 64, 64, 16, 4)
    efs.configure_ct(problem, mask, CT_GEOMETRY, 0.5, 60.0)
    samples = orig.make_samples_from_args(problem, args)
    ring = jnp.asarray(problem._ct_bearing_e)
    s = jnp.where(ring, 100.0, 1.0) * samples["strength_multiplier"][0]
    t = jnp.where(ring, 100.0, 1.0) * samples["toughness_multiplier"][0]
    problem._ct_grid = cfs.GridSolver(problem, 32, mode="vcycle", nu=2)
    problem._ct_two_level = True
    r = efs.forward_ct_warm(problem, jnp.asarray(mask, dtype=orig.dtype), s, t, jnp.asarray(1024.0),
                            jnp.asarray(problem.eta_intermediate), 1e-8, 60000)
    return _arrays(r, ("reactions", "final_damage", "absorbed_work", "cg_iterations"))


CASES = {
    "forward_cell": (new_forward_cell, original_forward_cell),
    "gradients": (new_gradients, original_gradients),
    "sequential_batch": (new_sequential_batch, original_sequential_batch),
    "gradient_check": (new_gradient_check, original_gradient_check),
    "certification": (new_certification, original_certification),
    "specimens": (new_specimens, original_specimens),
    "compact_tension": (new_compact_tension, original_compact_tension),
}
for _case in OPT_RECIPES:
    CASES[f"optimizer_{_case}"] = ((lambda c=_case: new_optimizer(c)),
                                   (lambda orig, mods, c=_case: original_optimizer(orig, mods, c)))
