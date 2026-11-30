#!/usr/bin/env python3
"""12-direction roses of single cells (per-realization rows) and the homogenized Young's-modulus roses.

Produces: the rows behind main-text Fig. 3 (direction dependence D of work and strength), SI Fig. S7 (omnidirectional
certification of CRAX-WΩ) and SI Tables S14 (directional profile), S15 (omnidirectional certification), S16 (specific
work per direction) and S38 (size of the direction effect: the simulated blocks at l_ch/L = 1.64 and, with
``--regime printed``, at l_ch/L = 0.103; ``--stiffness``: the Young's-modulus rows). ``analyze_roses.py`` turns the
rows into those tables.

Protocol (``configs/evaluation/rose.json``; ``crax.certify`` with ``angles``): the certification protocol of
``certify.py`` (beta 1024, 2 x 2 block replication to 200 x 200, l = 0.025 L, 136 x 6) under rotated uniaxial
strain (cos^2 phi, sin^2 phi, 2 sin phi cos phi), rounded to 6 decimals as executed (SI Table S13), at phi = 0, 15,
..., 165 degrees, on 16 realizations (seeds 424242-424245 x samples 0-3) that are the same at every angle and for every
square cell (the regular hexagon on its own). ``--regime printed``: the same with G_c = 5.0176e-5 (l_ch/L = 0.103,
the block ``printed_regime`` of ``configs/evaluation/rose.json``: material, designs) and a 0.6 % strain window
(``printed_regime.max_strain``), every design at l = 0.025 L (the paper's rows of this block,
``data/directional/rose_rows_printed_regime.csv``, include the matched-length re-run of the two reference cells).
``--stiffness``: the homogenized stiffness C of each design's physical density at beta 1024, block-replicated x1, x2,
x3 (undamaged, unit macroscopic strains, per unit cell area), and the directional moduli E(phi) = 1/(u' C^-1 u)
(uniaxial stress) and K(phi) = v' C v (uniaxial strain) at the 12 angles.

Inputs: ``designs/<key>/``, ``configs/evaluation/rose.json``. Outputs (``reproduce/results/roses/``):
``rose_rows.csv`` (or ``rose_rows_printed_regime.csv``; schema of ``data/directional/rose_rows.csv`` plus
``phase_field_length``), ``stiffness.json``, ``protocol.json``. Resumable.

Cost: 192 simulations per design at about 5.5 min each on a V100S, i.e. about 18 GPU-hours per design and about
220 GPU-hours for the 12 designs of the production regime (SI Table S26); a few GB of GPU memory. ``--stiffness``:
minutes on a CPU. Expected agreement with ``data/directional/rose_rows.csv``: peak to about 1e-6, work to about
1e-3 relative (GPU reductions).

Quick mode: designs subsampled to 50 x 50, no block replication, 8 x 1 load steps, one realization, angles 0 and 90,
two designs.

Examples::

    python reproduce/roses.py                                    # Fig. 3, Tables S14-S16 (12 designs)
    python reproduce/roses.py --designs crax_womega --angles 0 90
    python reproduce/roses.py --regime printed --designs crax_womega squashed_honeycomb running_bond crax_wu
    python reproduce/roses.py --stiffness
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

import common
import crax
from crax.homogenization import PeriodicCellSolver

STIFFNESS_DESIGNS = ("crax_womega", "squashed_honeycomb", "regular_hexagon", "running_bond", "crax_wu", "simp_komega",
                     "voronoi_foam")
FIELDS = ["design", "angle_deg", "regime", "res", "seed", "sample", "work", "peak_load", "final_max_damage",
          "damage_onset_displacement", "nx", "ny", "phase_field_length", "specific_divisor"]


def density_stiffness(rho: np.ndarray, problem: crax.Problem) -> np.ndarray:
    """Homogenized stiffness C (3 x 3, Voigt, per unit area) of an undamaged physical density grid (no filter)."""
    nely, nelx = rho.shape
    solver = PeriodicCellSolver(dataclasses.replace(problem, nelx=nelx, nely=nely, specimen="periodic_cell"),
                                crax.Loading(amplitude=1e-3, steps=1, sweeps=1))
    Ee, Gce, ft = solver.interpolate_material(jnp.asarray(rho.T.ravel()))
    amplitude = 1e-3
    area = solver.width * solver.height
    C = np.zeros((3, 3))
    for i in range(3):
        e = jnp.zeros(3).at[i].set(1.0)
        U = solver.u_solve_cell(solver.d0, Ee, Gce, ft, jnp.asarray(amplitude), macro_voigt=e)
        grad = jax.grad(lambda v: solver.cell_strain_energy(U, solver.d0, Ee, Gce, ft, v))(amplitude * e)
        C[:, i] = np.asarray(grad) / area / amplitude
    return 0.5 * (C + C.T)


def stiffness_roses(keys, problem, angles, quick, factors=None) -> dict:
    out = {"angles_deg": list(angles), "designs": {}}
    factors = factors or ((1, 2) if quick else (1, 2, 3))
    for key in keys:
        design = common.load_designs([key], quick=quick)[key]
        rho0 = crax.physical_density(design, problem, beta=1024.0)
        per = {}
        for f in factors:
            rho = rho0 if f == 1 else crax.upsample_block(rho0, f)
            C = density_stiffness(np.asarray(rho), problem)
            E = [crax.directional_modulus(C, a, "stress") for a in angles]
            K = [crax.directional_modulus(C, a, "strain") for a in angles]
            dlog = lambda x: float(np.std(np.log(np.asarray(x))))
            per[f"x{f}"] = {"C_voigt_per_unit_area": C.tolist(), "E_young": E, "K_uniaxial_strain": K,
                            "D_E": dlog(E), "D_K": dlog(K), "mesh": f"{rho.shape[1]}x{rho.shape[0]}"}
            common.log(f"stiffness {key} x{f}: D_E {per[f'x{f}']['D_E']:.4f} D_K {per[f'x{f}']['D_K']:.4f}")
        out["designs"][key] = {"name": common.paper_name(key), "per_refinement": per,
                               "D_E": per.get("x2", per["x1"])["D_E"], "D_K": per.get("x2", per["x1"])["D_K"],
                               "D_E_range": [min(p["D_E"] for p in per.values()), max(p["D_E"] for p in per.values())]}
    return out


def main():
    ap = common.base_parser(__doc__)
    ap.add_argument("--designs", nargs="+", default=None)
    ap.add_argument("--angles", nargs="+", type=float, default=None, help="load directions in degrees")
    ap.add_argument("--samples", nargs="+", type=int, default=None, help="subset of sample indices (default 0-3)")
    ap.add_argument("--regime", choices=("production", "printed"), default="production")
    ap.add_argument("--stiffness", action="store_true", help="homogenized Young's-modulus roses (Table S38)")
    args = ap.parse_args()

    cfg = common.load_config("rose")
    protocol = common.protocol_from_config(cfg)
    angles = args.angles or cfg["loading"]["angles_deg"]
    out = args.out or common.output_dir("roses", args.quick)
    out.mkdir(parents=True, exist_ok=True)

    if args.stiffness:
        keys = args.designs or list(STIFFNESS_DESIGNS)
        if args.quick:
            keys = keys[:2]
        res = stiffness_roses(keys, protocol.problem, angles, args.quick)
        common.write_json(out / "stiffness.json", res)
        common.log(f"wrote {out / 'stiffness.json'}")
        return

    if args.regime == "printed":
        printed = cfg["printed_regime"]           # SI Table S38, l_ch/L = 0.103: material, 0.6 % window, designs
        problem = common.problem_from_config(dict(cfg, material=printed["material"]),
                                             phase_field_length=float(printed["phase_field_length"]))
        protocol = dataclasses.replace(protocol, problem=problem,
                                       loading=dataclasses.replace(protocol.loading,
                                                                   amplitude=float(printed["max_strain"])))
        keys = args.designs or list(printed["designs"])
    else:
        keys = args.designs or list(common.ROSE_DESIGNS) + ["crax_mwomega"]
    if args.quick:
        protocol = common.quick_protocol(protocol)
        angles = args.angles or [0, 90]
        keys = keys[:2] if args.designs is None else keys
    designs = common.load_designs(keys, quick=args.quick)
    name = "rose_rows.csv" if args.regime == "production" else "rose_rows_printed_regime.csv"
    common.write_json(out / f"protocol_{args.regime}.json",
                      {"protocol": crax.to_dict(protocol), "angles": angles, "designs": keys,
                       "quick": args.quick, "devices": common.device_summary()})
    common.log(f"{args.regime} roses of {keys} at {angles}: l = {protocol.problem.phase_field_length} L, G_c = "
               f"{protocol.problem.material.Gc}, window {protocol.loading.amplitude}, {protocol.loading.steps} x "
               f"{protocol.loading.sweeps}, seeds {protocol.seeds} x {protocol.samples}; devices {common.device_summary()}")
    writer = common.RowWriter(out / name, FIELDS, ("design", "angle_deg", "seed", "sample"))
    samples = args.samples if args.samples is not None else list(range(protocol.samples))
    for key, design in designs.items():
        prot = protocol
        for angle in angles:
            angle_label = int(angle) if float(angle).is_integer() else float(angle)
            todo = [s for s in samples
                    if not all(writer.has(design=key, angle_deg=angle_label, seed=sd, sample=s) for sd in prot.seeds)]
            if not todo:
                continue

            def progress(row, key=key, angle_label=angle_label, prot=prot):
                if writer.has(design=key, angle_deg=angle_label, seed=row["seed"], sample=row["sample"]):
                    return
                writer.write({"design": key, "angle_deg": angle_label, "regime": args.regime, "res": row["nx"],
                              "seed": row["seed"], "sample": row["sample"], "work": row["work"],
                              "peak_load": row["peak_stress"], "final_max_damage": row["final_max_damage"],
                              "damage_onset_displacement": row["damage_onset_strain"], "nx": row["nx"],
                              "ny": row["ny"], "phase_field_length": prot.problem.phase_field_length,
                              "specific_divisor": row["specific_divisor"]})
                common.log(f"{key} {angle_label} deg seed {row['seed']} sample {row['sample']}: "
                           f"work {row['work']:.6e} peak {row['peak_stress']:.6e}")

            crax.certify({key: design}, prot, angles=(angle,), samples=todo, progress=progress)
    writer.close()
    common.log(f"wrote {out / name}")


if __name__ == "__main__":
    main()
