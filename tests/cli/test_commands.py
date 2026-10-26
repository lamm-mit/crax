"""The four commands on tiny CPU cases; the evaluation path equals crax.certify."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import crax
from crax import cli

from cli_support import ELL, TINY_PROTOCOL, run_cli, validate_output

MODEL = {"phase_field_length": ELL}
FAST_STATISTICS = {"bootstrap_resamples": 200, "cv_resamples": 200, "direction_dependence_resamples": 500}


def test_simulate(tmp_path, tiny_designs):
    data = {"command": "simulate", "design": {"path": tiny_designs["grid"]}, "model": MODEL,
            "realizations": {"set": "certification_uniaxial", "seeds": [424242], "samples": [0, 1]},
            "protocol": TINY_PROTOCOL, "loading": {"type": "uniaxial_strain", "direction_deg": 30},
            "physical_scale": {"cell_width_m": 0.001, "youngs_modulus_pa": 210e9},
            "output": {"directory": str(tmp_path / "sim"), "fields": "final"}}
    code, out = run_cli(["simulate"], tmp_path, data)
    assert code == 0, out
    validate_output("simulate", out)
    assert out["derived"]["phase_field_length"] == ELL
    assert out["resolved_input"]["model"]["phase_field_length"] == ELL
    assert out["comparable_to_paper"] is False and out["warnings"]
    assert len(out["realizations"]) == 2
    first = out["realizations"][0]
    assert first["work"] > 0 and len(first["history"]["strain"]) == TINY_PROTOCOL["load_steps"]
    assert abs(first["specific_work"] * out["design"]["specific_divisor"] - first["work"]) < 1e-12
    assert Path(out["artifacts"]["final_damage"]).exists()
    assert out["physical"]["stress_unit_pa"] == 1e9


def test_runner_equals_certify(tiny_designs):
    """The CLI evaluation path reproduces crax.certify row for row (square and rectangular cells, rotated)."""
    problem = crax.Problem(phase_field_length=ELL)
    loading = crax.Loading(amplitude=0.02, steps=3, sweeps=1)
    protocol = crax.CertificationProtocol(problem=problem, loading=loading, refinement=1, seeds=(424242,),
                                          samples=16)
    designs = {"grid": crax.load_design(tiny_designs["grid"]), "rect": crax.load_design(tiny_designs["rect"])}
    ref = crax.certify(designs, protocol, angles=(0, 30), samples=[0, 3])
    spec = cli.resolve_realizations({"set": "certification_uniaxial", "seeds": [424242], "samples": [0, 3]})
    runner = cli.Runner(problem, crax.Disorder(), cli.resolve_protocol(TINY_PROTOCOL), spec)
    rows = []
    for name, d in designs.items():
        rows += runner.run(name, d, [0, 30])
    def key(r):
        return (r["design"], float(r["angle"]), r["seed"], r["sample"])

    expected = {key(r): r for r in ref.rows}
    assert len(rows) == len(expected) == 8
    for r in rows:
        e = expected[key(r)]
        for q in ("work", "peak_stress", "strain_at_peak", "cell_area", "specific_divisor"):
            assert r[q] == e[q], (key(r), q, r[q], e[q])


def test_evaluate_and_resume(tmp_path, tiny_designs):
    data = {"command": "evaluate", "design": {"path": tiny_designs["stripes"]}, "model": MODEL,
            "realizations": {"set": "certification_rose", "samples": [0]}, "protocol": TINY_PROTOCOL,
            "directions_deg": [0, 60, 120], "statistics": FAST_STATISTICS,
            "output": {"directory": str(tmp_path / "rose")}}
    code, out = run_cli(["evaluate"], tmp_path, data)
    assert code == 0, out
    validate_output("evaluate", out)
    assert len(out["directions"]) == 3 and out["rose"]["specific_work"]["D"] is not None
    assert out["rose"]["specific_work"]["worst_direction_deg"] in (0.0, 60.0, 120.0)
    rows_file = tmp_path / "rose" / "rows.jsonl"
    n_rows = len(rows_file.read_text().splitlines())
    assert n_rows == 3 * 4
    code2, out2 = run_cli(["evaluate"], tmp_path, data)   # rerun: rows are reused, not recomputed
    assert code2 == 0 and len(rows_file.read_text().splitlines()) == n_rows
    assert out2["rose"]["specific_work"]["D"] == out["rose"]["specific_work"]["D"]
    changed = dict(data, directions_deg=[0, 90])
    code3, out3 = run_cli(["evaluate"], tmp_path, changed)   # a different input refuses the same folder
    assert code3 == 1 and out3["error"]["path"] == "$['output']['directory']"


def test_certify_uniaxial(tmp_path, tiny_designs):
    data = {"command": "certify", "design": {"path": tiny_designs["grid"]},
            "references": [{"path": tiny_designs["stripes"]}, {"path": tiny_designs["rect"]}],
            "mode": "uniaxial", "model": MODEL,
            "realizations": {"set": "certification_uniaxial", "seeds": [424242], "samples": [0, 1, 2, 3]},
            "allow_custom_protocol": True, "protocol": TINY_PROTOCOL,
            "statistics": FAST_STATISTICS}
    code, out = run_cli(["certify"], tmp_path, data)
    assert code == 0, out
    validate_output("certify", out)
    by_ref = {c["reference"]: c for c in out["comparisons"]}
    assert by_ref["stripes"]["paired"] is True and by_ref["rect"]["paired"] is False
    assert by_ref["stripes"]["mean_specific_work"]["won"] is not None
    assert all("p_holm" in c["mean_specific_work"] for c in out["comparisons"])
    a = [d for d in out["designs"] if d["label"] == "grid"][0]["specific_work"]["mean"]
    b = [d for d in out["designs"] if d["label"] == "stripes"][0]["specific_work"]["mean"]
    assert abs(by_ref["stripes"]["mean_specific_work"]["rel"] - (a / b - 1)) < 1e-12


def test_rose_comparison_statistics():
    """Rose-mode statistics on synthetic rows: an isotropic design against an anisotropic reference."""
    rng = np.random.default_rng(1)
    base = np.exp(0.1 * rng.standard_normal((1, 16)))
    iso = np.repeat(base, 12, axis=0) * np.exp(0.01 * rng.standard_normal((12, 16)))
    aniso = iso * np.exp(0.3 * np.cos(np.radians(2 * np.arange(0, 180, 15))))[:, None]
    seeds = [(s, k) for s in (424242, 424243, 424244, 424245) for k in range(4)]
    rows = [{"design": name, "angle": float(a), "seed": seeds[j][0], "sample": seeds[j][1], "work": Y[i, j],
             "peak_stress": Y[i, j], "cell_area": 1.0, "specific_divisor": 1.0}
            for name, Y in (("iso", iso), ("aniso", aniso)) for i, a in enumerate(crax.ROSE_ANGLES) for j in range(16)]
    stats = {"bootstrap_resamples": 2000, "direction_dependence_resamples": 2000, "cv_resamples": 200}
    designs, comparisons = cli.certify_statistics(rows, "iso", [("aniso", True)], "rose", crax.ROSE_ANGLES, stats)
    out = comparisons[0]["specific_work"]
    dd = out["direction_dependence"]
    assert dd["D_design"] < 0.05 < 0.15 < dd["D_reference"] and dd["p_one_sided_design_smaller"] < 0.01
    assert out["worst_direction"]["ci95"] is None and out["mean"]["ci95"][0] < out["mean"]["rel"]
    assert designs["iso"]["rose_specific_work"]["cv"] < designs["aniso"]["rose_specific_work"]["cv"]


def test_optimize_then_simulate(tmp_path):
    folder = tmp_path / "opt"
    data = {"command": "optimize", "model": {"phase_field_length": 0.25},
            "loading": {"type": "random_direction"}, "objective": {"batch_size": 2},
            "gradient": {"sequential_batch": True},
            "discretization": {"resolution": 10, "load_steps": 3, "staggered_sweeps": 1},
            "optimizer": {"max_iterations": 2}, "output": {"directory": str(folder)}}
    code, out = run_cli(["optimize"], tmp_path, data)
    assert code == 0, out
    validate_output("optimize", out)
    assert out["iterations_completed"] == 2 and out["certified"] is False
    recipe = crax.load_json(crax.Recipe, folder / "recipe.json")
    assert recipe.load_mode == "random_angle" and recipe.problem.phase_field_length == 0.25
    assert recipe.move_limit == 0.012 and recipe.batch_size == 2 and recipe.sequential_batch is True
    meta = json.loads((folder / "design" / "metadata.json").read_text())
    assert meta["binarization"]["rule"] == "support"
    design = crax.load_design(folder / "design")
    assert set(np.unique(design.x)) <= {0.0, 1.0}
    sim = {"design": {"path": out["design"]["path"]}, "model": {"phase_field_length": 0.25},
           "realizations": {"set": "deterministic"}, "protocol": TINY_PROTOCOL, "loading": {"direction_deg": 0}}
    code2, out2 = run_cli(["simulate"], tmp_path, sim)
    assert code2 == 0 and out2["realizations"][0]["work"] >= 0


def test_console_entry_reads_stdin(tiny_designs):
    data = {"design": {"path": tiny_designs["grid"]}, "model": MODEL, "realizations": {"set": "deterministic"},
            "protocol": TINY_PROTOCOL, "loading": {"direction": "uniaxial_x"}}
    proc = subprocess.run([sys.executable, "-m", "crax.cli", "simulate", "-"], input=json.dumps(data),
                          capture_output=True, text=True, timeout=600,
                          cwd=Path(__file__).resolve().parents[2])
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["status"] == "ok" and out["realizations"][0]["direction"] == [1.0, 0.0, 0.0]


@pytest.mark.slow
def test_certify_rose(tmp_path, tiny_designs):
    data = {"command": "certify", "design": {"path": tiny_designs["grid"]},
            "references": [{"path": tiny_designs["stripes"]}, {"path": tiny_designs["rect"]}],
            "mode": "rose", "model": MODEL, "realizations": {"set": "certification_rose", "samples": [0]},
            "allow_custom_protocol": True, "protocol": TINY_PROTOCOL, "statistics": FAST_STATISTICS,
            "output": {"directory": str(tmp_path / "rose")}}
    code, out = run_cli(["certify"], tmp_path, data)
    assert code == 0, out
    validate_output("certify", out)
    assert out["comparable_to_paper"] is False
    by_ref = {c["reference"]: c for c in out["comparisons"]}
    for ref, paired in (("stripes", True), ("rect", False)):
        work = by_ref[ref]["specific_work"]
        assert by_ref[ref]["paired"] is paired
        assert {"mean", "cvar50", "worst_direction"} <= set(work) and "p_holm" in work["worst_direction"]
        assert "D_design" in work["direction_dependence"]
    assert len((tmp_path / "rose" / "rows.jsonl").read_text().splitlines()) == 3 * 12 * 4
