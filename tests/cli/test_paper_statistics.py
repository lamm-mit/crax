"""The statistics of ``crax certify`` equal those of the paper's analysis scripts on the paper's rows.

The command line and ``reproduce/analyze_roses.py`` / ``reproduce/analyze_certification.py`` call the same
estimators (``crax.statistics``) on the same random streams. Here the stored per-realization rows of the paper
(``data/directional/rose_rows.csv``, ``data/certification/certification_rows.csv``) are fed to the statistics of the
command (``crax.cli.certify_statistics``, everything ``crax certify`` does after the simulations) and to the analysis
scripts, and the numbers are compared. CPU, about a minute.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import crax
from crax import cli

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data"
#: designs of the paper's rose statistics in the order of its analysis (reproduce/common.py ROSE_DESIGNS)
ROSE_REFERENCES = ("crax_wu", "crax_wu_lv", "crax_womega_exact_adjoint", "running_bond", "squashed_honeycomb",
                   "voronoi_foam", "simp_ku_lv", "simp_ku", "simp_komega", "regular_hexagon")
CANONICAL = ("running_bond", "squashed_honeycomb", "voronoi_foam", "simp_ku_lv", "simp_ku", "simp_komega",
             "regular_hexagon")


def divisor(key: str) -> float:
    key = {"running_bond_phi90": "running_bond"}.get(key, key)    # same cell, loaded along its bricks
    meta = json.loads((REPO / "designs" / key / "metadata.json").read_text(encoding="utf-8"))
    return float(meta["specific_value_divisor"])


def cli_rows(path: Path, angle_column=None) -> list:
    """Stored rows in the row format of the command line (cell area = ny / nx cell widths squared)."""
    out = []
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        area = float(r["ny"]) / float(r["nx"]) if r.get("nx") and r.get("ny") else 1.0
        out.append({"design": r["design"], "angle": float(r[angle_column]) if angle_column else 0.0,
                    "seed": int(r["seed"]), "sample": int(r["sample"]), "work": float(r["work"]),
                    "peak_stress": float(r["peak_load"]), "cell_area": area,
                    "specific_divisor": divisor(r["design"])})
    return out


def run_analysis(script: str, out: Path) -> None:
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    subprocess.run([sys.executable, str(REPO / "reproduce" / script), "--out", str(out)], check=True, env=env,
                   capture_output=True, text=True)


def same(a, b):
    """Numbers equal to rounding (the same arithmetic in the same order: in practice bit-identical)."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(u, v) for u, v in zip(a, b))
    return a == pytest.approx(b, rel=1e-12, abs=1e-15)


@pytest.fixture(scope="module")
def rose(tmp_path_factory):
    out = tmp_path_factory.mktemp("roses")
    run_analysis("analyze_roses.py", out)
    paper = json.loads((out / "rose_statistics.json").read_text())
    paper_dd = json.loads((out / "direction_dependence.json").read_text())
    rows = cli_rows(DATA / "directional" / "rose_rows.csv", angle_column="angle_deg")
    pairing = [(k, k != "regular_hexagon") for k in ROSE_REFERENCES]
    designs, comparisons = cli.certify_statistics(rows, "crax_womega", pairing, "rose", crax.ROSE_ANGLES, {})
    return paper, paper_dd, designs, {c["reference"]: c for c in comparisons}


def test_rose_profiles_equal_paper(rose):
    paper, _, designs, _ = rose
    for key, p in paper["designs"].items():
        w = designs[key]["rose_specific_work"]
        pk = designs[key]["rose_specific_peak_stress"]
        assert same(w["omnidirectional_mean"], p["mean"]) and same(w["worst_direction_mean"], p["worst"]), key
        assert w["worst_direction_deg"] == p["worst_deg"], key
        assert same(w["swing"], p["swing"]) and same(w["cv"], p["cv"]) and same(w["cv_ci95"], p["cv_ci"]), key
        assert same(w["omnidirectional_cvar50"], p["cvar50_all"]) and same(w["direction_means"], p["angle_means"]), key
        assert same(pk["swing"], p["peak_swing"]) and same(pk["cv"], p["peak_cv"]), key
        assert same(pk["cv_ci95"], p["peak_cv_ci"]), key


def test_rose_comparisons_equal_paper(rose):
    paper, _, _, comparisons = rose
    names = {"mean": "omni_mean", "cvar50": "cvar50_all", "worst_direction": "worst"}
    for key in ROSE_REFERENCES:
        ref = paper["designs"][key]["vs_womega"]
        cmp_ = comparisons[key]["specific_work"]
        for stat, old in names.items():
            assert same(cmp_[stat]["rel"], ref[old]["rel"]) and same(cmp_[stat]["p"], ref[old]["p"]), (key, stat)
            if stat != "worst_direction":
                assert same(cmp_[stat]["ci95"], ref[old]["ci"]), (key, stat)
    for stat, old in names.items():           # the paper adjusts across the canonical and SIMP references only
        family = [k for k in CANONICAL if comparisons[k]["specific_work"][stat]["p"] is not None]
        holm = crax.holm([comparisons[k]["specific_work"][stat]["p"] for k in family])
        for k, p in zip(family, holm):
            assert same(float(p), paper["designs"][k]["vs_womega"][old]["p_holm"]), (k, stat)


def test_rose_direction_dependence_equals_paper(rose):
    _, dd, designs, comparisons = rose
    for q, block in (("work", "rose_specific_work"), ("peak", "rose_specific_peak_stress")):
        for key, d in dd["designs"][q].items():
            mine = designs[key][block]
            assert same(mine["D"], d["D"]) and same(mine["D_ci95"], d["D_ci95"]), (q, key)
            assert same(mine["D_ub95_one_sided"], d["D_ub95_one_sided"]), (q, key)
        for ref, c in dd["contrasts"][q].items():
            mine = comparisons[ref]["specific_work" if q == "work" else "specific_peak_stress"]["direction_dependence"]
            assert same(mine["D_design"], c["D_design"]) and same(mine["D_reference"], c["D_ref"]), (q, ref)
            assert same(mine["delta_D2"], c["delta"]) and same(mine["delta_D2_ci95"], c["delta_ci95"]), (q, ref)
            assert same(mine["ratio"], c["ratio"]) and same(mine["ratio_ci95"], c["ratio_ci95"]), (q, ref)
            assert same(mine["p_one_sided_design_smaller"], c["p_one_sided"]), (q, ref)
    # and the published values (SI Table S38)
    assert comparisons["squashed_honeycomb"]["specific_work"]["direction_dependence"]["ratio"] == \
        pytest.approx(0.5167869, abs=1e-7)


def test_uniaxial_statistics_equal_paper(tmp_path):
    run_analysis("analyze_certification.py", tmp_path)
    paper = json.loads((tmp_path / "statistics_anchor_crax_wu.json").read_text())
    rows = cli_rows(DATA / "certification" / "certification_rows.csv")
    preset = cli.PRESETS["paper_uniaxial"]
    pairing = [(k, k != "regular_hexagon") for k in preset]
    designs, comparisons = cli.certify_statistics(rows, "crax_wu", pairing, "uniaxial", [0.0], {})
    assert same(designs["crax_wu"]["specific_work"]["mean"], paper["anchor"]["mean"])
    # The paper's Holm family has eight references since 2026-11-09 (running bond also at phi = 90 deg); the preset keeps
    # the seven of the command line, so its Holm values are compared with Holm over the same seven paper p values.
    from crax import statistics as S
    seven = {stat: dict(zip(preset, S.holm([paper["refs"][k]["vs_anchor"][stat]["p"] for k in preset])))
             for stat in ("mean", "cvar50")}
    for k in preset:
        for stat in ("mean", "cvar50"):
            paper["refs"][k]["vs_anchor"][stat]["p_holm"] = seven[stat][k]
    for c in comparisons:
        ref = paper["refs"][c["reference"]]["vs_anchor"]
        for stat, key in (("mean", "mean_specific_work"), ("cvar50", "cvar50_specific_work")):
            where = (c["reference"], stat)
            assert same(c[key]["rel"], ref[stat]["rel"]) and same(c[key]["ci95"], ref[stat]["ci"]), where
            assert same(c[key]["p"], ref[stat]["p"]) and same(c[key]["p_holm"], ref[stat]["p_holm"]), where
        if c["paired"]:
            assert c["mean_specific_work"]["won"] == paper["refs"][c["reference"]]["won_work"]


def test_spearman_exact_small_samples():
    """Exact permutation p of the rank correlations over designs (main-text Fig. 5g; SI Sections S10.1 and S10.3)."""
    r = crax.spearman_exact([1, 2, 3, 4, 5], [2, 1, 3, 4, 5])                 # one swapped neighbour pair of five
    assert same(r["rho"], 0.9) and same(r["p"], 10 / 120) and r["method"] == "exact"
    r = crax.spearman_exact(range(6), [1, 0, 3, 2, 4, 5])                      # six points, sum d^2 = 4
    assert same(r["rho"], 1 - 4 / 35) and same(r["p"], 24 / 720)
    r = crax.spearman_exact(range(7), [1, 0, 3, 2, 4, 5, 6])                   # seven points, sum d^2 = 4
    assert same(r["rho"], 1 - 4 / 56) and same(r["p"], 34 / 5040)
    r = crax.spearman_exact(range(8), [7, 6, 5, 4, 3, 2, 0, 1])                # eight points, rho < 0: two-sided
    assert same(r["rho"], -(1 - 2 / 84)) and same(r["p"], 16 / 40320)
    assert crax.spearman_exact(range(12), [1, 0, *range(2, 12)])["method"] == "t"
