"""The analysis scripts of reproduce/ regenerate the paper's statistics from the rows in data/ (CPU, seconds).

Each test runs one script on the stored rows into a temporary folder and compares its output with the statistics
stored in data/ (written by the original analysis) or with numbers printed in the SI.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "reproduce"
DATA = REPO / "data"


def run(script: str, out: Path, *args: str) -> None:
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    subprocess.run([sys.executable, str(SCRIPTS / script), "--out", str(out), *args], check=True, env=env,
                   capture_output=True, text=True)


def numbers(x, y, path=""):
    """Pairs of numbers at the same place in two nested JSON objects (keys of ``y`` that ``x`` has)."""
    if isinstance(x, dict) and isinstance(y, dict):
        for k in y:
            if k in x:
                yield from numbers(x[k], y[k], f"{path}.{k}")
    elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
        for i, (u, v) in enumerate(zip(x, y)):
            yield from numbers(u, v, f"{path}[{i}]")
    elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(y, bool):
        yield path, float(x), float(y)


@pytest.mark.parametrize("anchor", ["crax_wu", "crax_wu_lv"])
def test_certification_tables(tmp_path, anchor):
    run("analyze_certification.py", tmp_path)
    new = json.loads((tmp_path / f"statistics_anchor_{anchor}.json").read_text())
    ref = json.loads((DATA / "certification" / f"statistics_anchor_{anchor}.json").read_text())
    pairs = list(numbers(new, ref))
    assert len(pairs) > 100
    for path, a, b in pairs:
        assert a == pytest.approx(b, rel=1e-9, abs=1e-15), path


def test_rose_tables(tmp_path):
    run("analyze_roses.py", tmp_path)
    new = json.loads((tmp_path / "rose_statistics.json").read_text())
    ref = json.loads((DATA / "directional" / "rose_statistics.json").read_text())
    pairs = list(numbers(new, ref))
    assert len(pairs) > 300
    for path, a, b in pairs:
        assert a == pytest.approx(b, rel=1e-9, abs=1e-15), path
    dd = json.loads((tmp_path / "direction_dependence.json").read_text())
    assert dd["designs"]["work"]["crax_womega"]["D"] == pytest.approx(0.1026966, abs=1e-7)       # SI Table S38
    assert dd["contrasts"]["work"]["squashed_honeycomb"]["ratio"] == pytest.approx(0.5167869, abs=1e-7)


def test_printed_regime_rose_table(tmp_path):
    """SI Table S38, l_ch/L = 0.103 block (every design at l = 0.025 L): the stored rows give the stored block."""
    run("analyze_roses.py", tmp_path, "--regime", "printed")
    new = json.loads((tmp_path / "direction_dependence_printed_regime.json").read_text())
    ref = json.loads((DATA / "directional" / "direction_dependence_printed_regime.json").read_text())
    pairs = list(numbers(new["designs"], ref["designs"])) + list(numbers(new["contrasts"], ref["contrasts"]))
    assert len(pairs) > 100
    for path, a, b in pairs:                       # the stored file is rounded to 7 decimals
        assert a == pytest.approx(b, rel=1e-7, abs=6e-8), path
    holm = new["multiplicity"]["holm"]
    assert holm == pytest.approx(ref["multiplicity"]["bias_centred_percentile"]["holm"], rel=1e-6, abs=1e-7)
    w = new["contrasts"]["work"]
    assert round(w["squashed_honeycomb"]["D_ref"], 3) == 0.170 and round(w["running_bond"]["D_ref"], 3) == 0.175
    assert round(w["squashed_honeycomb"]["ratio"], 2) == 0.59 and round(w["running_bond"]["ratio"], 2) == 0.57
    assert round(new["contrasts"]["peak"]["running_bond"]["D_ref"], 3) == 0.592


def test_sent_table(tmp_path):
    run("analyze_sent.py", tmp_path)
    res = json.loads((tmp_path / "kq_statistics.json").read_text())
    wo = res["designs"]["crax_womega"]
    assert round(wo["rose_mean"], 3) == 0.147 and round(wo["swing"], 2) == 1.09               # SI Table S17
    assert round(res["vs_womega"]["regular_hexagon"]["rose_mean"]["ratio"] - 1, 3) == -0.049


def test_compact_tension_table(tmp_path):
    run("analyze_compact_tension.py", tmp_path)
    res = json.loads((tmp_path / "ct_statistics.json").read_text())
    ref = json.loads((DATA / "cracked_specimens" / "kq_rose_statistics.json").read_text())["ct"]
    for regime in ("printed", "production"):
        for key, d in ref[regime]["designs"].items():
            assert res["regimes"][regime]["designs"][key]["mean"] == pytest.approx(d["mean_norm"], rel=1e-12)
            assert res["regimes"][regime]["designs"][key]["swing"] == pytest.approx(d["swing"], rel=1e-12)


def test_knockout_table(tmp_path):
    run("analyze_knockouts.py", tmp_path)
    res = json.loads((tmp_path / "knockout_statistics.json").read_text())["designs"]
    ref = json.loads((DATA / "knockouts" / "knockout_summary.json").read_text())
    for key, d in res.items():
        assert d["r_mean_site"] == pytest.approx(ref[key]["r_mean_site"], rel=1e-12)
        assert d["r_worst_site"] == pytest.approx(ref[key]["r_worst_site"], rel=1e-12)
    assert round(res["running_bond"]["site_sd"], 3) == 0.013                                      # SI Table S20


def test_supercell_ladder(tmp_path):
    run("analyze_supercells.py", tmp_path)
    new = {(r["design"], r["tiling"]): r for r in csv.DictReader(open(tmp_path / "scale_ladder.csv"))}
    for r in csv.DictReader(open(DATA / "scale_transfer" / "scale_ladder.csv")):
        key = (r["design"], r["tiling"])
        if key not in new:
            continue
        for f in ("spec_work_per_cell_x1e3", "spec_peak_per_cell"):
            digits = len(r[f].split(".")[1])
            assert abs(float(new[key][f]) - float(r[f])) <= 0.5001 * 10 ** -digits, (key, f)


def test_standard_problem_ratios(tmp_path):
    run("analyze_standard_problems.py", tmp_path)
    res = json.loads((tmp_path / "twin_ratios.json").read_text())
    e = res["vnotch_bending"]["warm_peak@vnotch_bending"]
    assert round(e["work"]["det"], 2) == 4.26 and round(e["work"]["geometric_mean"], 2) == 4.10       # SI Table S9


def test_crack_path_statistics(tmp_path):
    run("crack_paths.py", tmp_path)
    res = json.loads((tmp_path / "summary.json").read_text())
    ref = json.loads((DATA / "cracked_specimens" / "compact_tension_crack_paths_summary.json").read_text())["statistics"]
    for reg, d in ref["anisotropy_vs_deflection"].items():
        assert res["anisotropy_vs_deflection"][reg]["spearman_rho"] == d["spearman_rho"]
        assert res["anisotropy_vs_deflection"][reg]["p"] == d["p"]          # exact permutation p (6 or 7 designs)
