"""Shared definitions of the printed-specimen pipeline: paths, specimen geometry constants, design names, and readers
for the test registry, the load records and the video gauge tracks.

Conventions
-----------
* A test is named ``<session>_<test number>_<specimen ID>`` (the name of its files here and in the Zenodo deposit). The
  session is the Bluehill sample file, named by its start time (``20261008_121914`` = 8 October 2026, 12:19:14).
* ``raster_angle`` (L, degrees) is the angle by which the lattice was rotated inside the fixed dogbone outline; it is
  the number engraved in the specimen ID (``wq150d1`` = CRAX-WΩ, L = 150, replicate 1). The paper reports the load
  direction in the cell frame, phi = (L - 90) mod 180. The analysis keys every direction by L, as the original analysis
  did, so that cell orderings (and with them every Monte Carlo stream) are unchanged.
* Test day 1 is 8 October 2026, test day 2 is 9 October 2026 (every solid was tested on day 2).
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = Path(os.environ.get("CRAX_PRINTED_DATA", REPO / "data" / "printed"))
RESULTS = Path(os.environ.get("CRAX_PRINTED_RESULTS", HERE / "results"))

# ---------------------------------------------------------------- specimen and material constants (SI Table S31)
GAUGE_WIDTH_MM = 13.0                  # ASTM D638-14 Type I narrow section
THICKNESS_MM = 3.2
GAUGE_LENGTH_MM = 50.0                 # video gauge length and the length over which the solid fraction is measured
GRIP_SEPARATION_MM = 115.0             # nominal grip separation; crosshead strain = u / 115 mm
A0_MM2 = GAUGE_WIDTH_MM * THICKNESS_MM                    # gross gauge section, 41.6 mm^2
V_GAUGE_MM3 = GAUGE_LENGTH_MM * GAUGE_WIDTH_MM * THICKNESS_MM   # 2080 mm^3
RHO_RESIN_G_CM3 = 1.195                # listed density of Elegoo 8K Standard resin (not weighed)

# ---------------------------------------------------------------- designs
LATTICES = ["crax_womega", "crax_wu", "crax_mwomega", "squashed_honeycomb", "regular_hexagon", "running_bond"]
SOLIDS = ["solid_vertical", "solid_flat"]
DESIGN_ORDER = LATTICES + SOLIDS
ROSE_DESIGNS = ["crax_womega", "squashed_honeycomb", "regular_hexagon"]   # printed over a full rose (by symmetry for the
PAPER_NAME = {                                                              # honeycomb and the hexagon)
    "crax_womega": "CRAX-WΩ", "crax_wu": "CRAX-WU", "crax_mwomega": "CRAX-MWΩ",
    "squashed_honeycomb": "squashed honeycomb", "regular_hexagon": "regular hexagon", "running_bond": "running bond",
    "solid_vertical": "solid, vertical", "solid_flat": "solid, flat",
}
COVERAGE = {"crax_womega": "full rose (12 directions)", "squashed_honeycomb": "full rose by symmetry (4 directions)",
            "regular_hexagon": "full rose by symmetry (3 directions)", "solid_vertical": "isotropic in-plane",
            "solid_flat": "isotropic in-plane", "crax_mwomega": "partial (4 of 12 directions)",
            "running_bond": "single direction (phi = 90 deg, bricks along the load)",
            "crax_wu": "single direction (phi = 0, its optimization direction)"}
# Symmetry weights of the printed directions over the full rose, keyed by raster angle L (SI Section S18.4): the
# honeycomb's phi = 0 and 90 count once and its 30 and 60 deg classes twice; the hexagon's 0 and 30 once and 15 twice.
ROSE_WEIGHTS = {"squashed_honeycomb": {0: 1, 30: 2, 60: 2, 90: 1}, "regular_hexagon": {0: 1, 15: 2, 30: 1}}
# Raster angle of CRAX-WU's printed direction (phi = 0, its optimization direction).
CRAX_WU_RASTER_ANGLE = 90


def load_direction(raster_angle: int | None) -> int | None:
    """phi = (L - 90) mod 180, the load direction in the cell frame (None for the solids)."""
    return None if raster_angle is None else (raster_angle - 90) % 180


def tq(df: float) -> float:
    """two-sided 95 % t quantile"""
    from scipy import stats
    return float(stats.t.ppf(0.975, df))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def truthy(x) -> bool:
    return str(x).strip().lower() in ("true", "1", "yes")


# ---------------------------------------------------------------- readers
def read_tests(path: Path | None = None) -> list[dict]:
    """The 77 tests of record (data/printed/tests.csv), in test order (session, test number)."""
    rows = []
    for r in csv.DictReader(open(path or DATA / "tests.csv", newline="")):
        L = r["raster_angle_deg"]
        rows.append(dict(
            test=r["test"], key=f"{r['session']}_{int(r['test_number']):02d}", session=r["session"],
            test_number=int(r["test_number"]), specimen_id=r["specimen_id"], design=r["design"],
            raster_angle=(int(L) if L != "" else None), load_direction=fnum(r["load_direction_deg"]),
            equivalent_direction=fnum(r["equivalent_direction_deg"]), replicate=int(r["replicate"]),
            day=int(r["test_day"]), video=truthy(r["video"]), grip_event=truthy(r["grip_event"]),
            reloaded_after_slip=truthy(r["reloaded_after_slip"]),
            specimen_id_corrected=truthy(r["specimen_id_corrected"]), note=r.get("note", "")))
    rows.sort(key=lambda t: (t["session"], t["test_number"]))
    return rows


def read_load_record(test: str) -> np.ndarray:
    """Crosshead record of one test: columns time (s), crosshead displacement (mm, absolute position), force (N)."""
    return np.loadtxt(DATA / "load_records" / f"{test}.csv", delimiter=",", skiprows=1, ndmin=2)


def read_gauge_track(test: str) -> dict | None:
    """Video gauge track of one test, or None if the test has no video. Keys: time_ms (load-record clock), force_N,
    crosshead_mm, gauge_strain, window_left_px, window_right_px, ncc_left, ncc_right."""
    p = DATA / "gauge_tracks" / f"{test}.csv"
    if not p.exists():
        return None
    with open(p, newline="") as fh:
        cols = next(csv.reader(fh))
    a = np.loadtxt(p, delimiter=",", skiprows=1, ndmin=2)
    return {c: a[:, i] for i, c in enumerate(cols)}


def read_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(open(path, newline="")))


def write_csv(path: Path, rows: list[dict], fieldnames=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def spearman_exact(x, y, max_exact: int = 9) -> tuple[float, float]:
    """Spearman rank correlation and its two-sided p-value: exact up to ``max_exact`` points (the share of all n!
    pairings whose |rho| is at least the observed one; ties get average ranks), the t approximation of
    ``scipy.stats.spearmanr`` above. The same estimator as ``crax.spearman_exact``."""
    import itertools

    from scipy import stats

    rx, ry = stats.rankdata(x), stats.rankdata(y)
    n = len(rx)
    if n > max_exact:
        s = stats.spearmanr(x, y)
        return float(s.statistic), float(s.pvalue)
    cx, cy = rx - rx.mean(), ry - ry.mean()
    den = math.sqrt(float(cx @ cx) * float(cy @ cy))
    if den == 0.0:
        return float("nan"), float("nan")
    rho = float(cx @ cy) / den
    perms = np.array(list(itertools.permutations(range(n))))
    return rho, float(np.mean(np.abs((cy[perms] @ cx) / den) >= abs(rho) - 1e-12))


def clean_json(o):
    """JSON-safe copy: numpy scalars to Python, NaN/inf to None, floats rounded to 6 decimals (as the paper's tables)."""
    if isinstance(o, dict):
        return {str(k): clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, np.ndarray):
        return [clean_json(v) for v in o.tolist()]
    if isinstance(o, np.floating):
        o = float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float):
        return None if (math.isnan(o) or math.isinf(o)) else round(o, 6)
    return o


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(clean_json(obj), open(path, "w"), indent=1, ensure_ascii=False)
