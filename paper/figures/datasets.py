"""Readers of the repository data shared by several figures (certification and rose rows, statistics files).

Per-realization values are keyed by (seed, sample) as strings and ordered by sorting those string pairs, the order in
which the published bootstrap intervals were drawn.
"""
import csv
import json
from functools import lru_cache

import numpy as np

import estimators as E
import style as st

ROSE_ANGLES = list(range(0, 180, 15))
ROSE_FIELDS = [(str(s), str(k)) for s in (424242, 424243, 424244, 424245) for k in range(4)]
BOOT, SEED = 10000, 20261011                     # bootstrap of the design means (Fig. 2e, Fig. 3)

# uniaxially certified designs; the paired forest rows; the rose designs
UNI = ["crax_wu", "crax_wu_lv", "simp_ku", "simp_ku_lv", "simp_komega", "running_bond", "squashed_honeycomb",
       "regular_hexagon", "voronoi_foam"]
REFS = ["simp_ku", "simp_ku_lv", "simp_komega", "running_bond", "squashed_honeycomb", "regular_hexagon",
        "voronoi_foam"]
ROSE = ["crax_womega"] + UNI
# running bond at phi = 90 deg (bricks along the load): certified on the same 48 realizations, specific values with
# running bond's divisor; its statistics are drawn after all the others, so the published draws are unchanged
RB90, RB90_DESIGN = "running_bond_phi90", "running_bond"
REFS8 = REFS[:REFS.index("running_bond") + 1] + [RB90] + REFS[REFS.index("running_bond") + 1:]


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def read_json(path):
    return json.loads(open(path).read())


def _area(r):
    """rectangular cells (regular hexagon, ny / nx = 1.73) report work per cell: divide by the cell area"""
    return float(r["ny"]) / float(r["nx"]) if r.get("nx") else 1.0


@lru_cache(maxsize=None)
def _certification_table():
    return read_csv(st.DATA / "certification" / "certification_rows.csv")


def certification_values(design, col="work"):
    """{(seed, sample): work or peak_load per unit cell area} of the uniaxial certification (48 realizations)"""
    return {(r["seed"], r["sample"]): float(r[col]) / _area(r) for r in _certification_table()
            if r["design"] == design}


@lru_cache(maxsize=None)
def _rose_table():
    return read_csv(st.DATA / "directional" / "rose_rows.csv")


def rose(design, divisor=None):
    """(12, 16) arrays: specific work (work per unit cell area / divisor) and peak per unit cell area, directions
    0-165 deg x the 16 rose realizations"""
    divisor = st.specific_divisor(design) if divisor is None else divisor
    W = np.full((12, 16), np.nan)
    P = np.full((12, 16), np.nan)
    for r in _rose_table():
        if r["design"] != design:
            continue
        k = (r["seed"], r["sample"])
        if k in ROSE_FIELDS:
            i, j = ROSE_ANGLES.index(int(float(r["angle_deg"]))), ROSE_FIELDS.index(k)
            W[i, j] = float(r["work"]) / _area(r) / divisor
            P[i, j] = float(r["peak_load"]) / _area(r)
    assert not np.isnan(W).any(), design
    return W, P


def anchor_statistics(anchor):
    """data/certification/statistics_anchor_<anchor>.json (CRAX-WU or CRAX-WU-LV against the references)"""
    return read_json(st.DATA / "certification" / f"statistics_anchor_{anchor}.json")


def rose_statistics():
    return read_json(st.DATA / "directional" / "rose_statistics.json")


@lru_cache(maxsize=None)
def certification_summary():
    """per-realization specific work / peak stress of the certified designs and the design means with 95 %
    percentile-bootstrap intervals (10,000 resamples, seed 20261011): uniaxial over the 48 realizations; rose over the
    12 x 16 simulations, realizations resampled jointly across directions. Means are checked against the statistics
    files."""
    J = {a: anchor_statistics(a) for a in ("crax_wu", "crax_wu_lv")}
    RJ = rose_statistics()
    rng = np.random.default_rng(SEED)
    D = {"J": J, "RJ": RJ, "uni": {}, "rose": {}}
    for k in UNI:
        v = st.specific_divisor(k)
        w, p = certification_values(k, "work"), certification_values(k, "peak_load")
        assert len(w) == 48 and set(w) == set(p), k
        D["uni"][k] = {"w": {q: x / v for q, x in w.items()}, "p": {q: x / v for q, x in p.items()}}
    v = st.specific_divisor(RB90_DESIGN)
    w, p = certification_values(RB90, "work"), certification_values(RB90, "peak_load")
    assert len(w) == 48 and set(w) == set(D["uni"]["running_bond"]["w"]) == set(p)
    D["uni"][RB90] = {"w": {q: x / v for q, x in w.items()}, "p": {q: x / v for q, x in p.items()}}
    keys = sorted(D["uni"]["crax_wu_lv"]["w"])
    for an in J:
        assert np.isclose(J[an]["volumes"][an], st.specific_divisor(an))
        a = np.array([D["uni"][an]["w"][q] for q in keys])
        assert np.isclose(a.mean(), J[an]["anchor"]["mean"], rtol=1e-12), an
        assert np.isclose(E.cvar(a), J[an]["anchor"]["cvar50"], rtol=1e-12), an
        pa = np.array([D["uni"][an]["p"][q] for q in keys])
        for lab, rec in J[an]["refs"].items():
            b = np.array([D["uni"][lab]["w"][q] for q in sorted(D["uni"][lab]["w"])])
            assert np.isclose(b.mean(), rec["mean"], rtol=1e-12), (an, lab)
            pb = np.array([D["uni"][lab]["p"][q] for q in sorted(D["uni"][lab]["p"])])
            assert np.isclose(pa.mean() / pb.mean() - 1, rec["peak_rel"], rtol=1e-10), (an, lab)
    idx = rng.integers(0, 48, size=(BOOT, 48))
    for k in UNI:
        kk = sorted(D["uni"][k]["w"])
        w = np.array([D["uni"][k]["w"][q] for q in kk])
        p = np.array([D["uni"][k]["p"][q] for q in kk])
        bw, bp = w[idx].mean(1), p[idx].mean(1)
        D["uni"][k].update(mw=w.mean(), mp=p.mean(), ciw=np.percentile(bw, [2.5, 97.5]),
                           cip=np.percentile(bp, [2.5, 97.5]))
    for k in ROSE:
        W, P = rose(k)
        Ps = P / st.specific_divisor(k)
        rj = RJ["designs"][k]
        assert np.isclose(W.mean(axis=1).mean(), rj["mean"], rtol=1e-12), k
        assert np.isclose(W.mean(1).min(), rj["worst"], rtol=1e-12), k
        n = W.shape[1]
        ir = rng.integers(0, n, size=(BOOT, n))
        bw = np.array([W[:, i].mean() for i in ir])
        bp = np.array([Ps[:, i].mean() for i in ir])
        pm = Ps.mean(axis=1)
        D["rose"][k] = dict(mw=W.mean(), mp=Ps.mean(), ciw=np.percentile(bw, [2.5, 97.5]),
                            cip=np.percentile(bp, [2.5, 97.5]), ww=W.mean(1).min(), wdeg=rj["worst_deg"],
                            wp=pm.min(), wpdeg=ROSE_ANGLES[int(pm.argmin())], n=n)
    kk = sorted(D["uni"][RB90]["w"])                       # running bond, phi = 90 deg: own generator, drawn last
    w = np.array([D["uni"][RB90]["w"][q] for q in kk])
    p = np.array([D["uni"][RB90]["p"][q] for q in kk])
    idx = np.random.default_rng(SEED).integers(0, 48, size=(BOOT, 48))
    D["uni"][RB90].update(mw=w.mean(), mp=p.mean(), ciw=np.percentile(w[idx].mean(1), [2.5, 97.5]),
                          cip=np.percentile(p[idx].mean(1), [2.5, 97.5]))
    return D


def peak_statistics(anchor, D=None, refs=REFS):
    """mean specific peak stress of `anchor` against each reference: ratio, 95 % CI and Holm-adjusted P (Holm over
    `refs`) with the certification estimators (paired; the regular hexagon unpaired), seed 20261011, references in
    REFS order with running bond at phi = 90 deg (refs=REFS8) drawn last"""
    D = D or certification_summary()
    keys = sorted(D["uni"][anchor]["w"])
    pa = np.array([D["uni"][anchor]["p"][q] for q in keys])
    rng = np.random.default_rng(SEED)
    out = {}
    for lab in [l for l in refs if l != RB90] + [l for l in refs if l == RB90]:
        if lab == "regular_hexagon":
            pb = np.array([D["uni"][lab]["p"][q] for q in sorted(D["uni"][lab]["p"])])
            s = E.unpaired(pa, pb, rng)["mean"]
        else:
            s = E.paired(pa, np.array([D["uni"][lab]["p"][q] for q in keys]), rng)["mean"]
        assert np.isclose(s["rel"], D["J"][anchor]["refs"][lab]["peak_rel"], rtol=1e-10), lab
        out[lab] = dict(s)
    for lab, ph in zip(refs, E.holm([out[l]["p"] for l in refs])):
        out[lab]["p_holm"] = float(ph)
    return out
