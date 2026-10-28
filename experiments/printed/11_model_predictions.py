"""Step 11: periodic-cell predictions for the single-direction printed comparisons (SI Section S18.5, "Periodic-cell
predictions").

1. Printed-regime estimate (l_ch/L = 0.103, resolution 200, 136 load steps x 6 sweeps over a 0.6 % strain window,
   16 realizations per direction, the same realizations for every design and direction): specific peak stress and
   work of running bond at theta = 90 deg (bricks along the load) and of the squashed honeycomb at theta = 0, each over
   CRAX-WU at theta = 0, paired on the realization; geometric mean with a t interval over the pairs. (theta is the same
   cell-frame angle as phi.) Every cell at l = 0.025 L: running bond and the honeycomb are the rows of their
   matched-length re-run (also in data/directional/rose_rows_printed_regime.csv, angles 0 and 90).
2. Finite-dogbone predictions: the load step of the selected (nucleation) peak in each simulated curve of the 14
   printed design-directions ("a peak at step 5-14 of 160"). The predictions themselves (SI Table S41, Fig. S21) are
   compared with the measurements in step 7.

Specific values divide by the binary solid fraction of each cell, as in the original analysis (CRAX-WU 0.3539, running
bond 0.384033, squashed honeycomb 0.350586; the ratio of two specific values only depends on these constants).

Input : data/printed/periodic_cell_predictions.csv, data/printed/simulated_dogbones.csv,
        data/printed/predictions/simulated_dogbone_curves.npz (curves: displacement and reaction over 160 load steps)
Output: results/model_predictions.json
"""
import math
from collections import OrderedDict, defaultdict

import numpy as np
from scipy import stats

from common import DATA, RESULTS, read_csv, read_tests, write_json

SOLID_FRACTION = {"crax_wu": 0.3539, "running_bond": 0.384033, "squashed_honeycomb": 0.350586}


def load():
    out = defaultdict(dict)
    for r in read_csv(DATA / "periodic_cell_predictions.csv"):
        key = (r["regime"], r["design"], int(r["theta_deg"]), float(r["phase_field_length"]))
        out[key][(r["seed"], r["sample"])] = (float(r["work"]), float(r["peak_load"]))
    return out


def paired(a, b, scale=1.0):
    """geometric-mean ratio a/b over shared realizations, with a t interval (work, peak)"""
    ks = sorted(set(a) & set(b))
    n = len(ks)
    res = OrderedDict(n=n)
    for j, q in enumerate(("work", "peak")):
        lg = np.log([a[k][j] / b[k][j] * scale for k in ks])
        t975 = stats.t.ppf(0.975, n - 1); h = t975 * lg.std(ddof=1) / math.sqrt(n)
        res[q] = dict(ratio=math.exp(lg.mean()), ci95=[math.exp(lg.mean() - h), math.exp(lg.mean() + h)],
                      sd_log=float(lg.std(ddof=1)))
    return res


def main():
    R = load()
    out = OrderedDict()
    est = OrderedDict()
    wu0 = R[("printed_estimate", "crax_wu", 0, 0.025)]
    for d, th in (("running_bond", 90), ("running_bond", 0), ("squashed_honeycomb", 0), ("squashed_honeycomb", 90)):
        a = R[("printed_estimate", d, th, 0.025)]
        est[f"{d}_theta{th}_over_crax_wu_theta0"] = paired(a, wu0, SOLID_FRACTION["crax_wu"] / SOLID_FRACTION[d])
    out["printed_regime_specific_ratios"] = est
    printed = {(t["design"], t["raster_angle"]) for t in read_tests()}
    curves = np.load(DATA / "predictions" / "simulated_dogbone_curves.npz")
    steps = defaultdict(list)
    for r in read_csv(DATA / "simulated_dogbones.csv"):
        key = (r["design"], int(r["raster_angle"]))
        if key not in printed:
            continue
        name = r["design"]
        c = curves[f"{name}__label{int(r['raster_angle']):03d}_s{r['seed']}__{r['sample']}"]
        steps[f"{key[0]}_L{key[1]:03d}"].append(dict(step=int(np.argmin(np.abs(c[0] - float(r["displacement_at_peak"])))),
                                                     n_steps=int(c.shape[1])))
    allsteps = [x["step"] for v in steps.values() for x in v]
    out["finite_dogbone_peak_step"] = dict(per_design_direction=steps, min=min(allsteps), max=max(allsteps),
                                           n_steps=sorted({x["n_steps"] for v in steps.values() for x in v}))
    write_json(RESULTS / "model_predictions.json", out)
    print(f"finite dogbones: peak at step {min(allsteps)}-{max(allsteps)} of {out['finite_dogbone_peak_step']['n_steps']}"
          f" ({len(steps)} design-directions)")
    for k, v in est.items():
        print(f"{k:45s} n {v['n']}: peak x{v['peak']['ratio']:.3f} [{v['peak']['ci95'][0]:.2f}, {v['peak']['ci95'][1]:.2f}]"
              f"  work x{v['work']['ratio']:.3f} [{v['work']['ci95'][0]:.2f}, {v['work']['ci95'][1]:.2f}]")


if __name__ == "__main__":
    main()
