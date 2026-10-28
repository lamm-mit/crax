"""Step 5: video gauge strain and correction of the crosshead record (SI Section S18.3, Table S33).

The crosshead displacement includes the grips, the tapers and fillets beyond the gauge, tab seating and machine
compliance, so crosshead strain, stiffness and work overstate the deformation of the gauge section. Two windows of the
specimen 50 mm apart in the straight 13 mm section, tracked in the video-extensometer frames (step 4), give the gauge
strain eps_g of the 57 tests with video.

Per test with a track (time base = the load-record clock):
  E_g      elastic modulus: Theil-Sen slope of F / A0 on eps_g between 10 and 40 % of the peak load P
  eps_g,p  gauge strain at the peak
  w_g      work per unit gauge volume: integral of F / A0 d eps_g up to the peak, times W_fail / W_peak of the crosshead
           record (a crack crossing a window ends the track, so the post-peak share comes from the crosshead)
A track is used only if (i) its median template correlation is >= 0.80, (ii) 0 < eps_g,p < 0.20 and
eps_g,p / eps_c,p lies in (0.25, 1.6), eps_c = u / 115 mm, (iii) fewer than 5 % of its samples up to the peak fall more
than 0.1 % strain below the running maximum beyond the elastic unloading implied by any force drop since that maximum
(the backward-step check), and (iv) eps_g,p >= 0.9 sigma_p / E_g (a track that lags the specimen falls below it).
Late video start: where the first frame is above 5 % of P (three tests), the strain reached before it is added by
linear extrapolation from the preload with the test's own elastic modulus, eps0 = (F0 - F_pre) / (A0 E_g); the track is
shifted by eps0 and the prefix work (F0^2 - F_pre^2) / (2 A0^2 E_g) is added. E_g is unchanged.
Capture gap at the peak: the extensometer saved frames in bursts; where the true peak of the load record falls after the
last frame before it (13 tests), the gauge strain is continued from that frame to the peak with crosshead increments
times the test's own gauge-to-crosshead strain ratio, and the work of that segment is added to the pre-peak work.
Tests with a grip event (specimen moving in the fixed grip, seen on video) do not enter the median ratios; the two
records reloaded after an early slip keep their (valid) gauge values; a grip-event test without a valid track keeps its
peak force only. Tests without video, or whose track fails a check, get their crosshead work, displacements and
stiffness times the median video/crosshead ratio of their design (pooled over all lattices if the design has fewer than
two valid tracks without a grip event). Peak loads use the force alone.

Input : data/printed/tests.csv, load_records/, gauge_tracks/; results/crosshead_metrics.csv
Output: results/tests_corrected.csv     per test: the crosshead columns replaced by gauge-equivalent values in the same
                                        units (W = w_g V_g, u = eps_g x 115 mm, k = E_g A0 / 115 mm), inclusion flags,
                                        and the correction provenance (gauge_source, ratio_work, ratio_modulus,
                                        ratio_strain, ncc, eps0, bridge_ratio, bridge_t0_s, bridge_dw)
        results/video_correction_summary.json   median ratios per design (Table S33), rejected tracks and reasons
"""
from collections import defaultdict

import numpy as np
from scipy.stats import theilslopes

from common import (A0_MM2, GRIP_SEPARATION_MM, LATTICES, RESULTS, V_GAUGE_MM3, read_csv, read_gauge_track,
                    read_load_record, read_tests, write_csv, write_json)

A0, V_G, L_GRIP = A0_MM2, V_GAUGE_MM3, GRIP_SEPARATION_MM
LATE_START = 0.05            # fill the prefix if the first tracked frame is above 5 % of the peak load


def evaluate(test, r, record):
    """gauge values of one test (dict) and 'measured', or (None, reason)"""
    d = read_gauge_track(test["test"])
    if d is None:
        return None, "no video"
    T, F, eps = d["time_ms"], d["force_N"], d["gauge_strain"]
    q = np.r_[d["ncc_left"], d["ncc_right"]]
    P = float(r["peak_N"]); ip = int(np.argmax(F))
    if F[ip] < 0.9 * P:
        return None, "track ends before peak"
    e = eps[:ip + 1]; f = F[:ip + 1]
    ncc = float(np.median(q))
    runmax = np.maximum.accumulate(e)
    m0 = (f >= 0.10 * P) & (f <= 0.40 * P)
    Eg0 = float(theilslopes(f[m0] / A0, e[m0])[0]) if m0.sum() >= 8 else float("nan")
    iarg = np.array([int(np.argmax(e[:i + 1])) for i in range(len(e))])      # where the running maximum was set
    expl = np.clip((f[iarg] - f) / A0 / Eg0, 0, None) if Eg0 > 0 else 0.0   # elastic recovery implied by the force drop
    back = float(np.mean((runmax - e) - expl > 1e-3))                       # unexplained drops of > 0.1 % strain
    eps_xh = float(r["u_peak_mm"]) / L_GRIP
    reasons = []
    if ncc < 0.80:
        reasons.append(f"ncc {ncc:.2f}")
    if not (0 < e[-1] < 0.2):
        reasons.append(f"eps_peak {e[-1]:.3f}")
    if back > 0.05:
        reasons.append(f"backward steps {back:.2f}")
    if eps_xh > 0 and not (0.25 < e[-1] / eps_xh < 1.6):
        reasons.append(f"eps ratio {e[-1] / eps_xh:.2f}")
    m = (f >= 0.10 * P) & (f <= 0.40 * P)
    if m.sum() < 8:
        reasons.append("few points in fit window")
    if reasons:
        return None, "; ".join(reasons)
    Eg = float(theilslopes(f[m] / A0, e[m])[0])
    if not (Eg > 0):
        return None, f"E {Eg:.0f}"
    eps0, w_prefix = 0.0, 0.0
    if f[0] > LATE_START * P:                                               # late video start: extrapolate from the preload
        F_pre = float(record[0, 2])
        eps0 = max(0.0, (float(f[0]) - F_pre) / (A0 * Eg))
        w_prefix = (float(f[0]) ** 2 - F_pre ** 2) / (2.0 * A0 ** 2 * Eg)
        e = e + eps0
    if e[-1] * Eg / (P / A0) < 0.9:                                        # below the linear-elastic strain at the peak
        return None, f"strain at peak {e[-1] * Eg / (P / A0):.2f} of the elastic value"
    w_pre = float(np.trapezoid(f / A0, e)) + w_prefix                       # mJ / mm^3 to the peak
    bridge = dict(ratio=0.0, t0=float("nan"), dw=0.0)
    tx, ux, Fx = record[:, 0], record[:, 1] - record[0, 1], record[:, 2]
    tp = tx[int(np.argmax(Fx))]; Tf = T / 1000.0                           # true peak time; frame times (s)
    if tp > Tf[ip] + 1e-3:                                                  # capture gap at the peak
        uxi = float(np.interp(Tf[ip], tx, ux))
        rr = e[-1] / (float(r["u_peak_mm"]) / L_GRIP)                      # test's own gauge / crosshead strain ratio
        mm = (tx > Tf[ip]) & (tx <= tp)
        es = e[-1] + rr * (np.r_[uxi, ux[mm]] - uxi) / L_GRIP
        dw = float(np.trapezoid(np.r_[f[-1], Fx[mm]] / A0, es))
        bridge = dict(ratio=float(rr), t0=float(Tf[ip]), dw=dw / w_pre)
        w_pre += dw
        e = np.r_[e, es[-1]]
    W_fail, W_peak = float(r["W_fail_mJ"]), float(r["W_peak_mJ"])
    w_tot = w_pre * (W_fail / W_peak if W_peak > 0 else 1.0)
    return dict(E_g=Eg, eps_g=float(e[-1]), w_g=w_tot, w_pre=w_pre, ncc=ncc, eps0=eps0, bridge=bridge), "measured"


def main():
    tests = read_tests()
    xh = {r["test"]: r for r in read_csv(RESULTS / "crosshead_metrics.csv")}
    ev = {}
    for t in tests:
        ev[t["test"]] = evaluate(t, xh[t["test"]], read_load_record(t["test"]))

    # median video / crosshead ratios per design, from valid tracks without a grip event
    ratios = defaultdict(lambda: defaultdict(list))
    for t in tests:
        res, _ = ev[t["test"]]
        if res is None or t["grip_event"] or t["reloaded_after_slip"]:
            continue
        r = xh[t["test"]]
        rW = res["w_g"] * V_G / float(r["W_fail_mJ"])
        rE = res["E_g"] / float(r["k_20_60"]) if r["k_20_60"] else None
        reps = res["eps_g"] / (float(r["u_peak_mm"]) / L_GRIP)
        for nm, v in (("rW", rW), ("rE", rE), ("reps", reps)):
            if v is not None:
                ratios[t["design"]][nm].append(v)
                if t["design"] in LATTICES:
                    ratios["all_lattices"][nm].append(v)
    med = {d: {nm: float(np.median(v)) for nm, v in dd.items()} for d, dd in ratios.items()}
    nval = {d: len(dd["rW"]) for d, dd in ratios.items()}

    out, per_design = [], defaultdict(list)
    for t in tests:
        r = dict(xh[t["test"]]); d = t["design"]
        res, why = ev[t["test"]]
        src = d if nval.get(d, 0) >= 2 else ("all_lattices" if d in LATTICES else d)
        k2060 = float(r["k_20_60"]) if r["k_20_60"] else None
        if res is not None:
            rW = res["w_g"] * V_G / float(r["W_fail_mJ"]); rE = res["E_g"] / k2060 if k2060 else med[src]["rE"]
            reps = res["eps_g"] / (float(r["u_peak_mm"]) / L_GRIP); method = "measured"
        else:
            rW, rE, reps = med[src]["rW"], med[src]["rE"], med[src]["reps"]
            method = f"design ratio ({src}; {why})"
        for col in ("W_fail_mJ", "W_peak_mJ"):
            r[col] = f"{float(r[col]) * rW:.5f}"
        for col in ("u_peak_mm", "u_fail_mm"):
            r[col] = f"{float(r[col]) * reps:.5f}"
        kfac = rE * A0 / L_GRIP                                             # E_g = rE k  ->  k_equivalent = E_g A0 / 115
        for col in ("k0_N_per_mm", "k_20_60", "k_50_300"):
            if r[col]:
                r[col] = f"{float(r[col]) * kfac:.5f}"
        used_for_work = res is not None or not t["grip_event"]
        note = ""
        if res is not None and t["reloaded_after_slip"]:
            note = "reloaded after an early grip slip: work, strain and stiffness from the gauge track"
        if res is None and t["grip_event"]:
            note = "grip event on video and no valid gauge track: peak force only"
        row = dict(test=t["test"], session=t["session"], test_number=t["test_number"], specimen_id=t["specimen_id"],
                   design=d, raster_angle=("" if t["raster_angle"] is None else t["raster_angle"]),
                   replicate=t["replicate"], day=t["day"],
                   used_for_peak=True, used_for_work=used_for_work,
                   sensitivity_peak=not t["specimen_id_corrected"],
                   sensitivity_work=used_for_work and not t["specimen_id_corrected"] and not t["reloaded_after_slip"],
                   grip_event=t["grip_event"], reloaded_after_slip=t["reloaded_after_slip"])
        row.update({k: r[k] for k in ("d_start", "peak_N", "u_peak_mm", "u_fail_mm", "W_fail_mJ", "W_peak_mJ",
                                      "k0_N_per_mm", "k_20_60", "k_50_300")})
        row.update(gauge_source=method, ratio_work=f"{rW:.4f}", ratio_modulus=f"{rE:.4f}", ratio_strain=f"{reps:.4f}",
                   ncc=f"{res['ncc']:.3f}" if res else "", eps0=f"{res['eps0']:.6f}" if res else "",
                   bridge_ratio=f"{res['bridge']['ratio']:.5f}" if res else "",
                   bridge_t0_s=f"{res['bridge']['t0']:.4f}" if res else "",
                   bridge_dw=f"{res['bridge']['dw']:.6f}" if res else "", note=note)
        out.append(row)
        per_design[d].append(dict(test=t["test"], method=method, rW=rW, rE=rE, reps=reps))
    write_csv(RESULTS / "tests_corrected.csv", out)
    summary = dict(design_median_ratios=med, n_valid_tracks=nval,
                   n_measured=sum(1 for res, _ in ev.values() if res is not None), n_tests=len(tests),
                   rejected={k: why for k, (res, why) in ev.items() if res is None and why != "no video"},
                   no_video=[k for k, (res, why) in ev.items() if why == "no video"], per_design=per_design)
    write_json(RESULTS / "video_correction_summary.json", summary)
    print(f"measured {summary['n_measured']} of {len(tests)}; valid tracks per design {nval}")
    for d, mm in med.items():
        print(f"  {d:20s} median work {mm['rW']:.3f}  modulus {mm.get('rE', float('nan')):.3f} MPa per N/mm  "
              f"strain {mm['reps']:.3f}")
    print("rejected:", summary["rejected"])


if __name__ == "__main__":
    main()
