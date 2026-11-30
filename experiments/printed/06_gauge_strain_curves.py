"""Step 6: stress-strain curves on the gauge strain, for the figures (SI Fig. S21, main Fig. 4).

Output: results/gauge_strain_curves.npz, one array per test (key = test name) with the columns of the load record --
time (s), displacement (mm), force (N) -- where the displacement is replaced by the gauge-equivalent displacement
eps_g x 115 mm (plus the record's starting position), so that u / 115 mm is the gauge strain.

  measured tracks (gauge_source = measured in tests_corrected.csv): eps_g(t) from the track, on the load-record time
    base; after the track ends (a crack crossing a window), crosshead increments times the test's own ratio
    (ratio_strain); before the first frame zero, except for the three late-start tracks (eps0 > 0, step 5), where the
    strain rises linearly with force from the preload, (F - F_pre) / (A0 E_g), and the track is shifted by eps0;
    capture gap at the peak (bridge_t0_s set): from the last frame before the peak to the peak, crosshead increments
    times bridge_ratio, then linear to the next tracked frame (or crosshead increments times ratio_strain if the track
    has ended)
  all other tests: crosshead displacement times ratio_strain (the design's median video/crosshead strain ratio)

Input : data/printed/tests.csv, load_records/, gauge_tracks/; results/tests_corrected.csv
"""
import numpy as np

from common import A0_MM2, GRIP_SEPARATION_MM, RESULTS, read_csv, read_gauge_track, read_load_record, read_tests

A0, L_GRIP = A0_MM2, GRIP_SEPARATION_MM


def main():
    vc = {r["test"]: r for r in read_csv(RESULTS / "tests_corrected.csv")}
    out, n_meas = {}, 0
    for t in read_tests():
        a = np.array(read_load_record(t["test"]), float)
        r = vc[t["test"]]
        tt, u, F = a[:, 0], a[:, 1] - a[0, 1], a[:, 2]
        reps = float(r["ratio_strain"])
        b = a.copy()
        if r["gauge_source"] == "measured":
            d = read_gauge_track(t["test"])
            Tt, et = d["time_ms"] / 1000.0, d["gauge_strain"]
            eps0 = float(r["eps0"] or 0.0)
            ug = np.interp(tt, Tt, (et + eps0) * L_GRIP)
            end = tt > Tt[-1]
            if end.any():
                i0 = int(np.argmax(end))
                ug[end] = ug[i0 - 1] + (u[end] - u[i0 - 1]) * reps
            t0 = float(r["bridge_t0_s"] or "nan")
            if np.isfinite(t0):                                         # capture gap at the peak
                rb = float(r["bridge_ratio"]); ip_ = int(np.argmax(F)); tp = tt[ip_]
                u0 = np.interp(t0, tt, u); e0 = np.interp(t0, Tt, (et + eps0) * L_GRIP)
                g1 = (tt > t0) & (tt <= tp)
                ug[g1] = e0 + rb * (u[g1] - u0)
                up = e0 + rb * (u[ip_] - u0)
                nxt = Tt[Tt > tp]
                if nxt.size:                                            # next frame after the peak: join linearly
                    t1 = nxt[0]; e1 = np.interp(t1, Tt, (et + eps0) * L_GRIP)
                    g2 = (tt > tp) & (tt < t1)
                    ug[g2] = up + (e1 - up) * (tt[g2] - tp) / (t1 - tp)
                else:                                                   # track ended before the peak
                    g2 = tt > tp
                    ug[g2] = up + (u[g2] - u[ip_]) * reps
            pre = tt < Tt[0]
            if eps0 > 0:                                                # late start: linear in force from the preload
                Eg = float(r["k_20_60"]) * L_GRIP / A0                  # k_20_60 holds E_g A0 / 115 for measured tracks
                ug[pre] = np.clip((F[pre] - F[0]) / (A0 * Eg), 0.0, eps0) * L_GRIP
            else:
                ug[pre] = 0.0
            b[:, 1] = ug + a[0, 1]
            n_meas += 1
        else:
            b[:, 1] = a[0, 1] + u * reps
        out[t["test"]] = b
    np.savez_compressed(RESULTS / "gauge_strain_curves.npz", **out)
    print(f"wrote {RESULTS / 'gauge_strain_curves.npz'}: {len(out)} tests, {n_meas} from measured tracks")


if __name__ == "__main__":
    main()
