"""Step 3: crosshead metrics of every test of record, from its load record (SI Section S18.2).

Input : data/printed/tests.csv, data/printed/load_records/<test>.csv
Output: results/crosshead_metrics.csv (one row per test; floats rounded to 5 decimals, as used downstream)

Definitions (u = crosshead displacement minus its first value, F = force, P = max F):
  k0       initial stiffness: least-squares line on the first ascent (points before the force first reaches the window's
           upper bound) over force windows [f, f + 0.20] P, f = 0.05 ... 0.45; the steepest window with R^2 >= 0.995 and
           >= 8 points (else the best R^2). Its F = 0 intercept is the toe length u_toe (>= 0).
  u_peak   crosshead displacement at P, toe-corrected (u - u_toe)
  failure  the first point after the peak from which the force stays below 0.10 P to the end of the record
  u_fail   toe-corrected displacement at failure
  W_fail   trapezoidal integral of F du from the first point to failure (mJ); W_peak, the same to the peak
  k_20_60  slope of F on u over all points up to the peak with 20 N <= F <= 60 N (a window common to every specimen)
  k_50_300 the same over 50-300 N (solids only, P > 400 N)
  d_start  absolute crosshead position at the start of the record (mm): how deep a specimen sat in the grips
These crosshead values are the starting point of the video correction (step 5); the paper's work, strain and stiffness
come from the video gauge strain.
"""
import numpy as np

from common import RESULTS, read_load_record, read_tests, write_csv

K0_WINDOWS = [round(0.05 * i, 2) for i in range(1, 10)]
K0_SPAN, K0_R2, K0_MIN_PTS = 0.20, 0.995, 8
FAIL_FRAC = 0.10


def initial_stiffness(u, F, P):
    cands = []
    for f in K0_WINDOWS:
        lo, hi = f * P, (f + K0_SPAN) * P
        above = np.nonzero(F >= hi)[0]
        if len(above) == 0:
            continue
        end = above[0]                                   # first ascent only
        idx = np.nonzero((F[:end] >= lo) & (F[:end] <= hi))[0]
        if len(idx) < K0_MIN_PTS:
            continue
        x, y = u[idx], F[idx]
        A = np.vstack([x, np.ones_like(x)]).T
        (k, b), *_ = np.linalg.lstsq(A, y, rcond=None)
        yhat = k * x + b
        ss = ((y - y.mean()) ** 2).sum()
        r2 = 1 - ((y - yhat) ** 2).sum() / ss if ss > 0 else 0.0
        cands.append(dict(f=f, k=float(k), b=float(b), r2=float(r2)))
    good = [c for c in cands if c["r2"] >= K0_R2]
    if good:
        return max(good, key=lambda c: c["k"])
    return max(cands, key=lambda c: c["r2"]) if cands else None


def window_slope(u, F, lo, hi):
    m = (F >= lo) & (F <= hi)
    if m.sum() < 5:
        return None
    return float(np.polyfit(u[m], F[m], 1)[0])


def metrics(a):
    t, d, F = a[:, 0], a[:, 1], a[:, 2]
    n = len(F)
    u = d - d[0]
    ip = int(np.argmax(F)); P = float(F[ip])
    k0 = initial_stiffness(u, F, P)
    u_toe = max(0.0, -k0["b"] / k0["k"]) if k0 and k0["k"] > 0 else 0.0
    above_after = np.nonzero(F[ip:] >= FAIL_FRAC * P)[0]
    last_above = ip + above_after[-1]
    i_fail = last_above + 1 if last_above + 1 < n else None
    end_idx = i_fail if i_fail is not None else n - 1
    W = np.concatenate([[0.0], np.cumsum(0.5 * (F[1:] + F[:-1]) * np.diff(u))])
    uu, FF = u[:ip + 1], F[:ip + 1]
    return dict(
        n_rows=n, duration_s=float(t[-1] - t[0]), d_start=float(d[0]), d_end=float(d[-1]), failed=i_fail is not None,
        peak_N=P, u_peak_mm=float(u[ip] - u_toe),
        u_fail_mm=(float(u[i_fail] - u_toe) if i_fail is not None else None),
        W_fail_mJ=float(W[end_idx]), W_peak_mJ=float(W[ip]),
        k0_N_per_mm=(k0["k"] if k0 else None), u_toe_mm=float(u_toe),
        k_20_60=window_slope(uu, FF, 20, 60), k_50_300=(window_slope(uu, FF, 50, 300) if P > 400 else None))


def main():
    rows = []
    for t in read_tests():
        m = metrics(read_load_record(t["test"]))
        assert m["failed"], t["test"]
        rows.append(dict(test=t["test"], **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in m.items()}))
    write_csv(RESULTS / "crosshead_metrics.csv", rows)
    print(f"wrote {RESULTS / 'crosshead_metrics.csv'}: {len(rows)} tests")


if __name__ == "__main__":
    main()
