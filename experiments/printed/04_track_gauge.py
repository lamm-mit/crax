"""Step 4 (optional, needs the Zenodo videos): video gauge strain by template tracking (SI Section S18.3).

Two windows of the specimen 50 mm apart in the straight 13 mm section are followed through the video-extensometer
frames by normalized cross-correlation of high-pass-filtered frames (difference of Gaussians, sigma 1 and 10 px), with
a parabola fit through the correlation peak for the sub-pixel position; the change of their separation over 50 mm is
the gauge strain. The templates come from the first frame; each window is searched within +-search px of its last
position.
  lattice tracker  windows of +-80 px centred 25 mm either side of the specimen centre (per-test centre, band rows,
                   search margin and image scale in data/printed/gauge_tracker_settings.csv); frames up to failure
                   (force below half the peak after the peak), every k-th frame with k = n // 450
  solid tracker    the vertical solids: specimen edges and the free length between the jaws found in the first frame
                   (image scale = specimen height in px / 13 mm), windows of +-80 px centred 25 mm either side of the
                   middle of the free length, search +-18 px; frames up to the force maximum, every k-th with k = n // 900
The paper's tracks (data/printed/gauge_tracks/, used by step 5) were made on the raw frames. The deposited videos are
processed (one fixed linear grey map per recording; a 1 px Gaussian for the nine low-light recordings), so re-tracking
reproduces the tracks closely but not bit for bit: in the deposit check, strain differences up to the force maximum
stayed below 0.0015 in 53 of 54 tests and the elastic modulus within 2 % in 51 of 54.

Input : the Zenodo deposit (lossless videos <test>.mkv and frame_times/<test>.csv; path from --zenodo or
        CRAX_ZENODO), data/printed/{tests.csv, load_records/, gauge_tracker_settings.csv}; ffmpeg on the PATH
Output: results/gauge_tracks_from_video/<test>.csv (same columns as data/printed/gauge_tracks) and
        results/gauge_tracks_from_video/comparison.json (strain at peak, elastic modulus and largest strain difference
        up to the peak against the paper's tracks)
usage: python 04_track_gauge.py --zenodo DIR [test ...]
"""
import argparse
import csv
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter1d
from scipy.stats import theilslopes
from skimage.feature import match_template

from common import A0_MM2, DATA, RESULTS, read_csv, read_gauge_track, read_load_record, read_tests, write_json

H_IMG, W_IMG = 300, 2048


def hp(im, s1=1.0):
    im = im.astype(float)
    return gaussian_filter(im, s1) - gaussian_filter(im, 10.0)


def subpix_x(c, i, j):
    def par(a, b, cc):
        den = a - 2 * b + cc
        return 0.0 if den == 0 else 0.5 * (a - cc) / den
    return par(c[i, j - 1], c[i, j], c[i, j + 1]) if 0 < j < c.shape[1] - 1 else 0.0


def frames(video: Path, keep: set):
    """yield (index, frame) for the 0-based frame indices in keep, decoded as 8-bit grey"""
    p = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video), "-f", "rawvideo",
                          "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    k, n = 0, H_IMG * W_IMG
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        if k in keep:
            yield k, np.frombuffer(buf, np.uint8).reshape(H_IMG, W_IMG)
        k += 1
    p.wait()


def solid_geometry(im):
    """specimen rows and the free span between the jaws in the first frame (solid tracker)"""
    spec, bg = np.median(im[140:160, 800:1000]), np.median(im[5:30, 800:1000])
    mask = uniform_filter1d(im, 5, axis=0) > (spec + bg) / 2
    col = np.where(mask[:, 1000])[0]
    ytop, ybot = int(col.min()), int(col.max())
    inside = mask[ytop + 5:ybot - 5, :].mean(axis=0) > 0.95
    outside = (~mask[max(ytop - 25, 0):ytop - 8, :]).mean(axis=0) > 0.6
    free = np.where(inside & outside)[0]
    seg = max(np.split(free, np.where(np.diff(free) > 3)[0] + 1), key=len)
    return ytop, ybot, ybot - ytop + 1, int(seg.min()), int(seg.max())


def track(test, setting, zenodo: Path):
    video = zenodo / f"{test['test']}.mkv"
    if not video.exists():
        video = zenodo / "videos_lossless" / f"{test['test']}.mkv"
    times = np.array([float(r["time_ms"]) for r in read_csv(zenodo / "frame_times" / f"{test['test']}.csv")])
    rec = read_load_record(test["test"]); t_ms, u_abs, F = rec[:, 0] * 1000.0, rec[:, 1], rec[:, 2]
    ip = int(np.argmax(F)); Fp = F[ip]
    solid = setting["tracker"] == "solid"
    if solid:
        idx = np.flatnonzero(times <= t_ms[ip]); step = max(1, len(idx) // 900)
    else:
        after = np.where((np.arange(len(F)) > ip) & (F < 0.5 * Fp))[0]
        t_fail = t_ms[after[0] - 1] if len(after) else t_ms[-1]
        idx = np.flatnonzero(times <= t_fail); step = max(1, len(idx) // 450)
    keep = set(idx[::step].tolist())
    hw = int(setting["half_window_px"]); S = int(setting["search_px"]); s1 = float(setting["highpass_sigma_px"])
    T, X, Q, tpl, pos, W = [], {"L": [], "R": []}, {"L": [], "R": []}, None, {"L": 0.0, "R": 0.0}, None
    for k, im_raw in frames(video, keep):
        im = hp(im_raw, s1)
        if tpl is None:
            if solid:
                ytop, ybot, narrow, jL, jR = solid_geometry(im_raw.astype(float))
                pxmm = narrow / 13.0; xc = (jL + jR) // 2; y0, y1 = ytop + 8, ybot - 8
            else:
                pxmm = float(setting["px_per_mm"]); xc = int(setting["centre_px"])
                y0, y1 = int(setting["band_row_top"]), int(setting["band_row_bottom"])
            hg = int(round(25.0 * pxmm))
            W = {"L": (xc - hg - hw, xc - hg + hw), "R": (xc + hg - hw, xc + hg + hw)}
            tpl = {s: im[y0:y1, a:b] for s, (a, b) in W.items()}
        for s, (a, b) in W.items():
            s0 = int(round(pos[s]))
            xa, xb = max(a + s0 - S, 0), min(b + s0 + S, im.shape[1])
            cc = match_template(im[max(y0 - 4, 0):y1 + 4, xa:xb], tpl[s])
            i, j = np.unravel_index(np.argmax(cc), cc.shape)
            pos[s] = (xa + j + subpix_x(cc, i, j)) - a
            X[s].append(pos[s]); Q[s].append(float(cc[i, j]))
        T.append(times[k])
    T = np.array(T); xL, xR = np.array(X["L"]), np.array(X["R"])
    Fi = np.interp(T, t_ms, F); ui = np.interp(T, t_ms, u_abs) - np.interp(T[0], t_ms, u_abs)
    return dict(time_ms=T, force_N=Fi, crosshead_mm=ui, gauge_strain=(xR - xL) / (2 * hg), window_left_px=xL,
                window_right_px=xR, ncc_left=np.array(Q["L"]), ncc_right=np.array(Q["R"]))


def summary(d, P):
    F, e = d["force_N"], d["gauge_strain"]
    ipk = int(np.argmax(F))
    m = (F >= 0.10 * P) & (F <= 0.40 * P) & (np.arange(len(F)) <= ipk)
    E = float(theilslopes(F[m] / A0_MM2, e[m])[0]) if m.sum() > 8 else float("nan")
    return float(e[ipk]), E, ipk


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zenodo", type=Path, default=Path(os.environ.get("CRAX_ZENODO", "zenodo")))
    ap.add_argument("tests", nargs="*", help="test names (default: every test with video)")
    a = ap.parse_args()
    settings = {r["test"]: r for r in read_csv(DATA / "gauge_tracker_settings.csv")}
    out = RESULTS / "gauge_tracks_from_video"; out.mkdir(parents=True, exist_ok=True)
    cmp_path = out / "comparison.json"
    comparison = json.load(open(cmp_path)) if cmp_path.exists() else {}
    for t in read_tests():
        if t["test"] not in settings or (a.tests and t["test"] not in a.tests):
            continue
        d = track(t, settings[t["test"]], a.zenodo)
        with open(out / f"{t['test']}.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(list(d))
            for i in range(len(d["time_ms"])):
                w.writerow([repr(float(v[i])) for v in d.values()])
        ref = read_gauge_track(t["test"])
        P = float(read_load_record(t["test"])[:, 2].max())
        e_new, E_new, ip_new = summary(d, P); e_old, E_old, ip_old = summary(ref, P)
        tpk = min(d["time_ms"][ip_new], ref["time_ms"][ip_old]); mk = d["time_ms"] <= tpk
        diff = np.abs(d["gauge_strain"][mk] - np.interp(d["time_ms"][mk], ref["time_ms"], ref["gauge_strain"]))
        comparison[t["test"]] = dict(frames=len(d["time_ms"]), frames_paper=len(ref["time_ms"]), eps_peak=e_new,
                                     eps_peak_paper=e_old, E_gauge_MPa=E_new, E_gauge_MPa_paper=E_old,
                                     ncc_median=float(np.median(np.r_[d["ncc_left"], d["ncc_right"]])),
                                     max_abs_eps_diff_to_peak=float(diff.max()))
        print(t["test"], {k: (round(v, 5) if isinstance(v, float) else v) for k, v in comparison[t["test"]].items()},
              flush=True)
        write_json(cmp_path, comparison)


if __name__ == "__main__":
    main()
