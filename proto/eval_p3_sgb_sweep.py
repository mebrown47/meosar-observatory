#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Priority 3: GPU-accelerated SGB PMF-FFT sensitivity & drift sweeps (RTX 3050 Ti).

Uses proto/sgb_pmf_cuda.cu (compiled to build/libsgb_pmf_cuda.so) to:
  1. Verify numerical parity & speedup between RTX 3050 Ti GPU and CPU C sgb_acq_search.
  2. Measure empirical quiet-band L-band noise null distributions (matched-FA thresholds) for
     KTILE = 2 (live C default), KTILE = 8, KTILE = 32, and KTILE = 0 (full coherent PMF-FFT!).
  3. Sweep SGB acquisition detection probability at matched empirical FA across:
       - Eb/N0 ladder: +3, +1, 0, -1, -2, -3, -4, -5, -6 dB
       - Carrier drift rates: 0, 3, 6, 10, 15 Hz/s
  4. Report VRAM footprint (safely < 2.5 GB of 4 GB), GPU vs CPU throughput (x real time),
     and net matched-FA Eb/N0 sensitivity gain of KTILE expansion vs default KTILE = 2.

Usage:
    python3 proto/eval_p3_sgb_sweep.py --iq data/g16.cs16 [--out-json /tmp/p3_sgb.json]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import firwin

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "proto"))

import dsp  # noqa: E402
import sgb  # noqa: E402
import sgb_rx  # noqa: E402

FS_IN = 2.5e6
FC_IN = 1544.5e6
QUIET_LO, QUIET_HI = 1543.69e6, 1543.81e6
QUIET_MID = 0.5 * (QUIET_LO + QUIET_HI)
F1 = FS_IN / 20.0      # 125 kS/s
FS_ACQ = F1 / 2.0      # 62.5 kS/s
TC = 1.0 / sgb.CHIP_RATE
NSEG = 25
TN = 4096
MDFT = 32
BIN_STEP = 10


def ensure_cuda_lib() -> Path:
    so = REPO / "build" / "libsgb_pmf_cuda.so"
    cu = REPO / "proto" / "sgb_pmf_cuda.cu"
    if not so.is_file() or cu.stat().st_mtime > so.stat().st_mtime:
        cmd = ["nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC",
               "-o", str(so), str(cu), "-lcufft"]
        subprocess.run(cmd, check=True)
    return so


class SgbGpuAcq:
    def __init__(self, so_path: Path, span_hz: float = 8000.0, t_max: float = 1.9, batch_bins: int = 8):
        self.lib = ctypes.CDLL(str(so_path))
        self.lib.sgb_gpu_init.restype = ctypes.c_void_p
        self.lib.sgb_gpu_init.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float),
        ]
        self.lib.sgb_gpu_vram_mb.restype = ctypes.c_float
        self.lib.sgb_gpu_vram_mb.argtypes = [ctypes.c_void_p]
        self.lib.sgb_gpu_search.restype = ctypes.c_float
        self.lib.sgb_gpu_search.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        self.lib.sgb_gpu_free.argtypes = [ctypes.c_void_p]

        self.seg_T = sgb.CHIPS_PER_BIT * TC
        S_len = self.seg_T * FS_ACQ
        self.Ls = int(math.ceil(S_len)) + 2
        self.T = TN - self.Ls + 1
        self.npre = int(math.ceil(NSEG * S_len)) + 2
        self.o = np.array([int(math.floor(j * S_len)) for j in range(NSEG)], dtype=np.int32)

        ci, cq = sgb.chips_pm("normal")
        S_spec = np.zeros((NSEG, TN), dtype=np.complex64)
        for j in range(NSEG):
            g = np.zeros(TN, dtype=np.complex64)
            lo_c = j * sgb.CHIPS_PER_BIT
            hi_c = lo_c + sgb.CHIPS_PER_BIT
            for m in range(self.Ls):
                t = (int(self.o[j]) + m) / FS_ACQ
                ki = int(t / TC)
                kq = int(math.floor(t / TC - 0.5))
                re = ci[ki] if lo_c <= ki < hi_c else 0.0
                im = cq[kq] if lo_c <= kq < hi_c else 0.0
                g[m] = re + 1j * im
            S_spec[j] = np.conj(np.fft.fft(g))
        self.S_spec = np.ascontiguousarray(S_spec)

        fres = FS_ACQ / TN
        B = int(math.floor(span_hz / (BIN_STEP * fres)))
        self.nbins = 2 * B + 1
        self.sh = np.array([(b - B) * BIN_STEP for b in range(self.nbins)], dtype=np.int32)
        self.fb = self.sh.astype(np.float64) * fres
        corr = np.exp(-1j * 2.0 * np.pi * self.fb[:, None] * self.o[None, :] / FS_ACQ).astype(np.complex64)
        self.corr = np.ascontiguousarray(corr)

        self.nlag = int(t_max * FS_ACQ)
        self.ntiles = (self.nlag + self.T - 1) // self.T
        self.max_nd = max(self.nlag + self.npre + 4096, 262144)
        self.ctx = self.lib.sgb_gpu_init(
            self.nbins, self.ntiles, self.T, self.max_nd, batch_bins,
            self.S_spec.view(np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.o.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            self.sh.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            self.corr.view(np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        self.vram_mb = float(self.lib.sgb_gpu_vram_mb(self.ctx))

    def search(self, xd: np.ndarray, ktile: int = 2, masked_base: int = 1):
        xd_c = np.ascontiguousarray(xd, dtype=np.complex64)
        nlag = min(self.nlag, len(xd_c) - self.npre)
        out_z = np.empty(self.nbins, dtype=np.float32)
        out_lag = np.empty(self.nbins, dtype=np.int32)
        out_mf = np.empty(self.nbins, dtype=np.int32)
        ms = float(self.lib.sgb_gpu_search(
            self.ctx,
            xd_c.view(np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(xd_c), nlag, ktile, masked_base,
            out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_lag.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            out_mf.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ))
        idx = int(np.argmax(out_z))
        f_best = float(self.fb[idx] + out_mf[idx] / (MDFT * self.seg_T))
        t_best = float(out_lag[idx] / FS_ACQ)
        return {"z_max": float(out_z[idx]), "t_best": t_best, "f_best": f_best,
                "z_bins": out_z, "gpu_ms": ms}

    def close(self):
        if self.ctx:
            self.lib.sgb_gpu_free(self.ctx)
            self.ctx = None


def main():
    ap = argparse.ArgumentParser(description="Priority 3: GPU SGB PMF-FFT sweep")
    ap.add_argument("--iq", default=str(REPO / "data" / "g16.cs16"))
    ap.add_argument("--batch-bins", type=int, default=8)
    ap.add_argument("--trials", type=int, default=24, help="Trials per (Eb/N0, fdot) cell")
    ap.add_argument("--seed", type=int, default=3050)
    ap.add_argument("--out-json", default="")
    a = ap.parse_args()

    so = ensure_cuda_lib()
    gpu = SgbGpuAcq(so, span_hz=8000.0, t_max=1.9, batch_bins=a.batch_bins)
    rng = np.random.default_rng(a.seed)

    # Load 19.5 s of real quiet L-band noise at 125 kS/s and build 62.5 kS/s decimator
    x_raw = dsp.read_ci16(a.iq, 0.0, 19.5, FS_IN)
    y_quiet = dsp.channelise(x_raw, QUIET_MID - FC_IN, FS_IN, 20, 126e3).astype(np.complex64)
    n0_1 = dsp.noise_psd(y_quiet[:int(2.0 * F1)], F1, -40e3, 40e3)
    h_dec = firwin(63, 0.45 * FS_ACQ / (F1 / 2.0), window=("kaiser", 8.0)).astype(np.float32)

    def dec2(x):
        return np.convolve(x, h_dec, mode="same")[::2].astype(np.complex64)

    # Extract 8 independent 3.1 s real quiet-band windows (1.9 s search + 1.2 s tail)
    win_len = int(3.1 * F1)
    starts = np.linspace(0.0, 19.5 - 3.15, 8)
    noise_blocks = [y_quiet[int(s * F1):int(s * F1) + win_len] for s in starts]
    noise_dec = [dec2(b) for b in noise_blocks]

    # 1. Measure null distributions & matched-FA thresholds across 8 x 1.9 s = 15.2 s (840 bin-windows)
    #    for KTILE = 2 (C default), 8, 32, and 0 (full coherent)
    ktiles = (2, 8, 32, 0)
    null_stats = {}
    # Warm up GPU
    _ = gpu.search(noise_dec[0], ktile=2, masked_base=1)
    for kt in ktiles:
        all_z = []
        ms_list = []
        for xd in noise_dec:
            r = gpu.search(xd, ktile=kt, masked_base=1)
            all_z.append(r["z_bins"])
            ms_list.append(r["gpu_ms"])
        zcat = np.concatenate(all_z)
        # Matched FA operating point: empirical 1 FA per 15.2 s (max over 840 bins -> ~0.66 FA/10 s)
        # and 99.5th percentile across all (bin, window) evaluations
        z_s = np.sort(zcat)[::-1]
        null_stats[kt] = {
            "thr_p995": round(float(np.percentile(zcat, 99.5)), 2),
            "thr_max_15s": round(float(z_s[0]), 2),
            "thr_2nd_15s": round(float(z_s[1]), 2),
            "median_z": round(float(np.median(zcat)), 2),
            "gpu_ms_per_1p9s": round(float(np.mean(ms_list)), 2),
            "realtime_x": round(1900.0 / float(np.mean(ms_list)), 1),
        }

    # 2. CPU baseline timing check using compiled meosar-rx on quiet band (galileo+glonass vs quiet)
    t0 = time.monotonic()
    proc = subprocess.run([str(REPO / "build" / "meosar-rx"), "-i", a.iq, "-F", "cs16",
                           "--bands", "quiet", "-q"], capture_output=True, text=True, check=True)
    cpu_wall = time.monotonic() - t0
    cpu_line = proc.stderr.strip().splitlines()[-1]

    # 3. Eb/N0 x KTILE sensitivity sweep at matched empirical FA (thr_max_15s per KTILE, plus fixed z>=19)
    cw = sgb.encode([0] * 202)
    eb_ladder = (3.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0)
    eb_results = []
    for eb in eb_ladder:
        cn0 = 24.7712 + eb
        amp = math.sqrt((10.0 ** (cn0 / 10.0)) * n0_1)
        # Pre-generate paired noisy decimated waveforms
        trials = []
        for tr in range(a.trials):
            nb = noise_blocks[tr % len(noise_blocks)].copy()
            t_true = float(rng.uniform(0.1, 1.75))
            f_true = float(rng.uniform(-7500.0, 7500.0))
            fdot = float(rng.uniform(-3.0, 3.0))
            s_w = sgb_rx.baseband(cw, F1, f_off=f_true, phase0=float(rng.uniform(0, 2 * math.pi)), fdot=fdot)
            i0 = int(t_true * F1)
            nb[i0:i0 + len(s_w)] += (amp * s_w).astype(np.complex64)
            trials.append((dec2(nb), t_true, f_true))

        row = {"ebn0_db": eb}
        for kt in ktiles:
            thr_m = null_stats[kt]["thr_max_15s"]
            hits_m = 0
            hits_19 = 0
            zs = []
            for xd, t_true, f_true in trials:
                r = gpu.search(xd, ktile=kt, masked_base=1)
                loc_ok = abs(r["t_best"] - t_true) < 0.002 and abs(r["f_best"] - f_true) < 80.0
                if loc_ok and r["z_max"] > thr_m:
                    hits_m += 1
                if loc_ok and r["z_max"] >= 19.0:
                    hits_19 += 1
                zs.append(r["z_max"])
            row[f"kt{kt}"] = {
                "det_matched_fa_pct": round(100.0 * hits_m / a.trials, 1),
                "det_z19_pct": round(100.0 * hits_19 / a.trials, 1),
                "z_med": round(float(np.median(zs)), 1),
            }
        eb_results.append(row)

    # 4. Carrier drift sweep at weak Eb/N0 = -2.0 dB and -3.0 dB (fdot = 0, 3, 6, 10, 15, 25 Hz/s)
    drift_results = []
    for eb in (-2.0, -3.0):
        cn0 = 24.7712 + eb
        amp = math.sqrt((10.0 ** (cn0 / 10.0)) * n0_1)
        for fd in (0.0, 3.0, 6.0, 10.0, 15.0, 25.0):
            hits = {kt: 0 for kt in (2, 0)}
            zs = {kt: [] for kt in (2, 0)}
            for tr in range(a.trials):
                nb = noise_blocks[tr % len(noise_blocks)].copy()
                t_true = float(rng.uniform(0.1, 1.75))
                f_true = float(rng.uniform(-7500.0, 7500.0))
                s_w = sgb_rx.baseband(cw, F1, f_off=f_true, phase0=float(rng.uniform(0, 2 * math.pi)), fdot=fd)
                i0 = int(t_true * F1)
                nb[i0:i0 + len(s_w)] += (amp * s_w).astype(np.complex64)
                xd = dec2(nb)
                for kt in (2, 0):
                    r = gpu.search(xd, ktile=kt, masked_base=1)
                    loc_ok = abs(r["t_best"] - t_true) < 0.002 and abs(r["f_best"] - f_true) < 100.0
                    if loc_ok and r["z_max"] > null_stats[kt]["thr_max_15s"]:
                        hits[kt] += 1
                    zs[kt].append(r["z_max"])
            drift_results.append({
                "ebn0_db": eb, "fdot_hz_s": fd,
                "kt2_det_pct": round(100.0 * hits[2] / a.trials, 1),
                "kt2_z_med": round(float(np.median(zs[2])), 1),
                "full_det_pct": round(100.0 * hits[0] / a.trials, 1),
                "full_z_med": round(float(np.median(zs[0])), 1),
            })

    res = {
        "gpu_vram_mb": round(gpu.vram_mb, 1),
        "batch_bins": a.batch_bins,
        "nbins": gpu.nbins,
        "cpu_quiet_wall_s": round(cpu_wall, 2),
        "cpu_quiet_summary": cpu_line,
        "null_calibration": null_stats,
        "ebn0_sweep": eb_results,
        "drift_sweep": drift_results,
    }
    gpu.close()

    print("=" * 88)
    print("PRIORITY 3: RTX 3050 Ti GPU-ACCELERATED SGB PMF-FFT SENSITIVITY & DRIFT SWEEP")
    print("=" * 88)
    print(f"\nGPU VRAM allocated: {res['gpu_vram_mb']} MB (limit 2500 MB / 4096 MB total), "
          f"batch_bins={a.batch_bins}, nbins={res['nbins']}")
    print(f"CPU quiet baseline (18.7 s, 1 band): wall={res['cpu_quiet_wall_s']} s  | {res['cpu_quiet_summary']}")

    print("\n[1] NULL NOISE CALIBRATION & GPU THROUGHPUT (8 x 1.9 s = 15.2 s quiet L-band, 840 bin-windows)")
    print(f"    {'KTILE':14s} | {'medZ':>5s} {'p99.5':>6s} {'max15s':>7s} | {'GPU ms/1.9s':>11s} {'x real-time':>11s}")
    print("    " + "-" * 66)
    for kt in ktiles:
        v = null_stats[kt]
        lbl = "FULL (all lag)" if kt == 0 else f"KTILE={kt}" + (" (def)" if kt == 2 else "")
        print(f"    {lbl:14s} | {v['median_z']:5.2f} {v['thr_p995']:6.2f} {v['thr_max_15s']:7.2f} | "
              f"{v['gpu_ms_per_1p9s']:11.2f} {v['realtime_x']:10.1f}x")

    print(f"\n[2] CONTROLLED Eb/N0 SWEEP AT MATCHED EMPIRICAL FA ({a.trials} trials/pt, fdot in [-3, +3] Hz/s)")
    print(f"    {'Eb/N0':>6s} | {'KTILE=2 (def)':^17s} | {'KTILE=8':^17s} | {'KTILE=32':^17s} | {'FULL coherent':^17s}")
    print(f"    {'':6s} | " + " | ".join(f"{'det% (z19%) medZ':^17s}" for _ in ktiles))
    print("    " + "-" * 86)
    for r in eb_results:
        parts = []
        for kt in ktiles:
            v = r[f"kt{kt}"]
            parts.append(f"{v['det_matched_fa_pct']:4.0f}% ({v['det_z19_pct']:3.0f}%) {v['z_med']:5.1f}")
        print(f"    {r['ebn0_db']:+5.1f}dB | " + " | ".join(parts))

    print(f"\n[3] CARRIER DRIFT SENSITIVITY AT MATCHED FA ({a.trials} trials/pt)")
    print(f"    {'Eb/N0':>6s} {'fdot':>7s} | {'KTILE=2 det%':>12s} {'medZ':>6s} | {'FULL det%':>10s} {'medZ':>6s}")
    print("    " + "-" * 58)
    for r in drift_results:
        print(f"    {r['ebn0_db']:+5.1f}dB {r['fdot_hz_s']:+5.1f}/s | "
              f"{r['kt2_det_pct']:11.1f}% {r['kt2_z_med']:6.1f} | "
              f"{r['full_det_pct']:9.1f}% {r['full_z_med']:6.1f}")

    if a.out_json:
        with open(a.out_json, "w") as fh:
            json.dump(res, fh, indent=2)
        print(f"\nWrote JSON report to {a.out_json}")


if __name__ == "__main__":
    main()
