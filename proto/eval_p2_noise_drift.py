#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Priority 2: Offline matched-FA evaluation of noise-floor masking & carrier drift/phase smoothing.

Uses genuine quiet L-band RF noise from data/g16.cs16 (1543.69-1543.81 MHz) to benchmark:
  2A. FGB 131 ms detector noise-floor estimation (src/detect.c):
        median/ln2 vs gap+burst-masked median, scored at matched empirical FA rate under clean noise,
        sample dropouts (zeroed frames), and crowded/sub-threshold burst bins.
  2B. FGB demodulator pre-CW noise estimate sig2 (src/fgb_demod.c:204-215):
        unmasked mean(s^2) vs 2-pass sigma-clipped robust sig2 under clean noise, pre-CW interferer,
        and sample-gap dropout spikes.
  2C. FGB carrier drift & DD phase smoothing (src/fgb_demod.c:58-90, 176-198):
        hard-DD 30ms (baseline) vs MMSE soft-DD (tanh(LLR/2)) 30ms/60ms vs carrier-only vs fdot+-6
        across Eb/N0 (+3 down to -4 dB) and drift (0, +-3, +-6 Hz/s), scoring BER, Chase-II decode
        yield, soft-bit margin, and fgb_match z-score.
  2D. SGB PMF-FFT acquisition baseline masking (src/sgb_rx.c:165-168, 228-229) & SGB demodulator
        soft-DD phase smoothing (src/sgb_rx.c:380-391) across Eb/N0 (+3 down to -3 dB) and drift.

Usage:
    python3 proto/eval_p2_noise_drift.py --iq data/g16.cs16 [--out-json /tmp/p2_eval.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "proto"))

import dsp  # noqa: E402
import fgb  # noqa: E402
import sgb  # noqa: E402
import sgb_rx  # noqa: E402
import calib_fgb_repeat as C  # noqa: E402

FS_IN = 2.5e6
FC_IN = 1544.5e6
QUIET_LO, QUIET_HI = 1543.69e6, 1543.81e6
QUIET_MID = 0.5 * (QUIET_LO + QUIET_HI)
F1 = FS_IN / 20.0          # 125 kS/s band stream
F2 = F1 / 6.0              # 20.8333 kS/s FGB demod stream

KNOWN_N = np.array(list(fgb.PREAMBLE) + list(fgb.SYNC_NORMAL), dtype=np.int64)
KNOWN_S = np.array(list(fgb.PREAMBLE) + list(fgb.SYNC_SELFTEST), dtype=np.int64)


def load_quiet_band(iq_path: str, dur_s: float = 19.5) -> np.ndarray:
    """Channelise the quiet L-band of iq_path to F1 = 125 kS/s complex64."""
    x = dsp.read_ci16(iq_path, 0.0, dur_s, FS_IN)
    y = dsp.channelise(x, QUIET_MID - FC_IN, FS_IN, 20, 126e3)
    return y.astype(np.complex64)


# ---------- 2A: FGB 131 ms Detector Baseline Masking ----------

def _fgb_det_spectrogram(y: np.ndarray, f1: float = F1, nfft: int = 16384, hop: int = 4096):
    nfr = (len(y) - nfft) // hop + 1
    win = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(nfft) / (nfft - 1))).astype(np.float32)
    freqs = (np.arange(nfft) - nfft // 2) * f1 / nfft + QUIET_MID
    mask_b = (freqs >= QUIET_LO) & (freqs < QUIET_HI)
    idx_b = np.where(mask_b)[0]
    k_unshift = (idx_b - nfft // 2) % nfft
    P = np.empty((nfr, len(idx_b)), dtype=np.float32)
    for fr in range(nfr):
        seg = y[fr * hop:fr * hop + nfft] * win
        X = np.fft.fft(seg)
        Xk = X[k_unshift]
        P[fr] = (Xk.real * Xk.real + Xk.imag * Xk.imag)
    return P, freqs[idx_b]


def _noise_baseline_detect(P: np.ndarray, mode: str) -> np.ndarray:
    """Return per-bin noise mean estimate (nb,) from spectrogram P (nfr, nb)."""
    if mode == "median":
        return np.median(P, axis=0) / math.log(2.0)
    elif mode == "masked_median":
        # 1) Quarantine near-zero / sample-gap frames (frame total power < 10% of median frame power)
        fr_pow = np.mean(P, axis=1)
        med_fr = float(np.median(fr_pow))
        good_fr = fr_pow > 0.1 * med_fr
        Pc = P[good_fr] if np.sum(good_fr) >= 8 else P
        # 2) Pass-1 per-bin median, then mask elevated burst/RFI frames (> 4x mean = +6 dB)
        # For Exp(1) truncated at c=4.0: P(X <= 4) = 1 - e^-4 = 0.9817, median of truncated Exp(1) is
        # -ln(1 - 0.5*(1 - e^-4)) = 0.6750 (vs ln(2) = 0.69315). Exact!
        n1 = np.median(Pc, axis=0) / math.log(2.0)
        keep = Pc <= (6.0 * n1[None, :])
        # Vectorized masked median per bin (fallback to n1 if too few clean frames)
        nb = Pc.shape[1]
        out = np.empty(nb, dtype=np.float64)
        trunc_med = -math.log(1.0 - 0.5 * (1.0 - math.exp(-6.0)))
        for b in range(nb):
            v = Pc[keep[:, b], b]
            out[b] = (float(np.median(v)) / trunc_med) if len(v) >= 8 else float(n1[b])
        return out
    raise ValueError(mode)


def _det_local_max_snrs(P: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Return SNR (dB) of all local maxima (3x5 neighborhood, mirroring src/detect.c:89-95)."""
    R = P / np.maximum(noise[None, :], 1e-30)
    # 3x5 max filter
    mx = ndimage.maximum_filter(R, size=(3, 5), mode="nearest")
    is_lm = (R == mx) & (R > 3.0)
    return 10.0 * np.log10(R[is_lm])


def run_test_2a(y_quiet: np.ndarray, rng: np.random.Generator):
    # Use an 8.0 s block (matching meosar-rx's exact block length)
    blk_n = int(8.0 * F1)
    y0 = y_quiet[:blk_n].copy()
    y1 = y_quiet[blk_n:2 * blk_n].copy()
    n0 = dsp.noise_psd(y0, F1, -40e3, 40e3)

    # Pre-generate identical random trials so both modes see exact same waveforms
    n_tr = 30
    tr_params = [(float(rng.uniform(-40e3, 40e3)), float(rng.uniform(0, 2 * math.pi))) for _ in range(n_tr)]

    # Measure empirical null local-max distribution on clean y0 + y1 (16 s total)
    results = {}
    for mode in ("median", "masked_median"):
        null_snrs = []
        for yb in (y0, y1):
            P, _ = _fgb_det_spectrogram(yb)
            noise = _noise_baseline_detect(P, mode)
            null_snrs.append(_det_local_max_snrs(P, noise))
        all_null = np.concatenate(null_snrs)
        s_desc = np.sort(all_null)[::-1]
        thr_fa1 = float(s_desc[min(1, len(s_desc) - 1)])
        thr_fa5 = float(s_desc[min(9, len(s_desc) - 1)])

        # Scenario 1: Sample dropouts (5% of block zeroed in 2 gaps) -> measure false-alarm inflation
        y_gap = y0.copy()
        y_gap[int(1.5 * F1):int(1.7 * F1)] = 0
        y_gap[int(5.0 * F1):int(5.2 * F1)] = 0
        Pg, _ = _fgb_det_spectrogram(y_gap)
        ng = _noise_baseline_detect(Pg, mode)
        gap_snrs = _det_local_max_snrs(Pg, ng)
        gap_fa_13 = int(np.sum(gap_snrs > 13.0))
        gap_fa_matched = int(np.sum(gap_snrs > thr_fa1))
        gap_bias_db = float(10.0 * np.log10(np.median(ng) / np.median(_noise_baseline_detect(_fgb_det_spectrogram(y0)[0], mode))))

        # Scenario 2: Crowded bin (paired trials)
        det_clean = 0
        det_crowded = 0
        snr_drop_db = []
        amp_w = math.sqrt((10.0 ** (23.0 / 10.0)) * n0)
        amp_s = math.sqrt((10.0 ** (35.0 / 10.0)) * n0)
        t_arr = np.arange(blk_n) / F1
        cw_len = int(0.160 * F1)
        for f_off, ph in tr_params:
            yc = y0.copy()
            i_w = int(6.5 * F1)
            yc[i_w:i_w + cw_len] += (amp_w * np.exp(1j * (2 * math.pi * f_off * t_arr[i_w:i_w + cw_len] + ph))).astype(np.complex64)
            Pc, freqs = _fgb_det_spectrogram(yc)
            b_idx = int(np.argmin(np.abs(freqs - (QUIET_MID + f_off))))
            nc = _noise_baseline_detect(Pc, mode)
            fr_w = int(round(i_w / 4096))
            snr_c = float(10.0 * np.log10(np.max(Pc[max(0, fr_w - 2):fr_w + 5, max(0, b_idx - 1):b_idx + 2] / nc[max(0, b_idx - 1):b_idx + 2])))
            det_clean += int(snr_c > thr_fa1)

            # Crowded: 4 earlier strong bursts / sub-threshold bursts (1.0 s total burst occupancy) in the same bin
            yk = yc.copy()
            for t_s in (0.5, 1.5, 2.5, 3.5, 4.5):
                is0 = int(t_s * F1)
                yk[is0:is0 + int(0.45 * F1)] += (amp_s * np.exp(1j * (2 * math.pi * f_off * t_arr[is0:is0 + int(0.45 * F1)]))).astype(np.complex64)
            Pk, _ = _fgb_det_spectrogram(yk)
            nk = _noise_baseline_detect(Pk, mode)
            snr_k = float(10.0 * np.log10(np.max(Pk[max(0, fr_w - 2):fr_w + 5, max(0, b_idx - 1):b_idx + 2] / nk[max(0, b_idx - 1):b_idx + 2])))
            det_crowded += int(snr_k > thr_fa1)
            snr_drop_db.append(snr_c - snr_k)

        results[mode] = {
            "thr_fa1_db": round(thr_fa1, 2),
            "thr_fa5_db": round(thr_fa5, 2),
            "gap5pct_noise_bias_db": round(gap_bias_db, 3),
            "gap5pct_fa_at_13db": gap_fa_13,
            "gap5pct_fa_at_matched": gap_fa_matched,
            "weak_det_clean_pct": round(100.0 * det_clean / n_tr, 1),
            "weak_det_crowded_pct": round(100.0 * det_crowded / n_tr, 1),
            "crowded_snr_loss_db": round(float(np.mean(snr_drop_db)), 2),
        }
    return results


# ---------- 2B & 2C: FGB Demodulator Noise Masking + Soft-DD Phase Smoothing ----------

def _manchester(bits: np.ndarray, spb: float, n: int) -> np.ndarray:
    t = np.arange(n) / spb
    k = np.clip(t.astype(np.int64), 0, len(bits) - 1)
    b = np.where(bits[k] > 0, 1.0, -1.0)
    return np.where((t - k) < 0.5, b, -b)


def _manchester_soft(weights: np.ndarray, spb: float, n: int) -> np.ndarray:
    """weights: per-bit soft value in [-1, +1] (tanh(LLR/2))."""
    t = np.arange(n) / spb
    k = np.clip(t.astype(np.int64), 0, len(weights) - 1)
    w = weights[k]
    return np.where((t - k) < 0.5, w, -w)


def _bit_stats(z: np.ndarray, spb: float, nstart: int, pol: int) -> np.ndarray:
    r = np.zeros(144, dtype=np.float64)
    n = len(z)
    zi = z.imag
    for b in range(144):
        a = nstart + b * spb
        h0, h1, h2 = int(round(a)), int(round(a + spb / 2)), int(round(a + spb))
        if h2 <= n:
            r[b] = (float(np.sum(zi[h0:h1])) - float(np.sum(zi[h1:h2]))) * pol
    return r


def _estimate_sig2(x: np.ndarray, ncw0: int, n_end: int, fs: float, spb: float, robust: bool = False) -> float:
    nz = ncw0 - int(0.02 * fs)
    if nz < 4 * spb:
        return 1e-12
    nsb = int((nz - spb) / spb)
    xi = x.imag
    vals = []
    for k in range(nsb):
        a = int(k * spb)
        b = int(k * spb + spb / 2)
        e = int((k + 1) * spb)
        s = float(np.sum(xi[a:b]) - np.sum(xi[b:e]))
        vals.append(s * s)
    if not robust:
        return float(np.mean(vals))
    # Include post-burst quiet margin if available (after burst end + 20 ms guard) so even a >50%
    # pre-CW interferer remains a minority of the noise reference!
    p0 = n_end + int(0.02 * fs)
    if len(x) - p0 >= int(4 * spb):
        npb = int((len(x) - p0 - spb) / spb)
        for k in range(npb):
            a = p0 + int(k * spb)
            b = p0 + int(k * spb + spb / 2)
            e = p0 + int((k + 1) * spb)
            s = float(np.sum(xi[a:b]) - np.sum(xi[b:e]))
            vals.append(s * s)
    arr = np.array(vals, dtype=np.float64)
    vmax = float(np.max(arr))
    nz_vals = arr[arr > 1e-8 * vmax] if vmax > 0 else arr
    if len(nz_vals) < 4:
        return float(np.mean(arr))
    sig2_med = float(np.median(nz_vals)) / 0.4549364
    clean = nz_vals[nz_vals <= 9.0 * sig2_med]
    if len(clean) >= 4:
        return float(np.mean(clean)) / 0.9733
    return sig2_med


def fgb_demod_variant(x: np.ndarray, fs: float, t_cw_guess: float,
                      dd_mode: str = "hard_30", robust_sig2: bool = False,
                      fd_max: float = 12.0):
    """Exact port of src/fgb_demod.c with selectable DD smoothing, sig2 estimator, and fdot range."""
    n = len(x)
    search_s = 0.08
    spb = fs / fgb.BIT_RATE
    i0 = max(0, int((t_cw_guess - search_s) * fs))
    i1 = min(n, int((t_cw_guess + fgb.CW_SECONDS + 144 / fgb.BIT_RATE + search_s) * fs))
    xs = x[i0:i1]
    ns = len(xs)
    nfft = 1 << int(math.ceil(math.log2(max(ns * 4, 16))))
    t_s = np.arange(ns) / fs
    freqs = np.fft.fftfreq(nfft, d=1.0 / fs)
    fmask = np.abs(freqs) <= 80.0
    bestp, f0, fd0 = -1.0, 0.0, 0.0
    fd_grid = np.arange(-fd_max, fd_max + 0.01, 1.5)
    for fd in fd_grid:
        de = xs * np.exp(-1j * math.pi * fd * t_s * t_s)
        X = np.fft.fft(de, n=nfft)
        P = X.real * X.real + X.imag * X.imag
        Pm = np.where(fmask, P, -1.0)
        k = int(np.argmax(Pm))
        if Pm[k] > bestp:
            bestp, f0, fd0 = float(Pm[k]), float(freqs[k]), float(fd)

    # Local search (same as src/fgb_demod.c:78-87)
    def score_fd(f, d):
        v = xs * np.exp(-1j * 2.0 * math.pi * (f * t_s + 0.5 * d * t_s * t_s))
        return float(abs(np.sum(v)))

    sf, sd, cur = fs / nfft, 0.75, score_fd(f0, fd0)
    for _ in range(25):
        moved = False
        for df, dd in ((sf, 0), (-sf, 0), (0, sd), (0, -sd)):
            if abs(fd0 + dd) > fd_max + 1.0:
                continue
            sc = score_fd(f0 + df, fd0 + dd)
            if sc > cur:
                cur, f0, fd0, moved = sc, f0 + df, fd0 + dd, True
        if not moved:
            sf *= 0.5; sd *= 0.5
            if sf < 0.02:
                break

    t_all = (np.arange(n) - i0) / fs
    z = x * np.exp(-1j * 2.0 * math.pi * (f0 * t_all + 0.5 * fd0 * t_all * t_all))
    a0 = -math.atan2(float(np.sum(z[i0:i1].imag)), float(np.sum(z[i0:i1].real)))
    z = z * complex(math.cos(a0), math.sin(a0))

    # Timing on 24 known bits
    nref = int(round(24 * spb))
    refn = _manchester(KNOWN_N, spb, nref)
    refs = _manchester(KNOWN_S, spb, nref)
    nd = int(round(144 * spb))
    lo = max(0, int((t_cw_guess + fgb.CW_SECONDS - search_s) * fs))
    hi = min(n - nref - nd // 2, int((t_cw_guess + fgb.CW_SECONDS + search_s) * fs))
    if hi <= lo:
        return None
    zi = z.imag
    # Fast cross-correlation over [lo, hi]
    seg_zi = zi[lo:hi + nref]
    cn = np.correlate(seg_zi, refn, mode="valid")
    cs = np.correlate(seg_zi, refs, mode="valid")
    kn_i = int(np.argmax(np.abs(cn)))
    ks_i = int(np.argmax(np.abs(cs)))
    if abs(cn[kn_i]) >= abs(cs[ks_i]):
        bestk, bestc, st = lo + kn_i, float(cn[kn_i]), 0
    else:
        bestk, bestc, st = lo + ks_i, float(cs[ks_i]), 1
    pol = 1 if bestc > 0 else -1
    n_data = bestk
    known = KNOWN_S if st else KNOWN_N
    nt = min(nd, n - n_data)
    ncw0 = max(0, n_data - int(fgb.CW_SECONDS * fs))
    last = n_data + nt - 1

    # Precompute noise variance (needed for soft-DD LLR scaling too)
    sig2 = _estimate_sig2(x, ncw0, last + 1, fs, spb, robust=robust_sig2)
    c0, c1 = ncw0 + int(0.01 * fs), n_data - int(0.01 * fs)

    if dd_mode != "carrier_only":
        smooth_s = 0.060 if "60" in dd_mode else 0.030
        w = max(3, int(smooth_s * fs)) | 1
        use_soft = dd_mode.startswith("soft")
        for _ in range(3):
            r = _bit_stats(z, spb, n_data, pol)
            if use_soft:
                A_est = max(float(np.mean(z[c0:c1].real)) if c1 - c0 > 10 else 0.0, 0.0)
                mu_est = A_est * math.sin(fgb.MOD_INDEX) * spb
                llr_est = 2.0 * mu_est * r / max(sig2, 1e-12)
                w_bits = np.tanh(0.5 * np.clip(llr_est, -12.0, 12.0))
                w_bits[:24] = np.where(known > 0, 1.0, -1.0)
                mm = _manchester_soft(w_bits, spb, nd)
                # Exact MMSE modulation-stripping factor: E[exp(-j*beta*m)] = cos(beta) - j*sin(beta)*w(t)
                c = np.zeros(n, dtype=np.complex128)
                # CW region (ncw0..n_data): unmodulated carrier (m = 0 -> factor = 1)
                c[ncw0:n_data] = z[ncw0:n_data]
                # Data region: multiply by cos(beta) - j*sin(beta)*mm*pol
                strip = math.cos(fgb.MOD_INDEX) - 1j * math.sin(fgb.MOD_INDEX) * (mm[:nt] * pol)
                c[n_data:n_data + nt] = z[n_data:n_data + nt] * strip
            else:
                hard = (r > 0).astype(np.int64)
                hard[:24] = known
                mm = _manchester(hard, spb, nd)
                m = np.zeros(n, dtype=np.float64)
                m[n_data:n_data + nt] = mm[:nt] * pol
                c = np.zeros(n, dtype=np.complex128)
                c[ncw0:last + 1] = z[ncw0:last + 1] * np.exp(-1j * fgb.MOD_INDEX * m[ncw0:last + 1])
            sre = ndimage.uniform_filter1d(c.real, w, mode="reflect")
            sim = ndimage.uniform_filter1d(c.imag, w, mode="reflect")
            ph = np.arctan2(sim, sre)
            ph[:ncw0] = ph[ncw0]
            ph[last + 1:] = ph[last]
            z = z * np.exp(-1j * ph)

    r = _bit_stats(z, spb, n_data, pol)
    A = float(np.mean(z[c0:c1].real)) if c1 - c0 > 10 else 0.0
    mu = A * math.sin(fgb.MOD_INDEX) * spb
    llr = 2.0 * mu * r / max(sig2, 1e-12)
    ebn0_db = 10.0 * math.log10(max(mu * mu / (2.0 * max(sig2, 1e-12)), 1e-12))
    ks = float(np.sum(r[:24] * (2 * known - 1)))
    sync_score = ks / 24.0 / math.sqrt(max(sig2, 1e-12))
    return {"llr": llr, "ebn0": ebn0_db, "sync": sync_score, "f_hz": f0, "fdot": fd0, "sig2": sig2}


def run_test_2b_and_2c(y_quiet: np.ndarray, rng: np.random.Generator):
    # Pre-channelise 18 windows of 1.05 s quiet noise at F2 = 20.833 kS/s (independent real L-band noise)
    n0 = dsp.noise_psd(y_quiet[:int(2.0 * F1)], F1, -40e3, 40e3)
    win_n1 = int(1.05 * F1)
    noise_wins = []
    for k in range(36):
        t0 = float(rng.uniform(0.1, len(y_quiet) / F1 - 1.2))
        f_off = float(rng.uniform(-45e3, 45e3))
        i0 = int(t0 * F1)
        xb = dsp.channelise(y_quiet[i0:i0 + win_n1], f_off, F1, 6, 8000.0)
        noise_wins.append(xb.astype(np.complex64))

    # Measure exact N0 at F2 on noise_wins (unit-DC-gain FIR preserves PSD/Hz)
    n0_f2 = float(np.mean([dsp.noise_psd(w, F2, -3000, 3000) for w in noise_wins[:8]]))
    bits = np.array(fgb.build_frame("CE013E96B18785040BA88E5A4EC14D"), dtype=np.int64)
    s82 = 2.0 * bits[24:106] - 1.0

    # --- 2B: sig2 noise-floor masking test ---
    # Inject Eb/N0 = +1 dB burst into noise_wins under: (a) clean, (b) pre-CW CW interferer, (c) 25% pre-CW gap
    eb_2b = 1.0
    cn0_2b = eb_2b + 10.0 * math.log10(fgb.BIT_RATE) - 10.0 * math.log10(math.sin(fgb.MOD_INDEX) ** 2)
    amp_2b = math.sqrt((10.0 ** (cn0_2b / 10.0)) * n0_f2)
    t2b = {}
    for scenario in ("clean", "pre_cw_interferer", "pre_cw_dropout"):
        t2b[scenario] = {}
        for robust in (False, True):
            ebs, syncs, decs, llr_scales = [], [], [], []
            for k in range(len(noise_wins)):
                xb = noise_wins[k].copy()
                if scenario == "pre_cw_interferer":
                    # A strong adjacent-time burst/CW during 0.03..0.15 s (before t_cw=0.25)
                    t_i = np.arange(int(0.12 * F2)) / F2
                    a0 = int(0.04 * F2)
                    xb[a0:a0 + len(t_i)] += (3.0 * amp_2b * np.exp(1j * 2 * math.pi * 420.0 * t_i)).astype(np.complex64)
                elif scenario == "pre_cw_dropout":
                    # 40% of pre-CW window zeroed (dropout gap)
                    xb[int(0.05 * F2):int(0.15 * F2)] = 0
                sig = dsp.fgb_baseband(bits, F2, f_off=float(rng.uniform(-10, 10)),
                                       fdot=float(rng.uniform(-3, 3)), phase0=float(rng.uniform(0, 2 * math.pi)))
                i_cw = int(0.25 * F2)
                xb[i_cw:i_cw + len(sig)] += (amp_2b * sig).astype(np.complex64)
                d = fgb_demod_variant(xb, F2, 0.25, dd_mode="hard_30", robust_sig2=robust)
                if d is None:
                    continue
                f = C.decode_soft_c(d["llr"], L=10)
                ok = f.ok and (f.hex[:15] == "CE013E96B187850") and (d["ebn0"] >= 0.0 and d["sync"] >= 1.0)
                ebs.append(d["ebn0"]); syncs.append(d["sync"]); decs.append(int(ok))
                llr_scales.append(float(np.mean(d["llr"][24:106] * s82)))
            t2b[scenario]["robust" if robust else "baseline"] = {
                "ebn0_med": round(float(np.median(ebs)), 2),
                "ebn0_iqr": round(float(np.percentile(ebs, 75) - np.percentile(ebs, 25)), 2),
                "sync_med": round(float(np.median(syncs)), 2),
                "llr_margin_med": round(float(np.median(llr_scales)), 2),
                "accept_pct": round(100.0 * float(np.mean(decs)), 1),
            }

    # --- 2C: FGB phase smoothing & drift sweep across Eb/N0 ---
    modes_2c = [
        ("hard_30_fd12",  "hard_30",      12.0),
        ("soft_30_fd12",  "soft_30",      12.0),
        ("soft_60_fd12",  "soft_60",      12.0),
        ("soft_30_fd6",   "soft_30",       6.0),
        ("carrier_only",  "carrier_only", 12.0),
    ]
    t2c = []
    for eb in (3.0, 1.0, 0.0, -1.0, -2.0, -3.0):
        cn0 = eb + 10.0 * math.log10(fgb.BIT_RATE) - 10.0 * math.log10(math.sin(fgb.MOD_INDEX) ** 2)
        amp = math.sqrt((10.0 ** (cn0 / 10.0)) * n0_f2)
        # Pre-generate identical noisy waveforms per Eb/N0 so every mode sees the EXACT same trials
        trials = []
        for k in range(len(noise_wins)):
            xb = noise_wins[k].copy()
            fdot = float(rng.uniform(-4.5, 4.5))
            f_off = float(rng.uniform(-12.0, 12.0))
            ph = float(rng.uniform(0, 2 * math.pi))
            sig = dsp.fgb_baseband(bits, F2, f_off=f_off, fdot=fdot, phase0=ph)
            i_cw = int(0.25 * F2)
            xb[i_cw:i_cw + len(sig)] += (amp * sig).astype(np.complex64)
            trials.append(xb)

        row = {"ebn0_db": eb}
        for mname, dd_m, fd_m in modes_2c:
            bers, decs, zs, margins = [], [], [], []
            for xb in trials:
                d = fgb_demod_variant(xb, F2, 0.25, dd_mode=dd_m, robust_sig2=True, fd_max=fd_m)
                if d is None:
                    continue
                L = d["llr"]
                bers.append(float(np.mean((L[24:106] > 0) != bits[24:106])))
                f = C.decode_soft_c(L, L=10)
                decs.append(int(f.ok and f.hex[:15] == "CE013E96B187850"))
                seg = L[24:106]
                den = float(np.linalg.norm(seg))
                zs.append(float(np.dot(seg, s82) / den) if den > 0 else 0.0)
                margins.append(float(np.mean(seg * s82)))
            row[mname] = {
                "ber": round(float(np.mean(bers)), 4),
                "decode_pct": round(100.0 * float(np.mean(decs)), 1),
                "match_z": round(float(np.mean(zs)), 2),
                "llr_margin": round(float(np.mean(margins)), 2),
            }
        t2c.append(row)
    return t2b, t2c


# ---------- 2D: SGB Acquisition Baseline Masking & Demod Soft-DD ----------

def run_test_2d(y_quiet: np.ndarray, rng: np.random.Generator):
    # Part 1: SGB PMF-FFT acquisition baseline masking (mirrors src/sgb_rx.c:104-239)
    # Build 25-segment replicas at fs = F1/2 = 62.5 kS/s
    fs_a = F1 / 2.0
    ntaps = 63
    h = dsp.fir_lowpass(ntaps, 0.45 * fs_a, F1, 8.0) if hasattr(dsp, "fir_lowpass") else None
    from scipy.signal import firwin, lfilter
    h = firwin(ntaps, 0.45 * fs_a / (F1 / 2.0), window=("kaiser", 8.0)).astype(np.float32)

    def decimate2(x):
        xf = np.convolve(x, h, mode="same")
        return xf[::2].astype(np.complex64)

    TC = 1.0 / sgb.CHIP_RATE
    NSEG = 25
    TN = 4096
    seg_T = sgb.CHIPS_PER_BIT * TC
    S_len = seg_T * fs_a
    Ls = int(math.ceil(S_len)) + 2
    T = TN - Ls + 1
    o = [int(math.floor(j * S_len)) for j in range(NSEG)]
    ci, cq = sgb.chips_pm("normal")
    # Precompute conjugate spectra S (NSEG, TN)
    S_spec = np.zeros((NSEG, TN), dtype=np.complex64)
    for j in range(NSEG):
        g = np.zeros(TN, dtype=np.complex64)
        lo_c = j * sgb.CHIPS_PER_BIT
        hi_c = lo_c + sgb.CHIPS_PER_BIT
        for m in range(Ls):
            t = (o[j] + m) / fs_a
            ki = int(t / TC)
            kq = int(math.floor(t / TC - 0.5))
            re = ci[ki] if lo_c <= ki < hi_c else 0.0
            im = cq[kq] if lo_c <= kq < hi_c else 0.0
            g[m] = re + 1j * im
        S_spec[j] = np.conj(np.fft.fft(g))
    # 32-pt DFT twiddles
    MDFT = 32
    tw = np.exp(-1j * 2.0 * np.pi * np.arange(MDFT)[:, None] * np.arange(NSEG)[None, :] / MDFT)

    def pmf_bin_score(xd, nlag, sh=0, baseline_mode="mean"):
        """Compute (z_peak, p_peak, baseline) for one frequency bin shift sh."""
        fres = fs_a / TN
        fb = sh * fres
        corr = np.exp(-1j * 2.0 * np.pi * fb * np.array(o) / fs_a).astype(np.complex64)
        ntiles = (nlag + T - 1) // T
        best_p = 0.0
        nc_all = []
        for ti in range(ntiles):
            L0 = ti * T
            nt = min(T, nlag - L0)
            Zt = np.empty((NSEG, nt), dtype=np.complex64)
            Nc = np.zeros(nt, dtype=np.float64)
            for j in range(NSEG):
                s0 = L0 + o[j]
                seg = np.zeros(TN, dtype=np.complex64)
                avail = min(TN, len(xd) - s0)
                if avail > 0:
                    seg[:avail] = xd[s0:s0 + avail]
                Xj = np.fft.fft(seg)
                if sh != 0:
                    Xj = np.roll(Xj, -sh)
                z = np.fft.ifft(Xj * S_spec[j])[:nt]
                Zt[j] = z * corr[j]
                Nc += (z.real * z.real + z.imag * z.imag)
            nc_all.append(Nc)
            # Pick top 2 lags >= 3 apart
            picks = []
            order = np.argsort(-Nc)
            for l in order:
                if all(abs(int(l) - p0) >= 3 for p0 in picks):
                    picks.append(int(l))
                    if len(picks) == 2:
                        break
            for l in picks:
                y_dft = tw @ Zt[:, l]
                p = float(np.max(y_dft.real * y_dft.real + y_dft.imag * y_dft.imag))
                if p > best_p:
                    best_p = p
        nc_cat = np.concatenate(nc_all)
        if baseline_mode == "mean":
            base = float(np.mean(nc_cat))
        elif baseline_mode == "masked_median":
            # Exclude zero/dropout lags (< 1% of median) and use chi2_50 median / 0.98670
            # (or 2-pass trimmed mean excluding > 2.0 * median, which rejects strong bursts & spikes!)
            med0 = float(np.median(nc_cat))
            nz = nc_cat[nc_cat > 0.05 * med0]
            if len(nz) < 16:
                nz = nc_cat
            med = float(np.median(nz))
            # Exact chi2_50: median/mean = 49.335/50 = 0.98670; trimming > 2.0*med keeps >99.99% of pure noise!
            clean = nz[nz <= 2.0 * med]
            base = float(np.mean(clean)) if len(clean) >= 16 else (med / 0.98670)
        else:
            raise ValueError(baseline_mode)
        return best_p / max(base, 1e-30), best_p, base

    # Measure SGB acq null distribution across 60 coarse bins on 1.9 s quiet noise
    y_19 = y_quiet[:int(3.1 * F1)].copy()
    xd_q = decimate2(y_19)
    nlag = int(1.9 * fs_a)
    n0_1 = dsp.noise_psd(y_19, F1, -40e3, 40e3)

    # Create a valid SGB codeword
    mids = sorted(C.C_MIDS)
    info = list(rng.integers(0, 2, 202))
    info[30:40] = [int(c) for c in format(int(rng.choice(mids)), "010b")]
    cw = sgb.encode(info)

    # Pre-generate identical paired waveforms for SGB acq masking test (clean + broadband impulse RFI)
    cn0_w = 24.77 - 1.0
    amp_w = math.sqrt((10.0 ** (cn0_w / 10.0)) * n0_1)
    amp_rfi = math.sqrt((10.0 ** (55.0 / 10.0)) * n0_1)  # strong 20 ms impulsive RFI burst
    sgb_acq_trials = []
    for tr in range(12):
        f_off = 20 * (fs_a / TN) + float(rng.uniform(-40, 40))
        s_w = sgb_rx.baseband(cw, F1, f_off=f_off, phase0=float(rng.uniform(0, 6.28)), fdot=float(rng.uniform(-3, 3)))
        yw = y_19.copy()
        i0 = int((0.2 + 0.08 * tr) * F1)
        yw[i0:i0 + len(s_w)] += (amp_w * s_w).astype(np.complex64)
        yi = yw.copy()
        ir = int(1.6 * F1)
        rlen = int(0.02 * F1)
        yi[ir:ir + rlen] += (amp_rfi * (rng.standard_normal(rlen) + 1j * rng.standard_normal(rlen))).astype(np.complex64)
        sgb_acq_trials.append((decimate2(yw), decimate2(yi)))

    y_gap = y_19.copy()
    y_gap[int(0.6 * F1):int(0.9 * F1)] = 0
    xd_gap = decimate2(y_gap)

    acq_res = {}
    for bmode in ("mean", "masked_median"):
        null_zs = [pmf_bin_score(xd_q, nlag, sh=10 * b, baseline_mode=bmode)[0] for b in range(-30, 31)]
        thr_null_max = float(np.max(null_zs))
        thr_p95 = float(np.percentile(null_zs, 95))

        gap_zs = [pmf_bin_score(xd_gap, nlag, sh=10 * b, baseline_mode=bmode)[0] for b in range(-15, 16)]
        gap_bias = float(np.median(gap_zs) / np.median(null_zs))

        z_clean_l, z_interf_l = [], []
        for xdc, xdi in sgb_acq_trials:
            z_clean_l.append(pmf_bin_score(xdc, nlag, sh=20, baseline_mode=bmode)[0])
            z_interf_l.append(pmf_bin_score(xdi, nlag, sh=20, baseline_mode=bmode)[0])

        acq_res[bmode] = {
            "null_max_z": round(thr_null_max, 2),
            "null_p95_z": round(thr_p95, 2),
            "gap10pct_z_inflation_ratio": round(gap_bias, 3),
            "gap10pct_max_z": round(float(np.max(gap_zs)), 2),
            "weak_z_clean_med": round(float(np.median(z_clean_l)), 2),
            "weak_z_with_rfi_med": round(float(np.median(z_interf_l)), 2),
            "rfi_z_loss_pct": round(100.0 * (1.0 - float(np.median(z_interf_l)) / max(float(np.median(z_clean_l)), 1e-9)), 1),
        }

    # Part 2: SGB demodulator hard-DD vs soft-DD phase smoothing (mirrors src/sgb_rx.c:380-412)
    def sgb_demod_dd_test(x, fs, t0, f_est, mode_dd="hard_31"):
        # Compute per-bit zi, zq (exact port of sgb_rx.py / src/sgb_rx.c:340-412)
        nchips = sgb.BITS_PER_CH * sgb.CHIPS_PER_BIT
        xm = x * np.exp(-2j * np.pi * f_est * (np.arange(len(x)) / fs))
        a = sgb_rx.chip_integrals(xm, fs, t0, nchips, 0.0)
        b = sgb_rx.chip_integrals(xm, fs, t0, nchips, 0.5)
        zi = (a * ci).reshape(sgb.BITS_PER_CH, sgb.CHIPS_PER_BIT).sum(1)
        zq = (-1j * b * cq).reshape(sgb.BITS_PER_CH, sgb.CHIPS_PER_BIT).sum(1)
        tb = (np.arange(sgb.BITS_PER_CH) + 0.5) * sgb.CHIPS_PER_BIT * TC
        tb = tb - tb.mean()
        w = zi * zi + zq * zq
        # Coarse grid (same as src/sgb_rx.c:362-370)
        dfs = np.arange(-3.0, 3.001, 0.1)
        fds = np.arange(-10.0, 10.001, 0.25)
        # Vectorized grid search
        th_f = 2 * np.pi * dfs[:, None] * tb[None, :]                 # (Df, 150)
        th_d = 2 * np.pi * 0.5 * fds[:, None] * (tb * tb)[None, :]    # (Fd, 150)
        W_f = w[None, :] * np.exp(-2j * th_f)                         # (Df, 150)
        scores = np.abs(W_f @ np.exp(-2j * th_d).T)                   # (Df, Fd)
        idf, ifd = np.unravel_index(int(np.argmax(scores)), scores.shape)
        bdf, bfd = float(dfs[idf]), float(fds[ifd])
        theta = 2 * np.pi * (bdf * tb + 0.5 * bfd * tb * tb)
        phi0 = float(np.angle(np.sum((zi[:25] + zq[:25]) * np.exp(-1j * theta[:25]))))
        phase = phi0 + theta

        if mode_dd != "no_dd":
            win = 51 if "51" in mode_dd else 31
            soft = mode_dd.startswith("soft")
            for _ in range(3):
                rot = np.exp(-1j * phase)
                ai, aq = zi * rot, zq * rot
                if soft:
                    sig2_e = float(np.mean(ai[25:].imag ** 2 + aq[25:].imag ** 2))
                    mu_e = float(np.mean(np.abs(ai[25:].real) + np.abs(aq[25:].real))) * 0.5
                    si = np.tanh(np.clip(mu_e * ai.real / max(sig2_e, 1e-12), -6.0, 6.0))
                    sq = np.tanh(np.clip(mu_e * aq.real / max(sig2_e, 1e-12), -6.0, 6.0))
                    si[:25] = 1.0; sq[:25] = 1.0
                else:
                    si = np.where(ai.real >= 0, 1.0, -1.0)
                    sq = np.where(aq.real >= 0, 1.0, -1.0)
                    si[:25] = 1.0; sq[:25] = 1.0
                res = (zi * si + zq * sq) * np.exp(-1j * (phi0 + theta))
                sm = ndimage.uniform_filter1d(res.real, win, mode="nearest") + 1j * ndimage.uniform_filter1d(res.imag, win, mode="nearest")
                phase = phi0 + theta + np.angle(sm)

        rot = np.exp(-1j * phase)
        a1, b1 = zi * rot, zq * rot
        ri, rq = a1.real, b1.real
        sig2 = float(np.mean(np.concatenate([a1[25:].imag ** 2, b1[25:].imag ** 2])))
        mu = float(np.mean(np.concatenate([np.abs(ri[25:]), np.abs(rq[25:])])))
        llr = np.empty(250, dtype=np.float64)
        llr[0::2] = -2.0 * mu * ri[25:] / max(sig2, 1e-12)
        llr[1::2] = -2.0 * mu * rq[25:] / max(sig2, 1e-12)
        return llr

    sgb_demod_rows = []
    cw_arr = np.array(cw, dtype=np.int64)
    s250 = 2.0 * cw_arr - 1.0
    for eb in (3.0, 1.5, 0.5, -0.5, -1.5):
        cn0 = eb + 10.0 * math.log10(300.0)
        amp = math.sqrt((10.0 ** (cn0 / 10.0)) * n0_1)
        # Generate 20 noisy SGB bursts in real quiet-band noise
        waves = []
        for tr in range(20):
            i_off = int(rng.uniform(0.05, len(y_quiet) / F1 - 1.3) * F1)
            seg = y_quiet[i_off:i_off + int(1.25 * F1)].copy()
            f_true = float(rng.uniform(-2000, 2000))
            fdot = float(rng.uniform(-6.0, 6.0))
            t0 = 0.1
            s_w = sgb_rx.baseband(cw, F1, f_off=f_true, phase0=float(rng.uniform(0, 6.28)), fdot=fdot)
            i0 = int(t0 * F1)
            seg[i0:i0 + len(s_w)] += (amp * s_w).astype(np.complex64)
            # Small residual frequency error (~1 Hz) as left by preamble stage
            waves.append((seg, t0, f_true + float(rng.uniform(-1.0, 1.0))))

        row = {"ebn0_db": eb}
        for mdd in ("hard_31", "soft_31", "soft_51", "no_dd"):
            bers, h_ok, c_ok, margins = [], [], [], []
            for seg, t0, f_est in waves:
                llr = sgb_demod_dd_test(seg, F1, t0, f_est, mode_dd=mdd)
                hard = (llr > 0).astype(np.int64)
                bers.append(float(np.mean(hard != cw_arr)))
                margins.append(float(np.mean(llr * s250)))
                dec, nerr = sgb.bm_decode(hard.tolist())
                ok_h = (dec is not None and dec == cw)
                h_ok.append(int(ok_h))
                if ok_h:
                    c_ok.append(1)
                else:
                    dec2, fl2, _ = sgb.chase(llr, L=8)
                    c_ok.append(int(dec2 is not None and dec2 == cw))
            row[mdd] = {
                "ber": round(float(np.mean(bers)), 4),
                "hard_pct": round(100.0 * float(np.mean(h_ok)), 1),
                "chase8_pct": round(100.0 * float(np.mean(c_ok)), 1),
                "llr_margin": round(float(np.mean(margins)), 2),
            }
        sgb_demod_rows.append(row)

    return {"acq_masking": acq_res, "demod_dd_sweep": sgb_demod_rows}


def print_report(res: dict):
    print("=" * 84)
    print("PRIORITY 2: NOISE-FLOOR MASKING & CARRIER DRIFT / PHASE SMOOTHING EVALUATION")
    print("=" * 84)

    print("\n[2A] FGB 131 ms DETECTOR BASELINE MASKING (matched empirical FA)")
    print(f"    {'mode':15s} | {'thrFA1':>6s} | {'gapBias':>7s} {'gapFA13':>7s} {'gapFAm':>6s} | {'clean%':>6s} {'crowd%':>6s} {'loss_dB':>7s}")
    print("    " + "-" * 74)
    for m, v in res["test_2a_fgb_detect"].items():
        print(f"    {m:15s} | {v['thr_fa1_db']:6.2f} | {v['gap5pct_noise_bias_db']:+7.3f} "
              f"{v['gap5pct_fa_at_13db']:7d} {v['gap5pct_fa_at_matched']:6d} | "
              f"{v['weak_det_clean_pct']:5.1f}% {v['weak_det_crowded_pct']:5.1f}% {v['crowded_snr_loss_db']:+7.2f}")

    print("\n[2B] FGB DEMODULATOR PRE-CW NOISE ESTIMATE sig2 (true Eb/N0 = +1.0 dB)")
    print(f"    {'scenario':18s} {'mode':10s} | {'ebn0_med':>8s} {'iqr':>5s} {'sync':>5s} {'llr_mrg':>7s} {'acc%':>6s}")
    print("    " + "-" * 68)
    for sc, d in res["test_2b_fgb_sig2"].items():
        for m, v in d.items():
            print(f"    {sc:18s} {m:10s} | {v['ebn0_med']:+8.2f} {v['ebn0_iqr']:5.2f} "
                  f"{v['sync_med']:5.2f} {v['llr_margin_med']:7.2f} {v['accept_pct']:5.1f}%")

    print("\n[2C] FGB PHASE SMOOTHING & DRIFT SWEEP (real quiet-band noise, 36 trials/pt)")
    modes = ("hard_30_fd12", "soft_30_fd12", "soft_60_fd12", "soft_30_fd6", "carrier_only")
    print(f"    {'Eb/N0':>6s} | " + " | ".join(f"{m:^17s}" for m in modes))
    print(f"    {'':6s} | " + " | ".join(f"{'BER  dec%   z':^17s}" for _ in modes))
    print("    " + "-" * 102)
    for r in res["test_2c_fgb_dd"]:
        parts = []
        for m in modes:
            v = r[m]
            parts.append(f"{v['ber']:.3f} {v['decode_pct']:4.0f}% {v['match_z']:4.2f}")
        print(f"    {r['ebn0_db']:+5.1f}dB | " + " | ".join(parts))

    print("\n[2D-1] SGB PMF-FFT ACQUISITION BASELINE MASKING (61 bins, 1.9 s window)")
    print(f"    {'mode':15s} | {'nullMax':>7s} {'nullP95':>7s} | {'gapInfl':>7s} {'gapMax':>6s} | {'zClean':>6s} {'zRFI':>6s} {'rfiLoss':>7s}")
    print("    " + "-" * 74)
    for m, v in res["test_2d_sgb"]["acq_masking"].items():
        print(f"    {m:15s} | {v['null_max_z']:7.2f} {v['null_p95_z']:7.2f} | "
              f"{v['gap10pct_z_inflation_ratio']:7.3f} {v['gap10pct_max_z']:6.2f} | "
              f"{v['weak_z_clean_med']:6.2f} {v['weak_z_with_rfi_med']:6.2f} {v['rfi_z_loss_pct']:6.1f}%")

    print("\n[2D-2] SGB DEMODULATOR PHASE SMOOTHING SWEEP (20 trials/pt, fdot in [-6, +6] Hz/s)")
    smodes = ("hard_31", "soft_31", "soft_51", "no_dd")
    print(f"    {'Eb/N0':>6s} | " + " | ".join(f"{m:^21s}" for m in smodes))
    print(f"    {'':6s} | " + " | ".join(f"{'BER  hard% ch8%  mrg':^21s}" for _ in smodes))
    print("    " + "-" * 100)
    for r in res["test_2d_sgb"]["demod_dd_sweep"]:
        parts = []
        for m in smodes:
            v = r[m]
            parts.append(f"{v['ber']:.3f} {v['hard_pct']:4.0f}% {v['chase8_pct']:4.0f}% {v['llr_margin']:4.1f}")
        print(f"    {r['ebn0_db']:+5.1f}dB | " + " | ".join(parts))


def main():
    ap = argparse.ArgumentParser(description="Priority 2: noise floor & carrier drift benchmark")
    ap.add_argument("--iq", default=str(REPO / "data" / "g16.cs16"))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out-json", default="")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    y_quiet = load_quiet_band(a.iq)
    res_2a = run_test_2a(y_quiet, rng)
    res_2b, res_2c = run_test_2b_and_2c(y_quiet, rng)
    res_2d = run_test_2d(y_quiet, rng)

    res = {
        "test_2a_fgb_detect": res_2a,
        "test_2b_fgb_sig2": res_2b,
        "test_2c_fgb_dd": res_2c,
        "test_2d_sgb": res_2d,
    }
    print_report(res)
    if a.out_json:
        with open(a.out_json, "w") as fh:
            json.dump(res, fh, indent=2)
        print(f"\nWrote JSON report to {a.out_json}")


if __name__ == "__main__":
    main()
