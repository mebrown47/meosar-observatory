#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Priority 1: Offline calibration harness for FGB repeat & match combining against decoys.

Reproduces src/fgb_repeat.c and src/fgb.c bit-for-bit with configurable thresholds, then measures:
  1. Baseline breakdown & C-parity check on real gap-free LLR captures (standalone, relay_combined,
     fgb_match, fgb_repeat) and empirical Eb/N0 gain.
  2. fgb_match decoy & null controls:
       - Wrong-beacon valid BCH-1 decoy codewords (matched known-table size, multi-seed)
       - Close sibling-beacon decoys (7-12 bits from confirmed beacons, testing lodds_vs_known)
       - Real quiet-band L-band noise candidates (demodulated from data/g16.cs16 --bands quiet)
     Sweeps (Z_KNOWN, LODDS_MIN, match_sync_min) to produce matched-FA ROC/yield tables.
  3. fgb_repeat decoy & null controls + Eb/N0 sensitivity ladder:
       - Off-cadence / time-shifted real unmatched candidates
       - Real quiet-band L-band noise pool
       - Calibrated synthetic Eb/N0 ladder (+2 to -5 dB) + 7-bit-apart sibling families
     Sweeps (Z_PAIR, Z_LINK, Z_MEMBER, LODDS_MIN, rep_sync_min).
  4. Physical consistency cross-check using observatory/satattr.py (SGP4 Doppler/delay) and
     cadence/frequency continuity on real archive & observatory SQLite records.

Usage:
    python3 proto/calib_fgb_repeat.py \\
        --llr-input ~/Downloads/meosar-rtl-20261125-021843Z.zip \\
        --iq data/g16.cs16 \\
        --db ~/meta-observatory/snapshots/meosar.db \\
        --tle-dir proto/tle \\
        --out-json /tmp/p1_calib.json
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import math
import os
import sqlite3
import subprocess
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "proto"))
sys.path.insert(0, str(REPO / "observatory"))

import fgb  # noqa: E402
import satattr as SA  # noqa: E402

SEG0 = 24
SEGN = 82
FGB_BITS = 144
SAME_BURST_S = 1.5
KNOWN_FORGET_S = 86400.0
MAX_KNOWN = 2048
MAX_WEAK = 1024
MAX_POOL = 4096
FGB_REP_MAXMEM = 16


# ---------- Exact C-equivalent FGB soft decoder (mirrors src/fgb.c) ----------

# Load exact ITU MIDs from src/mids.c so we match the C receiver identically
def _load_c_mids() -> set[int]:
    p = REPO / "src" / "mids.c"
    if p.is_file():
        import re
        txt = p.read_text()
        body = txt[txt.index("{"):txt.index("};")]
        return {int(x) for x in re.findall(r"\d+", body)}
    return set(fgb.MIDS)


C_MIDS = _load_c_mids()


@dataclass
class CFrame:
    ok: bool = False
    long_frame: bool = False
    selftest: bool = False
    bits: list[int] = field(default_factory=list)
    nbits: int = 0
    bch1_cost: float = float("inf")
    bch1_flips: int = -1
    bch2_cost: float = 0.0
    bch2_flips: int = 0
    pdf2: int = 0   # 0 none, 1 ok, 2 doubtful
    reasons: str = ""

    @property
    def hex(self) -> str:
        return fgb.frame_hex(self.bits[:self.nbits]) if self.nbits else ""


def decode_soft_c(llr: np.ndarray, L: int = 10) -> CFrame:
    """Bit-for-bit port of fgb_decode_soft() in src/fgb.c."""
    f = CFrame()
    hard = (llr > 0).astype(np.int64)
    dn = int(np.sum(hard[15:24] != np.array(fgb.SYNC_NORMAL)))
    ds = int(np.sum(hard[15:24] != np.array(fgb.SYNC_SELFTEST)))
    f.selftest = ds < dn
    dmin = min(dn, ds)
    c1, cost1, fl1, _ = fgb.BCH1.chase(llr[24:106], L=L)
    reasons = []
    if c1 is not None:
        f.bch1_cost, f.bch1_flips = cost1, fl1
    if dmin > 2 or (dmin == 2 and not (c1 is not None and fl1 <= 3)):
        reasons.append(f"sync errors {dmin}")
    if c1 is None:
        reasons.append("bch1 no codeword")
        f.reasons = "; ".join(reasons)
        return f
    bits = hard[:24].tolist() + list(c1)
    f.long_frame = bool(c1[0])
    if f.long_frame:
        f.nbits = 144
        if fgb.is_orbitography(bits):
            bits += hard[106:144].tolist()
        else:
            c2, cost2, fl2, _ = fgb.BCH2.chase(llr[106:144], L=min(L, 8))
            if c2 is not None:
                bits += list(c2)
                f.bch2_cost, f.bch2_flips = cost2, fl2
                f.pdf2 = 1 if fl2 <= 2 else 2
            else:
                bits += hard[106:144].tolist()
                f.bch2_flips = -1
                f.bch2_cost = 0.0
                f.pdf2 = 2
    else:
        f.nbits = 112
        bits += hard[106:112].tolist()
    f.bits = bits
    mid = fgb.country(bits)
    if mid not in C_MIDS:
        reasons.append(f"country {mid} not assigned")
    f.reasons = "; ".join(reasons)
    f.ok = (len(reasons) == 0)
    return f


def hex_to_codeword_pm1(hexs: str) -> np.ndarray:
    """Convert payload hex (bits 25..) to +-1 array of length 82 (bits 24..105 0-based)."""
    v = bin(int(hexs, 16))[2:].zfill(len(hexs) * 4)
    return np.array([1.0 if c == "1" else -1.0 for c in v[:SEGN]], dtype=np.float64)


# ---------- Exact configurable port of src/fgb_repeat.c ----------

@dataclass
class RepeatParams:
    window_s: float = 1200.0
    L: int = 10
    z_known: float = 6.0
    z_pair: float = 5.0
    z_link: float = 4.0
    z_member: float = 3.0
    lodds_min: float = 6.9
    llr_clip: float = 6.0
    match_sync_min: float = -1e9   # src/fgb_repeat.c currently has no sync gate on fgb_match
    rep_sync_min: float = 0.8
    cadence_gate: bool = False     # experimental: require pair dt near k*50 s (+-5 s) or within +-2.5*sqrt(k)
    cadence_tol_s: float = 4.0
    homogeneity_guard: bool = True # mirror src/fgb_repeat.c CONF_EXC7_MAX / CONF_RAT7_MAX guard
    conf_exc7_max: float = 26.0
    conf_rat7_max: float = 0.34


@dataclass
class RecUnit:
    t_cw: float
    f_hz: float
    ebn0: float
    sync: float
    band: str
    accept: int          # 0 none, 1 weak, 2 single
    hex: str
    long_frame: bool
    llr: np.ndarray      # (144,) float64
    combined: int = 0
    relay_idx: list[int] = field(default_factory=list)
    utc: str | None = None


@dataclass
class RepOut:
    kind: int            # 1 fgb_match, 2 fgb_repeat
    bid: str
    hex: str
    long_frame: bool
    z: float
    z2: float
    lodds: float
    flips: tuple[int, int]
    bursts: int
    members: list[dict]


class FgbRepeatEngine:
    """Configurable exact port of src/fgb_repeat.c."""

    def __init__(self, params: RepeatParams | None = None):
        self.p = params or RepeatParams()
        self.known: list[dict] = []   # {id, s (82,), hex, long, t_last}
        self.weak: list[dict] = []    # {id, hex, long, t}
        self.pool: list[dict] = []    # {llr, v (82,), t_cw, f_hz, ebn0, sync, band, utc}
        self.t_now: float = 0.0

    @staticmethod
    def zscore(llr: np.ndarray, s: np.ndarray) -> float:
        seg = llr[SEG0:SEG0 + SEGN]
        den = float(np.dot(seg, seg))
        return float(np.dot(seg, s) / math.sqrt(den)) if den > 0 else 0.0

    def lodds_vs_known(self, llr: np.ndarray, s: np.ndarray) -> float:
        if not self.known:
            return 1e9
        clip = self.p.llr_clip
        seg = np.clip(llr[SEG0:SEG0 + SEGN], -clip, clip)
        worst = 1e9
        for k in self.known:
            diff = (k["s"] != s)
            if np.any(diff):
                lo = float(np.sum(seg[diff] * s[diff]))
                if lo < worst:
                    worst = lo
        return worst

    def known_add(self, hexs: str, long_frame: bool, t: float, s_override: np.ndarray | None = None):
        bid = hexs[:15]
        s = s_override if s_override is not None else hex_to_codeword_pm1(hexs)
        for k in self.known:
            if k["id"] == bid:
                k["hex"] = hexs
                k["long"] = long_frame
                k["s"] = s
                k["t_last"] = t
                return
        entry = {"id": bid, "hex": hexs, "long": long_frame, "s": s, "t_last": t}
        if len(self.known) >= MAX_KNOWN:
            oldest = min(range(len(self.known)), key=lambda i: self.known[i]["t_last"])
            self.known[oldest] = entry
        else:
            self.known.append(entry)

    def weak_add(self, hexs: str, long_frame: bool, t: float):
        bid = hexs[:15]
        for i, w in enumerate(self.weak):
            if w["id"] != bid:
                continue
            if abs(t - w["t"]) > SAME_BURST_S:
                self.known_add(hexs, long_frame, t)
                self.weak[i] = self.weak[-1]
                self.weak.pop()
            return
        if len(self.weak) >= MAX_WEAK:
            self.weak.pop(0)
        self.weak.append({"id": bid, "hex": hexs, "long": long_frame, "t": t})

    def prune(self):
        self.pool = [u for u in self.pool if self.t_now - u["t_cw"] <= self.p.window_s]
        self.weak = [w for w in self.weak if self.t_now - w["t"] <= self.p.window_s]
        self.known = [k for k in self.known if self.t_now - k["t_last"] <= KNOWN_FORGET_S]

    @staticmethod
    def pair_z(a: dict, b: dict) -> float:
        return float(np.dot(a["v"], b["v"])) * math.sqrt(SEGN)

    def _cadence_ok(self, dt: float) -> bool:
        if not self.p.cadence_gate:
            return True
        dt = abs(dt)
        if dt <= SAME_BURST_S:
            return False
        k = max(1, round(dt / 50.0))
        # C/S T.001 jitter is +-2.5 s per repeat; allow tol * sqrt(k) capped at 12 s
        tol = min(12.0, self.p.cadence_tol_s * math.sqrt(k))
        return abs(dt - 50.0 * k) <= tol

    def _try_cluster(self, u: dict) -> RepOut | None:
        p = self.p
        idx: list[int] = []
        strong = False
        for i, pu in enumerate(self.pool):
            if len(idx) >= FGB_REP_MAXMEM - 1:
                break
            dt = abs(pu["t_cw"] - u["t_cw"])
            if dt <= SAME_BURST_S or not self._cadence_ok(dt):
                continue
            z = self.pair_z(u, pu)
            if z >= p.z_link:
                idx.append(i)
                if z >= p.z_pair:
                    strong = True
        if not idx:
            return None
        # one level of expansion
        na = len(idx)
        for a in range(na):
            if len(idx) >= FGB_REP_MAXMEM - 1:
                break
            for i, pu in enumerate(self.pool):
                if len(idx) >= FGB_REP_MAXMEM - 1:
                    break
                if i in idx:
                    continue
                dt = abs(pu["t_cw"] - u["t_cw"])
                if dt > SAME_BURST_S and self._cadence_ok(dt) and self.pair_z(self.pool[idx[a]], pu) >= p.z_pair:
                    idx.append(i)

        cl_lodds = 0.0
        f = None
        s = None
        while True:
            if not idx or (not strong and len(idx) < 2):
                return None
            llrs = u["llr"].copy()
            for k in idx:
                llrs += self.pool[k]["llr"]
            f = decode_soft_c(llrs, L=p.L)
            if not f.ok or f.bch1_flips > 3 or f.pdf2 == 2:
                return None
            s = np.array([1.0 if b else -1.0 for b in f.bits[SEG0:SEG0 + SEGN]], dtype=np.float64)
            if self.zscore(u["llr"], s) < p.z_member or self.lodds_vs_known(u["llr"], s) < 0:
                return None
            new_idx = []
            for k in idx:
                l = self.pool[k]["llr"]
                if self.zscore(l, s) >= p.z_member and self.lodds_vs_known(l, s) >= 0:
                    new_idx.append(k)
            if len(new_idx) == len(idx):
                if p.homogeneity_guard:
                    clip = p.llr_clip
                    mat = np.vstack([self.pool[k]["llr"][SEG0:SEG0 + SEGN] for k in idx] +
                                    [u["llr"][SEG0:SEG0 + SEGN]])
                    c = np.clip(mat, -clip, clip)
                    pos = np.sum(np.maximum(0.0, c), axis=0)
                    neg = np.sum(np.maximum(0.0, -c), axis=0)
                    mn = np.minimum(pos, neg)
                    mx = np.maximum(pos, neg)
                    order = np.argsort(mn)
                    top7_idx = order[-7:]
                    top7_sum = float(np.sum(mn[top7_idx]))
                    rest_mean = float(np.mean(mn[order[:-7]]))
                    exc7 = top7_sum - 7.0 * rest_mean
                    mean_mx = float(np.mean(mx))
                    rat7 = (top7_sum / (7.0 * mean_mx)) if mean_mx > 0 else 0.0
                    if exc7 > p.conf_exc7_max and rat7 > p.conf_rat7_max:
                        u_dis = float(np.sum(np.maximum(0.0, -np.clip(u["llr"][SEG0 + top7_idx], -clip, clip) * s[top7_idx])))
                        k_dis = [float(np.sum(np.maximum(0.0, -np.clip(self.pool[k]["llr"][SEG0 + top7_idx], -clip, clip) * s[top7_idx]))) for k in idx]
                        worst = int(np.argmax(k_dis))
                        if len(idx) < 2 or u_dis > k_dis[worst]:
                            return None
                        idx.pop(worst)
                        strong = any(self.pair_z(u, self.pool[k]) >= p.z_pair for k in idx)
                        continue
                cl_lodds = self.lodds_vs_known(llrs, s)
                if cl_lodds < p.lodds_min:
                    return None
                break
            idx = new_idx
            strong = any(self.pair_z(u, self.pool[k]) >= p.z_pair for k in idx)

        all_u = [self.pool[k] for k in idx] + [u]
        tdist: list[float] = []
        members = []
        for m in all_u:
            members.append({
                "band": m["band"], "t_cw": m["t_cw"], "f_hz": m["f_hz"],
                "ebn0": m["ebn0"], "sync": m["sync"], "utc": m["utc"],
                "z": self.zscore(m["llr"], s),
                "lodds": min(self.lodds_vs_known(m["llr"], s), 999.0),
            })
            if not any(abs(t - m["t_cw"]) <= SAME_BURST_S for t in tdist):
                tdist.append(m["t_cw"])
        # remove members from pool (highest index first, swap-with-last as in C)
        for k in sorted(idx, reverse=True):
            self.pool[k] = self.pool[-1]
            self.pool.pop()
        return RepOut(
            kind=2, bid=f.hex[:15], hex=f.hex, long_frame=f.long_frame,
            z=0.0, z2=0.0, lodds=min(cl_lodds, 999.0),
            flips=(f.bch1_flips, f.bch2_flips), bursts=len(tdist), members=members,
        )

    def process_block(self, recs: list[RecUnit], allow_learn: bool = True) -> list[RepOut]:
        p = self.p
        n = len(recs)
        inside = [False] * n
        for r in recs:
            if r.combined:
                for k in r.relay_idx:
                    if 0 <= k < n:
                        inside[k] = True
        decoded = [False] * n
        for i, r in enumerate(recs):
            if r.t_cw > self.t_now:
                self.t_now = r.t_cw
            acc = r.accept
            if r.combined:
                for k in r.relay_idx:
                    if 0 <= k < n:
                        acc |= recs[k].accept
            decoded[i] = acc > 0
            if allow_learn:
                if r.accept == 2 and r.hex:
                    self.known_add(r.hex, r.long_frame, r.t_cw)
                elif r.accept == 1 and r.hex:
                    self.weak_add(r.hex, r.long_frame, r.t_cw)
        self.prune()
        out: list[RepOut] = []
        for i, r in enumerate(recs):
            if inside[i] or decoded[i]:
                continue
            # 1. Known beacon matching
            best = -1
            bz, z2, lo = -1e9, -1e9, 0.0
            if r.sync >= p.match_sync_min and self.known:
                seg = r.llr[SEG0:SEG0 + SEGN]
                den = math.sqrt(float(np.dot(seg, seg)))
                if den > 0:
                    for k, kn in enumerate(self.known):
                        z = float(np.dot(seg, kn["s"])) / den
                        if z > bz:
                            z2, bz, best = bz, z, k
                        elif z > z2:
                            z2 = z
                if best >= 0 and bz >= p.z_known:
                    lo = self.lodds_vs_known(r.llr, self.known[best]["s"])
                if bz < p.z_known or lo < p.lodds_min:
                    best = -1
            if best >= 0:
                kn = self.known[best]
                kn["t_last"] = r.t_cw
                out.append(RepOut(
                    kind=1, bid=kn["id"], hex=kn["hex"], long_frame=kn["long"],
                    z=bz, z2=(z2 if z2 > -1e8 else 0.0), lodds=min(lo, 999.0),
                    flips=(0, 0), bursts=1,
                    members=[{"band": r.band, "t_cw": r.t_cw, "f_hz": r.f_hz,
                              "ebn0": r.ebn0, "sync": r.sync, "utc": r.utc,
                              "z": bz, "lodds": min(lo, 999.0)}],
                ))
                continue
            # 2. Repeat clustering
            if r.sync < p.rep_sync_min:
                continue
            seg = r.llr[SEG0:SEG0 + SEGN]
            norm = math.sqrt(float(np.dot(seg, seg)))
            v = (seg / norm) if norm > 0 else np.zeros(SEGN, dtype=np.float64)
            u = {"llr": r.llr, "v": v, "t_cw": r.t_cw, "f_hz": r.f_hz,
                 "ebn0": r.ebn0, "sync": r.sync, "band": r.band, "utc": r.utc}
            rep = self._try_cluster(u)
            if rep is not None:
                if allow_learn:
                    self.known_add(rep.hex, rep.long_frame, r.t_cw)
                out.append(rep)
                continue
            if len(self.pool) >= MAX_POOL:
                self.pool.pop(0)
            self.pool.append(u)
        return out


# ---------- Input loading: reconstruct exact (block, band) stream from JSONL or ZIP ----------

def iter_jsonl(path: str):
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if n.endswith(".jsonl")]
            for name in sorted(names):
                with zf.open(name) as fh:
                    for line in fh:
                        if line.strip():
                            yield json.loads(line)
    else:
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def load_capture_blocks(path: str):
    """Parse a meosar-rx JSONL (or zip) into chronological (band, list[RecUnit]) blocks matching
    src/main.c's exact block/band grouping, plus the live C receiver's emitted fgb_match/fgb_repeat."""
    blocks: list[tuple[str, list[RecUnit]]] = []
    live_matches: list[dict] = []
    live_repeats: list[dict] = []
    stats: list[dict] = []

    cur_band: str | None = None
    cur_recs: list[RecUnit] = []
    cur_blk_idx: int | None = None

    def flush():
        nonlocal cur_band, cur_recs
        if cur_recs and cur_band is not None:
            blocks.append((cur_band, cur_recs))
        cur_recs = []

    acc_map = {"single": 2, "weak": 1, "": 0, None: 0}

    for r in iter_jsonl(path):
        kind = r.get("kind")
        if kind in ("start", "stat"):
            stats.append(r)
            continue
        if kind == "fgb_match":
            live_matches.append(r)
            continue
        if kind == "fgb_repeat":
            live_repeats.append(r)
            continue
        if kind == "sgb" or "t_cw" not in r:
            continue

        band = r["band"]
        blk_idx = int(r["t"] // 8.0)
        if cur_band is not None and (band != cur_band or blk_idx != cur_blk_idx):
            flush()
        cur_band = band
        cur_blk_idx = blk_idx

        if r.get("combined"):
            # Reconstruct combined LLR & relay_idx from preceding individual records in cur_recs
            rel_idx = []
            sum_llr = np.zeros(FGB_BITS, dtype=np.float64)
            for q in r.get("relays", []):
                qf = q["f_hz"]
                qt = r["t_cw"] + q["dt_ms"] * 1e-3
                best_j, best_err = -1, 1e9
                for j, prev in enumerate(cur_recs):
                    if prev.combined or j in rel_idx:
                        continue
                    err = abs(prev.f_hz - qf) * 1e-2 + abs(prev.t_cw - qt) * 1e3
                    if abs(prev.f_hz - qf) < 1.0 and abs(prev.t_cw - qt) < 0.005 and err < best_err:
                        best_j, best_err = j, err
                if best_j >= 0:
                    rel_idx.append(best_j)
                    sum_llr += cur_recs[best_j].llr
            cur_recs.append(RecUnit(
                t_cw=r["t_cw"], f_hz=r["f_hz"], ebn0=r["ebn0"], sync=r["sync"],
                band=band, accept=acc_map[r.get("accept")], hex=r.get("hex", ""),
                long_frame=bool(r.get("long")), llr=sum_llr,
                combined=int(r["combined"]), relay_idx=rel_idx, utc=r.get("utc"),
            ))
        else:
            if "llr" not in r:
                continue
            cur_recs.append(RecUnit(
                t_cw=r["t_cw"], f_hz=r["f_hz"], ebn0=r["ebn0"], sync=r["sync"],
                band=band, accept=acc_map[r.get("accept")], hex=r.get("hex", ""),
                long_frame=bool(r.get("long")), llr=np.array(r["llr"], dtype=np.float64),
                combined=0, relay_idx=[], utc=r.get("utc"),
            ))
    flush()
    return blocks, live_matches, live_repeats, stats


def extract_quiet_noise_units(iq_path: str, thr_db: float = 10.0, bin_path: Path | None = None) -> list[RecUnit]:
    """Run compiled meosar-rx on the quiet L-band of a recording to get genuine noise-only LLR candidates."""
    rx = bin_path or (REPO / "build" / "meosar-rx")
    cmd = [str(rx), "-i", iq_path, "--no-sgb", "--bands", "quiet",
           "--thr", str(thr_db), "--no-repeat", "--no-combine"]
    if iq_path.endswith(".cs16") or iq_path.endswith(".ci16"):
        cmd += ["-F", "cs16"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    units: list[RecUnit] = []
    for line in proc.stdout.splitlines():
        if not line.startswith('{"t"'):
            continue
        r = json.loads(line)
        if "llr" not in r:
            continue
        units.append(RecUnit(
            t_cw=r["t_cw"], f_hz=r["f_hz"], ebn0=r["ebn0"], sync=r["sync"],
            band="quiet", accept=0, hex="", long_frame=False,
            llr=np.array(r["llr"], dtype=np.float64),
        ))
    return units


# ---------- Decoy codeword generators ----------

def random_valid_bch1_codeword(rng: np.random.Generator, avoid: list[np.ndarray], min_hd: int = 15) -> np.ndarray:
    mids = sorted(C_MIDS)
    while True:
        pdf1 = [int(rng.integers(0, 2))] + list(rng.integers(0, 2, 60))
        mid = int(rng.choice(mids))
        pdf1[2:12] = fgb.int_to_bits(mid, 10)
        cw = np.array(fgb.BCH1.encode(pdf1), dtype=np.int64)
        s = 2.0 * cw - 1.0
        if all(int(np.sum(s != a)) >= min_hd for a in avoid):
            return s


def make_sibling_codeword(base_s: np.ndarray, rng: np.random.Generator, hd_range=(7, 12)) -> np.ndarray | None:
    """Create a valid BCH-1 codeword at Hamming distance 7..12 from base_s (like consecutive serial beacons)."""
    base_bits = (base_s > 0).astype(np.int64)
    pdf1 = base_bits[:61].copy()
    # Perturb 1-3 bits in the serial/ID region (bits 32..60 of PDF-1) and re-encode BCH-1
    for _ in range(400):
        cand = pdf1.copy()
        nflip = int(rng.integers(1, 4))
        pos = rng.choice(np.arange(32, 61), size=nflip, replace=False)
        for p in pos:
            cand[p] ^= 1
        cw = np.array(fgb.BCH1.encode(cand.tolist()), dtype=np.int64)
        s = 2.0 * cw - 1.0
        hd = int(np.sum(s != base_s))
        if hd_range[0] <= hd <= hd_range[1]:
            return s
    return None


# ---------- Cadence / Frequency verification for real captures ----------

def build_ground_truth_tracks(blocks: list[tuple[str, list[RecUnit]]]):
    """Collect confirmed standalone/combined bursts per beacon ID (t_cw, f_hz, ebn0, band, accept)."""
    by_id: dict[str, list[dict]] = collections.defaultdict(list)
    for _, recs in blocks:
        for r in recs:
            if r.accept and r.hex:
                by_id[r.hex[:15]].append({
                    "t_cw": r.t_cw, "f_hz": r.f_hz, "ebn0": r.ebn0,
                    "band": r.band, "accept": r.accept, "combined": r.combined, "hex": r.hex,
                })
    # Keep confirmed beacons (any single, or >=2 distinct transmissions > 1.5 s apart)
    confirmed: dict[str, list[dict]] = {}
    for bid, rs in by_id.items():
        rs.sort(key=lambda x: x["t_cw"])
        bursts = []
        for x in rs:
            if not bursts or x["t_cw"] - bursts[-1]["t_cw"] > SAME_BURST_S:
                bursts.append(x)
        if any(x["accept"] == 2 for x in rs) or len(bursts) >= 2:
            confirmed[bid] = rs
    return confirmed


def check_burst_physical_consistency(bid: str, t_cw: float, f_hz: float, band: str,
                                     tracks: dict[str, list[dict]]) -> dict:
    """Check whether a candidate burst (t_cw, f_hz, band) aligns with standalone bursts of bid in
    cadence (~50 s multiples) and Doppler-tracked carrier frequency."""
    rs = tracks.get(bid, [])
    if not rs:
        return {"has_ref": False, "cadence_ok": False, "freq_ok": False, "both_ok": False,
                "min_dt": None, "cad_err_s": None, "min_df_hz": None}
    # Nearest standalone transmission in time (excluding same-burst within 1.5 s)
    dts = [abs(t_cw - x["t_cw"]) for x in rs if abs(t_cw - x["t_cw"]) > SAME_BURST_S]
    same_burst = any(abs(t_cw - x["t_cw"]) <= SAME_BURST_S for x in rs)
    if same_burst:
        cad_err = 0.0
        min_dt = 0.0
        cad_ok = True
    elif dts:
        min_dt = min(dts)
        # Evaluate cadence error relative to nearest standalone burst(s)
        best_err = 1e9
        for dt in dts:
            k = max(1, round(dt / 50.0))
            err = abs(dt - 50.0 * k) / math.sqrt(k)
            if err < best_err:
                best_err = err
        cad_err = best_err
        # FGB period is 50 +- 2.5 s (uniform); normalized err <= 3.5 s covers >99% of true repeats
        cad_ok = (cad_err <= 3.5)
    else:
        min_dt = None
        cad_err = None
        cad_ok = False

    # Frequency consistency: compare with same-band standalone bursts within +-10 min.
    # A satellite relay drifts up to ~2-5 Hz/s -> +-3000 Hz over 10 min, or another relay sits within +-6 kHz
    # (vs 120 kHz band width -> random noise has ~10% chance of landing within +-6 kHz).
    same_band = [x for x in rs if x["band"] == band]
    if same_band:
        # Closest in frequency among standalone bursts of same beacon & band
        df_same = min(abs(f_hz - x["f_hz"]) for x in same_band)
        # Tight Doppler check against standalone bursts within 120 s: allow 500 Hz (same sat) or 6000 Hz (multi-sat)
        near_t = [x for x in same_band if abs(t_cw - x["t_cw"]) <= 180.0]
        df_near = min(abs(f_hz - x["f_hz"]) for x in near_t) if near_t else df_same
        freq_ok = df_near <= 6000.0
    else:
        df_near = None
        freq_ok = False

    return {"has_ref": True, "cadence_ok": cad_ok, "freq_ok": freq_ok,
            "both_ok": cad_ok and freq_ok, "min_dt": min_dt, "cad_err_s": cad_err, "min_df_hz": df_near}


# ---------- Experiment 1: Baseline + C Parity ----------

def run_baseline_and_parity(blocks, live_matches, live_repeats, duration_s: float):
    eng = FgbRepeatEngine(RepeatParams())
    outs: list[RepOut] = []
    n_ind = n_comb = 0
    eb_std, eb_comb, eb_match, eb_rep = [], [], [], []
    std_bursts = set()
    comb_only_bursts = set()

    for _, recs in blocks:
        for r in recs:
            if r.combined:
                n_comb += 1
                if r.accept and r.hex:
                    eb_comb.append(r.ebn0)
                    bkey = (r.hex[:15], round(r.t_cw / 2.0))
                    comb_only_bursts.add(bkey)
            else:
                n_ind += 1
                if r.accept and r.hex:
                    eb_std.append(r.ebn0)
                    bkey = (r.hex[:15], round(r.t_cw / 2.0))
                    std_bursts.add(bkey)
        outs.extend(eng.process_block(recs))

    matches = [o for o in outs if o.kind == 1]
    repeats = [o for o in outs if o.kind == 2]
    for o in matches:
        eb_match.append(o.members[0]["ebn0"])
    for o in repeats:
        for m in o.members:
            eb_rep.append(m["ebn0"])

    tracks = build_ground_truth_tracks(blocks)
    m_checks = [check_burst_physical_consistency(o.bid, o.members[0]["t_cw"], o.members[0]["f_hz"],
                                                 o.members[0]["band"], tracks) for o in matches]
    m_cad = sum(1 for c in m_checks if c["cadence_ok"])
    m_freq = sum(1 for c in m_checks if c["freq_ok"])
    m_both = sum(1 for c in m_checks if c["both_ok"])

    def pcts(arr):
        if not arr:
            return {}
        a = np.array(arr)
        return {"n": len(a), "p10": round(float(np.percentile(a, 10)), 2),
                "median": round(float(np.median(a)), 2), "mean": round(float(np.mean(a)), 2)}

    return {
        "duration_min": round(duration_s / 60.0, 2),
        "candidates_individual": n_ind,
        "candidates_relay_combined": n_comb,
        "confirmed_standalone_beacons": len(tracks),
        "standalone_bursts": len(std_bursts),
        "relay_combined_only_bursts": len(comb_only_bursts - std_bursts),
        "fgb_match_python": len(matches),
        "fgb_match_live_c": len(live_matches),
        "fgb_repeat_python": len(repeats),
        "fgb_repeat_live_c": len(live_repeats),
        "fgb_repeat_new_beacons": len({o.bid for o in repeats} - set(tracks)),
        "fgb_match_physical_check": {
            "total": len(matches), "cadence_ok": m_cad, "freq_ok": m_freq, "both_ok": m_both,
        },
        "ebn0_summary": {
            "standalone_accepted": pcts(eb_std),
            "relay_combined_accepted": pcts(eb_comb),
            "fgb_match": pcts(eb_match),
            "fgb_repeat_members": pcts(eb_rep),
        },
        "known_table": eng.known,
        "tracks": tracks,
        "matches": matches,
        "repeats": repeats,
    }


# ---------- Experiment 2: fgb_match Decoy & Null Sweeps ----------

def extract_unmatched_pool_snapshot(blocks):
    """Collect the exact stream of (rec, known_snapshot_size, is_eligible) that reach fgb_match
    in chronological order using default known-table learning."""
    eng = FgbRepeatEngine(RepeatParams())
    eligible: list[tuple[RecUnit, list[dict]]] = []
    for _, recs in blocks:
        n = len(recs)
        inside = [False] * n
        for r in recs:
            if r.combined:
                for k in r.relay_idx:
                    if 0 <= k < n:
                        inside[k] = True
        decoded = [False] * n
        for i, r in enumerate(recs):
            if r.t_cw > eng.t_now:
                eng.t_now = r.t_cw
            acc = r.accept
            if r.combined:
                for k in r.relay_idx:
                    if 0 <= k < n:
                        acc |= recs[k].accept
            decoded[i] = acc > 0
            if r.accept == 2 and r.hex:
                eng.known_add(r.hex, r.long_frame, r.t_cw)
            elif r.accept == 1 and r.hex:
                eng.weak_add(r.hex, r.long_frame, r.t_cw)
        eng.prune()
        # Snapshot of known table at this block
        snap = list(eng.known)
        for i, r in enumerate(recs):
            if not inside[i] and not decoded[i]:
                eligible.append((r, snap))
    return eligible, list(eng.known)


def _eval_match_scores(units: list[RecUnit], codewords: np.ndarray, llr_clip: float = 6.0):
    """Vectorized computation of (best_idx, bz, z2, lodds) for every unit against codewords (K, 82)."""
    if not units or len(codewords) == 0:
        return np.array([]), np.array([]), np.array([]), np.array([])
    L = np.array([u.llr[SEG0:SEG0 + SEGN] for u in units], dtype=np.float64)   # (N, 82)
    norms = np.linalg.norm(L, axis=1)
    norms_safe = np.where(norms > 0, norms, 1.0)
    Z = (L @ codewords.T) / norms_safe[:, None]                               # (N, K)
    Z = np.where(norms[:, None] > 0, Z, 0.0)
    if codewords.shape[0] == 1:
        best_idx = np.zeros(len(units), dtype=np.int64)
        bz = Z[:, 0]
        z2 = np.zeros(len(units), dtype=np.float64)
        lodds = np.full(len(units), 1e9, dtype=np.float64)
        return best_idx, bz, z2, lodds
    order = np.argsort(-Z, axis=1)
    best_idx = order[:, 0]
    bz = Z[np.arange(len(units)), best_idx]
    z2 = Z[np.arange(len(units)), order[:, 1]]
    # Exact lodds_vs_known: min over all k != best of sum_{diff} clip(L) * s_best
    Lc = np.clip(L, -llr_clip, llr_clip)                                      # (N, 82)
    s_best = codewords[best_idx]                                              # (N, 82)
    # Note: for diff bits (s_k != s_best), (1 - s_k * s_best)/2 == 1, else 0.
    # So sum_{diff} Lc * s_best = 0.5 * sum_i Lc_i * (s_best_i - s_k_i)
    #                           = 0.5 * (dot(Lc, s_best) - (Lc @ codewords.T))
    dot_best = np.sum(Lc * s_best, axis=1, keepdims=True)                     # (N, 1)
    all_lo = 0.5 * (dot_best - (Lc @ codewords.T))                            # (N, K)
    # Mask self (and any identical codeword)
    same = (codewords[best_idx] @ codewords.T) == SEGN                        # (N, K)
    all_lo = np.where(same, 1e9, all_lo)
    lodds = np.min(all_lo, axis=1)
    return best_idx, bz, z2, lodds


def run_fgb_match_calibration(blocks, quiet_units: list[RecUnit], duration_s: float,
                              n_decoy_trials: int = 20, seed: int = 42):
    """Sweep fgb_match thresholds on real capture + wrong-beacon decoys + sibling decoys + quiet noise."""
    eligible, final_known = extract_unmatched_pool_snapshot(blocks)
    tracks = build_ground_truth_tracks(blocks)
    rng = np.random.default_rng(seed)

    true_S = np.array([k["s"] for k in final_known], dtype=np.float64)
    true_ids = [k["id"] for k in final_known]
    K = len(final_known)
    real_units = [u for u, _ in eligible]
    real_syncs = np.array([u.sync for u in real_units], dtype=np.float64)
    quiet_syncs = np.array([u.sync for u in quiet_units], dtype=np.float64)

    # Precompute real chronological scores (respecting causal known-table growth per block)
    # Group eligible units by exact known-table size to vectorize cleanly
    real_bz = np.zeros(len(real_units))
    real_lo = np.zeros(len(real_units))
    real_bid = [""] * len(real_units)
    for i, (u, snap) in enumerate(eligible):
        if not snap:
            continue
        S = np.array([k["s"] for k in snap], dtype=np.float64)
        bi, bz, _, lo = _eval_match_scores([u], S, llr_clip=6.0)
        real_bz[i] = bz[0]
        real_lo[i] = lo[0]
        real_bid[i] = snap[int(bi[0])]["id"]

    # Precompute physical consistency for every (i, real_bid[i])
    real_phys_both = np.zeros(len(real_units), dtype=bool)
    real_phys_cad = np.zeros(len(real_units), dtype=bool)
    real_phys_freq = np.zeros(len(real_units), dtype=bool)
    for i, u in enumerate(real_units):
        if not real_bid[i]:
            continue
        chk = check_burst_physical_consistency(real_bid[i], u.t_cw, u.f_hz, u.band, tracks)
        real_phys_both[i] = chk["both_ok"]
        real_phys_cad[i] = chk["cadence_ok"]
        real_phys_freq[i] = chk["freq_ok"]

    # Control 1: Wrong-beacon decoy tables (n_decoy_trials independent random valid BCH-1 tables of size K)
    # Scale causally: each unit i is tested against len(snap_i) decoys (or full K for conservative upper bound)
    decoy_bz_all = []
    decoy_lo_all = []
    decoy_sync_all = []
    avoid_list = [k["s"] for k in final_known]
    for _ in range(n_decoy_trials):
        dec_S = np.array([random_valid_bch1_codeword(rng, avoid_list, min_hd=15) for _ in range(K)])
        _, bz, _, lo = _eval_match_scores(real_units, dec_S, llr_clip=6.0)
        decoy_bz_all.append(bz)
        decoy_lo_all.append(lo)
        decoy_sync_all.append(real_syncs)
    dec_bz = np.concatenate(decoy_bz_all)
    dec_lo = np.concatenate(decoy_lo_all)
    dec_sync = np.concatenate(decoy_sync_all)

    # Control 2: Quiet-band L-band noise tested against real known table (+ decoy tables to boost N)
    q_bz_list, q_lo_list, q_sync_list = [], [], []
    if quiet_units:
        _, qbz, _, qlo = _eval_match_scores(quiet_units, true_S, llr_clip=6.0)
        q_bz_list.append(qbz); q_lo_list.append(qlo); q_sync_list.append(quiet_syncs)
        for _ in range(9):  # 10x tables total -> ~5,000 quiet-noise trials
            dec_S = np.array([random_valid_bch1_codeword(rng, avoid_list, min_hd=15) for _ in range(K)])
            _, qbz, _, qlo = _eval_match_scores(quiet_units, dec_S, llr_clip=6.0)
            q_bz_list.append(qbz); q_lo_list.append(qlo); q_sync_list.append(quiet_syncs)
    q_bz = np.concatenate(q_bz_list) if q_bz_list else np.array([])
    q_lo = np.concatenate(q_lo_list) if q_lo_list else np.array([])
    q_sync = np.concatenate(q_sync_list) if q_sync_list else np.array([])

    # Control 3: Sibling-decoy test! Add a synthetic 7-12 bit sibling for every real known beacon
    # and check how often a real candidate matches a FAKE sibling instead of the true beacon!
    sib_S_list = []
    for k in final_known:
        sib = make_sibling_codeword(k["s"], rng, hd_range=(7, 12))
        if sib is not None:
            sib_S_list.append(sib)
    sib_S = np.array(sib_S_list, dtype=np.float64) if sib_S_list else np.zeros((0, SEGN))
    aug_S = np.vstack([true_S, sib_S]) if len(sib_S) else true_S
    aug_bi, aug_bz, _, aug_lo = _eval_match_scores(real_units, aug_S, llr_clip=6.0)
    aug_is_fake_sib = aug_bi >= K

    # Sweep grid
    dur_10m = duration_s / 600.0
    rows = []
    for sync_min in (-1e9, 0.5, 0.8):
        for lodds_min in (0.0, 4.6, 6.9, 9.2):
            for z_min in (4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0):
                m_real = (real_bz >= z_min) & (real_lo >= lodds_min) & (real_syncs >= sync_min)
                m_dec = (dec_bz >= z_min) & (dec_lo >= lodds_min) & (dec_sync >= sync_min)
                m_q = (q_bz >= z_min) & (q_lo >= lodds_min) & (q_sync >= sync_min) if len(q_bz) else np.array([], bool)
                m_sib = aug_is_fake_sib & (aug_bz >= z_min) & (aug_lo >= lodds_min) & (real_syncs >= sync_min)

                n_real = int(np.sum(m_real))
                n_phys_both = int(np.sum(m_real & real_phys_both))
                n_phys_cad = int(np.sum(m_real & real_phys_cad))
                n_phys_freq = int(np.sum(m_real & real_phys_freq))
                dec_fa_per_10m = float(np.sum(m_dec)) / (n_decoy_trials * dur_10m)
                dec_fmr_pct = 100.0 * float(np.sum(m_dec)) / max(len(dec_bz), 1)
                q_fmr_pct = 100.0 * float(np.sum(m_q)) / max(len(q_bz), 1) if len(q_bz) else 0.0
                n_sib_err = int(np.sum(m_sib))
                eb_matched = [real_units[i].ebn0 for i in np.where(m_real)[0]]
                med_eb = round(float(np.median(eb_matched)), 2) if eb_matched else None

                rows.append({
                    "z_known": z_min, "lodds_min": lodds_min,
                    "sync_min": None if sync_min < -1e6 else sync_min,
                    "real_matches": n_real,
                    "phys_cad_ok": n_phys_cad,
                    "phys_freq_ok": n_phys_freq,
                    "phys_both_ok": n_phys_both,
                    "phys_verify_pct": round(100.0 * n_phys_both / n_real, 1) if n_real else 100.0,
                    "median_ebn0": med_eb,
                    "decoy_fa_per_10m": round(dec_fa_per_10m, 4),
                    "decoy_fmr_pct": round(dec_fmr_pct, 4),
                    "quiet_fmr_pct": round(q_fmr_pct, 4),
                    "fake_sibling_matches": n_sib_err,
                })

    return {
        "n_eligible_candidates": len(real_units),
        "known_table_size": K,
        "n_decoy_trials": n_decoy_trials,
        "n_quiet_noise_units": len(quiet_units),
        "n_fake_siblings": len(sib_S),
        "sweep": rows,
    }


# ---------- Experiment 3: fgb_repeat Off-Cadence / Noise Decoys & Controlled Eb/N0 Ladder ----------

def run_fgb_repeat_calibration(blocks, quiet_units: list[RecUnit], duration_s: float, seed: int = 101):
    """Evaluate fgb_repeat across threshold settings on:
       1. Real capture (full replay)
       2. Off-cadence / bit-permuted decoy pool (real unmatched candidates with bit-order scrambled
          per candidate + off-cadence timestamps so real repeats cannot legitimately form)
       3. Real quiet-band L-band noise pool (stretched across a 20-minute window)
       4. Controlled Eb/N0 ladder (+1 to -5 dB) with 6-burst repeats & 7-bit sibling families.
    """
    rng = np.random.default_rng(seed)

    # Build off-cadence / scrambled real candidate decoy blocks:
    # Take every unmatched real candidate (sync >= 0.8), randomly permute the 82 BCH-1 bit positions
    # independently per candidate (destroys true beacon identity while preserving real LLR amplitude
    # distribution & demodulator artifacts!), and place on off-cadence timestamps (spacing 13.7 s,
    # never near 50 s multiples).
    raw_unmatched: list[RecUnit] = []
    eng0 = FgbRepeatEngine(RepeatParams())
    for _, recs in blocks:
        n = len(recs)
        inside = [False] * n
        for r in recs:
            if r.combined:
                for k in r.relay_idx:
                    if 0 <= k < n:
                        inside[k] = True
        decoded = [False] * n
        for i, r in enumerate(recs):
            acc = r.accept
            if r.combined:
                for k in r.relay_idx:
                    if 0 <= k < n:
                        acc |= recs[k].accept
            decoded[i] = acc > 0
        for i, r in enumerate(recs):
            if not inside[i] and not decoded[i] and r.sync >= 0.5:
                raw_unmatched.append(r)

    decoy_blocks: list[tuple[str, list[RecUnit]]] = []
    t_cur = 10.0
    for trial in range(3):  # 3x real duration (~42 min of off-cadence real-LLR decoys)
        blk_recs = []
        for r in raw_unmatched:
            llr = r.llr.copy()
            # Permute BCH-1 bits independently per candidate (and random sign flip) -> pure null control
            perm = rng.permutation(SEGN)
            signs = rng.choice([-1.0, 1.0], size=SEGN)
            llr[SEG0:SEG0 + SEGN] = llr[SEG0:SEG0 + SEGN][perm] * signs
            t_cur += float(rng.uniform(2.1, 3.7))   # off-cadence spacing
            blk_recs.append(RecUnit(
                t_cw=t_cur, f_hz=r.f_hz, ebn0=r.ebn0, sync=r.sync,
                band="decoy", accept=0, hex="", long_frame=False, llr=llr,
            ))
        decoy_blocks.append(("decoy", blk_recs))
    decoy_dur_10m = (t_cur - 10.0) / 600.0

    # Quiet-band noise pool (assign timestamps spaced by 2.4 s over ~20 min)
    quiet_pool_recs = []
    for i, u in enumerate(quiet_units):
        quiet_pool_recs.append(RecUnit(
            t_cw=2.4 * (i + 1), f_hz=u.f_hz, ebn0=u.ebn0,
            sync=max(u.sync, 0.8),  # force into pool to stress-test cluster false-decode rate!
            band="quiet", accept=0, hex="", long_frame=False, llr=u.llr,
        ))
    quiet_dur_10m = max((len(quiet_pool_recs) * 2.4) / 600.0, 1e-6)

    configs = [
        ("default (5.0/4.0/3.0, lo=6.9)",       RepeatParams(z_pair=5.0, z_link=4.0, z_member=3.0, lodds_min=6.9)),
        ("tighter (5.5/4.5/3.5, lo=6.9)",       RepeatParams(z_pair=5.5, z_link=4.5, z_member=3.5, lodds_min=6.9)),
        ("looser  (4.5/3.5/3.0, lo=6.9)",       RepeatParams(z_pair=4.5, z_link=3.5, z_member=3.0, lodds_min=6.9)),
        ("very loose (4.0/3.5/2.5, lo=6.9)",    RepeatParams(z_pair=4.0, z_link=3.5, z_member=2.5, lodds_min=6.9)),
        ("default + sync>=0.5",                 RepeatParams(z_pair=5.0, z_link=4.0, z_member=3.0, lodds_min=6.9, rep_sync_min=0.5)),
        ("default + cadence gate (50s+-4s)",    RepeatParams(z_pair=5.0, z_link=4.0, z_member=3.0, lodds_min=6.9, cadence_gate=True, cadence_tol_s=4.0)),
        ("looser  + cadence gate (4.5/3.5/3.0)",RepeatParams(z_pair=4.5, z_link=3.5, z_member=3.0, lodds_min=6.9, cadence_gate=True, cadence_tol_s=4.0)),
    ]

    tracks = build_ground_truth_tracks(blocks)
    sweep_rows = []
    for name, params in configs:
        # 1) Real capture
        e_real = FgbRepeatEngine(params)
        real_reps = []
        for _, recs in blocks:
            for o in e_real.process_block(recs):
                if o.kind == 2:
                    real_reps.append(o)
        new_ids = {o.bid for o in real_reps} - set(tracks)

        # 2) Decoy scrambled-LLR pool (use a 1200s rolling window, feed in chunks of 200)
        e_dec = FgbRepeatEngine(params)
        dec_reps = 0
        for _, drecs in decoy_blocks:
            for j in range(0, len(drecs), 200):
                dec_reps += sum(1 for o in e_dec.process_block(drecs[j:j + 200], allow_learn=False) if o.kind == 2)

        # 3) Quiet-band noise pool (forced into pool)
        e_q = FgbRepeatEngine(params)
        q_reps = sum(1 for o in e_q.process_block(quiet_pool_recs, allow_learn=False) if o.kind == 2)

        sweep_rows.append({
            "config": name,
            "real_repeat_clusters": len(real_reps),
            "real_repeat_bursts": sum(o.bursts for o in real_reps),
            "real_new_beacons": len(new_ids),
            "decoy_false_clusters": dec_reps,
            "decoy_fa_per_10m": round(dec_reps / max(decoy_dur_10m, 1e-6), 4),
            "quiet_forced_false_clusters": q_reps,
            "quiet_fa_per_10m": round(q_reps / quiet_dur_10m, 4),
        })

    # Controlled Eb/N0 sensitivity ladder (standalone vs fgb_match vs fgb_repeat across +2..-5 dB)
    bits_a = np.array(fgb.build_frame("CE013E96B18785040BA88E5A4EC14D"), dtype=np.int64)
    bits_sib1 = np.array(fgb.build_frame("8C9EF9C0011A2A0D8E7A11CC54D691"), dtype=np.int64)
    bits_sib2 = np.array(fgb.build_frame("8C9EF9C0031A2A09C2EA154E4CD6D3"), dtype=np.int64)  # 7 bits away
    s_a = 2.0 * bits_a[SEG0:SEG0 + SEGN] - 1.0
    s_sib1 = 2.0 * bits_sib1[SEG0:SEG0 + SEGN] - 1.0
    s_sib2 = 2.0 * bits_sib2[SEG0:SEG0 + SEGN] - 1.0
    hex_a = fgb.frame_hex(bits_a)
    hex_sib1 = fgb.frame_hex(bits_sib1)
    hex_sib2 = fgb.frame_hex(bits_sib2)

    ladder = []
    n_trials = 50
    for eb in (2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0, -5.0):
        sig = math.sqrt(1.0 / (2.0 * (10.0 ** (eb / 10.0))))
        standalone_ok = 0
        match_ok = 0
        repeat_6b_ok = 0
        sib_right = 0
        sib_wrong = 0

        for tr in range(n_trials):
            # Test standalone & fgb_match (single burst) + fgb_repeat (up to 6 repeats at ~50s)
            e_m = FgbRepeatEngine(RepeatParams())
            e_m.known_add(hex_a, True, 0.0, s_a)
            e_r = FgbRepeatEngine(RepeatParams())
            rep_done = False
            for k in range(6):
                t = 50.0 * (k + 1) + float(rng.uniform(-2.0, 2.0))
                llr = 2.0 * ((2.0 * bits_a - 1.0) + sig * rng.standard_normal(FGB_BITS)) / (sig * sig)
                f = decode_soft_c(llr, L=10)
                if k == 0:
                    ok_s = f.ok and f.hex[:15] == hex_a[:15]
                    standalone_ok += int(ok_s)
                    # Test match if not accepted standalone
                    u = RecUnit(t_cw=t, f_hz=1544.1e6, ebn0=eb, sync=1.0, band="galileo",
                                accept=0, hex="", long_frame=True, llr=llr)
                    mo = e_m.process_block([u], allow_learn=False)
                    match_ok += int(any(o.kind == 1 and o.bid == hex_a[:15] for o in mo))
                if not rep_done:
                    u = RecUnit(t_cw=t, f_hz=1544.1e6, ebn0=eb, sync=1.0, band="galileo",
                                accept=0, hex="", long_frame=True, llr=llr)
                    ro = e_r.process_block([u], allow_learn=True)
                    if any(o.kind == 2 and o.bid == hex_a[:15] for o in ro):
                        rep_done = True
            repeat_6b_ok += int(rep_done)

            # Sibling test (both known, 7 bits apart): 2 bursts of sib1
            e_s = FgbRepeatEngine(RepeatParams())
            e_s.known_add(hex_sib1, True, 0.0, s_sib1)
            e_s.known_add(hex_sib2, True, 5.0, s_sib2)
            for k in range(2):
                llr = 2.0 * ((2.0 * bits_sib1 - 1.0) + sig * rng.standard_normal(FGB_BITS)) / (sig * sig)
                u = RecUnit(t_cw=50.0 * (k + 1), f_hz=1544.1e6, ebn0=eb, sync=1.0, band="galileo",
                            accept=0, hex="", long_frame=True, llr=llr)
                so = e_s.process_block([u], allow_learn=False)
                for o in so:
                    if o.kind == 1:
                        if o.bid == hex_sib1[:15]:
                            sib_right += 1
                        else:
                            sib_wrong += 1

        ladder.append({
            "ebn0_db": eb,
            "standalone_pct": round(100.0 * standalone_ok / n_trials, 1),
            "fgb_match_pct": round(100.0 * match_ok / n_trials, 1),
            "fgb_repeat_6burst_pct": round(100.0 * repeat_6b_ok / n_trials, 1),
            "sibling_7bit_match_right_pct": round(100.0 * sib_right / (2 * n_trials), 1),
            "sibling_7bit_match_wrong_pct": round(100.0 * sib_wrong / (2 * n_trials), 1),
        })

    return {
        "decoy_pool_size": len(raw_unmatched) * 3,
        "decoy_span_min": round(decoy_dur_10m * 10.0, 1),
        "quiet_pool_size": len(quiet_pool_recs),
        "sweep": sweep_rows,
        "ebn0_ladder": ladder,
    }


# ---------- Experiment 4: Physical Consistency Cross-Check (DB + satattr.py) ----------

def infer_station_from_sat_now(con: sqlite3.Connection) -> tuple[float, float] | None:
    """Solve station (lat, lon) to ~1 km directly from observatory DB's sat_now (subpoint + el/az)."""
    rows = con.execute("SELECT lat, lon, alt, el, az FROM sat_now WHERE el > 5").fetchall()
    if len(rows) < 4:
        return None
    sats = []
    for slat, slon, salt, el, az in rows:
        r, _, _ = SA.ecef(slat, slon, salt)
        sats.append((r, el, az))

    def err(lat, lon):
        obs = SA.ecef(lat, lon)
        s = 0.0
        for r, el, az in sats:
            _, _, el_p = SA.look(r, (0.0, 0.0, 0.0), obs)
            az_p = SA.azimuth(r, obs)
            da = ((az_p - az + 180.0) % 360.0) - 180.0
            s += (el_p - el) ** 2 + (da * math.cos(math.radians(el))) ** 2
        return s

    best = (1e18, 0.0, 0.0)
    for lat in range(-60, 75, 5):
        for lon in range(-180, 180, 5):
            e = err(lat, lon)
            if e < best[0]:
                best = (e, float(lat), float(lon))
    lat, lon = best[1], best[2]
    for step in (2.0, 0.5, 0.1, 0.02, 0.005):
        improved = True
        while improved:
            improved = False
            for dl in (-step, 0.0, step):
                for dn in (-step, 0.0, step):
                    if dl == 0.0 and dn == 0.0:
                        continue
                    e = err(lat + dl, lon + dn)
                    if e < best[0]:
                        best = (e, lat + dl, lon + dn)
                        lat, lon = best[1], best[2]
                        improved = True
    return (round(lat, 4), round(lon, 4))


def run_db_physical_audit(db_path: str, tle_dir: str):
    """Audit all match & repeat bursts in meosar.db for cadence, frequency continuity,
    repeat-only beacon validity, and SGP4 Doppler consistency via observatory/satattr.py."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    station = infer_station_from_sat_now(con)

    # 1. Load standalone reference bursts per bid (only bids that have match or repeat bursts)
    via_bids = {r[0] for r in con.execute("SELECT DISTINCT bid FROM fgb_bursts WHERE via != ''")}
    std_by_bid: dict[str, list[tuple[float, float, str]]] = collections.defaultdict(list)
    for bid, t, f_hz, band in con.execute(
            "SELECT bid, t, f_hz, band FROM fgb_bursts WHERE via = '' ORDER BY t"):
        if bid in via_bids and f_hz is not None:
            std_by_bid[bid].append((t, f_hz, band))

    # Build fast sorted time arrays per bid
    std_times = {b: np.array([x[0] for x in v]) for b, v in std_by_bid.items()}
    std_freqs = {b: np.array([x[1] for x in v]) for b, v in std_by_bid.items()}

    # Audit every match & repeat burst binned by Eb/N0
    eb_bins = [(-99, -4, "<-4 dB"), (-4, -2, "-4..-2"), (-2, 0, "-2..0"),
               (0, 2, "0..+2"), (2, 99, ">=+2 dB")]
    audit = {via: {lbl: {"n": 0, "has_std": 0, "cad_ok": 0, "freq_ok": 0, "both_ok": 0}
                   for _, _, lbl in eb_bins}
             for via in ("match", "repeat")}

    for via, bid, t, f_hz, eb, band in con.execute(
            "SELECT via, bid, t, f_hz, ebn0, band FROM fgb_bursts WHERE via IN ('match','repeat')"):
        ebv = eb if eb is not None else -99.0
        lbl = next(l for lo, hi, l in eb_bins if lo <= ebv < hi)
        st = audit[via][lbl]
        st["n"] += 1
        ts = std_times.get(bid)
        if ts is None or len(ts) == 0:
            continue
        st["has_std"] += 1
        idx = int(np.searchsorted(ts, t))
        cands = []
        for j in range(max(0, idx - 3), min(len(ts), idx + 3)):
            dt = abs(t - ts[j])
            if dt <= 600.0:
                cands.append((dt, abs(f_hz - std_freqs[bid][j]) if f_hz is not None else 1e9))
        if not cands:
            continue
        cad_ok = False
        freq_ok = False
        for dt, df in cands:
            if dt <= SAME_BURST_S:
                cad_ok = True
            else:
                k = max(1, round(dt / 50.0))
                if abs(dt - 50.0 * k) / math.sqrt(k) <= 3.5:
                    cad_ok = True
            if df <= 6000.0:
                freq_ok = True
        st["cad_ok"] += int(cad_ok)
        st["freq_ok"] += int(freq_ok)
        st["both_ok"] += int(cad_ok and freq_ok)

    # 2. Audit the repeat/match-only beacons (no standalone burst ever)
    rep_only = []
    q_ro = """
    SELECT bid, COUNT(*) AS nb, MIN(t), MAX(t), AVG(ebn0), MAX(ebn0),
           SUM(CASE WHEN via='repeat' THEN 1 ELSE 0 END),
           SUM(CASE WHEN via='match' THEN 1 ELSE 0 END)
    FROM fgb_bursts
    GROUP BY bid
    HAVING SUM(CASE WHEN via='' THEN 1 ELSE 0 END) = 0
    ORDER BY nb DESC
    """
    for bid, nb, t0, t1, eb_avg, eb_max, nr, nm in con.execute(q_ro).fetchall():
        ts = [r[0] for r in con.execute("SELECT t FROM fgb_bursts WHERE bid=? ORDER BY t", (bid,))]
        dts = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]
        cad_hits = sum(1 for dt in dts if dt > 1.5 and abs(dt - 50.0 * max(1, round(dt / 50.0))) / math.sqrt(max(1, round(dt / 50.0))) <= 3.5)
        rep_only.append({
            "bid": bid, "bursts": nb, "span_min": round((t1 - t0) / 60.0, 1),
            "eb_avg": round(eb_avg, 2) if eb_avg is not None else None,
            "eb_max": round(eb_max, 2) if eb_max is not None else None,
            "n_repeat": nr, "n_match": nm,
            "cadence_intervals_ok": f"{cad_hits}/{len(dts)}",
        })

    # 3. SGP4 Doppler consistency via observatory/satattr.py on match & repeat bursts
    #    within the TLE window (proto/tle/2026-11-18 covers Nov 15-21 nicely)
    sgp4_res = {"station_inferred": station, "available": False}
    if station is not None and SA.Satrec is not None and os.path.isdir(tle_dir):
        tles = SA.Tles(tle_dir)
        if tles.snaps:
            obs = SA.ecef(station[0], station[1])
            # Load clear standalone f0 references per bid
            refs_by_bid: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
            for bid, t, f0 in con.execute(
                    "SELECT bid, t, f0 FROM attr WHERE gen=1 AND state='clear' AND f0 IS NOT NULL ORDER BY t"):
                refs_by_bid[bid].append((t, f0))
            ref_ts = {b: np.array([x[0] for x in v]) for b, v in refs_by_bid.items()}
            ref_f0 = {b: np.array([x[1] for x in v]) for b, v in refs_by_bid.items()}

            # Query match & repeat bursts whose beacon has a frame position AND a clear f0 reference within 1 hour
            rows = con.execute("""
                SELECT b.via, b.bid, b.t, b.band, b.f_hz, b.ebn0, f.lat, f.lon
                FROM fgb_bursts b
                JOIN frames f ON f.hex = b.hex
                WHERE b.via IN ('match', 'repeat') AND f.lat IS NOT NULL AND b.f_hz IS NOT NULL
                ORDER BY b.t
            """).fetchall()

            rng = np.random.default_rng(7)
            sgp4_stats = {k: {"tested": 0, "clear_5sig": 0, "within_25hz": 0, "within_50hz": 0,
                              "residuals_hz": []}
                          for k in ("match", "repeat", "match_decoy_freq", "repeat_decoy_freq")}

            # Limit to bursts within +-4 days of TLE snapshot (2026-11-18) for accurate SGP4
            tle_t0 = tles.times[0]
            for via, bid, t, band, f_hz, eb, lat, lon in rows:
                if abs(t - tle_t0) > 4 * 86400:
                    continue
                if abs(lat - 1.0) < 1e-5 and abs(lon) < 1e-5:
                    continue
                rts = ref_ts.get(bid)
                if rts is None:
                    continue
                idx = int(np.searchsorted(rts, t))
                near = []
                for j in range(max(0, idx - 3), min(len(rts), idx + 3)):
                    if abs(t - rts[j]) <= SA.REF_S:
                        near.append(ref_f0[bid][j])
                if not near:
                    continue
                f0_ref = float(np.median(near))
                b_obs = SA.ecef(lat, lon)
                band_use = SA.band_of(band, f_hz)
                sats = tles.at(t, band_use)
                if not sats:
                    continue

                # Compute predicted rx freq for every visible satellite in this band
                pred_f = []
                f_dn = SA.T_XLATE[band_use] + SA.F_NOM[1]
                for _, _, sat in sats:
                    st = SA.sat_state(sat, t)
                    if not st:
                        continue
                    r, v = st
                    _, rr_st, el_st = SA.look(r, v, obs)
                    if el_st < SA.MIN_EL:
                        continue
                    _, rr_bc, el_bc = SA.look(r, v, b_obs)
                    if el_bc < 0.0:
                        continue
                    f_pred = f0_ref + SA.T_XLATE[band_use] - SA.F_NOM[1] * rr_bc / SA.C - f_dn * rr_st / SA.C
                    pred_f.append(f_pred)
                if not pred_f:
                    continue

                pred_arr = np.array(pred_f)
                # Real burst residual
                res_real = float(np.min(np.abs(f_hz - pred_arr)))
                st_r = sgp4_stats[via]
                st_r["tested"] += 1
                st_r["residuals_hz"].append(res_real)
                st_r["clear_5sig"] += int(res_real <= 3.0 * SA.SIG_REF[1])   # <= 15 Hz (3 sigma)
                st_r["within_25hz"] += int(res_real <= 25.0)
                st_r["within_50hz"] += int(res_real <= 50.0)

                # Decoy control: uniform random frequency inside the same 120 kHz band
                lo_f = 1544.04e6 if band_use == "galileo" else 1544.84e6
                f_dec = float(rng.uniform(lo_f, lo_f + 120e3))
                res_dec = float(np.min(np.abs(f_dec - pred_arr)))
                st_d = sgp4_stats[via + "_decoy_freq"]
                st_d["tested"] += 1
                st_d["residuals_hz"].append(res_dec)
                st_d["clear_5sig"] += int(res_dec <= 3.0 * SA.SIG_REF[1])
                st_d["within_25hz"] += int(res_dec <= 25.0)
                st_d["within_50hz"] += int(res_dec <= 50.0)

            summary = {}
            for k, v in sgp4_stats.items():
                n = v["tested"]
                arr = np.array(v["residuals_hz"]) if n else np.array([])
                summary[k] = {
                    "tested": n,
                    "pct_within_15hz": round(100.0 * v["clear_5sig"] / n, 1) if n else 0.0,
                    "pct_within_25hz": round(100.0 * v["within_25hz"] / n, 1) if n else 0.0,
                    "pct_within_50hz": round(100.0 * v["within_50hz"] / n, 1) if n else 0.0,
                    "median_res_hz": round(float(np.median(arr)), 2) if n else None,
                    "p90_res_hz": round(float(np.percentile(arr, 90)), 2) if n else None,
                }
            sgp4_res = {"station_inferred": station, "available": True, "summary": summary}

    con.close()
    return {
        "ebn0_audit": audit,
        "repeat_match_only_beacons_count": len(rep_only),
        "repeat_match_only_beacons_top15": rep_only[:15],
        "sgp4_doppler_check": sgp4_res,
    }


# ---------- Pretty printing ----------

def print_report(res: dict):
    b = res["baseline"]
    print("=" * 84)
    print("PRIORITY 1: FGB REPEAT & MATCH COMBINING CALIBRATION AGAINST DECOYS")
    print("=" * 84)
    print(f"\n[1] BASELINE & C-PARITY ({b['duration_min']} min gap-free capture)")
    print(f"    Individual FGB candidates : {b['candidates_individual']}")
    print(f"    Relay-combined candidates : {b['candidates_relay_combined']}")
    print(f"    Confirmed beacons (std)   : {b['confirmed_standalone_beacons']}")
    print(f"    Standalone bursts         : {b['standalone_bursts']}")
    print(f"    Relay-combined-only bursts: {b['relay_combined_only_bursts']}")
    print(f"    fgb_match  (Python / C)   : {b['fgb_match_python']} / {b['fgb_match_live_c']}")
    print(f"    fgb_repeat (Python / C)   : {b['fgb_repeat_python']} / {b['fgb_repeat_live_c']}  (new beacons: {b['fgb_repeat_new_beacons']})")
    pc = b["fgb_match_physical_check"]
    print(f"    fgb_match physical check  : {pc['both_ok']}/{pc['total']} cadence+freq OK "
          f"(cadence: {pc['cadence_ok']}, freq: {pc['freq_ok']})")
    print("\n    Eb/N0 Sensitivity Gain (dB):")
    for k, v in b["ebn0_summary"].items():
        if v:
            print(f"      {k:26s}: n={v['n']:4d}  p10={v['p10']:6.2f}  median={v['median']:6.2f}  mean={v['mean']:6.2f}")

    m = res["fgb_match_calibration"]
    print(f"\n[2] fgb_match DECOY & NULL CONTROLS "
          f"(eligible={m['n_eligible_candidates']}, K={m['known_table_size']}, "
          f"decoy_trials={m['n_decoy_trials']}, quiet_units={m['n_quiet_noise_units']}, "
          f"fake_siblings={m['n_fake_siblings']})")
    print(f"    {'z_min':>5s} {'lo_min':>6s} {'sync':>5s} | {'match':>5s} {'phys%':>6s} {'medEb':>6s} | "
          f"{'decFA/10m':>9s} {'decFMR%':>8s} {'qFMR%':>7s} {'sibErr':>6s}")
    print("    " + "-" * 78)
    for r in m["sweep"]:
        # Print key operating slices cleanly
        if r["lodds_min"] in (0.0, 6.9) and r["sync_min"] in (None, 0.5, 0.8):
            if r["sync_min"] is not None and r["lodds_min"] == 0.0:
                continue
            sm = "none" if r["sync_min"] is None else f"{r['sync_min']:.1f}"
            eb = f"{r['median_ebn0']:6.2f}" if r["median_ebn0"] is not None else "   n/a"
            mark = " <-- default" if (r["z_known"] == 6.0 and r["lodds_min"] == 6.9 and r["sync_min"] is None) else ""
            print(f"    {r['z_known']:5.1f} {r['lodds_min']:6.1f} {sm:>5s} | "
                  f"{r['real_matches']:5d} {r['phys_verify_pct']:5.1f}% {eb} | "
                  f"{r['decoy_fa_per_10m']:9.4f} {r['decoy_fmr_pct']:7.4f}% {r['quiet_fmr_pct']:6.3f}% "
                  f"{r['fake_sibling_matches']:6d}{mark}")

    # Matched-FA operating points summary
    print("\n    Matched-FA Operating Points (best real physically-verified yield under decoy FA cap):")
    for cap_fa in (0.0, 0.05, 0.25, 1.0):
        feas = [r for r in m["sweep"] if r["decoy_fa_per_10m"] <= cap_fa and r["fake_sibling_matches"] == 0]
        if not feas:
            continue
        best = max(feas, key=lambda r: (r["phys_both_ok"], -r["decoy_fa_per_10m"], r["real_matches"]))
        sm = "none" if best["sync_min"] is None else f"{best['sync_min']:.1f}"
        print(f"      decoy FA <= {cap_fa:4.2f}/10m & 0 sibErr -> "
              f"z>={best['z_known']:.1f}, lodds>={best['lodds_min']:.1f}, sync>={sm}: "
              f"real={best['real_matches']} (phys={best['phys_both_ok']}, {best['phys_verify_pct']}%), "
              f"medEb={best['median_ebn0']} dB, decFA={best['decoy_fa_per_10m']:.4f}/10m")

    rp = res["fgb_repeat_calibration"]
    print(f"\n[3] fgb_repeat DECOY / OFF-CADENCE CONTROLS "
          f"(decoy_pool={rp['decoy_pool_size']} over {rp['decoy_span_min']} min, quiet_pool={rp['quiet_pool_size']})")
    print(f"    {'config':38s} | {'clst':>4s} {'brst':>4s} {'newB':>4s} | {'decFA':>5s} {'dec/10m':>7s} {'qFA':>4s}")
    print("    " + "-" * 78)
    for r in rp["sweep"]:
        print(f"    {r['config']:38s} | {r['real_repeat_clusters']:4d} {r['real_repeat_bursts']:4d} "
              f"{r['real_new_beacons']:4d} | {r['decoy_false_clusters']:5d} {r['decoy_fa_per_10m']:7.4f} "
              f"{r['quiet_forced_false_clusters']:4d}")

    print("\n    Controlled Eb/N0 Sensitivity Ladder (50 trials/pt, 6-burst repeats, 7-bit siblings):")
    print(f"    {'Eb/N0':>6s} | {'standalone':>10s} {'fgb_match':>10s} {'fgb_rep(6)':>10s} | {'sib7_ok':>8s} {'sib7_err':>8s}")
    print("    " + "-" * 64)
    for r in rp["ebn0_ladder"]:
        print(f"    {r['ebn0_db']:+5.1f}dB | {r['standalone_pct']:9.1f}% {r['fgb_match_pct']:9.1f}% "
              f"{r['fgb_repeat_6burst_pct']:9.1f}% | {r['sibling_7bit_match_right_pct']:7.1f}% "
              f"{r['sibling_7bit_match_wrong_pct']:7.1f}%")

    if "db_physical_audit" in res and res["db_physical_audit"]:
        da = res["db_physical_audit"]
        print(f"\n[4] OBSERVATORY DB PHYSICAL CONSISTENCY AUDIT (17-day snapshot)")
        for via in ("match", "repeat"):
            print(f"\n    via='{via}' cadence & frequency continuity vs standalone bursts (by Eb/N0):")
            print(f"      {'Eb/N0 bin':10s} | {'total':>6s} {'w/std':>6s} {'cadOK%':>7s} {'freqOK%':>8s} {'bothOK%':>8s}")
            print("      " + "-" * 56)
            for lbl, st in da["ebn0_audit"][via].items():
                hs = st["has_std"]
                cp = 100.0 * st["cad_ok"] / hs if hs else 0.0
                fp = 100.0 * st["freq_ok"] / hs if hs else 0.0
                bp = 100.0 * st["both_ok"] / hs if hs else 0.0
                print(f"      {lbl:10s} | {st['n']:6d} {hs:6d} {cp:6.1f}% {fp:7.1f}% {bp:7.1f}%")

        sg = da["sgp4_doppler_check"]
        if sg.get("available"):
            print(f"\n    SGP4 Doppler Consistency (observatory/satattr.py, station={sg['station_inferred']}):")
            print(f"      {'category':20s} | {'tested':>6s} {'<=15Hz':>7s} {'<=25Hz':>7s} {'<=50Hz':>7s} {'medHz':>7s} {'p90Hz':>8s}")
            print("      " + "-" * 72)
            for k, v in sg["summary"].items():
                m_hz = f"{v['median_res_hz']:7.2f}" if v["median_res_hz"] is not None else "    n/a"
                p_hz = f"{v['p90_res_hz']:8.2f}" if v["p90_res_hz"] is not None else "     n/a"
                print(f"      {k:20s} | {v['tested']:6d} {v['pct_within_15hz']:6.1f}% "
                      f"{v['pct_within_25hz']:6.1f}% {v['pct_within_50hz']:6.1f}% {m_hz} {p_hz}")

        print(f"\n    Repeat/match-only beacons (no standalone decode): {da['repeat_match_only_beacons_count']} total (top 10):")
        for x in da["repeat_match_only_beacons_top15"][:10]:
            print(f"      {x['bid']}  bursts={x['bursts']:3d} (rep={x['n_repeat']:2d}, mat={x['n_match']:2d})  "
                  f"span={x['span_min']:6.1f}m  eb={x['eb_avg']}..{x['eb_max']} dB  cadence_ok={x['cadence_intervals_ok']}")


def main():
    ap = argparse.ArgumentParser(description="Priority 1: FGB repeat/match decoy calibration harness")
    ap.add_argument("--llr-input", required=True, help="JSONL or ZIP with meosar-rx LLR records")
    ap.add_argument("--iq", default=str(REPO / "data" / "g16.cs16"), help="IQ file with quiet band for real L-band noise")
    ap.add_argument("--quiet-thr", type=float, default=10.0, help="Detector threshold (dB) on quiet band")
    ap.add_argument("--db", default="", help="Optional observatory SQLite DB for physical consistency audit")
    ap.add_argument("--tle-dir", default=str(REPO / "proto" / "tle"), help="TLE directory for satattr.py SGP4 check")
    ap.add_argument("--decoy-trials", type=int, default=20)
    ap.add_argument("--out-json", default="", help="Optional path to write full JSON results")
    a = ap.parse_args()

    blocks, live_matches, live_repeats, stats = load_capture_blocks(a.llr_input)
    all_t = [r.t_cw for _, recs in blocks for r in recs]
    duration_s = (max(all_t) - min(all_t)) if len(all_t) >= 2 else 600.0

    baseline = run_baseline_and_parity(blocks, live_matches, live_repeats, duration_s)
    quiet_units = extract_quiet_noise_units(a.iq, thr_db=a.quiet_thr) if a.iq and os.path.isfile(a.iq) else []
    match_cal = run_fgb_match_calibration(blocks, quiet_units, duration_s, n_decoy_trials=a.decoy_trials)
    rep_cal = run_fgb_repeat_calibration(blocks, quiet_units, duration_s)
    db_audit = run_db_physical_audit(a.db, a.tle_dir) if a.db and os.path.isfile(a.db) else None

    res = {
        "baseline": {k: v for k, v in baseline.items() if k not in ("known_table", "tracks", "matches", "repeats")},
        "fgb_match_calibration": match_cal,
        "fgb_repeat_calibration": rep_cal,
        "db_physical_audit": db_audit,
    }
    print_report(res)
    if a.out_json:
        with open(a.out_json, "w") as fh:
            json.dump(res, fh, indent=2)
        print(f"\nWrote JSON report to {a.out_json}")


if __name__ == "__main__":
    main()
