#!/usr/bin/env python3
# Copyright (c) 2026 Mike Brown
# SPDX-License-Identifier: GPL-3.0-or-later
"""
MEOSAR Observatory: passive station self-location from relayed bursts

Fits the receiving station's geodetic position from clearly attributed multi-copy bursts
in observatory.db (default: second-generation SGB bursts, whose ~4 us timing and ~0.6 Hz
frequency precision pin the station down to ~1-2 km). Uses satattr.py's SGP4/TLE loader
and numpy — no skyfield dependency.

Each copy of a burst relayed by a known satellite s obeys:
    f_rx = f0 + D_up(s, B) + T(s) + D_dn(s, S)
    t_rx = t_tx + (r_up(s, B) + r_dn(s, S)) / c

With the beacon position B (from the decoded frame) and satellite s (from satattr) known,
every copy implies the burst's transmit frequency f0 and time t_tx as a function of trial
station position S. At the true station position, copies of each burst agree; a multi-stage
coarse-to-fine grid search minimises the combined MAD of within-burst timing and frequency
residuals.

Usage:
    stationfit.py DB [--tle-dir DIR] [--where LAT,LON] [--gen 2|1|all]
                     [--box LAT0 LAT1 LON0 LON1] [--alt-m 100] [--max-bursts 200]
"""
from __future__ import annotations

import argparse
import math
import os
import sqlite3
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import satattr as SA  # noqa: E402

C = SA.C
DEFAULT_ALT_M = 100.0  # matches 0.1 km used across satattr.py, geoloc.py, skycov.py, server.py


def gc_km(lat1, lon1, lat2, lon2):
    r = math.radians
    h = (math.sin(r(lat2 - lat1) / 2) ** 2
         + math.cos(r(lat1)) * math.cos(r(lat2)) * math.sin(r(lon2 - lon1) / 2) ** 2)
    return 12742.0 * math.asin(math.sqrt(min(1.0, h)))


def ecef_grid(lat, lon, h_km=0.1):
    """ECEF positions (G,3) in km and unit up vectors (G,3) at altitude h_km."""
    a, f = 6378.137, 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    la, lo = np.radians(lat), np.radians(lon)
    n = a / np.sqrt(1.0 - e2 * np.sin(la) ** 2)
    up = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    xyz = np.stack([(n + h_km) * up[:, 0], (n + h_km) * up[:, 1], (n * (1.0 - e2) + h_km) * up[:, 2]], -1)
    return xyz, up


def load_observations(con, tles, gen="2", min_margin=9.0, max_bursts=200):
    """Load clearly attributed multi-copy bursts with known beacon positions from SQLite."""
    gens = (1, 2) if gen == "all" else (int(gen),)
    rows = []
    for g in gens:
        table = "sgb_bursts" if g == 2 else "fgb_bursts"
        q = (
            f"SELECT a.gen, a.burst, a.t, f.lat, f.lon "
            f"FROM attr a "
            f"JOIN {table} b ON b.id = a.burst "
            f"JOIN frames f ON f.hex = b.hex "
            f"WHERE a.gen = ? AND a.state = 'clear' AND a.n >= 2 "
            f"AND COALESCE(a.margin, 0) >= ? AND f.lat IS NOT NULL AND f.lon IS NOT NULL "
            f"ORDER BY a.t"
        )
        rows.extend(con.execute(q, (g, min_margin)).fetchall())
    if not rows:
        return None
    if len(rows) > max_bursts:
        idx = np.linspace(0, len(rows) - 1, max_bursts).round().astype(int)
        rows = [rows[i] for i in sorted(set(idx))]

    P, V, BP, F, DT, T, FNOM, bidx = [], [], [], [], [], [], [], []
    nb = 0
    for g, burst_id, t, blat, blon in rows:
        cps = con.execute(
            "SELECT tc, f_hz, band, sat FROM copies "
            "WHERE gen = ? AND burst = ? AND sat IS NOT NULL ORDER BY k",
            (g, burst_id),
        ).fetchall()
        if len(cps) < 2:
            continue
        t0 = min(c[0] for c in cps)
        bpos = SA.ecef(blat, blon, 0.0)[0]
        # Resolve satellite records from TLE snapshot nearest t
        sat_cache = {}
        burst_obs = []
        for tc, f_hz, band_raw, sat_lbl in cps:
            band = SA.band_of(band_raw, f_hz)
            if band not in sat_cache:
                sat_cache[band] = {lbl: sat for lbl, _name, sat in tles.at(t, band)}
            satrec = sat_cache[band].get(sat_lbl)
            if satrec is None:
                continue
            st = SA.sat_state(satrec, t)
            if st is None:
                continue
            r, v = st
            burst_obs.append((r, v, bpos, f_hz, (tc - t0) * 1e3, SA.T_XLATE[band], SA.F_NOM[g]))
        if len(burst_obs) < 2:
            continue
        for r, v, bp, f_hz, dt_ms, tx, fn in burst_obs:
            P.append(r)
            V.append(v)
            BP.append(bp)
            F.append(f_hz)
            DT.append(dt_ms)
            T.append(tx)
            FNOM.append(fn)
            bidx.append(nb)
        nb += 1

    if nb == 0:
        return None
    P = np.array(P, dtype=np.float64)
    V = np.array(V, dtype=np.float64)
    BP = np.array(BP, dtype=np.float64)
    F = np.array(F, dtype=np.float64)
    DT = np.array(DT, dtype=np.float64)
    T = np.array(T, dtype=np.float64)
    FNOM = np.array(FNOM, dtype=np.float64)
    bidx = np.array(bidx, dtype=np.int32)
    du = P - BP
    r_up = np.maximum(np.linalg.norm(du, axis=1), 1e-6)
    rr_up = np.sum(du * V, axis=1) / r_up
    counts = np.bincount(bidx, minlength=nb).astype(np.float64)
    # Burst-mean projection matrix: (M, nb)
    B = np.zeros((len(bidx), nb), dtype=np.float64)
    B[np.arange(len(bidx)), bidx] = 1.0 / counts[bidx]
    return {
        "nb": nb, "nc": len(F), "P": P, "V": V, "F": F, "DT": DT, "T": T, "FNOM": FNOM,
        "r_up": r_up, "rr_up": rr_up, "bidx": bidx, "B": B,
    }


def eval_grid(obs, lats, lons, h_km=0.1, chunk=512, require_vis=True):
    """Evaluate (score, timing_mad_ms, freq_mad_hz) across arrays of trial station lat/lon."""
    xyz, up = ecef_grid(lats, lons, h_km)
    G = len(lats)
    scores = np.full(G, np.inf, dtype=np.float64)
    mt_out = np.full(G, np.inf, dtype=np.float64)
    mf_out = np.full(G, np.inf, dtype=np.float64)

    P, V, F, DT, T, FNOM = obs["P"], obs["V"], obs["F"], obs["DT"], obs["T"], obs["FNOM"]
    r_up, rr_up, bidx, B = obs["r_up"], obs["rr_up"], obs["bidx"], obs["B"]
    f_dn_scale = (T + FNOM) / C
    f_base = F - T + FNOM * rr_up / C
    t_base = DT - r_up / C * 1e3

    for i0 in range(0, G, chunk):
        i1 = min(G, i0 + chunk)
        st = xyz[i0:i1]
        u = up[i0:i1]
        dd = P[None, :, :] - st[:, None, :]                              # g,M,3
        r_dn = np.maximum(np.linalg.norm(dd, axis=-1), 1e-6)             # g,M
        rr_dn = np.einsum("gmk,mk->gm", dd, V) / r_dn
        f0 = f_base[None, :] + f_dn_scale[None, :] * rr_dn
        tx = t_base[None, :] - r_dn / C * 1e3
        dem_f = f0 - (f0 @ B)[:, bidx]
        dem_t = tx - (tx @ B)[:, bidx]
        mt = np.median(np.abs(dem_t), axis=1)
        mf = np.median(np.abs(dem_f), axis=1)
        sc = (mt / 0.15) ** 2 + (mf / 15.0) ** 2
        if require_vis:
            vis = np.einsum("gmk,gk->gm", dd, u) >= -0.05 * r_dn         # > -3 deg horizon slack
            bad = vis.mean(axis=1) < 0.8
            sc = np.where(bad, np.inf, sc)
        scores[i0:i1] = sc
        mt_out[i0:i1] = mt
        mf_out[i0:i1] = mf
    return scores, mt_out, mf_out


def fit_station(con, tles, gen="2", min_margin=9.0, max_bursts=200, box=None, alt_m=DEFAULT_ALT_M,
                where=None):
    """Estimate station position from observatory.db; returns result dict or None."""
    obs = load_observations(con, tles, gen=gen, min_margin=min_margin, max_bursts=max_bursts)
    if obs is None:
        return None
    h_km = alt_m / 1000.0
    if box is not None:
        lat0, lat1, lon0, lon1 = box
        la = np.arange(lat0, lat1 + 1e-9, 1.0)
        lo = np.arange(lon0, lon1 + 1e-9, 1.0)
        LA, LO = np.meshgrid(la, lo, indexing="ij")
        lats, lons = LA.ravel(), LO.ravel()
    else:
        lats_l, lons_l = [], []
        for x in np.arange(-86.0, 86.01, 2.0):
            step = 2.0 / max(0.2, math.cos(math.radians(x)))
            ys = np.arange(-180.0, 180.0, step)
            lats_l.append(np.full(len(ys), x))
            lons_l.append(ys)
        lats, lons = np.concatenate(lats_l), np.concatenate(lons_l)

    sc, mt, mf = eval_grid(obs, lats, lons, h_km=h_km, require_vis=True)
    if not np.isfinite(sc).any():
        sc, mt, mf = eval_grid(obs, lats, lons, h_km=h_km, require_vis=False)
    i = int(np.argmin(sc))
    c_lat, c_lon = float(lats[i]), float(lons[i])

    # Multi-stage refinement down to 0.005 deg (~0.55 km)
    for span, step in ((3.0, 0.15), (0.35, 0.02), (0.05, 0.005)):
        g = np.arange(-span, span + step / 2.0, step)
        cos_l = max(0.2, math.cos(math.radians(c_lat)))
        LA, LO = np.meshgrid(np.clip(c_lat + g, -89.9, 89.9),
                             ((c_lon + g / cos_l + 180.0) % 360.0) - 180.0, indexing="ij")
        la_f, lo_f = LA.ravel(), LO.ravel()
        sc, mt, mf = eval_grid(obs, la_f, lo_f, h_km=h_km, require_vis=False)
        i = int(np.argmin(sc))
        c_lat, c_lon = float(la_f[i]), float(lo_f[i])

    order = np.argsort(sc)[:5]
    top = [
        {"lat": float(la_f[k]), "lon": float(lo_f[k]), "score": float(sc[k]),
         "timing_mad_us": float(mt[k] * 1e3), "freq_mad_hz": float(mf[k])}
        for k in order
    ]
    res = {
        "lat": c_lat, "lon": c_lon, "alt_m": alt_m,
        "bursts": obs["nb"], "copies": obs["nc"],
        "score": float(sc[i]), "timing_mad_us": float(mt[i] * 1e3), "freq_mad_hz": float(mf[i]),
        "top": top,
    }
    if where is not None:
        w_sc, w_mt, w_mf = eval_grid(obs, np.array([where[0]]), np.array([where[1]]), h_km=h_km, require_vis=False)
        res["where"] = {
            "lat": where[0], "lon": where[1],
            "offset_km": gc_km(c_lat, c_lon, where[0], where[1]),
            "score": float(w_sc[0]),
            "timing_mad_us": float(w_mt[0] * 1e3),
            "freq_mad_hz": float(w_mf[0]),
        }
    return res


def main():
    ap = argparse.ArgumentParser(description="Fit receiving station position from observatory.db")
    ap.add_argument("db", help="path to observatory.db")
    ap.add_argument("--tle-dir", default="", help="TLE snapshot directory (default: tle/ beside DB)")
    ap.add_argument("--gen", choices=("1", "2", "all"), default="2",
                    help="beacon generation to use (default: 2 = SGB)")
    ap.add_argument("--min-margin", type=float, default=9.0, help="minimum attribution margin (default: 9)")
    ap.add_argument("--max-bursts", type=int, default=200, help="maximum bursts to fit (default: 200)")
    ap.add_argument("--box", type=float, nargs=4, metavar=("LAT0", "LAT1", "LON0", "LON1"),
                    help="restrict coarse search to bounding box (default: global)")
    ap.add_argument("--alt-m", type=float, default=DEFAULT_ALT_M, help="assumed station altitude in m (default: 100)")
    ap.add_argument("--where", default="", help="configured LAT,LON to compare against the fit")
    a = ap.parse_args()

    if SA.Satrec is None:
        print("stationfit: python3-sgp4 is required", file=sys.stderr)
        return 1
    tle_dir = a.tle_dir or os.path.join(os.path.dirname(os.path.abspath(a.db)), "tle")
    tles = SA.Tles(tle_dir)
    if not tles.snaps:
        print(f"stationfit: no TLE snapshots found in {tle_dir}", file=sys.stderr)
        return 1
    where = None
    if a.where:
        try:
            parts = tuple(float(x) for x in a.where.split(","))
            assert len(parts) == 2
            where = parts
        except (ValueError, AssertionError):
            print(f"stationfit: --where {a.where!r} is not LAT,LON", file=sys.stderr)
            return 1

    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    try:
        res = fit_station(con, tles, gen=a.gen, min_margin=a.min_margin, max_bursts=a.max_bursts,
                          box=a.box, alt_m=a.alt_m, where=where)
    finally:
        con.close()
    if res is None:
        print("stationfit: no clearly attributed multi-copy bursts with known beacon positions found", file=sys.stderr)
        return 1
    print(f"{res['bursts']} bursts, {res['copies']} copies (gen={a.gen})")
    print(f"fit: {res['lat']:.4f}, {res['lon']:.4f}  timing MAD {res['timing_mad_us']:.1f} us, "
          f"frequency MAD {res['freq_mad_hz']:.2f} Hz")
    for p in res["top"]:
        print(f"  {p['lat']:8.4f} {p['lon']:9.4f}: timing MAD {p['timing_mad_us']:5.1f} us, "
              f"frequency MAD {p['freq_mad_hz']:5.2f} Hz")
    if "where" in res:
        w = res["where"]
        print(f"configured ({w['lat']:.4f}, {w['lon']:.4f}): offset {w['offset_km']:.2f} km  "
              f"timing MAD {w['timing_mad_us']:.1f} us, frequency MAD {w['freq_mad_hz']:.2f} Hz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
