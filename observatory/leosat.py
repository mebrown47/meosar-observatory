#!/usr/bin/env python3
# Copyright (c) 2026 Mike Brown
# SPDX-License-Identifier: GPL-3.0-or-later
"""
LEOSAR satellite propagation, pass attribution, SARP-3 time calibration, and
single-satellite LEO Doppler geolocation (classic LEOLUT Doppler S-curve solver).
"""

import datetime
import math
import os
import statistics
import time
import urllib.request

try:
    from sgp4.api import Satrec, jday
except ImportError:
    Satrec = None
    jday = None

C_KM_S = 299792.458
OMEGA_E = 7.2921150e-5
DOWNLINK_HZ = 1544.5e6
UPLINK_NOM_HZ = 406.05e6
SARP3_ROLLOVER_S = (1 << 23) * 0.020   # 167772.16 s (~46.603 h)

# Active Cospas-Sarsat LEOSAR spacecraft (QARS 2026: MetOp-C does not carry SARSAT;
# Meteor-M2 2 1544.5 MHz SARP is inactive)
LEOSAR_CATNRS = {
    38771: ("SARSAT-13 (METOP-B)", "SARP-3", "EUMETSAT"),
    57166: ("COSPAS-15 (METEOR-M2 3)", "COSPAS-SARP-2", "Roscosmos"),
    59051: ("COSPAS-16 (METEOR-M2 4)", "COSPAS-SARP-2", "Roscosmos"),
}

CELESTRAK_GP = "https://celestrak.org/NORAD/elements/gp.php?CATNR={catnr}&FORMAT=tle"


def ecef(lat_deg, lon_deg, h_km=0.0):
    """WGS-84 ECEF position (km), local up unit vector, and (lat_rad, lon_rad)."""
    a, f = 6378.137, 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    la, lo = math.radians(lat_deg), math.radians(lon_deg)
    sl, cl, so, co = math.sin(la), math.cos(la), math.sin(lo), math.cos(lo)
    n = a / math.sqrt(1.0 - e2 * sl * sl)
    r = ((n + h_km) * cl * co, (n + h_km) * cl * so, (n * (1.0 - e2) + h_km) * sl)
    up = (cl * co, cl * so, sl)
    return r, up, (la, lo)


def gmst(jd, fr):
    t = ((jd - 2451545.0) + fr) / 36525.0
    s = 67310.54841 + (876600.0 * 3600.0 + 8640184.812866) * t + 0.093104 * t * t - 6.2e-6 * t ** 3
    return math.radians((s / 240.0) % 360.0)


def sat_state(sat, t_epoch):
    """Earth-fixed (ECEF) position (km) and velocity (km/s) at unix epoch seconds."""
    dt = datetime.datetime.fromtimestamp(t_epoch, tz=datetime.timezone.utc)
    jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second + dt.microsecond * 1e-6)
    e, r, v = sat.sgp4(jd, fr)
    if e != 0:
        return None
    g = gmst(jd, fr)
    c, s = math.cos(g), math.sin(g)
    x, y = c * r[0] + s * r[1], -s * r[0] + c * r[1]
    vx, vy = c * v[0] + s * v[1] + OMEGA_E * y, -s * v[0] + c * v[1] - OMEGA_E * x
    return (x, y, r[2]), (vx, vy, v[2])


def look(r, v, obs):
    """(range_km, range_rate_km_s, el_deg, az_deg) of satellite (r, v) from obs = ecef(...)."""
    o, up, (la, lo) = obs
    dx, dy, dz = r[0] - o[0], r[1] - o[1], r[2] - o[2]
    rng = math.sqrt(dx * dx + dy * dy + dz * dz)
    rr = (dx * v[0] + dy * v[1] + dz * v[2]) / rng
    el = math.degrees(math.asin(max(-1.0, min(1.0, (dx * up[0] + dy * up[1] + dz * up[2]) / rng))))
    e = -math.sin(lo) * dx + math.cos(lo) * dy
    n = -math.sin(la) * math.cos(lo) * dx - math.sin(la) * math.sin(lo) * dy + math.cos(la) * dz
    az = math.degrees(math.atan2(e, n)) % 360.0
    return rng, rr, el, az


def subpoint(r):
    """Geodetic (lat_deg, lon_deg, alt_km) under Earth-fixed vector r (km)."""
    a, f = 6378.137, 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    p = math.hypot(r[0], r[1])
    lat = math.atan2(r[2], p * (1.0 - e2))
    h = 0.0
    for _ in range(5):
        n = a / math.sqrt(1.0 - e2 * math.sin(lat) ** 2)
        h = p / max(math.cos(lat), 1e-9) - n
        lat = math.atan2(r[2], p * (1.0 - e2 * n / (n + h)))
    lon = math.atan2(r[1], r[0])
    return math.degrees(lat), math.degrees(lon), h


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def load_tles(tle_path=None, tle_dir=None, allow_fetch=True):
    """Load LEOSAR Satrec objects as {name: {'sat': Satrec, 'catnr': int, 'sarp': str, 'agency': str}}."""
    if Satrec is None:
        return {}
    texts = []
    if tle_path and os.path.isfile(tle_path):
        with open(tle_path, "r") as f:
            texts.append(f.read())
    if tle_dir:
        os.makedirs(tle_dir, exist_ok=True)
        cache = os.path.join(tle_dir, "leosar.tle")
        stale = (not os.path.isfile(cache)) or (time.time() - os.path.getmtime(cache) > 12 * 3600)
        if stale and allow_fetch:
            fetched = []
            for catnr in LEOSAR_CATNRS:
                try:
                    req = urllib.request.Request(CELESTRAK_GP.format(catnr=catnr), headers={"User-Agent": "leosar-observatory/0.1"})
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        txt = resp.read().decode("ascii", errors="ignore").strip()
                        if txt.count("\n") >= 2:
                            fetched.append(txt)
                except Exception:
                    pass
            if fetched:
                with open(cache, "w") as f:
                    f.write("\n".join(fetched) + "\n")
        if os.path.isfile(cache):
            with open(cache, "r") as f:
                texts.append(f.read())

    sats = {}
    for txt in texts:
        lines = [l.strip() for l in txt.splitlines() if l.strip()]
        for i in range(0, len(lines) - 2):
            if lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 "):
                try:
                    catnr = int(lines[i + 1][2:7])
                except ValueError:
                    continue
                if catnr in LEOSAR_CATNRS:
                    name, sarp, agency = LEOSAR_CATNRS[catnr]
                    sats[name] = {
                        "sat": Satrec.twoline2rv(lines[i + 1], lines[i + 2]),
                        "catnr": catnr,
                        "sarp": sarp,
                        "agency": agency,
                    }
    return sats


def identify_pass(carrier_pts, obs, sats):
    """
    Match observed (t, doppler_hz) pass curve to the overhead LEOSAR satellite.
    Returns (sat_name, freq_offset_hz, rms_hz) or (None, 0.0, None).
    """
    if not carrier_pts or not sats or obs is None:
        return None, 0.0, None
    best = (None, 0.0, 1e9)
    # Sample up to 60 points across the pass for speed
    step = max(1, len(carrier_pts) // 60)
    pts = carrier_pts[::step]
    for name, info in sats.items():
        sat = info["sat"]
        diffs = []
        max_el = -90.0
        for t, dop in pts:
            st = sat_state(sat, t)
            if st is None:
                continue
            _, rr, el, _ = look(st[0], st[1], obs)
            max_el = max(max_el, el)
            pred = -rr / C_KM_S * DOWNLINK_HZ
            diffs.append(dop - pred)
        if not diffs or max_el < -2.0:
            continue
        off = statistics.median(diffs)
        if abs(off) > 15000.0:
            continue
        inliers = [d - off for d in diffs if abs(d - off) < 2500.0]
        if len(inliers) < max(5, len(diffs) // 3):
            continue
        rms = math.sqrt(sum(e * e for e in inliers) / len(inliers))
        if rms < best[2]:
            best = (name, off, rms)
    if best[0] is not None and best[2] < 1500.0:
        return best
    return None, 0.0, None


def calibrate_sarp3_time(msgs, sat=None):
    """
    Estimate SARP-3 time-counter origin T0 (mod SARP3_ROLLOVER_S) from real-time (RT=1)
    messages (which SARP-3 transmits ~15 s after reception) and optionally refine with
    known-position beacons' 406 MHz Doppler curves.
    Returns T0_mod (seconds in [0, SARP3_ROLLOVER_S)) or None.
    """
    rt_t0s = []
    for m in msgs:
        if m.get("realtime") and m.get("time_par_ok", True) and m.get("t_rx") is not None:
            t_rel = 0.020 * (m["time_raw"] + 1)
            est_burst = m["t_rx"] - 15.0
            rt_t0s.append((est_burst - t_rel) % SARP3_ROLLOVER_S)

    t0_coarse = None
    if rt_t0s:
        # Robust circular mode: find the value with the most neighbors within +-60 s
        # (immune to single-bit flips in Word 0's unprotected RT/PB flag!)
        def cdist(a, b):
            d = (a - b + 0.5 * SARP3_ROLLOVER_S) % SARP3_ROLLOVER_S - 0.5 * SARP3_ROLLOVER_S
            return d
        best_cluster = []
        for cand in rt_t0s:
            cl = [cand + cdist(x, cand) for x in rt_t0s if abs(cdist(x, cand)) <= 60.0]
            if len(cl) > len(best_cluster):
                best_cluster = cl
        if len(best_cluster) >= 2:
            t0_coarse = statistics.median(best_cluster) % SARP3_ROLLOVER_S

    # Optional sub-second Doppler-curve time refinement using known-position beacons in the pass
    if sat is not None and t0_coarse is not None:
        by_bid = {}
        for m in msgs:
            if m.get("lat") is not None and m.get("lon") is not None and m.get("dop_par_ok", True) and m.get("time_par_ok", True):
                by_bid.setdefault(m["bid"], []).append(m)
        dt_ests = []
        for bid, blist in by_bid.items():
            if len(blist) < 3:
                continue
            lat, lon = blist[0]["lat"], blist[0]["lon"]
            b_obs = ecef(lat, lon, 0.0)
            # Deduplicate by time_raw
            uniq = {m["time_raw"]: m for m in blist}
            if len(uniq) < 3:
                continue
            pts = []
            for m in uniq.values():
                tb = resolve_sarp3_utc(m["t_rx"], m["time_raw"], t0_coarse)
                pts.append((tb, m["f_406_hz"]))
            pts.sort()
            if pts[-1][0] - pts[0][0] < 60.0:
                continue
            # 1D grid search over time shift dt in [-25, +25] s
            best_dt, best_rms = 0.0, 1e9
            for k in range(-100, 101):
                dt_s = k * 0.25
                res = []
                for tb, f in pts:
                    st = sat_state(sat, tb + dt_s)
                    if st is None:
                        continue
                    _, rr, el, _ = look(st[0], st[1], b_obs)
                    pred_dop = -rr / C_KM_S * UPLINK_NOM_HZ
                    res.append(f - pred_dop)
                if len(res) < 3:
                    continue
                med = statistics.median(res)
                rms = math.sqrt(sum((r - med) ** 2 for r in res) / len(res))
                if rms < best_rms:
                    best_rms = rms
                    best_dt = dt_s
            if best_rms < 15.0:
                dt_ests.append(best_dt)
        if dt_ests:
            t0_coarse = (t0_coarse + statistics.median(dt_ests)) % SARP3_ROLLOVER_S

    return t0_coarse


def resolve_sarp3_utc(t_rx, time_raw, t0_mod):
    """Map SARP-3 23-bit time counter time_raw to UTC epoch <= t_rx + 5 s."""
    if t0_mod is None:
        return None
    t_rel = 0.020 * (time_raw + 1)
    # Find largest t = k * ROLLOVER + t0_mod + t_rel <= t_rx + 5.0
    base = t0_mod + t_rel
    k = math.floor((t_rx + 5.0 - base) / SARP3_ROLLOVER_S)
    return base + k * SARP3_ROLLOVER_S


def _doppler_residuals(obs_pts, sat_states, lat, lon, f_tx):
    b_obs = ecef(lat, lon, 0.0)
    res = []
    for (_, f_obs), (r, v) in zip(obs_pts, sat_states):
        _, rr, _, _ = look(r, v, b_obs)
        f_pred = f_tx * (1.0 - rr / C_KM_S)
        res.append(f_obs - f_pred)
    return res


def _lm_solve(obs_pts, sat_states, lat0, lon0, f_tx0):
    """Damped Gauss-Newton (Levenberg-Marquardt) over (lat_deg, lon_deg, f_tx_hz)."""
    lat, lon, f_tx = lat0, lon0, f_tx0
    lam = 1e-2
    eps_deg = 1e-4
    eps_f = 1e-2

    def eval_r(la, lo, ft):
        return _doppler_residuals(obs_pts, sat_states, la, lo, ft)

    r0 = eval_r(lat, lon, f_tx)
    cost0 = sum(x * x for x in r0)
    for _ in range(30):
        # Numerical Jacobian (n x 3)
        r_la = eval_r(lat + eps_deg, lon, f_tx)
        r_lo = eval_r(lat, lon + eps_deg, f_tx)
        r_ft = eval_r(lat, lon, f_tx + eps_f)
        # Note: r = f_obs - f_pred, so dr/dx = (r_x - r0)/eps
        J = []
        for i in range(len(r0)):
            J.append([(r_la[i] - r0[i]) / eps_deg, (r_lo[i] - r0[i]) / eps_deg, (r_ft[i] - r0[i]) / eps_f])
        # Normal equations (J^T J + lam * diag) dx = -J^T r0
        A = [[0.0] * 3 for _ in range(3)]
        b = [0.0] * 3
        for i in range(len(r0)):
            for p in range(3):
                b[p] -= J[i][p] * r0[i]
                for q in range(3):
                    A[p][q] += J[i][p] * J[i][q]
        for p in range(3):
            A[p][p] += lam * max(A[p][p], 1e-6)
        # Solve 3x3 via Gaussian elimination
        dx = _solve3(A, b)
        if dx is None:
            lam *= 10.0
            continue
        # Clamp single-step jump to 15 degrees
        step_deg = math.hypot(dx[0], dx[1])
        if step_deg > 15.0:
            sc = 15.0 / step_deg
            dx = [dx[0] * sc, dx[1] * sc, dx[2] * sc]
        nlat = max(-89.9, min(89.9, lat + dx[0]))
        nlon = ((lon + dx[1] + 180.0) % 360.0) - 180.0
        nft = f_tx + dx[2]
        r1 = eval_r(nlat, nlon, nft)
        cost1 = sum(x * x for x in r1)
        if cost1 < cost0:
            lat, lon, f_tx, r0, cost0 = nlat, nlon, nft, r1, cost1
            lam = max(1e-6, lam * 0.3)
            if step_deg < 1e-5 and abs(dx[2]) < 1e-3:
                break
        else:
            lam = min(1e6, lam * 5.0)
    rms = math.sqrt(cost0 / max(1, len(r0)))
    return lat, lon, f_tx, rms


def _solve3(A, b):
    M = [A[i][:] + [b[i]] for i in range(3)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-18:
            return None
        M[col], M[piv] = M[piv], M[col]
        div = M[col][col]
        for j in range(col, 4):
            M[col][j] /= div
        for r in range(3):
            if r != col:
                f = M[r][col]
                for j in range(col, 4):
                    M[r][j] -= f * M[col][j]
    return [M[0][3], M[1][3], M[2][3]]


def geolocate_doppler(obs_pts, sat):
    """
    Single-satellite LEO Doppler geolocation from >=4 (t_utc, f_406_hz) points of one pass.
    Requires >=4 bursts over >=120 s so the 3-parameter (lat, lon, f_tx) fit has at least one
    degree of freedom to separate the true fix from its mirror image across the ground track.
    Returns dict or None.
    """
    if sat is None or len(obs_pts) < 4:
        return None
    pts = sorted(obs_pts, key=lambda x: x[0])
    span = pts[-1][0] - pts[0][0]
    if span < 120.0 or span > 1500.0:
        return None

    states = []
    valid_pts = []
    for t, f in pts:
        st = sat_state(sat, t)
        if st is not None:
            valid_pts.append((t, f))
            states.append(st)
    if len(valid_pts) < 4:
        return None

    # Find midpoint sub-satellite point and heading to seed left/right cross-track guesses
    mid = len(valid_pts) // 2
    r_mid, v_mid = states[mid]
    lat0, lon0, _ = subpoint(r_mid)
    # Cross-track heading perpendicular to ground track
    t_step = valid_pts[mid][0] + 10.0
    st2 = sat_state(sat, t_step)
    lat2, lon2, _ = subpoint(st2[0]) if st2 else (lat0 + 0.5, lon0, 0.0)
    dlat, dlon = lat2 - lat0, (lon2 - lon0) * max(math.cos(math.radians(lat0)), 0.1)
    norm = math.hypot(dlat, dlon) or 1.0
    # Perpendicular unit vector in (lat, lon) deg
    p_lat, p_lon = -dlon / norm, (dlat / norm) / max(math.cos(math.radians(lat0)), 0.15)
    f_med = statistics.median([f for _, f in valid_pts])

    sols = []
    for side in (-1.0, +1.0):
        best_side = None
        for dist_deg in (3.0, 10.0, 18.0):
            s_lat = max(-85.0, min(85.0, lat0 + side * dist_deg * p_lat))
            s_lon = ((lon0 + side * dist_deg * p_lon + 180.0) % 360.0) - 180.0
            la, lo, ft, rms = _lm_solve(valid_pts, states, s_lat, s_lon, f_med)
            # Check beacon is actually visible (> -5 deg el) from satellite at midpoint
            _, _, el, _ = look(r_mid, v_mid, ecef(la, lo, 0.0))
            if el < -5.0:
                continue
            if best_side is None or rms < best_side[3]:
                best_side = (la, lo, ft, rms)
        if best_side is not None:
            sols.append(best_side)

    if not sols:
        return None
    sols.sort(key=lambda x: x[3])
    prim = sols[0]
    mirr = sols[1] if len(sols) > 1 and haversine_km(prim[0], prim[1], sols[1][0], sols[1][1]) > 50.0 else None

    if len(valid_pts) >= 4 and span >= 120.0 and prim[3] < 25.0:
        qual = "good"
    else:
        qual = "poor"

    return {
        "lat": prim[0],
        "lon": prim[1],
        "f_tx_hz": prim[2],
        "rms_hz": prim[3],
        "mirror_lat": mirr[0] if mirr else None,
        "mirror_lon": mirr[1] if mirr else None,
        "mirror_rms_hz": mirr[3] if mirr else None,
        "n_bursts": len(valid_pts),
        "span_s": span,
        "quality": qual,
    }


def predict_passes(sats, obs, hours=24.0, min_el=5.0, t_start=None):
    """Predict upcoming LEOSAR passes over station obs."""
    if not sats or obs is None:
        return []
    t0 = t_start if t_start is not None else time.time()
    out = []
    for name, info in sats.items():
        sat = info["sat"]
        in_p = False
        aos = tca = None
        max_el = -90.0
        for dt_s in range(0, int(hours * 3600), 20):
            t = t0 + dt_s
            st = sat_state(sat, t)
            if st is None:
                continue
            _, _, el, _ = look(st[0], st[1], obs)
            if el >= min_el:
                if not in_p:
                    in_p = True
                    aos = tca = t
                    max_el = el
                elif el > max_el:
                    max_el = el
                    tca = t
            elif in_p:
                out.append({"sat": name, "sarp": info["sarp"], "aos": aos, "tca": tca, "los": t,
                            "max_el": round(max_el, 1), "dur_s": int(t - aos)})
                in_p = False
    out.sort(key=lambda x: x["aos"])
    return out
