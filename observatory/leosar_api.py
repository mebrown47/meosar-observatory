#!/usr/bin/env python3
# Copyright (c) 2026 Mike Brown
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Read-only LEOSAR SQLite query helpers for the unified MEOSAR + LEOSAR Observatory server.
Reads the separate leosar.db built by leosar_rollup.py without touching MEOSAR's observatory.db.
"""

import json
import os
import sqlite3
import time

import context


def connect_ro(path):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)


def _newest(con):
    r = con.execute("""SELECT MAX(t) FROM (
        SELECT MAX(t_end) t FROM passes
        UNION ALL SELECT MAX(t) t FROM carrier
        UNION ALL SELECT MAX(t_rx) t FROM pds_msgs)""").fetchone()
    return r[0]


def _query_overview(con, hours, station="", where=None):
    tmax = _newest(con)
    t0 = 0.0 if (hours <= 0 or tmax is None) else (tmax - hours * 3600.0)

    passes = []
    for r in con.execute("""SELECT id, sat, sarp, t_start, t_end, max_el, max_cn0, med_cn0, max_ebn0,
                                   freq_off_hz, dop_rms_hz, msgs_ok, msgs_rt, msgs_pb, uniq_beacons
                            FROM passes
                            WHERE t_end >= ? AND (sat IS NOT NULL OR msgs_ok > 0)
                            ORDER BY t_start DESC LIMIT 100""", (t0,)):
        passes.append({
            "id": r[0], "sat": r[1] or "Unknown", "sarp": r[2] or "",
            "t_start": r[3], "t_end": r[4], "dur_s": round((r[4] or 0) - (r[3] or 0), 1),
            "max_el": None if r[5] is None else round(r[5], 1),
            "max_cn0": None if r[6] is None else round(r[6], 1),
            "med_cn0": None if r[7] is None else round(r[7], 1),
            "max_ebn0": None if r[8] is None else round(r[8], 1),
            "freq_off_hz": None if r[9] is None else round(r[9], 1),
            "dop_rms_hz": None if r[10] is None else round(r[10], 1),
            "msgs_ok": r[11] or 0, "msgs_rt": r[12] or 0, "msgs_pb": r[13] or 0,
            "uniq_beacons": r[14] or 0,
        })

    geolocs = {}
    for r in con.execute("""SELECT bid, lat, lon, mirror_lat, mirror_lon, f_tx_hz, rms_hz,
                                   n_bursts, span_s, quality, truth_km
                            FROM geoloc WHERE quality='good' ORDER BY rms_hz"""):
        if r[0] not in geolocs:
            geolocs[r[0]] = {
                "lat": round(r[1], 4), "lon": round(r[2], 4),
                "mirror_lat": None if r[3] is None else round(r[3], 4),
                "mirror_lon": None if r[4] is None else round(r[4], 4),
                "f_tx_hz": round(r[5], 1), "rms_hz": round(r[6], 2),
                "n_bursts": r[7], "span_s": round(r[8], 1), "quality": r[9],
                "truth_km": None if r[10] is None else round(r[10], 1),
            }

    beacons = []
    for r in con.execute("""SELECT p.bid, MAX(p.hex), COUNT(*), SUM(p.realtime), SUM(1 - p.realtime),
                                   MIN(p.t_rx), MAX(p.t_rx), MIN(p.t_burst), MAX(p.t_burst),
                                   AVG(p.pe_dbm), MAX(p.sno_dbhz),
                                   MAX(p.sat), MAX(p.sarp), MAX(p.orbitography),
                                   f.protocol, f.btype, f.country, f.country_name, f.ident, f.lat, f.lon, f.fields
                            FROM pds_msgs p LEFT JOIN frames f ON f.hex=p.hex
                            WHERE p.t_rx >= ?
                            GROUP BY p.bid
                            ORDER BY MAX(p.t_rx) DESC, COUNT(*) DESC LIMIT 500""", (t0,)):
        bid = r[0]
        g = geolocs.get(bid)
        beacons.append({
            "bid": bid, "hex": r[1], "bursts": r[2], "rt": r[3] or 0, "pb": r[4] or 0,
            "first_rx": r[5], "last_rx": r[6], "first_burst": r[7], "last_burst": r[8],
            "pe_dbm": None if r[9] is None else round(r[9], 1),
            "sno_dbhz": None if r[10] is None else round(r[10], 1),
            "sat": r[11] or "", "sarp": r[12] or "", "orbitography": bool(r[13]),
            "protocol": r[14] or "", "btype": r[15] or "other", "country": r[16],
            "country_name": r[17] or "", "ident": r[18] or "",
            "lat": r[19], "lon": r[20], "fields": json.loads(r[21] or "[]"), "geoloc": g,
        })

    sats_now = []
    for r in con.execute("SELECT sat, catnr, sarp, agency, t, lat, lon, alt, el, az FROM sat_now ORDER BY sat"):
        sats_now.append({
            "sat": r[0], "catnr": r[1], "sarp": r[2], "agency": r[3], "t": r[4],
            "lat": round(r[5], 3), "lon": round(r[6], 3), "alt": round(r[7], 1),
            "el": None if r[8] is None else round(r[8], 1),
            "az": None if r[9] is None else round(r[9], 1),
        })

    next_passes = []
    now = time.time()
    for r in con.execute("SELECT sat, sarp, aos, tca, los, max_el, dur_s FROM next_passes WHERE los >= ? ORDER BY aos LIMIT 20", (now,)):
        next_passes.append({"sat": r[0], "sarp": r[1], "aos": r[2], "tca": r[3], "los": r[4], "max_el": r[5], "dur_s": r[6]})

    tot_rt = sum(b["rt"] for b in beacons)
    tot_pb = sum(b["pb"] for b in beacons)
    return {
        "station": station, "where": where, "newest": tmax, "hours": hours,
        "summary": {
            "passes": len(passes),
            "beacons": len(beacons),
            "msgs_total": tot_rt + tot_pb,
            "msgs_rt": tot_rt,
            "msgs_pb": tot_pb,
            "geolocs": sum(1 for b in beacons if b["geoloc"] and b["geoloc"]["quality"] == "good"),
            "with_gps": sum(1 for b in beacons if b["lat"] is not None),
        },
        "passes": passes,
        "beacons": beacons,
        "sats_now": sats_now,
        "next_passes": next_passes,
    }


def build_overview(db_path, hours, station="", where=None):
    hours = float(hours or 24)
    con = connect_ro(db_path)
    try:
        return _query_overview(con, hours, station=station, where=where)
    finally:
        con.close()


def build_pass_detail(db_path, pid):
    pid = int(pid or 0)
    con = connect_ro(db_path)
    try:
        pr = con.execute("""SELECT id, sat, sarp, t_start, t_end, max_el, max_cn0, med_cn0, max_ebn0,
                                   freq_off_hz, dop_rms_hz, msgs_ok, msgs_rt, msgs_pb, uniq_beacons
                            FROM passes WHERE id=?""", (pid,)).fetchone()
        if not pr:
            return {"error": "not found"}
        curve = []
        for r in con.execute("""SELECT t, locked, pds_locked, doppler_hz, rate_hz_s, cn0_dbhz, ebn0_db,
                                       mod_idx_rad, el, az, rng_km, sub_lat, sub_lon
                                FROM carrier WHERE pass_id=? ORDER BY t""", (pid,)):
            curve.append({
                "t": r[0], "locked": bool(r[1]), "pds_locked": bool(r[2]),
                "doppler_hz": r[3], "rate_hz_s": r[4], "cn0": r[5], "ebn0": r[6],
                "mod_idx": r[7], "el": r[8], "az": r[9], "rng_km": r[10],
                "sub_lat": r[11], "sub_lon": r[12],
            })
        return {
            "id": pr[0], "sat": pr[1] or "Unknown", "sarp": pr[2] or "",
            "t_start": pr[3], "t_end": pr[4], "max_el": pr[5],
            "max_cn0": pr[6], "med_cn0": pr[7], "max_ebn0": pr[8],
            "freq_off_hz": pr[9], "dop_rms_hz": pr[10],
            "msgs_ok": pr[11], "msgs_rt": pr[12], "msgs_pb": pr[13], "uniq_beacons": pr[14],
            "curve": curve,
        }
    finally:
        con.close()


def build_beacon_detail(db_path, bid, where=None):
    con = connect_ro(db_path)
    try:
        rows = con.execute("""SELECT p.t_rx, p.t_burst, p.sat, p.sarp, p.hex, p.realtime, p.latest,
                                     p.f_406_hz, p.pe_dbm, p.sno_dbhz, p.bch1_flips, p.bch2_flips,
                                     p.dl_cn0, p.dl_ebn0, p.pass_id
                              FROM pds_msgs p WHERE p.bid=? ORDER BY COALESCE(p.t_burst, p.t_rx) DESC LIMIT 200""",
                           (bid,)).fetchall()
        if not rows:
            return {"error": "not found"}
        hexs = rows[0][4]
        fr = con.execute("SELECT protocol, btype, country, country_name, ident, lat, lon, fields FROM frames WHERE hex=?",
                         (hexs,)).fetchone()
        frame = {}
        if fr:
            frame = {"protocol": fr[0], "btype": fr[1], "country": fr[2], "country_name": fr[3],
                     "ident": fr[4], "lat": fr[5], "lon": fr[6], "fields": json.loads(fr[7] or "[]")}
        geos = []
        for g in con.execute("""SELECT pass_id, lat, lon, mirror_lat, mirror_lon, f_tx_hz, rms_hz,
                                       mirror_rms_hz, n_bursts, span_s, quality, truth_km
                                FROM geoloc WHERE bid=? AND quality='good' ORDER BY rms_hz""", (bid,)):
            geos.append({
                "pass_id": g[0], "lat": round(g[1], 4), "lon": round(g[2], 4),
                "mirror_lat": None if g[3] is None else round(g[3], 4),
                "mirror_lon": None if g[4] is None else round(g[4], 4),
                "f_tx_hz": round(g[5], 1), "rms_hz": round(g[6], 2),
                "mirror_rms_hz": None if g[7] is None else round(g[7], 2),
                "n_bursts": g[8], "span_s": round(g[9], 1), "quality": g[10],
                "truth_km": None if g[11] is None else round(g[11], 1),
            })
        bursts = [{
            "t_rx": r[0], "t_burst": r[1], "sat": r[2], "sarp": r[3], "hex": r[4],
            "realtime": bool(r[5]), "latest": bool(r[6]), "f_406_hz": r[7],
            "pe_dbm": r[8], "sno_dbhz": r[9], "bch1_flips": r[10], "bch2_flips": r[11],
            "dl_cn0": r[12], "dl_ebn0": r[13], "pass_id": r[14],
        } for r in rows]
        lat = frame.get("lat") if frame.get("lat") is not None else (geos[0]["lat"] if geos else None)
        lon = frame.get("lon") if frame.get("lon") is not None else (geos[0]["lon"] if geos else None)
        ctx = context.build_context(
            fields=frame.get("fields"), ident=frame.get("ident") or "",
            btype=frame.get("btype") or "", country=frame.get("country"),
            hexs=hexs, lat=lat, lon=lon, where=where, bursts=bursts,
        )
        return {"bid": bid, "hex": hexs, "frame": frame, "geolocs": geos, "bursts": bursts, "context": ctx}
    finally:
        con.close()


def build_coverage(db_path, hours, station="", where=None):
    hours = float(hours or 24)
    con = connect_ro(db_path)
    try:
        tmax = _newest(con)
        t0 = 0.0 if (hours <= 0 or tmax is None) else (tmax - hours * 3600.0)
        az_step, el_step = 10, 5
        cells_acc = {}
        sat_stats = {}
        tracks = []

        passes = con.execute("""SELECT id, sat, sarp, t_start, t_end, max_el, max_cn0, med_cn0, msgs_ok
                                FROM passes
                                WHERE t_end >= ? AND sat IS NOT NULL
                                ORDER BY t_start DESC LIMIT 50""", (t0,)).fetchall()
        for pid, sat, sarp, ts, te, max_el, max_cn0, med_cn0, msgs_ok in passes:
            st = sat_stats.setdefault(sat, {"sat": sat, "sarp": sarp or "", "passes": 0, "sec": 0,
                                            "max_cn0": None, "cn0s": [], "msgs": 0, "max_el": None})
            st["passes"] += 1
            st["msgs"] += msgs_ok or 0
            if max_el is not None:
                st["max_el"] = max_el if st["max_el"] is None else max(st["max_el"], max_el)
            if max_cn0 is not None:
                st["max_cn0"] = max_cn0 if st["max_cn0"] is None else max(st["max_cn0"], max_cn0)

            rows = con.execute("""SELECT el, az, cn0_dbhz, ebn0_db, pds_locked
                                  FROM carrier
                                  WHERE pass_id=? AND locked=1 AND el IS NOT NULL AND az IS NOT NULL AND el >= 0
                                  ORDER BY t""", (pid,)).fetchall()
            arc = []
            for el_v, az_v, cn0, ebn0, pds_lk in rows:
                if cn0 is not None and cn0 < 15.0:
                    continue
                st["sec"] += 1
                if cn0 is not None:
                    st["cn0s"].append(cn0)
                arc.append([round(az_v, 1), round(el_v, 1), None if cn0 is None else round(cn0, 1)])
                ai = int(az_v // az_step) % (360 // az_step)
                ei = min(int(el_v // el_step), 90 // el_step - 1)
                k = (ai, ei)
                c = cells_acc.setdefault(k, {"n": 0, "pds": 0, "cn0_sum": 0.0, "cn0_n": 0, "cn0_max": -99.0, "sats": set()})
                c["n"] += 1
                c["pds"] += 1 if pds_lk else 0
                if cn0 is not None:
                    c["cn0_sum"] += cn0
                    c["cn0_n"] += 1
                    if cn0 > c["cn0_max"]:
                        c["cn0_max"] = cn0
                c["sats"].add(sat)
            if len(arc) >= 2 and len(tracks) < 16:
                step = max(1, len(arc) // 80)
                tracks.append({"pass_id": pid, "sat": sat, "pts": arc[::step]})

        cells = []
        n_az = 360 // az_step
        horizon = [None] * n_az
        for (ai, ei), c in cells_acc.items():
            mean_cn0 = round(c["cn0_sum"] / c["cn0_n"], 1) if c["cn0_n"] else None
            pds_rate = round(c["pds"] / c["n"], 3) if c["n"] else 0.0
            cells.append({
                "az": ai, "el": ei, "n": c["n"], "pds_rate": pds_rate,
                "cn0": mean_cn0, "cn0_max": round(c["cn0_max"], 1) if c["cn0_n"] else None,
                "sats": len(c["sats"]),
            })
            if mean_cn0 is not None and mean_cn0 >= 26.0:
                el_deg = ei * el_step
                if horizon[ai] is None or el_deg < horizon[ai]:
                    horizon[ai] = el_deg

        sats_list = []
        now_map = {r[0]: {"el": r[1], "az": r[2], "lat": r[3], "lon": r[4]}
                   for r in con.execute("SELECT sat, el, az, lat, lon FROM sat_now")}
        for sat, st in sorted(sat_stats.items(), key=lambda kv: (-kv[1]["sec"], kv[0])):
            cn0s = sorted(st["cn0s"])
            sats_list.append({
                "sat": sat, "sarp": st["sarp"], "passes": st["passes"], "sec": st["sec"],
                "max_el": None if st["max_el"] is None else round(st["max_el"], 1),
                "max_cn0": None if st["max_cn0"] is None else round(st["max_cn0"], 1),
                "med_cn0": round(cn0s[len(cn0s) // 2], 1) if cn0s else None,
                "msgs": st["msgs"], "now": now_map.get(sat),
            })
        for sat, nv in now_map.items():
            if sat not in sat_stats:
                sats_list.append({"sat": sat, "sarp": "", "passes": 0, "sec": 0, "max_el": None,
                                  "max_cn0": None, "med_cn0": None, "msgs": 0, "now": nv})

        return {
            "station": station, "where": where, "newest": tmax, "hours": hours,
            "az_step": az_step, "el_step": el_step,
            "cells": cells, "horizon": horizon, "tracks": tracks, "sats": sats_list,
        }
    finally:
        con.close()


def merge_into_map(meo_map, leosar_db, hours):
    """Merge LEOSAR global beacons, live polar sats, and pass ground tracks into /api/map."""
    items = meo_map.get("items", [])
    for it in items:
        it.setdefault("src", ["meosar"])
    meo_map["has_leosar"] = bool(leosar_db)
    meo_map["leosar_sats"] = []
    meo_map["leosar_tracks"] = []
    if not leosar_db or not os.path.isfile(leosar_db):
        return meo_map

    hours_f = float(hours or 24)
    try:
        con = connect_ro(leosar_db)
    except sqlite3.OperationalError:
        return meo_map

    try:
        ov = _query_overview(con, hours_f)
        by_id = {it["id"]: it for it in items}

        for b in ov["beacons"]:
            bid = b["bid"]
            g = b.get("geoloc")
            leo_info = {
                "bursts": b["bursts"], "rt": b["rt"], "pb": b["pb"],
                "sat": b["sat"], "sarp": b["sarp"],
                "pe_dbm": b["pe_dbm"], "sno_dbhz": b["sno_dbhz"],
                "last_rx": b["last_rx"], "last_burst": b["last_burst"],
                "geoloc": g,
            }
            est = None
            if g and g.get("quality") == "good":
                est = {
                    "quality": "good", "lat": g["lat"], "lon": g["lon"],
                    "r95": round(max(10.0, min(50.0, 2.5 * g["rms_hz"] + 8.0)), 1),
                    "bursts": g["n_bursts"], "fit": g["rms_hz"],
                    "span_h": round(g["span_s"] / 3600.0, 2),
                    "truth_km": g.get("truth_km"),
                    "source": "leosar_doppler",
                    "mirror_lat": g.get("mirror_lat"),
                    "mirror_lon": g.get("mirror_lon"),
                }

            if bid in by_id:
                it = by_id[bid]
                if "leosar" not in it["src"]:
                    it["src"].append("leosar")
                it["leosar"] = leo_info
                if it.get("lat") is None and b["lat"] is not None:
                    it["lat"], it["lon"] = b["lat"], b["lon"]
                if it.get("est") is None and est is not None:
                    it["est"] = est
                if b["last_rx"] and (it.get("last") is None or b["last_rx"] > it["last"]):
                    it["last"] = b["last_rx"]
                clat = it.get("lat") if it.get("lat") is not None else (it["est"]["lat"] if it.get("est") else None)
                clon = it.get("lon") if it.get("lon") is not None else (it["est"]["lon"] if it.get("est") else None)
                it["ctx"] = context.build_context(
                    fields=it.get("fields"), ident=it.get("ident") or "",
                    btype=it.get("btype") or "", country=it.get("country"),
                    tac=it.get("tac"), hexs=it.get("hex") or "",
                    lat=clat, lon=clon, where=meo_map.get("station"),
                )
            else:
                btype = "orbitography" if b["orbitography"] else (b["btype"] or "other")
                is_sys = b["orbitography"] or btype in ("orbitography", "test")
                t_span = ((b["last_burst"] or b["last_rx"] or 0) - (b["first_burst"] or b["first_rx"] or 0))
                if is_sys:
                    cls = "system"
                elif b["bursts"] >= 5 and t_span >= 600:
                    cls = "alert"
                else:
                    cls = "brief"
                clat = b["lat"] if b["lat"] is not None else (est["lat"] if est else None)
                clon = b["lon"] if b["lon"] is not None else (est["lon"] if est else None)
                ctx = context.build_context(
                    fields=b["fields"], ident=b["ident"] or "",
                    btype=btype, country=b["country"], hexs=b["hex"] or "",
                    lat=clat, lon=clon, where=meo_map.get("station"),
                )
                items.append({
                    "id": bid, "gen": 1, "btype": btype,
                    "ident": b["ident"] or b["protocol"],
                    "country": b["country"], "country_name": b["country_name"],
                    "bursts": b["bursts"], "ebn0": None, "relays": 1,
                    "first": b["first_rx"], "last": b["last_rx"],
                    "selftest": False, "fields": b["fields"], "hex": b["hex"],
                    "tac": None, "serial": None,
                    "lat": b["lat"], "lon": b["lon"],
                    "track": [], "relay": None, "est": est, "cls": cls,
                    "src": ["leosar"], "leosar": leo_info, "ctx": ctx,
                })

        tracks = []
        for p in ov["passes"][:10]:
            pts = [{"lat": r[0], "lon": r[1]} for r in con.execute(
                "SELECT sub_lat, sub_lon FROM carrier WHERE pass_id=? AND sub_lat IS NOT NULL ORDER BY t", (p["id"],))]
            if len(pts) >= 2:
                tracks.append({"pass_id": p["id"], "sat": p["sat"], "points": pts[::max(1, len(pts) // 80)]})

        meo_map["leosar_sats"] = ov["sats_now"]
        meo_map["leosar_tracks"] = tracks
        if ov["newest"] and (meo_map.get("newest") is None or ov["newest"] > meo_map["newest"]):
            meo_map["newest"] = ov["newest"]
            meo_map.pop("empty", None)
        items.sort(key=lambda b: -(b.get("last") or 0))
        meo_map["items"] = items
    except sqlite3.OperationalError:
        pass
    finally:
        con.close()
    return meo_map
