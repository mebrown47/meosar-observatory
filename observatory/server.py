#!/usr/bin/env python3
# Copyright (c) 2026 Mike Brown
# SPDX-License-Identifier: GPL-3.0-or-later
"""
MEOSAR Observatory: the dashboard server

A small read-only HTTP server over the database rollup.py builds from meosar-rx's archive.
Stdlib only, no external assets. Follows inmarsat-rx's observatory server.

  GET /                 -> the dashboard (tables)
  GET /globe            -> the globe: beacons on the left, their positions and tracks on a globe
  GET /api/overview     -> the dashboard's data (?hours=N, 0 = everything)
  GET /api/map          -> the globe's data (?hours=N)
  GET /api/beacon?id=B  -> one beacon: decoded fields and its bursts, with the satellites that relayed each
                           (and, as everywhere, its position estimated from the relays: geoloc.py)
  GET /static/...       -> the globe's script and its vendored assets (three.js, Earth texture, coastlines)
  GET /healthz          -> ok

Usage:
    server.py [--db PATH] [--port 8896] [--host 0.0.0.0] [--station NAME] [--where LAT,LON]
"""

import argparse
import collections
import glob
import json
import os
import sqlite3
import statistics
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import context
import enrich
import leosar_api

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = "observatory.db"
PORT = 8896


def connect_ro(path):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)


def newest(con):
    """The newest time in the database: windows count back from it, not the clock, so imported
    recordings show too."""
    r = con.execute("SELECT MAX(t) FROM (SELECT MAX(t) t FROM fgb_bursts UNION ALL SELECT MAX(t) FROM sgb_bursts "
                    "UNION ALL SELECT MAX(t) FROM rx_events)").fetchone()
    return r[0]


def frame_info(con, hexs):
    r = con.execute("SELECT protocol, btype, country, country_name, ident, lat, lon, fields FROM frames WHERE hex=?",
                    (hexs,)).fetchone()
    if not r:
        return {}
    return {"protocol": r[0], "btype": r[1], "country": r[2], "country_name": r[3], "ident": r[4],
            "lat": r[5], "lon": r[6], "fields": json.loads(r[7] or "[]")}


def has_attr(con):
    return con.execute("SELECT 1 FROM sqlite_master WHERE name='attr'").fetchone() is not None


def estimates(con, bid=None):
    """Positions estimated from the relays (geoloc.py), {bid: {...}}: the ones with a position."""
    if con.execute("SELECT 1 FROM sqlite_master WHERE name='geoloc'").fetchone() is None:
        return {}
    q = ("SELECT bid, quality, lat, lon, r95, r95_fit, bursts, fit, span_h, t_first, t_last, "
         "score, alt_score, alt_lat, alt_lon, scale, truth_km, computed FROM geoloc "
         "WHERE quality IN ('good', 'rough')" + (" AND bid=?" if bid else ""))
    out = {}
    for r in con.execute(q, (bid,) if bid else ()):
        out[r[0]] = {
            "quality": r[1], "lat": round(r[2], 4), "lon": round(r[3], 4),
            "r95": round(r[4], 1), "r95_fit": None if r[5] is None else round(r[5], 1),
            "bursts": r[6], "fit": r[7], "span_h": round(r[8], 1),
            "t_first": r[9], "t_last": r[10],
            "score": None if r[11] is None else round(r[11], 1),
            "alt_score": None if r[12] is None else round(r[12], 1),
            "alt_lat": None if r[13] is None else round(r[13], 4),
            "alt_lon": None if r[14] is None else round(r[14], 4),
            "scale": None if r[15] is None else round(r[15], 2),
            "truth_km": None if r[16] is None else round(r[16], 1),
            "computed": r[17],
        }
    return out


def stationfit_info(con):
    """Latest passive station position calibration stored in meta['stationfit'], or None."""
    try:
        row = con.execute("SELECT value FROM meta WHERE key='stationfit'").fetchone()
        return json.loads(row[0]) if row and row[0] else None
    except (sqlite3.OperationalError, ValueError, TypeError):
        return None


def positions(con, db_path, where):
    """Why no beacon has an estimated position yet, for the pages to say; None once some have."""
    if where is None:
        return {"code": "no_station", "text": "No station position is set, so beacon positions can't be estimated "
                "from the relays. Run ./install.sh --reconfigure and enter the station's LAT,LON."}
    if estimates(con):
        return None
    tle_dir = os.path.join(os.path.dirname(os.path.abspath(db_path)), "tle")
    if not glob.glob(os.path.join(tle_dir, "????-??-??", "*.tle")):
        return {"code": "no_tles", "text": "No satellite orbit data (TLEs) yet. The rollup fetches it from "
                "celestrak.org every day: this machine needs to reach the internet."}
    return {"code": "waiting", "text": "No beacon position estimated yet. A beacon needs 10 bursts relayed by two "
            "satellites or more, over an hour or more; the estimates run every hour."}


def build_sats(con, t0):
    """Satellite attribution in the window: per satellite, the bursts it relayed (clearly
    attributed ones), and where it is now; and how the bursts with a known beacon position fared."""
    if not has_attr(con):
        return None
    states = dict(con.execute("SELECT state, COUNT(*) FROM attr WHERE t>=? GROUP BY state", (t0,)).fetchall())
    per = {}
    for sat, band, bid, burst, gen, t, el in con.execute(
            "SELECT c.sat, a.band, a.bid, a.burst, a.gen, a.t, c.el FROM attr a JOIN copies c ON c.gen=a.gen AND c.burst=a.burst "
            "WHERE a.t>=? AND a.state='clear' AND c.sat IS NOT NULL", (t0,)):
        p = per.setdefault(sat, {"sat": sat, "band": band, "bursts": 0, "beacons": set(), "els": [], "last": 0})
        p["bursts"] += 1
        p["beacons"].add(bid)
        p["els"].append(el)
        p["last"] = max(p["last"], t)
    now = {r[0]: r for r in con.execute("SELECT sat, name, constellation, t, lat, lon, alt, el, az FROM sat_now")}
    out = []
    for sat in set(per) | set(now):
        p = per.get(sat, {"sat": sat, "band": None, "bursts": 0, "beacons": set(), "els": [], "last": None})
        n = now.get(sat)
        els = sorted(p["els"])
        out.append({"sat": sat, "name": n[1] if n else sat,
                    "constellation": n[2] if n else {"galileo": "Galileo", "glonass": "GLONASS"}.get(p["band"], ""),
                    "bursts": p["bursts"], "beacons": len(p["beacons"]), "el_med": els[len(els) // 2] if els else None,
                    "last": p["last"], "now": {"t": n[3], "lat": n[4], "lon": n[5], "alt": n[6], "el": n[7], "az": n[8]} if n else None})
    out.sort(key=lambda x: (-x["bursts"], x["sat"]))
    # The beacon frequency the copies imply, from second-generation bursts (406.05 MHz nominal,
    # and tightly held): its offset is the receiver's own frequency reference error.
    offs = sorted(r[0] - 406.05e6 for r in con.execute(
        "SELECT f0 FROM attr WHERE gen=2 AND state='clear' AND n>1 AND t>=?", (t0,)))
    return {"states": states, "sats": out, "ref_hz": offs[len(offs) // 2] if offs else None, "ref_n": len(offs)}


def burst_sats(con, gen, ids):
    """{burst id: (state, "SAT1,SAT2")} for bursts that were looked at."""
    if not ids or not has_attr(con):
        return {}
    out = {}
    ids = list(ids)
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        out.update({r[0]: (r[1], r[2]) for r in con.execute(
            f"SELECT burst, state, sats FROM attr WHERE gen=? AND burst IN ({','.join('?' * len(chunk))})", (gen, *chunk))})
    return out


# What a beacon was doing in the window. A distress beacon sends a burst about every 50 s once it
# is activated; a self-test is one burst with the self-test sync word. Most beacons heard are
# self-tests, test transmitters and orbitography (system) beacons; an alert is a distress-type
# beacon heard in distress mode ALERT_N times or more over ALERT_S or more.
ALERT_N, ALERT_S = 5, 600


def classify(btype, n, selftests, nspan, test=False):
    if test or btype in ("orbitography", "test"):
        return "system"
    normal = n - (selftests or 0)
    if normal >= ALERT_N and (nspan or 0) >= ALERT_S:
        return "alert"
    if (selftests or 0) > 0.8 * n:
        return "selftest"
    return "brief"


def build_overview(db, hours, where=None):
    con = connect_ro(db)
    try:
        t1 = newest(con)
        if t1 is None:
            return {"empty": True, "generated": time.time()}
        hours = int(hours or 24)
        t0 = t1 - hours * 3600 if hours > 0 else 0
        span_h = hours if hours > 0 else max(1, (t1 - (con.execute("SELECT MIN(t) FROM fgb_bursts").fetchone()[0] or t1)) / 3600)
        # Bin width for the activity chart: about 100 bars.
        bin_s = next(b for b in (300, 900, 1800, 3600, 3 * 3600, 6 * 3600, 86400, 7 * 86400) if span_h * 3600 / b <= 120)
        tstart = (t0 if t0 else t1 - span_h * 3600) // bin_s * bin_s

        # First-generation beacons: confirmed by a strict single decode or two separate bursts.
        rows = con.execute(
            "SELECT bid, COUNT(*), MAX(single), MAX(ebn0), MAX(relays), MIN(t), MAX(t), SUM(selftest), "
            "SUM(combined_only), (SELECT hex FROM fgb_bursts f2 WHERE f2.bid=f.bid AND t>=? ORDER BY t DESC LIMIT 1), "
            "MAX(CASE WHEN selftest=0 THEN t END) - MIN(CASE WHEN selftest=0 THEN t END) "
            "FROM fgb_bursts f WHERE t>=? GROUP BY bid", (t0, t0)).fetchall()
        beacons = []
        for bid, n, single, eb, rel, first, last, st, co, hexs, nspan in rows:
            if not single and n < 2:
                continue
            fi = frame_info(con, hexs)
            ids = context.extract_ids(fields=fi.get("fields"), ident=fi.get("ident") or "",
                                      btype=fi.get("btype") or "", country=fi.get("country"), hexs=hexs)
            beacons.append({"id": bid, "hex": hexs, "bursts": n, "ebn0": eb, "relays": rel, "first": first,
                            "last": last, "selftest": st > 0.8 * n, "combined_only": co, **fi,
                            "tail": ids["tail"], "icao24": ids["icao24"], "mmsi": ids["mmsi"],
                            "tac_info": ids["tac_info"],
                            "cls": classify(fi.get("btype"), n, st, nspan)})
        est = estimates(con)
        for b in beacons:
            b["est"] = est.get(b["id"])
        beacons.sort(key=lambda b: -b["last"])
        ok_ids = {b["id"] for b in beacons}

        sg = con.execute(
            "SELECT bid, COUNT(*), MAX(ebn0), MAX(relays), MIN(t), MAX(t), MAX(test), SUM(alone=0), tac, serial, "
            "country, (SELECT hex FROM sgb_bursts s2 WHERE s2.bid=s.bid AND t>=? ORDER BY t DESC LIMIT 1), MAX(single) "
            "FROM sgb_bursts s WHERE t>=? GROUP BY bid", (t0, t0)).fetchall()
        sgb = []
        for bid, n, eb, rel, first, last, test, co, tac, serial, country, hexs, single in sg:
            if not single and n < 2:
                continue
            fi = frame_info(con, hexs)
            ids = context.extract_ids(fields=fi.get("fields"), ident=fi.get("ident") or "",
                                      btype=fi.get("btype") or "", country=country, tac=tac, hexs=hexs)
            sgb.append({"id": bid, "hex": hexs, "bursts": n, "ebn0": eb, "relays": rel, "first": first, "last": last,
                        "test": bool(test), "combined_only": co, "tac": tac, "serial": serial, **fi,
                        "tail": ids["tail"], "icao24": ids["icao24"], "mmsi": ids["mmsi"],
                        "tac_info": ids["tac_info"],
                        "country": country, "est": est.get(bid), "cls": classify(None, n, 0, last - first, bool(test))})
        sgb.sort(key=lambda b: -b["last"])

        # Activity: confirmed-beacon bursts and SGB bursts per bin.
        act = collections.defaultdict(lambda: [0, 0])
        for t, bid in con.execute("SELECT t, bid FROM fgb_bursts WHERE t>=?", (tstart,)):
            if bid in ok_ids:
                act[int(t // bin_s * bin_s)][0] += 1
        sgb_ids = {s["id"] for s in sgb}
        for t, bid in con.execute("SELECT t, bid FROM sgb_bursts WHERE t>=?", (tstart,)):
            if bid in sgb_ids:
                act[int(t // bin_s * bin_s)][1] += 1
        nb = int((t1 - tstart) // bin_s) + 1
        activity = [[int(tstart + i * bin_s), *act.get(int(tstart + i * bin_s), [0, 0])] for i in range(nb)]

        relays = collections.Counter()
        n_bursts = only_comb = by_repeat = 0
        for rel, co, bid, via in con.execute("SELECT relays, combined_only, bid, COALESCE(via, '') FROM fgb_bursts WHERE t>=?", (t0,)):
            if bid in ok_ids:
                relays[min(rel, 8)] += 1
                n_bursts += 1
                if via:
                    by_repeat += 1
                else:
                    only_comb += co
        cand = con.execute("SELECT band, gen, SUM(cand), SUM(acc) FROM cand_hourly WHERE hour>=? GROUP BY band, gen",
                           (int(t0) // 3600 * 3600,)).fetchall()
        bands = collections.defaultdict(lambda: {"fgb_cand": 0, "fgb_acc": 0, "sgb_cand": 0, "sgb_acc": 0})
        for band, gen, c, a in cand:
            k = "fgb" if gen == 1 else "sgb"
            bands[band][k + "_cand"] += c or 0
            bands[band][k + "_acc"] += a or 0
        bt = collections.Counter(b.get("btype") or "other" for b in beacons)
        classes = collections.Counter(b["cls"] for b in beacons + sgb)
        countries = {b.get("country") for b in beacons} | {b.get("country") for b in sgb}

        # Receiver: its last start and status record.
        rx = {}
        st = con.execute("SELECT t, cand, acc, sgb, dropped_s, cpu FROM rx_events WHERE kind='stat' ORDER BY t DESC LIMIT 1").fetchone()
        sr = con.execute("SELECT t, src FROM rx_events WHERE kind='start' ORDER BY t DESC LIMIT 1").fetchone()
        if st:
            rx = {"last": st[0], "cand": st[1], "acc": st[2], "sgb": st[3], "dropped_s": st[4], "cpu": st[5]}
        if sr:
            rx.update(started=sr[0], src=sr[1])
        rx["starts"] = con.execute("SELECT COUNT(*) FROM rx_events WHERE kind='start' AND t>=?", (t0,)).fetchone()[0]
        meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
        return {
            "generated": time.time(), "newest": t1, "hours": hours, "bin_s": bin_s,
            "totals": {"beacons": len(beacons), "bursts": n_bursts, "only_combined": only_comb, "by_repeat": by_repeat,
                       "sgb_beacons": len(sgb), "sgb_bursts": sum(s["bursts"] for s in sgb),
                       "countries": len(countries - {None}), "types": dict(bt.most_common()),
                       "classes": dict(classes)},
            "beacons": beacons, "sgb": sgb, "activity": activity, "relays": dict(sorted(relays.items())),
            "bands": dict(bands), "rx": rx, "last_rollup": float(meta.get("last_run", 0)),
            "dec406": meta.get("dec406") == "yes", "satellites": build_sats(con, t0),
            "positions": positions(con, db, where), "stationfit": stationfit_info(con),
        }
    finally:
        con.close()


def build_beacon(db, bid, where=None):
    con = connect_ro(db)
    try:
        if "-" in (bid or ""):
            rows = con.execute("SELECT b.t, b.band, b.hex, b.ebn0, b.relays, b.alone=0, b.f_hz, b.ebn0s, b.how, "
                               "f.lat, f.lon, b.id FROM sgb_bursts b LEFT JOIN frames f ON f.hex=b.hex "
                               "WHERE b.bid=? ORDER BY b.t DESC LIMIT 1000", (bid,)).fetchall()
            sats = burst_sats(con, 2, [r[11] for r in rows])
            bursts = [{"t": r[0], "band": r[1], "hex": r[2], "ebn0": r[3], "relays": r[4], "combined_only": r[5],
                       "f_hz": r[6], "detail": f"{r[8]} · relays {r[7]} dB", "lat": r[9], "lon": r[10],
                       "attr": sats.get(r[11])} for r in rows]
        else:
            cols = {c[1] for c in con.execute("PRAGMA table_info(fgb_bursts)")}
            has_rep = {"rep_z", "rep_z2", "rep_lodds", "rep_bursts"} <= cols
            rep_sel = ", b.rep_z, b.rep_z2, b.rep_lodds, b.rep_bursts" if has_rep else ", NULL, NULL, NULL, NULL"
            rows = con.execute("SELECT b.t, b.band, b.hex, b.ebn0, b.relays, b.combined_only, b.f_hz, b.cn0, b.single, "
                               f"f.lat, f.lon, COALESCE(b.via, ''), b.id{rep_sel} FROM fgb_bursts b LEFT JOIN frames f ON f.hex=b.hex "
                               "WHERE b.bid=? ORDER BY b.t DESC LIMIT 1000", (bid,)).fetchall()
            sats = burst_sats(con, 1, [r[12] for r in rows])
            def _fgb_detail(r):
                via, single, cn0, rz, rz2, rlo, rb = r[11], r[8], r[7], r[13], r[14], r[15], r[16]
                if via == "match":
                    parts = ["matched to this beacon's frame"]
                    if rz is not None:
                        parts.append(f"z {rz:.1f}" + (f"/{rz2:.1f}" if rz2 is not None else ""))
                    if rlo is not None:
                        parts.append(f"lodds {rlo:.1f}")
                    return " · ".join(parts)
                if via == "repeat":
                    parts = [f"decoded with its repeats" + (f" ({rb} bursts)" if rb else "")]
                    if rz is not None:
                        parts.append(f"z {rz:.1f}")
                    if rlo is not None:
                        parts.append(f"lodds {rlo:.1f}")
                    return " · ".join(parts)
                return ("strict" if single else "weak") + (f" · C/N0 {cn0:.1f}" if cn0 else "")
            bursts = [{"t": r[0], "band": r[1], "hex": r[2], "ebn0": r[3], "relays": r[4], "combined_only": r[5],
                       "f_hz": r[6], "detail": _fgb_detail(r), "lat": r[9], "lon": r[10], "attr": sats.get(r[12]),
                       "rep_z": r[13], "rep_z2": r[14], "rep_lodds": r[15], "rep_bursts": r[16]} for r in rows]
        if not bursts:
            return {"id": bid, "bursts": []}
        # The latest frame's fields; a beacon that updates its position (or an orbitography
        # beacon's time) changes its frame, and the bursts carry each frame's position.
        nframes = len({b["hex"] for b in bursts})
        latest = {"hex": bursts[0]["hex"], **frame_info(con, bursts[0]["hex"])}
        est = estimates(con, bid).get(bid)
        lat = latest.get("lat") if latest.get("lat") is not None else (est["lat"] if est else None)
        lon = latest.get("lon") if latest.get("lon") is not None else (est["lon"] if est else None)
        tac_val = int(bid.split("-")[0]) if ("-" in (bid or "") and bid.split("-")[0].isdigit()) else None
        ctx = context.build_context(
            fields=latest.get("fields"), ident=latest.get("ident") or "",
            btype=latest.get("btype") or "", country=latest.get("country"),
            tac=tac_val, hexs=bursts[0]["hex"],
            lat=lat, lon=lon, where=where, bursts=bursts,
        )
        return {"id": bid, "bursts": bursts, "latest": latest,
                "frames": nframes, "est": est, "context": ctx}
    finally:
        con.close()


def build_map(db, hours, where):
    """Confirmed beacons of both generations with their last known position and track."""
    ov = build_overview(db, hours, where)
    if ov.get("empty"):
        return {**ov, "station": where}
    t0 = ov["newest"] - ov["hours"] * 3600 if ov["hours"] > 0 else 0
    con = connect_ro(db)
    try:
        tracks = {}
        for table in ("fgb_bursts", "sgb_bursts"):
            for bid, t, lat, lon in con.execute(
                    f"SELECT b.bid, b.t, f.lat, f.lon FROM {table} b JOIN frames f ON f.hex=b.hex "
                    "WHERE b.t>=? AND f.lat IS NOT NULL ORDER BY b.t", (t0,)):
                tr = tracks.setdefault(bid, [])
                p = [round(t), round(lat, 4), round(lon, 4)]
                if tr and tr[-1][1:] == p[1:]:
                    tr[-1][0] = p[0]          # same place again: keep the latest time
                else:
                    tr.append(p)
        # Each beacon's latest clearly attributed burst: the satellites (sub-satellite points at the
        # time) that relayed it, for the globe's beacon -> satellite -> station links.
        relay = {}
        if has_attr(con):
            latest = {}
            for gen, bid, burst, t in con.execute("SELECT gen, bid, burst, t FROM attr WHERE state='clear' AND t>=?", (t0,)):
                if bid not in latest or t > latest[bid][2]:
                    latest[bid] = (gen, burst, t)
            for bid, (gen, burst, t) in latest.items():
                relay[bid] = {"t": t, "sats": [{"sat": r[0], "lat": r[1], "lon": r[2], "alt": r[3], "el": r[4]} for r in con.execute(
                    "SELECT sat, slat, slon, salt, el FROM copies WHERE gen=? AND burst=? AND sat IS NOT NULL ORDER BY k", (gen, burst))]}
        sats = build_sats(con, t0)
    finally:
        con.close()
    items = []
    for gen, lst in ((1, ov["beacons"]), (2, ov["sgb"])):
        for b in lst:
            tr = tracks.get(b["id"], [])
            lat = tr[-1][1] if tr else None
            lon = tr[-1][2] if tr else None
            est = b.get("est")
            clat = lat if lat is not None else (est["lat"] if est else None)
            clon = lon if lon is not None else (est["lon"] if est else None)
            btype = "test" if gen == 2 and b.get("test") else b.get("btype")
            ctx = context.build_context(
                fields=b.get("fields"), ident=b.get("ident") or "",
                btype=btype or "", country=b.get("country"),
                tac=b.get("tac"), hexs=b.get("hex") or "",
                lat=clat, lon=clon, where=where,
            )
            items.append({"id": b["id"], "gen": gen, "btype": btype,
                          "ident": b.get("ident") or b.get("protocol"), "country": b.get("country"),
                          "country_name": b.get("country_name"), "bursts": b["bursts"], "ebn0": b["ebn0"],
                          "relays": b["relays"], "first": b["first"], "last": b["last"], "selftest": b.get("selftest"),
                          "fields": b.get("fields", []), "hex": b.get("hex"),
                          "tac": b.get("tac"), "serial": b.get("serial"),
                          "lat": lat, "lon": lon,
                          "track": tr[-500:], "relay": relay.get(b["id"]), "est": est, "cls": b["cls"],
                          "ctx": ctx})
    items.sort(key=lambda b: -b["last"])
    return {"generated": ov["generated"], "newest": ov["newest"], "hours": ov["hours"], "items": items,
            "station": where, "rx": ov["rx"], "last_rollup": ov["last_rollup"], "satellites": sats,
            "positions": ov["positions"]}


# ---------- Coverage page: where in the sky the station hears the SAR satellites (skycov.py) ----------

COV_MIN_CELL = 20       # expected copies a cell needs before its hear rate is shown
TRACK_BACK_S, TRACK_AHEAD_S, TRACK_STEP_S = 3600, 3 * 3600, 300
_tles = {"t": 0, "dir": None, "obj": None}


def tles_for(db_path):
    """The TLE snapshots beside the database, reread every 10 minutes."""
    import satattr as SA
    d = os.path.join(os.path.dirname(os.path.abspath(db_path)), "tle")
    if _tles["dir"] != d or time.time() - _tles["t"] > 600:
        _tles.update(t=time.time(), dir=d, obj=SA.Tles(d) if SA.Satrec is not None else None)
    return SA, _tles["obj"]


def build_coverage(db, hours, where):
    hours = int(hours or 24)
    con = connect_ro(db)
    try:
        sf = stationfit_info(con)
        if con.execute("SELECT 1 FROM sqlite_master WHERE name='cov_hourly'").fetchone() is None:
            rows, first, sar = [], None, set()
        else:
            since = int(time.time()) // 3600 * 3600 - (hours - 1) * 3600 if hours > 0 else 0
            rows = con.execute("SELECT az, el, sat, SUM(exp), SUM(heard), SUM(eb_sum), SUM(eb_n) FROM cov_hourly "
                               "WHERE hour>=? GROUP BY az, el, sat", (since,)).fetchall()
            first = con.execute("SELECT MIN(hour) FROM cov_hourly").fetchone()[0]
            import skycov
            sar = skycov.sar_sats(con)
    finally:
        con.close()
    cells, per_sat = {}, {}
    for az, el, sat, n, h, es, en in rows:
        c = cells.setdefault((az, el), [0, 0, 0.0, 0, set()])
        c[0] += n; c[1] += h; c[2] += es or 0; c[3] += en or 0; c[4].add(sat)
        p = per_sat.setdefault(sat, [0, 0, 0.0, 0])
        p[0] += n; p[1] += h; p[2] += es or 0; p[3] += en or 0
    out_cells = [{"az": az, "el": el, "exp": n, "heard": h, "rate": round(h / n, 4) if n else None,
                  "eb": round(es / en, 1) if en else None, "sats": len(ss)} for (az, el), (n, h, es, en, ss) in cells.items()]
    # The effective horizon: per azimuth, the lowest cell that hears at least half as well as the
    # station's typical cell high in the sky (a share of copies, which depends on the decoder too).
    high = [c["rate"] for c in out_cells if c["exp"] >= COV_MIN_CELL and c["el"] * 5 >= 30]
    ref = statistics.median(high) if high else None
    grid = {(c["az"], c["el"]): c for c in out_cells}
    horizon = []
    for a in range(36):
        h = None
        if ref:
            for e in range(18):
                c = grid.get((a, e))
                if c and c["exp"] >= COV_MIN_CELL and c["rate"] >= ref / 2:
                    h = e * 5
                    break
        horizon.append(h)
    # The SAR satellites now, and their tracks across the station's sky.
    sats = []
    SA, tles = tles_for(db)
    now = time.time()
    if tles and tles.snaps and where:
        station = SA.ecef(where["lat"], where["lon"], 0.1)
        for band, lst in tles.latest().items():
            for label, name, sat in lst:
                if label not in sar:
                    continue
                track, cur = [], None
                for t in range(int(now - TRACK_BACK_S), int(now + TRACK_AHEAD_S) + 1, TRACK_STEP_S):
                    st = SA.sat_state(sat, t)
                    if st is None:
                        track.append(None); continue
                    el = SA.look(st[0], st[1], station)[2]
                    track.append([round(SA.azimuth(st[0], station), 1), round(el, 1)] if el >= 0 else None)
                st = SA.sat_state(sat, now)
                if st is not None:
                    cur = {"az": round(SA.azimuth(st[0], station), 1), "el": round(SA.look(st[0], st[1], station)[2], 1)}
                if cur is None and not any(track):
                    continue
                m = __import__("re").search(r"\(([^)]+)\)", name or "")
                p = per_sat.get(label, [0, 0, 0.0, 0])
                sats.append({"sat": label, "alias": m.group(1) if m else "", "constellation": "Galileo" if band == "galileo" else "GLONASS",
                             "now": cur, "track": track, "exp": p[0], "heard": p[1],
                             "rate": round(p[1] / p[0], 4) if p[0] else None, "eb": round(p[2] / p[3], 1) if p[3] else None})
    sats.sort(key=lambda x: -(x["now"]["el"] if x["now"] else -99))
    return {"generated": now, "hours": hours, "first_data": first, "az_step": 10, "el_step": 5, "min_el": 5,
            "min_cell": COV_MIN_CELL, "cells": out_cells, "horizon": horizon, "ref_rate": ref,
            "totals": {"exp": sum(c["exp"] for c in out_cells), "heard": sum(c["heard"] for c in out_cells)},
            "track": {"back_s": TRACK_BACK_S, "ahead_s": TRACK_AHEAD_S, "step_s": TRACK_STEP_S},
            "sats": sats, "station": where is not None, "tles": bool(tles and tles.snaps), "stationfit": sf}


STATIC_TYPES = {".js": "text/javascript", ".json": "application/json", ".jpg": "image/jpeg", ".css": "text/css",
                ".md": "text/plain; charset=utf-8", "": "text/plain; charset=utf-8"}


class Handler(BaseHTTPRequestHandler):
    db_path = DB_PATH
    leosar_db = ""
    enrich_db = ""
    station = ""
    where = None
    server_version = "meosar-observatory"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype, cache="no-store"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", cache)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, build, *a):
        try:
            self._send(200, json.dumps(build(*a)), "application/json")
        except sqlite3.OperationalError as e:   # no database yet: the rollup hasn't run
            self._send(200, json.dumps({"empty": True, "error": str(e), "generated": time.time()}), "application/json")
        except Exception as e:  # noqa: keep the server alive
            self._send(500, json.dumps({"error": str(e)}), "application/json")

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        arg = lambda k: (q.get(k, [None])[0] or None)
        if u.path in ("/", "/index.html", "/leosar", "/globe", "/coverage"):
            name = {"/leosar": "leosar.html", "/globe": "globe.html", "/coverage": "coverage.html"}.get(u.path, "page.html")
            has_leo = "1" if self.leosar_db else "0"
            has_enr = "1" if self.enrich_db else "0"
            with open(os.path.join(HERE, name), encoding="utf-8") as f:
                html = f.read().replace("__STATION__", self.station).replace("__HAS_LEOSAR__", has_leo).replace("__ENRICH__", has_enr)
                self._send(200, html, "text/html; charset=utf-8")
        elif u.path.startswith("/static/"):
            root = os.path.join(HERE, "static")
            path = os.path.realpath(os.path.join(root, u.path[len("/static/"):]))
            if not path.startswith(root + os.sep) or not os.path.isfile(path):
                self._send(404, "not found", "text/plain")
                return
            with open(path, "rb") as f:
                body = f.read()
            ext = os.path.splitext(path)[1]
            # The vendored assets never change; the page's own script may, with an update.
            cache = "max-age=86400" if "/vendor/" in path else "no-cache"
            self._send(200, body, STATIC_TYPES.get(ext, "application/octet-stream"), cache)
        elif u.path == "/api/map":
            def _map_combined(db, hours, where, leo_db):
                try:
                    m = build_map(db, hours, where)
                except sqlite3.OperationalError:
                    m = {"generated": time.time(), "newest": None, "hours": int(hours or 24), "items": [],
                         "station": where, "rx": None, "last_rollup": None, "satellites": None, "positions": None}
                return leosar_api.merge_into_map(m, leo_db, hours)
            self._json(_map_combined, self.db_path, arg("hours"), self.where, self.leosar_db)
        elif u.path == "/api/coverage":
            self._json(build_coverage, self.db_path, arg("hours"), self.where)
        elif u.path == "/api/overview":
            self._json(build_overview, self.db_path, arg("hours"), self.where)
        elif u.path == "/api/beacon":
            self._json(build_beacon, self.db_path, arg("id"), self.where)
        elif u.path == "/api/enrich":
            if not self.enrich_db:
                self._send(200, json.dumps({"disabled": True}), "application/json")
            else:
                self._json(enrich.enrich, self.enrich_db, arg("icao24"), arg("tail"), arg("apt"),
                           arg("lat"), arg("lon"), arg("cache_only") == "1")
        elif u.path == "/api/leosar/overview":
            if not self.leosar_db:
                self._send(404, json.dumps({"error": "leosar not configured"}), "application/json")
            else:
                self._json(leosar_api.build_overview, self.leosar_db, arg("hours"), self.station, self.where)
        elif u.path == "/api/leosar/pass":
            if not self.leosar_db:
                self._send(404, json.dumps({"error": "leosar not configured"}), "application/json")
            else:
                self._json(leosar_api.build_pass_detail, self.leosar_db, arg("id"))
        elif u.path == "/api/leosar/beacon":
            if not self.leosar_db:
                self._send(404, json.dumps({"error": "leosar not configured"}), "application/json")
            else:
                self._json(leosar_api.build_beacon_detail, self.leosar_db, arg("id"), self.where)
        elif u.path == "/api/leosar/coverage":
            if not self.leosar_db:
                self._send(404, json.dumps({"error": "leosar not configured"}), "application/json")
            else:
                self._json(leosar_api.build_coverage, self.leosar_db, arg("hours"), self.station, self.where)
        elif u.path == "/healthz":
            self._send(200, "ok", "text/plain")
        else:
            self._send(404, "not found", "text/plain")

    do_HEAD = do_GET


def main():
    ap = argparse.ArgumentParser(description="MEOSAR Observatory server")
    ap.add_argument("--db", default=DB_PATH)
    ap.add_argument("--leosar-db", default="", help="optional LEOSAR SQLite database (enables LEOSAR tab, unified globe & coverage)")
    ap.add_argument("--no-enrich", action="store_true", help="disable on-demand public airframe/METAR lookups")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--station", default="", help="station name for the page header")
    ap.add_argument("--where", default="", help="station position LAT,LON for the globe (empty = not shown)")
    a = ap.parse_args()
    Handler.db_path = a.db
    Handler.leosar_db = a.leosar_db.strip()
    Handler.enrich_db = "" if a.no_enrich else os.path.join(os.path.dirname(os.path.abspath(a.db)), "enrich.db")
    Handler.station = a.station
    try:
        lat, lon = (float(x) for x in a.where.split(","))
        Handler.where = {"lat": lat, "lon": lon}
    except ValueError:
        Handler.where = None
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    leo_s = f"  leosar_db={Handler.leosar_db}" if Handler.leosar_db else ""
    print(f"meosar observatory: http://{a.host}:{a.port}/  db={a.db}{leo_s}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
