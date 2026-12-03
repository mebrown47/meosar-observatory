#!/usr/bin/env python3
# Copyright (c) 2026 Mike Brown
# SPDX-License-Identifier: GPL-3.0-or-later
"""
LEOSAR Observatory — archive rollup

Folds JSONL records from leosar-rx (--archive or explicit files) into a SQLite database:
  * passes:   detected LEOSAR satellite passes with SGP4 satellite attribution & peak C/N0
  * carrier:  1-second carrier lock / Doppler / C/N0 / Eb/N0 / elevation / azimuth tracks
  * pds_msgs: decoded 406 MHz beacon messages from the 2400 bps PDS stream (RT local + PB global dumps)
  * frames:   dec406_hex beacon fields, country, type, identification, and encoded GPS position
  * geoloc:   single-satellite LEO Doppler S-curve geolocation solutions (primary + mirror)
  * sat_now:  current LEOSAR satellite positions and upcoming pass predictions
"""

import argparse
import glob
import gzip
import json
import os
import re
import sqlite3
import statistics
import subprocess
import sys
import time
from datetime import datetime

import leosat

SCHEMA_VERSION = 1
PASS_GAP_S = 180.0   # gap > 3 min starts a new satellite pass

FGB_USER = {0: ("Orbitography", "orbitography"), 1: ("ELT aviation user", "ELT"), 2: ("Maritime user", "EPIRB"),
            3: ("Serial user", None), 4: ("National user", None), 5: ("Second-generation spare", None),
            6: ("Radio call sign", "EPIRB"), 7: ("Test user", "test")}
FGB_LOC = {2: ("Standard location, EPIRB MMSI", "EPIRB"), 3: ("Standard location, ELT 24-bit address", "ELT"),
           4: ("Standard location, ELT serial", "ELT"), 5: ("Standard location, ELT operator", "ELT"),
           6: ("Standard location, EPIRB serial", "EPIRB"), 7: ("Standard location, PLB serial", "PLB"),
           8: ("National location, ELT", "ELT"), 9: ("ELT-DT location", "ELT"), 10: ("National location, EPIRB", "EPIRB"),
           11: ("National location, PLB", "PLB"), 12: ("Ship security", "SSAS"), 13: ("RLS location", "RLS"),
           14: ("Standard test", "test"), 15: ("National test", "test")}
SERIAL_TYPE = {0: "ELT", 1: "ELT", 2: "EPIRB", 3: "ELT", 4: "EPIRB", 6: "PLB"}
KEEP = ("Protocol", "Country", "Hex ID", "23 Hex ID", "Identification", "Type", "TAC", "Serial", "MMSI",
        "Aircraft", "Vessel", "Radio call sign", "Position", "Orbitography ID", "UTC time", "Test Protocol",
        "Homing", "Frame Mode", "Battery", "GNSS Status", "Elapsed time", "Last position", "Altitude")
POS_RE = re.compile(r"Position[^:]*:\s*([\d.]+)°?\s*([NS]),\s*([\d.]+)°?\s*([EW])")


def bits_of(hexs, n):
    return [int(c) for c in bin(int(hexs, 16))[2:].zfill(n)]


def num(b, a, n):
    return int("".join(map(str, b[a:a + n])), 2)


def fgb_bid(hexs):
    """15-hex beacon ID (bits 26..85 = bits 1..60 of the payload hex)."""
    b = bits_of(hexs, len(hexs) * 4)
    return f"{num(b, 1, 60):015X}"


def fgb_basic(hexs):
    b = [0] * 24 + bits_of(hexs, len(hexs) * 4)
    country, pf = num(b, 26, 10), b[25]
    if pf:
        code = num(b, 36, 3)
        name, btype = FGB_USER.get(code, (f"User protocol {code}", None))
        if code == 3:
            btype = SERIAL_TYPE.get(num(b, 39, 3))
    else:
        code = num(b, 36, 4)
        name, btype = FGB_LOC.get(code, (f"Location protocol {code}", None))
    return name, btype or "other", country


def dec406_fields(tool, hexs):
    if not tool or not os.path.isfile(tool):
        return None
    try:
        out = subprocess.run([tool, hexs], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    lines, cname, ident, pos = [], None, None, None
    for l in out.splitlines():
        l = l.strip()
        if not l.startswith(KEEP) or l in lines or l.startswith("Coordinates"):
            continue
        lines.append(l)
        k, _, v = l.partition(":")
        v = v.strip()
        if k.strip() in ("Country", "Country Code") and "(" in v:
            cname = v[v.index("(") + 1:v.rindex(")")]
        elif k.strip() in ("Identification", "Type") and not ident:
            ident = v
        m = POS_RE.search(l)
        if m and pos is None:
            lat = float(m.group(1)) * (1 if m.group(2) == "N" else -1)
            lon = float(m.group(3)) * (1 if m.group(4) == "E" else -1)
            if (lat, lon) != (0.0, 0.0) and abs(lat) <= 90 and abs(lon) <= 180:
                pos = (lat, lon)
    return {"lines": lines[:16], "country_name": cname, "ident": ident, "pos": pos}


def epoch(utc):
    try:
        return datetime.fromisoformat(utc.replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError, AttributeError):
        return None


def init_db(con):
    con.executescript("""
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS ingest_state (
            file TEXT PRIMARY KEY, offset INTEGER NOT NULL, size INTEGER NOT NULL, updated INTEGER NOT NULL);

        CREATE TABLE IF NOT EXISTS passes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sat TEXT, sarp TEXT,
            t_start REAL, t_end REAL,
            max_el REAL, max_cn0 REAL, med_cn0 REAL, max_ebn0 REAL,
            freq_off_hz REAL, dop_rms_hz REAL,
            blocks_ok INTEGER, msgs_ok INTEGER, msgs_rt INTEGER, msgs_pb INTEGER,
            uniq_beacons INTEGER, sarp3_t0 REAL);
        CREATE INDEX IF NOT EXISTS ix_passes_t ON passes(t_start);

        CREATE TABLE IF NOT EXISTS carrier (
            t REAL PRIMARY KEY, pass_id INTEGER,
            locked INTEGER, pds_locked INTEGER,
            doppler_hz REAL, rate_hz_s REAL,
            cn0_dbhz REAL, ebn0_db REAL, mod_idx_rad REAL, bit_rate_hz REAL,
            el REAL, az REAL, rng_km REAL, sub_lat REAL, sub_lon REAL);
        CREATE INDEX IF NOT EXISTS ix_carrier_pass ON carrier(pass_id, t);

        CREATE TABLE IF NOT EXISTS pds_msgs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pass_id INTEGER, t_rx REAL, t_burst REAL,
            sarp TEXT, sat TEXT, bid TEXT, hex TEXT,
            country INTEGER, long_frame INTEGER, orbitography INTEGER,
            realtime INTEGER, latest INTEGER,
            f_406_hz REAL, pe_dbm REAL, sno_dbhz REAL,
            time_raw INTEGER, time_par_ok INTEGER, dop_par_ok INTEGER,
            bch1_flips INTEGER, bch2_flips INTEGER,
            dl_cn0 REAL, dl_ebn0 REAL,
            UNIQUE(pass_id, bid, time_raw, realtime));
        CREATE INDEX IF NOT EXISTS ix_pds_t ON pds_msgs(t_rx);
        CREATE INDEX IF NOT EXISTS ix_pds_bid ON pds_msgs(bid, t_burst);

        CREATE TABLE IF NOT EXISTS frames (
            hex TEXT PRIMARY KEY, protocol TEXT, btype TEXT, country INTEGER,
            country_name TEXT, ident TEXT, lat REAL, lon REAL, fields TEXT);

        CREATE TABLE IF NOT EXISTS geoloc (
            bid TEXT, pass_id INTEGER,
            lat REAL, lon REAL, mirror_lat REAL, mirror_lon REAL,
            f_tx_hz REAL, rms_hz REAL, mirror_rms_hz REAL,
            n_bursts INTEGER, span_s REAL, quality TEXT, truth_km REAL,
            computed REAL,
            PRIMARY KEY (bid, pass_id));

        CREATE TABLE IF NOT EXISTS sat_now (
            sat TEXT PRIMARY KEY, catnr INTEGER, sarp TEXT, agency TEXT,
            t REAL, lat REAL, lon REAL, alt REAL, el REAL, az REAL);

        CREATE TABLE IF NOT EXISTS next_passes (
            sat TEXT, sarp TEXT, aos REAL, tca REAL, los REAL, max_el REAL, dur_s INTEGER,
            PRIMARY KEY (sat, aos));
    """)
    con.execute("INSERT OR REPLACE INTO meta VALUES('schema', ?)", (str(SCHEMA_VERSION),))
    con.commit()


def ensure_frame(con, hexs, tool, seen):
    if hexs in seen:
        return
    seen.add(hexs)
    if con.execute("SELECT 1 FROM frames WHERE hex=?", (hexs,)).fetchone():
        return
    protocol, btype, country = fgb_basic(hexs)
    d = dec406_fields(tool, hexs) or {}
    pos = d.get("pos") or (None, None)
    con.execute("INSERT INTO frames VALUES(?,?,?,?,?,?,?,?,?)",
                (hexs, protocol, btype, country, d.get("country_name"), d.get("ident"),
                 pos[0], pos[1], json.dumps(d.get("lines", []))))


def open_jsonl(path):
    return gzip.open(path, "rb") if path.endswith(".gz") else open(path, "rb")


def msg_is_clean(rec):
    """Filter out low-Eb/N0 Chase-II noise hallucinations while keeping true weak-edge decodes."""
    bch1 = rec.get("bch1_flips")
    if bch1 is None:
        return True
    tp = bool(rec.get("time_par_ok"))
    dp = bool(rec.get("dop_par_ok"))
    if bch1 <= 1:
        return True
    if bch1 == 2:
        return tp or dp
    if bch1 == 3:
        eb = rec.get("dl_ebn0_db")
        return tp and dp and (eb is None or eb >= -0.5)
    return False


def ingest_files(con, files, dec406_tool, verbose=False):
    seen_frames = set()
    n_car = n_msg = n_skip = 0
    for path in sorted(files):
        ap = os.path.abspath(path)
        try:
            sz = os.path.getsize(ap)
        except OSError:
            continue
        st = con.execute("SELECT offset, size FROM ingest_state WHERE file=?", (ap,)).fetchone()
        off = st[0] if (st and sz >= st[0]) else 0
        if st and off == sz:
            continue
        with open_jsonl(ap) as f:
            if off > 0 and not ap.endswith(".gz"):
                f.seek(off)
            for raw in f:
                if not raw.endswith(b"\n"):
                    break
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                t = epoch(rec.get("utc"))
                if t is None:
                    continue
                rtype = rec.get("type")
                if rtype == "carrier":
                    locked = 1 if rec.get("locked") else 0
                    con.execute("""INSERT OR REPLACE INTO carrier
                        (t, pass_id, locked, pds_locked, doppler_hz, rate_hz_s, cn0_dbhz, ebn0_db, mod_idx_rad, bit_rate_hz)
                        VALUES (?,NULL,?,?,?,?,?,?,?,?)""",
                        (t, locked, 1 if rec.get("pds_locked") else 0,
                         rec.get("doppler_hz"), rec.get("rate_hz_s"), rec.get("cn0_dbhz"),
                         rec.get("ebn0_db"), rec.get("mod_idx_rad"), rec.get("bit_rate_hz")))
                    n_car += 1
                elif rtype == "pds_msg":
                    hexs = rec.get("hex")
                    if not hexs:
                        continue
                    if not msg_is_clean(rec):
                        n_skip += 1
                        continue
                    # Temporary negative 30-min bucket pass_id until segment_passes maps to real pass id
                    tmp_pid = -(int(t // 1800) + 1)
                    bid = fgb_bid(hexs)
                    ensure_frame(con, hexs, dec406_tool, seen_frames)
                    t_burst = None
                    if rec.get("sarp") == "COSPAS-SARP-2" and rec.get("cospas_utc_s") is not None:
                        day0 = (int(t) // 86400) * 86400
                        tb = day0 + float(rec["cospas_utc_s"])
                        if tb > t + 60.0:
                            tb -= 86400.0
                        t_burst = tb
                    con.execute("""INSERT OR IGNORE INTO pds_msgs
                        (pass_id, t_rx, t_burst, sarp, bid, hex, country, long_frame, orbitography,
                         realtime, latest, f_406_hz, pe_dbm, sno_dbhz, time_raw, time_par_ok, dop_par_ok,
                         bch1_flips, bch2_flips, dl_cn0, dl_ebn0)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (tmp_pid, t, t_burst, rec.get("sarp"), bid, hexs, rec.get("country"),
                         1 if rec.get("long") else 0, 1 if rec.get("orbitography") else 0,
                         1 if rec.get("realtime") else 0, 1 if rec.get("latest") else 0,
                         rec.get("f_406_hz"), rec.get("pe_dbm"), rec.get("sno_dbhz"),
                         rec.get("time_raw"), 1 if rec.get("time_par_ok") else 0,
                         1 if rec.get("dop_par_ok") else 0, rec.get("bch1_flips"),
                         rec.get("bch2_flips"), rec.get("dl_cn0_dbhz"), rec.get("dl_ebn0_db")))
                    n_msg += 1
            new_off = sz if ap.endswith(".gz") else f.tell()
        con.execute("INSERT OR REPLACE INTO ingest_state VALUES(?,?,?,?)", (ap, new_off, sz, int(time.time())))
    con.commit()
    if verbose or n_car or n_msg:
        print(f"rollup: ingested {n_car} carrier, {n_msg} clean pds_msg records ({n_skip} noisy skipped)")
    return n_car, n_msg


def segment_passes(con):
    """Segment real LEO satellite passes from locked carrier rows, ignoring stationary GEOSAR/local spurs."""
    rows = con.execute("""SELECT t, pds_locked, doppler_hz, cn0_dbhz
                          FROM carrier WHERE locked=1 ORDER BY t""").fetchall()
    if not rows:
        return

    # 1. Group contiguous locked carrier runs (dt <= 12 s and no huge frequency jump)
    runs = []
    cur = [rows[0]]
    for r in rows[1:]:
        prev = cur[-1]
        dt = r[0] - prev[0]
        df = abs((r[2] or 0.0) - (prev[2] or 0.0))
        if dt <= 12.0 and df < 3500.0:
            cur.append(r)
        else:
            runs.append(cur)
            cur = [r]
    runs.append(cur)

    # 2. Keep only genuine satellite runs: has PDS lock, OR >=15s with >=800 Hz Doppler sweep (not stationary spur!)
    sat_pts = []
    for run in runs:
        has_pds = any(r[1] for r in run)
        dops = [r[2] for r in run if r[2] is not None]
        dop_span = (max(dops) - min(dops)) if len(dops) >= 2 else 0.0
        dur = run[-1][0] - run[0][0]
        if has_pds or (dur >= 15.0 and dop_span >= 800.0):
            sat_pts.extend(run)

    if not sat_pts:
        return
    sat_pts.sort(key=lambda r: r[0])

    # 3. Merge satellite points within PASS_GAP_S into discrete passes
    clusters = [[sat_pts[0]]]
    for r in sat_pts[1:]:
        if r[0] - clusters[-1][-1][0] <= PASS_GAP_S:
            clusters[-1].append(r)
        else:
            clusters.append([r])

    valid_clusters = [c for c in clusters if len(c) >= 15 or sum(1 for r in c if r[1]) >= 3]

    # 4. Rebuild pass rows cleanly (fast, idempotent, stable 1..N pass IDs)
    con.execute("UPDATE carrier SET pass_id=NULL")
    con.execute("UPDATE pds_msgs SET pass_id = -id")
    con.execute("DELETE FROM passes")
    con.execute("DELETE FROM sqlite_sequence WHERE name='passes'")
    con.execute("DELETE FROM geoloc")
    for c in valid_clusters:
        ts, te = c[0][0], c[-1][0]
        cur = con.execute("INSERT INTO passes (t_start, t_end) VALUES (?, ?)", (ts, te))
        pid = cur.lastrowid
        # Assign carrier points belonging to this cluster
        con.executemany("UPDATE carrier SET pass_id=? WHERE t=?", [(pid, r[0]) for r in c])
        # Assign pds_msgs within [ts - 15, te + 15], deduplicating safely
        mids = con.execute("SELECT id FROM pds_msgs WHERE t_rx >= ? AND t_rx <= ?", (ts - 15.0, te + 15.0)).fetchall()
        for (mid,) in mids:
            try:
                con.execute("UPDATE pds_msgs SET pass_id=? WHERE id=?", (pid, mid))
            except sqlite3.IntegrityError:
                con.execute("DELETE FROM pds_msgs WHERE id=?", (mid,))
    # Remove orphan pds_msgs not belonging to any real pass
    con.execute("DELETE FROM pds_msgs WHERE pass_id <= 0")
    con.commit()


def update_passes_and_geoloc(con, sats, obs, verbose=False, force=False):
    # Skip expensive re-segmentation/geolocation when nothing new arrived unless forced
    has_passes = con.execute("SELECT COUNT(*) FROM passes").fetchone()[0] > 0
    if force or not has_passes:
        segment_passes(con)
        passes = con.execute("SELECT id, t_start, t_end, sat FROM passes ORDER BY t_start").fetchall()
    else:
        passes = []
    for pid, ts, te, old_sat in passes:
        crows = con.execute("SELECT t, doppler_hz, cn0_dbhz, ebn0_db, pds_locked FROM carrier WHERE pass_id=? AND locked=1 ORDER BY t",
                            (pid,)).fetchall()
        pds_pts = [(r[0], r[1]) for r in crows if r[4] and r[1] is not None]
        id_pts = pds_pts if len(pds_pts) >= 5 else [(r[0], r[1]) for r in crows if r[1] is not None]

        sat_name, freq_off, dop_rms = old_sat, None, None
        if id_pts and sats and obs is not None:
            sat_name, freq_off, dop_rms = leosat.identify_pass(id_pts, obs, sats)

        sat_obj = sats[sat_name]["sat"] if (sat_name and sat_name in sats) else None
        max_el = None
        good_crows = []
        if sat_obj is not None and obs is not None:
            for r in crows:
                st = leosat.sat_state(sat_obj, r[0])
                if st is None:
                    continue
                rng, rr, el, az = leosat.look(st[0], st[1], obs)
                pred_dop = -rr / leosat.C_KM_S * leosat.DOWNLINK_HZ
                # Drop any stray off-Doppler spur point that happened to occur during the pass window
                if freq_off is not None and r[1] is not None and abs((r[1] - pred_dop) - freq_off) > 2500.0:
                    con.execute("UPDATE carrier SET pass_id=NULL WHERE t=?", (r[0],))
                    continue
                sla, slo, _ = leosat.subpoint(st[0])
                if max_el is None or el > max_el:
                    max_el = el
                con.execute("UPDATE carrier SET el=?, az=?, rng_km=?, sub_lat=?, sub_lon=? WHERE t=?",
                            (round(el, 2), round(az, 2), round(rng, 1), round(sla, 4), round(slo, 4), r[0]))
                good_crows.append(r)
        else:
            good_crows = crows

        cn0s = [r[2] for r in good_crows if r[2] is not None and r[2] > 15.0]
        pds_ebn0s = [r[3] for r in good_crows if r[4] and r[3] is not None]
        ebn0s = pds_ebn0s if pds_ebn0s else [r[3] for r in good_crows if r[3] is not None and (r[2] or 0) >= 30.0]

        # Determine true SARP kind for this pass
        expected_sarp = sats[sat_name]["sarp"] if (sat_name and sat_name in sats) else None
        if expected_sarp:
            # Drop rare cross-format false matches (e.g. 1 Cospas match inside a 3500-msg MetOp-B pass)
            con.execute("DELETE FROM pds_msgs WHERE pass_id=? AND sarp != ?", (pid, expected_sarp))

        mrows = con.execute("""SELECT p.id, p.t_rx, p.sarp, p.bid, p.realtime, p.time_raw, p.time_par_ok,
                                      p.dop_par_ok, p.f_406_hz, f.lat, f.lon
                               FROM pds_msgs p LEFT JOIN frames f ON f.hex=p.hex
                               WHERE p.pass_id=?""", (pid,)).fetchall()
        sarp_kind = expected_sarp or (mrows[0][2] if mrows else None)
        t0_mod = None
        if mrows and sarp_kind == "SARP-3":
            mdicts = [{"id": r[0], "t_rx": r[1], "bid": r[3], "realtime": r[4], "time_raw": r[5],
                       "time_par_ok": r[6], "dop_par_ok": r[7], "f_406_hz": r[8], "lat": r[9], "lon": r[10]}
                      for r in mrows]
            t0_mod = leosat.calibrate_sarp3_time(mdicts, sat=sat_obj)
            # Fallback: borrow recent calibrated SARP-3 clock origin from same satellite (20ms counter doesn't reset!)
            if t0_mod is None and sat_name:
                prev = con.execute("SELECT sarp3_t0 FROM passes WHERE sat=? AND sarp3_t0 IS NOT NULL ORDER BY ABS(t_start - ?) LIMIT 1",
                                   (sat_name, ts)).fetchone()
                if prev:
                    t0_mod = prev[0]
            if t0_mod is not None:
                for md in mdicts:
                    tb = leosat.resolve_sarp3_utc(md["t_rx"], md["time_raw"], t0_mod)
                    con.execute("UPDATE pds_msgs SET t_burst=?, sat=? WHERE id=?", (tb, sat_name, md["id"]))
        elif mrows and sat_name:
            con.execute("UPDATE pds_msgs SET sat=? WHERE pass_id=?", (sat_name, pid))

        n_ok = len(mrows)
        # Drop empty unattributed drifting-spur clusters rather than cluttering the passes table
        if sat_name is None and n_ok == 0 and (obs is not None or not pds_pts):
            con.execute("UPDATE carrier SET pass_id=NULL WHERE pass_id=?", (pid,))
            con.execute("DELETE FROM passes WHERE id=?", (pid,))
            continue
        n_rt = sum(1 for r in mrows if r[4])
        n_pb = n_ok - n_rt
        n_uniq = len({r[3] for r in mrows})
        t_start_clean = good_crows[0][0] if good_crows else ts
        t_end_clean = good_crows[-1][0] if good_crows else te
        con.execute("""UPDATE passes SET sat=?, sarp=?, t_start=?, t_end=?, max_el=?, max_cn0=?, med_cn0=?, max_ebn0=?,
                       freq_off_hz=?, dop_rms_hz=?, msgs_ok=?, msgs_rt=?, msgs_pb=?, uniq_beacons=?, sarp3_t0=?
                       WHERE id=?""",
                    (sat_name, sarp_kind, t_start_clean, t_end_clean, max_el,
                     max(cn0s) if cn0s else None, statistics.median(cn0s) if cn0s else None,
                     max(ebn0s) if ebn0s else None, freq_off, dop_rms,
                     n_ok, n_rt, n_pb, n_uniq, t0_mod, pid))

        # Single-satellite LEO Doppler geolocation for every beacon with >=4 bursts in this pass
        if sat_obj is not None:
            by_bid = {}
            for r in con.execute("""SELECT p.bid, p.t_burst, p.f_406_hz, f.lat, f.lon
                                    FROM pds_msgs p LEFT JOIN frames f ON f.hex=p.hex
                                    WHERE p.pass_id=? AND p.t_burst IS NOT NULL AND p.dop_par_ok=1 AND p.time_par_ok=1""",
                                 (pid,)).fetchall():
                by_bid.setdefault(r[0], []).append(r)
            for bid, blist in by_bid.items():
                if len(blist) < 4:
                    continue
                blist.sort(key=lambda x: x[1])
                clusters = [[blist[0]]]
                for item in blist[1:]:
                    if item[1] - clusters[-1][-1][1] > 1200.0:
                        clusters.append([item])
                    else:
                        clusters[-1].append(item)
                best_cl = max(clusters, key=len)
                if len(best_cl) < 4:
                    continue
                sol = leosat.geolocate_doppler([(x[1], x[2]) for x in best_cl], sat_obj)
                if sol is None or sol["quality"] != "good":
                    continue
                t_lat, t_lon = best_cl[0][3], best_cl[0][4]
                truth_km = leosat.haversine_km(sol["lat"], sol["lon"], t_lat, t_lon) if (t_lat is not None and t_lon is not None) else None
                con.execute("""INSERT OR REPLACE INTO geoloc
                    (bid, pass_id, lat, lon, mirror_lat, mirror_lon, f_tx_hz, rms_hz, mirror_rms_hz,
                     n_bursts, span_s, quality, truth_km, computed)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (bid, pid, sol["lat"], sol["lon"], sol["mirror_lat"], sol["mirror_lon"],
                     sol["f_tx_hz"], sol["rms_hz"], sol["mirror_rms_hz"], sol["n_bursts"],
                     sol["span_s"], sol["quality"], truth_km, time.time()))
                if verbose:
                    err_s = f" (truth err {truth_km:.1f} km)" if truth_km is not None else ""
                    print(f"  geoloc {bid} ({sol['quality']}): {sol['lat']:.3f}, {sol['lon']:.3f} rms={sol['rms_hz']:.2f} Hz n={sol['n_bursts']}{err_s}")

    # Prune any legacy non-'good' geoloc rows or empty unattributed passes on idle ticks too
    con.execute("DELETE FROM geoloc WHERE quality != 'good'")
    if obs is not None:
        con.execute("UPDATE carrier SET pass_id=NULL WHERE pass_id IN (SELECT id FROM passes WHERE sat IS NULL AND msgs_ok=0)")
        con.execute("DELETE FROM passes WHERE sat IS NULL AND msgs_ok=0")

    # Refresh live satellite positions & upcoming passes
    if sats:
        now = time.time()
        con.execute("DELETE FROM sat_now")
        for name, info in sats.items():
            st = leosat.sat_state(info["sat"], now)
            if st is None:
                continue
            sla, slo, alt = leosat.subpoint(st[0])
            el = az = None
            if obs is not None:
                _, _, el, az = leosat.look(st[0], st[1], obs)
            con.execute("INSERT INTO sat_now VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (name, info["catnr"], info["sarp"], info["agency"], now, sla, slo, alt, el, az))
        if obs is not None:
            con.execute("DELETE FROM next_passes")
            for p in leosat.predict_passes(sats, obs, hours=24.0, min_el=5.0, t_start=now):
                con.execute("INSERT OR REPLACE INTO next_passes VALUES(?,?,?,?,?,?,?)",
                            (p["sat"], p["sarp"], p["aos"], p["tca"], p["los"], p["max_el"], p["dur_s"]))
    con.commit()


def main():
    ap = argparse.ArgumentParser(description="LEOSAR Observatory archive rollup")
    ap.add_argument("--archive", help="Directory containing leosar-YYYY-MM-DD.jsonl[.gz]")
    ap.add_argument("--db", default="leosar_observatory.db", help="SQLite DB path")
    ap.add_argument("--dec406", help="Path to dec406_hex binary")
    ap.add_argument("--where", help="Station LAT,LON (e.g. 31.414,-86.067)")
    ap.add_argument("--tle", help="Explicit TLE file path")
    ap.add_argument("--tle-dir", help="Directory to cache fetched LEOSAR TLEs")
    ap.add_argument("--no-fetch", action="store_true", help="Do not fetch TLEs over network")
    ap.add_argument("--recompute", action="store_true", help="Force full pass re-segmentation and geolocation")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("files", nargs="*", help="Extra JSONL files to ingest")
    args = ap.parse_args()

    files = list(args.files)
    if args.archive:
        files.extend(glob.glob(os.path.join(args.archive, "leosar-*.jsonl")))
        files.extend(glob.glob(os.path.join(args.archive, "leosar-*.jsonl.gz")))

    obs = None
    if args.where and args.where.strip():
        la, lo = map(float, args.where.strip().split(","))
        obs = leosat.ecef(la, lo, 0.0)

    con = sqlite3.connect(args.db, timeout=10)
    init_db(con)
    n_car, n_msg = ingest_files(con, files, args.dec406, verbose=args.verbose)
    # Re-segment only when new messages or >=15 new carrier samples arrived (keeps idle 1-min runs <0.2s)
    recent_new = (n_msg > 0) or (n_car >= 15)
    sats = leosat.load_tles(tle_path=args.tle, tle_dir=args.tle_dir, allow_fetch=not args.no_fetch)
    update_passes_and_geoloc(con, sats, obs, verbose=args.verbose, force=recent_new or args.recompute)
    con.close()


if __name__ == "__main__":
    main()
