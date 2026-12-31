#!/usr/bin/env python3
# Copyright (c) 2026 Mike Brown
# SPDX-License-Identifier: GPL-3.0-or-later
"""
On-demand Tier-2 public enrichment with dedicated SQLite cache (enrich.db).
Never called automatically during rollup or receiver operation — strictly triggered
when an operator clicks "Look up airframe & weather" in the dashboard.

Sources (no API keys required):
  - hexdb.io             -> aircraft manufacturer, model, ICAO type code (owner PII stripped!)
  - api.planespotters.net -> public thumbnail photo + photographer attribution link
  - aviationweather.gov  -> official NOAA/NWS METAR at nearest reporting station
"""

import collections
import json
import os
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import context

UA = "SARSAT-Observatory/0.2.3 (https://github.com/mebrown47/meosar-observatory)"
TTL_AIRCRAFT_OK = 30 * 86400     # 30 days for airframe & photo
TTL_AIRCRAFT_MISS = 86400        # 24 hours for negative hits
TTL_METAR = 20 * 60              # 20 minutes for live METAR weather
MAX_FETCH_PER_MIN = 30           # simple abuse guard on public-facing dashboards

_ICAO_RE = re.compile(r"^[0-9A-F]{6}$")
_APT_RE = re.compile(r"^[A-Z0-9]{3,5}$")

_lock = threading.Lock()
_recent_fetches = collections.deque()


def _init_db(path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    con = sqlite3.connect(path, timeout=5)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("""CREATE TABLE IF NOT EXISTS cache (
        k TEXT PRIMARY KEY,
        val TEXT NOT NULL,
        fetched REAL NOT NULL,
        ttl REAL NOT NULL
    )""")
    con.commit()
    return con


def _cache_get(con, key):
    r = con.execute("SELECT val, fetched, ttl FROM cache WHERE k=?", (key,)).fetchone()
    if not r:
        return None, None
    val_s, fetched, ttl = r
    if time.time() - fetched > ttl:
        return None, None
    try:
        return json.loads(val_s), fetched
    except json.JSONDecodeError:
        return None, None


def _cache_put(con, key, val, ttl):
    now = time.time()
    con.execute("INSERT OR REPLACE INTO cache (k, val, fetched, ttl) VALUES (?, ?, ?, ?)",
                (key, json.dumps(val), now, ttl))
    con.commit()
    return now


def _rate_allow():
    now = time.time()
    while _recent_fetches and now - _recent_fetches[0] > 60.0:
        _recent_fetches.popleft()
    if len(_recent_fetches) >= MAX_FETCH_PER_MIN:
        return False
    _recent_fetches.append(now)
    return True


def _http_json(url, timeout=5.0):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            raw = resp.read(262144).decode("utf-8", errors="ignore")
            return json.loads(raw) if raw.strip() else None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def _fetch_aircraft(icao24):
    data = _http_json(f"https://hexdb.io/api/v1/aircraft/{icao24}")
    if not isinstance(data, dict) or not (data.get("Manufacturer") or data.get("Type") or data.get("Registration")):
        return {"found": False}
    # Deliberately omit RegisteredOwners to avoid surfacing private individual PII on public ports.
    return {
        "found": True,
        "icao24": icao24,
        "registration": (data.get("Registration") or "").strip() or None,
        "manufacturer": (data.get("Manufacturer") or "").strip() or None,
        "model": (data.get("Type") or "").strip() or None,
        "icao_type": (data.get("ICAOTypeCode") or "").strip() or None,
        "source": "hexdb.io",
    }


def _fetch_photo(icao24):
    data = _http_json(f"https://api.planespotters.net/pub/photos/hex/{icao24}")
    photos = data.get("photos") if isinstance(data, dict) else None
    if not photos:
        return {"found": False}
    p = photos[0]
    thumb = (p.get("thumbnail") or {}).get("src")
    if not thumb:
        return {"found": False}
    return {
        "found": True,
        "thumb": thumb,
        "link": p.get("link") or "",
        "photographer": p.get("photographer") or "",
        "source": "planespotters.net",
    }


def _parse_metar_entry(m, ref_lat=None, ref_lon=None):
    lat = m.get("lat")
    lon = m.get("lon")
    km = None
    if ref_lat is not None and ref_lon is not None and lat is not None and lon is not None:
        km = round(context.haversine_bearing(ref_lat, ref_lon, float(lat), float(lon))[0], 1)
    return {
        "found": True,
        "station": m.get("icaoId") or "",
        "name": m.get("name") or "",
        "km": km,
        "flt_cat": m.get("fltCat") or "",
        "temp_c": m.get("temp"),
        "dewp_c": m.get("dewp"),
        "wdir": m.get("wdir"),
        "wspd_kt": m.get("wspd"),
        "wgst_kt": m.get("wgst"),
        "visib": str(m.get("visib")) if m.get("visib") is not None else "",
        "cover": m.get("cover") or "",
        "obs_time": m.get("obsTime"),
        "raw": (m.get("rawOb") or "").strip(),
        "source": "aviationweather.gov",
    }


def _fetch_metar(apt_code=None, lat=None, lon=None):
    # 1. Try exact nearest airport ICAO code first
    if apt_code and _APT_RE.match(apt_code):
        rows = _http_json(f"https://aviationweather.gov/api/data/metar?ids={urllib.parse.quote(apt_code)}&format=json")
        if isinstance(rows, list) and rows:
            return _parse_metar_entry(rows[0], lat, lon)
    # 2. Fallback: bounding box around beacon coordinates (picks closest reporting METAR station)
    if lat is not None and lon is not None:
        for d in (0.75, 2.0):
            bbox = f"{lat - d:.3f},{lon - d:.3f},{lat + d:.3f},{lon + d:.3f}"
            rows = _http_json(f"https://aviationweather.gov/api/data/metar?bbox={bbox}&format=json")
            if isinstance(rows, list) and rows:
                parsed = [_parse_metar_entry(m, lat, lon) for m in rows if m.get("rawOb")]
                parsed = [p for p in parsed if p["km"] is not None]
                if parsed:
                    parsed.sort(key=lambda p: p["km"])
                    return parsed[0]
    return {"found": False}


def enrich(cache_db, icao24=None, tail=None, apt=None, lat=None, lon=None, cache_only=False):
    """
    On-demand Tier-2 lookup (or cache-only peek).
    Returns dict with optional `aircraft`, `photo`, `metar`, and `cached` flags.
    """
    if icao24:
        icao24 = str(icao24).strip().upper()
        if not _ICAO_RE.match(icao24):
            icao24 = None
    if not icao24 and tail:
        icao24 = context.n_number_to_icao24(tail)
    if apt:
        apt = str(apt).strip().upper()
        if not _APT_RE.match(apt):
            apt = None
    try:
        lat = None if lat is None or lat == "" else float(lat)
        lon = None if lon is None or lon == "" else float(lon)
        if lat is not None and (abs(lat) > 90 or abs(lon) > 180):
            lat = lon = None
    except (TypeError, ValueError):
        lat = lon = None

    out = {"icao24": icao24, "aircraft": None, "photo": None, "metar": None, "rate_limited": False}
    if not cache_db:
        return out

    with _lock:
        try:
            con = _init_db(cache_db)
        except OSError as e:
            out["error"] = str(e)
            return out
        try:
            # --- Aircraft + Photo ---
            if icao24:
                ac_key = f"ac:{icao24}"
                ac, ac_t = _cache_get(con, ac_key)
                if ac is not None:
                    out["aircraft"] = {**ac, "cached": True, "fetched": ac_t}
                elif not cache_only:
                    if _rate_allow():
                        ac = _fetch_aircraft(icao24)
                        t = _cache_put(con, ac_key, ac, TTL_AIRCRAFT_OK if ac.get("found") else TTL_AIRCRAFT_MISS)
                        out["aircraft"] = {**ac, "cached": False, "fetched": t}
                    else:
                        out["rate_limited"] = True

                ph_key = f"ph:{icao24}"
                ph, ph_t = _cache_get(con, ph_key)
                if ph is not None:
                    out["photo"] = {**ph, "cached": True, "fetched": ph_t}
                elif not cache_only and not out["rate_limited"]:
                    if _rate_allow():
                        ph = _fetch_photo(icao24)
                        t = _cache_put(con, ph_key, ph, TTL_AIRCRAFT_OK if ph.get("found") else TTL_AIRCRAFT_MISS)
                        out["photo"] = {**ph, "cached": False, "fetched": t}
                    else:
                        out["rate_limited"] = True

            # --- Nearest METAR weather ---
            if apt or (lat is not None and lon is not None):
                m_key = f"wx:{apt or ''}:{'' if lat is None else round(lat, 1)},{'' if lon is None else round(lon, 1)}"
                wx, wx_t = _cache_get(con, m_key)
                if wx is not None:
                    out["metar"] = {**wx, "cached": True, "fetched": wx_t}
                elif not cache_only and not out["rate_limited"]:
                    if _rate_allow():
                        wx = _fetch_metar(apt_code=apt, lat=lat, lon=lon)
                        t = _cache_put(con, m_key, wx, TTL_METAR)
                        out["metar"] = {**wx, "cached": False, "fetched": t}
                    else:
                        out["rate_limited"] = True
        finally:
            con.close()
    return out
