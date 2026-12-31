#!/usr/bin/env python3
# Copyright (c) 2026 Mike Brown
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Offline Tier-1 beacon context enrichment for SARSAT Observatory.
Stdlib only, zero runtime network calls:
  - Structured ID extraction (ICAO 24-bit hex, aircraft tail/registration, MMSI, callsign, TAC)
  - Offline FAA ICAO24 <-> US N-number resolution (A00001..ADF7C7)
  - Offline C/S T.001 Modified Baudot tail/MMSI extraction from raw FGB hex
  - Offline Cospas-Sarsat TAC hardware lookup (data/tacs.json)
  - Offline nearest-airport lookup & station range/bearing (data/airports.tsv.gz)
  - Signal & activation forensics (duration, cadence, Eb/N0 trend, motion)
  - One-click external context links (ADS-B Exchange, FAA, FlightAware, SkyVector, CalTopo, MarineTraffic, ...)
"""

import gzip
import json
import math
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

_N_ALPHA = "ABCDEFGHJKLMNPQRSTUVWXYZ"   # 24 letters (no I, O)
_CARDINALS = ("N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
              "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW")

# C/S T.001 / T.018 6-bit Modified Baudot table
_BAUDOT = {
    0b000001: "5", 0b000011: "9", 0b001010: "4", 0b001100: "8",
    0b001101: "0", 0b010000: "3", 0b010101: "6", 0b010111: "/",
    0b011000: "-", 0b011001: "2", 0b011100: "7", 0b011101: "1",
    0b100001: "T", 0b100011: "O", 0b100100: " ", 0b100101: "H",
    0b100110: "N", 0b100111: "M", 0b101001: "L", 0b101010: "R",
    0b101011: "G", 0b101100: "I", 0b101101: "P", 0b101110: "C",
    0b101111: "V", 0b110000: "E", 0b110001: "Z", 0b110010: "D",
    0b110011: "B", 0b110100: "S", 0b110101: "Y", 0b110110: "F",
    0b110111: "X", 0b111000: "A", 0b111001: "W", 0b111010: "J",
    0b111100: "U", 0b111101: "Q", 0b111110: "K",
}

_ICAO_RES = (
    re.compile(r"\bICAO24\s*:\s*([0-9A-Fa-f]{6})\b"),
    re.compile(r"\bAircraft\s+Address\s*:\s*([0-9A-Fa-f]{6})\b", re.I),
    re.compile(r"\bAircraft\s+([0-9A-Fa-f]{6})\b"),
)
_MMSI_RE = re.compile(r"\bMMSI\s*:\s*([0-9]{6,9})\b", re.I)
_TAC_RES = (
    re.compile(r"\bTAC\s+Number\s*:\s*(\d+)\b", re.I),
    re.compile(r"\bType\s+Approval\s*:\s*(\d+)\b", re.I),
    re.compile(r"\bTAC\s*:\s*(\d+)\b", re.I),
    re.compile(r"\bC/S\s+Cert\s*:\s*(\d+)\b", re.I),
)
_VESSEL_ID_RE = re.compile(r"^Vessel ID:\s*(.+)$", re.I)
_CALLSIGN_RE = re.compile(r"^Radio call sign:\s*([A-Z0-9/-]{3,9})\b", re.I)
_TAIL_LIKE_RE = re.compile(r"^[A-Z0-9][A-Z0-9-]{2,7}$")

_tacs_cache = None
_airports_grid = None


def icao24_to_n_number(icao_hex):
    """Exact offline FAA mapping from US ICAO 24-bit hex (A00001..ADF7C7) to N-number."""
    if not icao_hex:
        return None
    try:
        val = int(str(icao_hex).strip(), 16)
    except ValueError:
        return None
    if val < 0xA00001 or val > 0xADF7C7:
        return None
    off = val - 0xA00001
    d1 = off // 101711 + 1
    r1 = off % 101711
    if r1 == 0:
        return f"N{d1}"
    r1 -= 1
    if r1 < 600:
        c1, rem = _N_ALPHA[r1 // 25], r1 % 25
        return f"N{d1}{c1}" if rem == 0 else f"N{d1}{c1}{_N_ALPHA[rem - 1]}"
    r1 -= 600
    d2, r2 = r1 // 10111, r1 % 10111
    if r2 == 0:
        return f"N{d1}{d2}"
    r2 -= 1
    if r2 < 600:
        c1, rem = _N_ALPHA[r2 // 25], r2 % 25
        return f"N{d1}{d2}{c1}" if rem == 0 else f"N{d1}{d2}{c1}{_N_ALPHA[rem - 1]}"
    r2 -= 600
    d3, r3 = r2 // 951, r2 % 951
    if r3 == 0:
        return f"N{d1}{d2}{d3}"
    r3 -= 1
    if r3 < 600:
        c1, rem = _N_ALPHA[r3 // 25], r3 % 25
        return f"N{d1}{d2}{d3}{c1}" if rem == 0 else f"N{d1}{d2}{d3}{c1}{_N_ALPHA[rem - 1]}"
    r3 -= 600
    d4, r4 = r3 // 35, r3 % 35
    if r4 == 0:
        return f"N{d1}{d2}{d3}{d4}"
    r4 -= 1
    if r4 < 24:
        return f"N{d1}{d2}{d3}{d4}{_N_ALPHA[r4]}"
    d5 = r4 - 24
    return f"N{d1}{d2}{d3}{d4}{d5}"


def n_number_to_icao24(tail):
    """Exact inverse FAA mapping from US N-number (N1..N99999) to 6-hex ICAO 24-bit address."""
    if not tail:
        return None
    s = str(tail).strip().upper()
    if len(s) < 2 or len(s) > 6 or s[0] != "N" or s[1] not in "123456789":
        return None
    rest = s[1:]
    off = (int(rest[0]) - 1) * 101711
    tail_s = rest[1:]
    if not tail_s:
        return f"{0xA00001 + off:06X}"

    def _suffix_off(suf):
        if len(suf) == 1:
            idx = _N_ALPHA.find(suf)
            return None if idx < 0 else idx * 25
        if len(suf) == 2:
            i1, i2 = _N_ALPHA.find(suf[0]), _N_ALPHA.find(suf[1])
            return None if (i1 < 0 or i2 < 0) else i1 * 25 + 1 + i2
        return None

    off += 1
    if not tail_s[0].isdigit():
        so = _suffix_off(tail_s)
        return None if so is None else f"{0xA00001 + off + so:06X}"
    off += 600 + int(tail_s[0]) * 10111
    tail_s = tail_s[1:]
    if not tail_s:
        return f"{0xA00001 + off:06X}"

    off += 1
    if not tail_s[0].isdigit():
        so = _suffix_off(tail_s)
        return None if so is None else f"{0xA00001 + off + so:06X}"
    off += 600 + int(tail_s[0]) * 951
    tail_s = tail_s[1:]
    if not tail_s:
        return f"{0xA00001 + off:06X}"

    off += 1
    if not tail_s[0].isdigit():
        so = _suffix_off(tail_s)
        return None if so is None else f"{0xA00001 + off + so:06X}"
    off += 600 + int(tail_s[0]) * 35
    tail_s = tail_s[1:]
    if not tail_s:
        return f"{0xA00001 + off:06X}"

    if len(tail_s) != 1:
        return None
    off += 1
    if tail_s[0].isdigit():
        off += 24 + int(tail_s[0])
    else:
        idx = _N_ALPHA.find(tail_s[0])
        if idx < 0:
            return None
        off += idx
    return f"{0xA00001 + off:06X}"


def baudot_from_fgb_hex(hexs):
    """Extract Baudot registration (Aviation User) or MMSI/callsign (Maritime User) from FGB hex."""
    if not hexs or len(hexs) not in (22, 28, 30, 36):
        return {}
    try:
        raw = bin(int(hexs, 16))[2:].zfill(len(hexs) * 4)
    except ValueError:
        return {}
    # FGB stored hex starts at T.001 bit 25 (index 0 in raw -> bit 25; prefix 24 zeros for 1-based indexing)
    b = "0" * 24 + raw
    if len(b) < 82:
        return {}
    pf = int(b[25], 2)
    if pf != 1:
        return {}
    ucode = int(b[36:39], 2)
    if ucode == 1:  # Aviation User Protocol: 7 x 6-bit Modified Baudot (bits 40..81, 0-based 39..80)
        chars = []
        for i in range(7):
            c = _BAUDOT.get(int(b[39 + i * 6:45 + i * 6], 2))
            if c is None:
                return {}
            chars.append(c)
        reg = "".join(chars).strip()
        if len(reg) >= 3 and _TAIL_LIKE_RE.match(reg) and not reg.isdigit():
            return {"tail": reg}
    elif ucode == 2:  # Maritime User Protocol: 6 x 6-bit Modified Baudot (bits 40..75, 0-based 39..74)
        chars = []
        for i in range(6):
            c = _BAUDOT.get(int(b[39 + i * 6:45 + i * 6], 2))
            if c is None:
                return {}
            chars.append(c)
        val = "".join(chars).strip()
        if len(val) == 6 and val.isdigit():
            return {"mmsi_last6": val}
        if len(val) >= 3 and _TAIL_LIKE_RE.match(val):
            return {"callsign": val}
    return {}


def _load_tacs():
    global _tacs_cache
    if _tacs_cache is not None:
        return _tacs_cache
    path = os.path.join(DATA_DIR, "tacs.json")
    try:
        with open(path, encoding="utf-8") as f:
            _tacs_cache = json.load(f)
    except OSError:
        _tacs_cache = {}
    return _tacs_cache


def lookup_tac(tac_num):
    """Return (manufacturer, model, beacon_type) for an official Cospas-Sarsat TAC, or None."""
    if tac_num is None:
        return None
    entry = _load_tacs().get(str(int(tac_num)))
    if not entry:
        return None
    return {"tac": int(tac_num), "mfr": entry[0], "model": entry[1], "type": entry[2]}


def _load_airports():
    global _airports_grid
    if _airports_grid is not None:
        return _airports_grid
    grid = {}
    path = os.path.join(DATA_DIR, "airports.tsv.gz")
    if os.path.isfile(path):
        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 5:
                        continue
                    code, name, cc = parts[0], parts[1], parts[2]
                    lat, lon = float(parts[3]), float(parts[4])
                    key = (int(math.floor(lat)), int(math.floor(lon)))
                    grid.setdefault(key, []).append((code, name, cc, lat, lon))
        except (OSError, ValueError):
            pass
    _airports_grid = grid
    return _airports_grid


def haversine_bearing(lat1, lon1, lat2, lon2):
    """Return (distance_km, initial_bearing_deg) from (lat1, lon1) to (lat2, lon2)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    km = 12742.0 * math.asin(min(1.0, math.sqrt(a)))
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    brg = (math.degrees(math.atan2(y, x)) + 360.0) % 360.0
    return km, brg


def cardinal(deg):
    return _CARDINALS[int((deg + 11.25) // 22.5) % 16]


def nearest_airport(lat, lon, max_km=250.0):
    """Find nearest airport within max_km using a 1x1 deg spatial grid. Returns dict or None."""
    if lat is None or lon is None:
        return None
    grid = _load_airports()
    if not grid:
        return None
    lat0, lon0 = int(math.floor(lat)), int(math.floor(lon))
    # Search expanding degree rings so typical inland hits resolve on ring 1 (< 0.1 ms)
    best = None
    best_km = max_km + 1.0
    cos_lat = max(0.15, math.cos(math.radians(lat)))
    for r_lat in (1, 3):
        r_lon = min(10, int(math.ceil(r_lat / cos_lat)) + 1)
        for dlat in range(-r_lat, r_lat + 1):
            la = lat0 + dlat
            if la < -90 or la > 90:
                continue
            for dlon in range(-r_lon, r_lon + 1):
                lo = ((lon0 + dlon + 180) % 360) - 180
                for code, name, cc, alat, alon in grid.get((la, lo), ()):
                    km, brg_from_apt = haversine_bearing(alat, alon, lat, lon)
                    if km < best_km:
                        best_km = km
                        best = {
                            "code": code, "name": name, "country": cc,
                            "km": round(km, 1), "bearing": round(brg_from_apt, 0),
                            "cardinal": cardinal(brg_from_apt),
                        }
        if best is not None and best_km <= r_lat * 85.0:
            break
    return best if (best and best["km"] <= max_km) else None


def station_vector(lat, lon, where):
    """Return distance & bearing from station `where` ({lat, lon}) to beacon (lat, lon)."""
    if lat is None or lon is None or not where:
        return None
    km, brg = haversine_bearing(where["lat"], where["lon"], lat, lon)
    return {"km": round(km, 1), "bearing": round(brg, 0), "cardinal": cardinal(brg)}


def extract_ids(fields=None, ident="", btype="", country=None, tac=None, hexs=""):
    """Extract normalized identifiers (icao24, tail, mmsi, callsign, tac) from frame data."""
    lines = list(fields or [])
    text = "\n".join(lines + ([ident] if ident else []))

    icao24 = None
    for pat in _ICAO_RES:
        m = pat.search(text)
        if m:
            cand = m.group(1).upper()
            if cand != "000000" and cand != "FFFFFF":
                icao24 = cand
                break

    tail = None
    tail_source = None
    callsign = None
    mmsi = None

    # Check V2G Vessel ID line (may hold registration, MMSI, ICAO24, or call sign)
    for l in lines:
        mv = _VESSEL_ID_RE.match(l.strip())
        if mv:
            v = mv.group(1).strip()
            if v and v.lower() not in ("none", "reserved type", "no registration", "no call sign", "no mmsi available"):
                if not mmsi:
                    mm = _MMSI_RE.search(v)
                    if mm:
                        mmsi = mm.group(1)
                if not icao24:
                    for pat in _ICAO_RES:
                        mi = pat.search(v)
                        if mi:
                            icao24 = mi.group(1).upper()
                            break
                if not tail and btype == "ELT" and _TAIL_LIKE_RE.match(v) and not v.isdigit() and ":" not in v:
                    tail, tail_source = v.upper(), "frame"
        mc = _CALLSIGN_RE.match(l.strip())
        if mc and not callsign:
            callsign = mc.group(1).upper()

    # Check MMSI anywhere in text
    if not mmsi:
        mm = _MMSI_RE.search(text)
        if mm:
            raw_m = mm.group(1)
            # dec406_v1g prints 6-digit MMSI with %09u (leading 000): prepend 3-digit country MID
            if len(raw_m) == 9 and raw_m.startswith("000") and country and 201 <= int(country) <= 775:
                mmsi = f"{int(country):03d}{raw_m[3:]}"
            elif len(raw_m) == 6 and country and 201 <= int(country) <= 775:
                mmsi = f"{int(country):03d}{raw_m}"
            elif len(raw_m) == 9 and not raw_m.startswith("000"):
                mmsi = raw_m

    # Fallback: decode Baudot directly from FGB hex for Aviation User / Maritime User protocols
    if hexs and (not tail or (not mmsi and not callsign)):
        bd = baudot_from_fgb_hex(hexs)
        if not tail and "tail" in bd:
            tail, tail_source = bd["tail"], "baudot"
        if not mmsi and "mmsi_last6" in bd and country and 201 <= int(country) <= 775:
            mmsi = f"{int(country):03d}{bd['mmsi_last6']}"
        if not callsign and "callsign" in bd:
            callsign = bd["callsign"]

    # Resolve US N-number <-> ICAO 24-bit hex offline in both directions
    if icao24 and not tail:
        nnum = icao24_to_n_number(icao24)
        if nnum:
            tail, tail_source = nnum, "icao24"
    elif tail and not icao24:
        hx = n_number_to_icao24(tail)
        if hx:
            icao24 = hx

    # Extract TAC number
    tac_num = int(tac) if tac is not None else None
    if tac_num is None:
        for pat in _TAC_RES:
            mt = pat.search(text)
            if mt:
                tac_num = int(mt.group(1))
                break

    tac_info = lookup_tac(tac_num) if tac_num else None

    return {
        "icao24": icao24,
        "tail": tail,
        "tail_source": tail_source,
        "mmsi": mmsi,
        "callsign": callsign,
        "tac": tac_num,
        "tac_info": tac_info,
    }


def compute_forensics(bursts):
    """Compute activation duration, burst cadence, Eb/N0 trend, and motion from a beacon's bursts."""
    if not bursts:
        return None
    pts = sorted(bursts, key=lambda b: b.get("t") or b.get("t_burst") or b.get("t_rx") or 0)
    ts = [b.get("t") or b.get("t_burst") or b.get("t_rx") for b in pts]
    ts = [t for t in ts if t is not None]
    if not ts:
        return None

    span_s = max(0.0, ts[-1] - ts[0])
    # Cadence: filter intervals to single-session gaps (2 s .. 180 s)
    dts = [ts[i] - ts[i - 1] for i in range(1, len(ts)) if 2.0 <= ts[i] - ts[i - 1] <= 180.0]
    cadence_s = round(statistics.median(dts), 1) if dts else None
    cadence_kind = None
    if cadence_s is not None:
        if cadence_s <= 12.0:
            cadence_kind = "rapid (ELT-DT)"
        elif 40.0 <= cadence_s <= 60.0:
            cadence_kind = "normal (~50 s)"
        else:
            cadence_kind = "irregular"

    # Eb/N0 trend (first third vs last third when >= 6 bursts with Eb/N0)
    ebs = [b["ebn0"] for b in pts if b.get("ebn0") is not None]
    eb_trend = None
    eb_delta = None
    if len(ebs) >= 6:
        k = max(2, len(ebs) // 3)
        delta = statistics.median(ebs[-k:]) - statistics.median(ebs[:k])
        eb_delta = round(delta, 1)
        if delta >= 1.5:
            eb_trend = "rising"
        elif delta <= -1.5:
            eb_trend = "fading"
        else:
            eb_trend = "steady"

    # Motion from sequential valid positions (skip impossible > 1000 km/h test jumps)
    pos_pts = [(b.get("t") or b.get("t_burst") or b.get("t_rx"), b["lat"], b["lon"])
               for b in pts if b.get("lat") is not None and b.get("lon") is not None]
    motion = None
    if len(pos_pts) >= 2:
        t0, la0, lo0 = pos_pts[0]
        t1, la1, lo1 = pos_pts[-1]
        if t1 and t0 and t1 > t0:
            dist_km, _ = haversine_bearing(la0, lo0, la1, lo1)
            dt_h = (t1 - t0) / 3600.0
            spd_kmh = dist_km / dt_h if dt_h > 0 else 0.0
            if spd_kmh <= 1000.0:
                if dist_km < 0.5:
                    motion = {"state": "stationary", "drift_km": round(dist_km, 2)}
                else:
                    motion = {"state": "moving", "dist_km": round(dist_km, 1),
                              "kmh": round(spd_kmh, 1), "kt": round(spd_kmh / 1.852, 1)}

    return {
        "n_bursts": len(ts),
        "span_s": round(span_s, 0),
        "cadence_s": cadence_s,
        "cadence_kind": cadence_kind,
        "eb_trend": eb_trend,
        "eb_delta": eb_delta,
        "motion": motion,
    }


def context_links(ids, lat=None, lon=None, btype=""):
    """Build one-click external context links (strictly public registries, charts, and maps)."""
    links = []
    icao = ids.get("icao24")
    tail = ids.get("tail")
    mmsi = ids.get("mmsi")

    if icao:
        links.append({"label": f"ADS-B Exchange ({icao})", "url": f"https://globe.adsbexchange.com/?icao={icao.lower()}"})
    if tail:
        if tail.startswith("N") and len(tail) >= 2 and tail[1].isdigit():
            links.append({"label": f"FAA Registry ({tail})",
                          "url": f"https://registry.faa.gov/AircraftInquiry/Search/NNumberResult?nNumberTxt={tail[1:]}"})
        links.append({"label": f"FlightAware ({tail})", "url": f"https://www.flightaware.com/live/flight/{tail}"})
    if mmsi:
        links.append({"label": f"MarineTraffic ({mmsi})",
                      "url": f"https://www.marinetraffic.com/en/ais/details/ships/mmsi:{mmsi}"})
        links.append({"label": f"VesselFinder ({mmsi})",
                      "url": f"https://www.vesselfinder.com/vessels/details/{mmsi}"})

    if lat is not None and lon is not None:
        la, lo = f"{lat:.5f}", f"{lon:.5f}"
        if btype == "ELT" or icao or tail:
            links.append({"label": "SkyVector VFR", "url": f"https://skyvector.com/?ll={la},{lo}&chart=301&zoom=2"})
            if not icao:
                links.append({"label": "ADS-B Area", "url": f"https://globe.adsbexchange.com/?lat={la}&lon={lo}&zoom=11"})
        if btype in ("EPIRB", "SSAS") or mmsi:
            links.append({"label": "OpenSeaMap", "url": f"https://map.openseamap.org/?zoom=11&lat={la}&lon={lo}"})
        links.append({"label": "Google Satellite",
                      "url": f"https://www.google.com/maps/@?api=1&map_action=map&center={la},{lo}&zoom=14&basemap=satellite"})
        links.append({"label": "CalTopo", "url": f"https://caltopo.com/map.html#ll={la},{lo}&z=13&b=mbt"})
        links.append({"label": "OpenStreetMap", "url": f"https://www.openstreetmap.org/?mlat={la}&mlon={lo}#map=12/{la}/{lo}"})
    return links


def build_context(fields=None, ident="", btype="", country=None, tac=None, hexs="",
                  lat=None, lon=None, where=None, bursts=None):
    """Assemble full Tier-1 offline context for a beacon detail card or globe sidebar."""
    ids = extract_ids(fields=fields, ident=ident, btype=btype, country=country, tac=tac, hexs=hexs)
    apt = nearest_airport(lat, lon) if (lat is not None and lon is not None) else None
    st = station_vector(lat, lon, where) if (lat is not None and lon is not None and where) else None
    foren = compute_forensics(bursts) if bursts else None
    links = context_links(ids, lat=lat, lon=lon, btype=btype)
    return {
        **ids,
        "airport": apt,
        "from_station": st,
        "forensics": foren,
        "links": links,
    }
