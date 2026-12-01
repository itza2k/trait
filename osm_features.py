"""Geographic / contextual feature extraction (data layer).

Responsibilities
----------------
* Fetch points of interest (supermarkets, gyms, cafes, parks, public transport stops) from
  OpenStreetMap via the Overpass API, with on-disk caching.
* Fall back to synthetic POIs if the network call fails, so the prototype
  always runs offline.
* Turn listings + POIs into numeric features used by the recommender.
* Walk / bike / car minutes come from OSRM. Transit minutes come from the
  Rejseplanen trip API (https://www.rejseplanen.dk/api/trip).

This module knows nothing about user preferences or ranking.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

DTU = (55.7859, 12.5233)  # (lat, lon) approx. DTU Lyngby campus
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
CACHE_DIR = Path(__file__).parent / "data" / "cache"
AMENITY_RADIUS_M = 1000

Bbox = tuple[float, float, float, float]  # (south, west, north, east)

POI_FILTERS: dict[str, list[str]] = {
    "supermarkets": ['["shop"="supermarket"]'],
    "gyms": ['["leisure"="fitness_centre"]', '["amenity"="gym"]'],
    "cafes": ['["amenity"="cafe"]'],
    "parks": ['["leisure"="park"]'],
    "stops": [
        '["highway"="bus_stop"]',
        '["railway"="station"]',
        '["railway"="tram_stop"]',
        '["railway"="halt"]',
    ],
}


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres (supports numpy broadcasting)."""
    r = 6_371_000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def estimate_commute_minutes(distance_m: float, nearest_stop_m: float) -> float:
    """Rough door-to-DTU commute estimate in minutes.

    Faster of the bike heuristic and a public-transport heuristic.
    Prefer `route_minutes` (OSRM walk / bike / car) when the network is up.
    """
    road_km = distance_m * 1.35 / 1000  # detour factor over straight line
    bike = road_km / 14 * 60 + 2
    transit = 6 + nearest_stop_m / 80 + road_km / 24 * 60 + 4
    return float(round(min(bike, transit), 1))


# FOSSGIS public OSRM. router.project-osrm.org only has the car graph,
# so walk and bike have to hit the foot and bike servers.
TRAVEL_MODES = ("walk", "bike", "car", "transit")
_OSRM_MODES = ("walk", "bike", "car")
_OSRM_TABLE = {
    "walk": "https://routing.openstreetmap.de/routed-foot/table/v1/foot/{coords}",
    "bike": "https://routing.openstreetmap.de/routed-bike/table/v1/bike/{coords}",
    "car": "https://routing.openstreetmap.de/routed-car/table/v1/driving/{coords}",
}
TRIP_URL = "https://www.rejseplanen.dk/api/trip"
DEPART_TIME = "08:00"
_ISO_DUR = re.compile(
    r"^P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?)?$",
    re.IGNORECASE,
)
_CLOCK_DUR = re.compile(r"^(?:(\d+)d)?(\d{1,2}):(\d{2})(?::(\d{2}))?$")
_HEURISTIC = {
    # (detour factor, speed km/h, extra minutes)
    "walk": (1.25, 4.8, 0.0),
    "bike": (1.35, 15.0, 1.0),
    "car": (1.40, 32.0, 3.0),
}


def heuristic_minutes(distance_m, mode: str):
    """Straight-line heuristic, minutes, for one travel mode."""
    if mode == "transit":
        return heuristic_transit_minutes(distance_m, None)
    detour, speed, extra = _HEURISTIC[mode]
    road_km = np.asarray(distance_m, dtype=float) * detour / 1000
    return np.round(road_km / speed * 60 + extra, 1)


def heuristic_transit_minutes(distance_m, nearest_stop_m):
    """Door-to-DTU transit guess: walk to a stop, then a bus/train leg."""
    distance_m = np.asarray(distance_m, dtype=float)
    if nearest_stop_m is None:
        nearest_stop_m = np.full(distance_m.shape, 400.0)
    else:
        nearest_stop_m = np.asarray(nearest_stop_m, dtype=float)
    road_km = distance_m * 1.35 / 1000
    minutes = 6 + nearest_stop_m / 80 + road_km / 24 * 60 + 4
    return np.round(minutes, 1)


def access_id_from_env() -> str:
    return os.environ.get("REJSEPLANEN_ACCESS_ID", "").strip()


def _commute_date(today: date | None = None) -> date:
    """Next weekday, so a Saturday run still asks for a Monday-morning trip."""
    if today is None:
        today = datetime.now(ZoneInfo("Europe/Copenhagen")).date()
    day = today
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return day


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _parse_duration(value) -> float | None:
    """Minutes from a HAFAS duration: PT1H2M, 01:02:03, 00d01:02:03, or HHMMSS."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) / 60 if value > 24 * 60 else float(value)
    text = str(value).strip()
    if not text:
        return None
    iso = _ISO_DUR.fullmatch(text)
    if iso and any(iso.groups()):
        days, hours, mins, secs = (float(p or 0) for p in iso.groups())
        return days * 1440 + hours * 60 + mins + secs / 60
    clock = _CLOCK_DUR.fullmatch(text)
    if clock:
        days, hours, mins, secs = (float(p or 0) for p in clock.groups())
        return days * 1440 + hours * 60 + mins + secs / 60
    if re.fullmatch(r"\d{6}", text):
        return int(text[:2]) * 60 + int(text[2:4]) + int(text[4:]) / 60
    if re.fullmatch(r"\d{4}", text):
        return int(text[:2]) * 60 + int(text[2:])
    return None


def _clock_on(node: dict) -> datetime | None:
    raw_time = str(node.get("time") or node.get("rtTime") or "").strip()
    parts = raw_time.split(":")
    if len(parts) < 2:
        return None
    try:
        hour, minute = int(parts[0]), int(parts[1])
        second = int(parts[2]) if len(parts) > 2 and parts[2] else 0
    except ValueError:
        return None
    raw_date = str(node.get("date") or node.get("rtDate") or "").strip()
    parsed = None
    for fmt in ("%Y-%m-%d", "%d.%m.%y", "%d.%m.%Y"):
        try:
            parsed = datetime.strptime(raw_date, fmt)
            break
        except ValueError:
            continue
    if parsed is None:
        parsed = datetime(2000, 1, 1)
    return parsed.replace(hour=hour, minute=minute, second=second)


def _legs(trip: dict) -> list:
    if "Leg" in trip:
        return _as_list(trip["Leg"])
    leg_list = trip.get("LegList")
    if isinstance(leg_list, dict):
        return _as_list(leg_list.get("Leg"))
    if isinstance(leg_list, list):
        return leg_list
    return []


def _span_minutes(trip: dict) -> float | None:
    origin = trip.get("Origin") if isinstance(trip.get("Origin"), dict) else None
    dest = trip.get("Destination") if isinstance(trip.get("Destination"), dict) else None
    legs = [leg for leg in _legs(trip) if isinstance(leg, dict)]
    if legs:
        origin = origin or (legs[0].get("Origin") if isinstance(legs[0].get("Origin"), dict) else None)
        dest = dest or (legs[-1].get("Destination") if isinstance(legs[-1].get("Destination"), dict) else None)
    if not origin or not dest:
        return None
    start, end = _clock_on(origin), _clock_on(dest)
    if start is None or end is None:
        return None
    if end < start:
        end += timedelta(days=1)
    return (end - start).total_seconds() / 60


def trip_minutes(payload) -> float | None:
    """Shortest trip in a Rejseplanen trip JSON body, in minutes."""
    if not isinstance(payload, dict) or payload.get("errorCode") or payload.get("errorText"):
        return None
    if "Trip" in payload:
        trips = _as_list(payload["Trip"])
    elif isinstance(payload.get("TripList"), dict):
        trips = _as_list(payload["TripList"].get("Trip"))
    else:
        trips = []
    best = None
    for trip in trips:
        if not isinstance(trip, dict):
            continue
        minutes = _parse_duration(trip.get("duration") or trip.get("dur"))
        if minutes is None:
            minutes = _span_minutes(trip)
        if minutes is None or minutes <= 0:
            continue
        best = minutes if best is None else min(best, minutes)
    return None if best is None else round(best, 1)


def _one_trip(access_id: str, lat: float, lon: float, day: date) -> float | None:
    try:
        resp = requests.get(
            TRIP_URL,
            params={
                "accessId": access_id,
                "format": "json",
                "originCoordLat": f"{lat:.6f}",
                "originCoordLong": f"{lon:.6f}",
                "originCoordName": "Listing",
                "destCoordLat": f"{DTU[0]:.6f}",
                "destCoordLong": f"{DTU[1]:.6f}",
                "destCoordName": "DTU",
                "date": day.isoformat(),
                "time": DEPART_TIME,
                "numF": 1,
            },
            headers={
                "User-Agent": "student-accommodation-recommender/0.1",
                "Accept": "application/json",
            },
            timeout=20,
        )
        resp.raise_for_status()
        return trip_minutes(resp.json())
    except (requests.RequestException, ValueError):
        return None


def _transit_cache() -> dict:
    path = CACHE_DIR / "transit_minutes.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _save_transit_cache(cache: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / "transit_minutes.json").write_text(json.dumps(cache))


def transit_minutes(lat, lon, access_id: str, nearest_stop_m, distance_m) -> tuple[np.ndarray, str]:
    """Minutes from each point to DTU by public transport. Returns (minutes, source)."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    fallback = heuristic_transit_minutes(distance_m, nearest_stop_m)
    n = len(lat)
    if n == 0 or not access_id:
        return fallback, "heuristic"

    day = _commute_date()
    cache = _transit_cache()
    minutes: list[float | None] = [None] * n
    pending = []
    for i, (la, lo) in enumerate(zip(lat, lon)):
        if not np.isfinite(la) or not np.isfinite(lo):
            continue
        key = f"{la:.5f},{lo:.5f}|{day.isoformat()}|{DEPART_TIME}"
        hit = cache.get(key)
        if isinstance(hit, (int, float)):
            minutes[i] = float(hit)
        else:
            pending.append((i, float(la), float(lo), key))

    if pending:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {
                pool.submit(_one_trip, access_id, la, lo, day): (i, key)
                for i, la, lo, key in pending
            }
            for fut in as_completed(futures):
                i, key = futures[fut]
                value = fut.result()
                if value is not None:
                    minutes[i] = value
                    cache[key] = value
        if any(cache.get(key) is not None for _, _, _, key in pending):
            _save_transit_cache(cache)

    out = []
    api_hits = 0
    for i, value in enumerate(minutes):
        if value is None:
            out.append(float(fallback[i]))
        else:
            api_hits += 1
            out.append(round(float(value), 1))
    if api_hits == n:
        how = "Rejseplanen"
    elif api_hits == 0:
        how = "heuristic"
    else:
        how = "Rejseplanen+heuristic"
    return np.asarray(out), how


def route_minutes(lat, lon, mode: str) -> tuple[np.ndarray, str]:
    """Minutes from each point to DTU. Returns (minutes, source label)."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    fallback = heuristic_minutes(haversine_m(lat, lon, DTU[0], DTU[1]), mode)
    if len(lat) == 0:
        return fallback, "heuristic"

    dest = f"{DTU[1]},{DTU[0]}"
    coords = ";".join(f"{lo:.6f},{la:.6f}" for la, lo in zip(lat, lon)) + ";" + dest
    n = len(lat)
    try:
        resp = requests.get(
            _OSRM_TABLE[mode].format(coords=coords),
            params={
                "sources": ";".join(str(i) for i in range(n)),
                "destinations": str(n),
                "annotations": "duration",
            },
            headers={"User-Agent": "student-accommodation-recommender/0.1"},
            timeout=45,
        )
        resp.raise_for_status()
        durations = resp.json().get("durations") or []
        minutes = []
        for i, row in enumerate(durations):
            seconds = row[0] if row else None
            if seconds is None:
                minutes.append(float(fallback[i]))
            else:
                minutes.append(round(float(seconds) / 60, 1))
        if len(minutes) == n:
            return np.asarray(minutes), "OSRM"
    except (requests.RequestException, ValueError, KeyError, IndexError):
        pass
    return fallback, "heuristic"


# --------------------------------------------------------------------------
# POI retrieval
# --------------------------------------------------------------------------
def _overpass_query(bbox: Bbox) -> str:
    s, w, n, e = bbox
    parts = []
    for filters in POI_FILTERS.values():
        for f in filters:
            parts.append(f"nwr{f}({s},{w},{n},{e});")
    return f"[out:json][timeout:40];({''.join(parts)});out center;"


def _classify(tags: dict[str, str]) -> str | None:
    if tags.get("shop") == "supermarket":
        return "supermarkets"
    if tags.get("leisure") == "fitness_centre" or tags.get("amenity") == "gym":
        return "gyms"
    if tags.get("amenity") == "cafe":
        return "cafes"
    if tags.get("leisure") == "park":
        return "parks"
    if (
        tags.get("highway") == "bus_stop"
        or tags.get("railway") in {"station", "tram_stop", "halt"}
    ):
        return "stops"
    return None


def _parse_overpass(payload: dict) -> dict[str, list[list[float]]]:
    pois: dict[str, list[list[float]]] = {k: [] for k in POI_FILTERS}
    for el in payload.get("elements", []):
        lat = el.get("lat") or el.get("center", {}).get("lat")
        lon = el.get("lon") or el.get("center", {}).get("lon")
        kind = _classify(el.get("tags", {}))
        if lat is not None and lon is not None and kind:
            pois[kind].append([float(lat), float(lon)])
    return pois


def _mock_pois(bbox: Bbox, seed: int = 7) -> dict[str, list[list[float]]]:
    """Synthetic POIs scattered over the bounding box (offline fallback)."""
    s, w, n, e = bbox
    rng = np.random.default_rng(seed)
    counts = {"supermarkets": 150, "gyms": 80, "cafes": 100, "parks": 40, "stops": 1200}
    return {
        kind: np.column_stack([rng.uniform(s, n, c), rng.uniform(w, e, c)]).tolist()
        for kind, c in counts.items()
    }


def fetch_pois(bbox: Bbox, use_network: bool = True) -> tuple[dict, str]:
    """Return (pois, source) where source describes where the data came from."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(json.dumps([round(x, 3) for x in bbox]).encode()).hexdigest()[:12]
    cache_file = CACHE_DIR / f"pois_{key}.json"

    if cache_file.exists():
        cached = json.loads(cache_file.read_text())
        if isinstance(cached, dict) and all(k in cached for k in POI_FILTERS):
            return cached, "OpenStreetMap (cached)"

    if use_network:
        try:
            resp = requests.post(
                OVERPASS_URL,
                data={"data": _overpass_query(bbox)},
                headers={"User-Agent": "student-accommodation-recommender/0.1"},
                timeout=45,
            )
            resp.raise_for_status()
            pois = _parse_overpass(resp.json())
            if sum(len(v) for v in pois.values()) > 0:
                cache_file.write_text(json.dumps(pois))
                return pois, "OpenStreetMap (live)"
        except (requests.RequestException, ValueError):
            pass  # fall through to mock data

    return _mock_pois(bbox), "Mock fallback (synthetic POIs)"


# --------------------------------------------------------------------------
# Feature construction
# --------------------------------------------------------------------------
def _nearest_and_count(lat, lon, poi: list[list[float]], radius_m: float):
    """For each listing: distance to nearest POI and number within radius."""
    if not poi:
        return np.full(len(lat), 2000.0), np.zeros(len(lat), dtype=int)
    arr = np.asarray(poi)
    d = haversine_m(lat[:, None], lon[:, None], arr[None, :, 0], arr[None, :, 1])
    return d.min(axis=1), (d <= radius_m).sum(axis=1)


def add_features(
    listings: pd.DataFrame,
    use_osm: bool = True,
    access_id: str = "",
) -> tuple[pd.DataFrame, str]:
    """Append numeric features to the listings. Returns (df, data_source)."""
    df = listings.copy()
    lat, lon = df["lat"].to_numpy(), df["lon"].to_numpy()

    pad = 0.02
    bbox: Bbox = (
        min(lat.min(), DTU[0]) - pad,
        min(lon.min(), DTU[1]) - pad,
        max(lat.max(), DTU[0]) + pad,
        max(lon.max(), DTU[1]) + pad,
    )
    pois, source = fetch_pois(bbox, use_network=use_osm)

    df["dist_dtu_m"] = haversine_m(lat, lon, DTU[0], DTU[1]).round(0)
    df["nearest_stop_m"], _ = _nearest_and_count(lat, lon, pois["stops"], AMENITY_RADIUS_M)
    df["nearest_stop_m"] = df["nearest_stop_m"].round(0)
    _, df["n_supermarkets_1km"] = _nearest_and_count(lat, lon, pois["supermarkets"], AMENITY_RADIUS_M)
    _, df["n_gyms_1km"] = _nearest_and_count(lat, lon, pois["gyms"], AMENITY_RADIUS_M)
    _, df["n_cafes_1km"] = _nearest_and_count(lat, lon, pois.get("cafes", []), AMENITY_RADIUS_M)
    _, df["n_parks_1km"] = _nearest_and_count(lat, lon, pois.get("parks", []), AMENITY_RADIUS_M)

    route_bits = []
    if use_osm:
        for mode in _OSRM_MODES:
            minutes, how = route_minutes(lat, lon, mode)
            df[f"{mode}_min"] = minutes
            route_bits.append(f"{mode}:{how}")
        transit, how = transit_minutes(
            lat, lon, access_id, df["nearest_stop_m"].to_numpy(), df["dist_dtu_m"].to_numpy(),
        )
        df["transit_min"] = transit
        route_bits.append(f"transit:{how}")
    else:
        for mode in _OSRM_MODES:
            df[f"{mode}_min"] = heuristic_minutes(df["dist_dtu_m"], mode)
        df["transit_min"] = heuristic_transit_minutes(df["dist_dtu_m"], df["nearest_stop_m"])
        route_bits.append("walk/bike/car/transit:heuristic")

    # Default ranking column. The UI overwrites this from the selected mode.
    df["commute_min"] = df["bike_min"]
    return df, source + " · " + ", ".join(route_bits)
