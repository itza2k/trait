"""Geographic / contextual feature extraction (data layer).

Responsibilities
----------------
* Fetch points of interest (supermarkets, gyms, public transport stops) from
  OpenStreetMap via the Overpass API, with on-disk caching.
* Fall back to synthetic POIs if the network call fails, so the prototype
  always runs offline.
* Turn listings + POIs into numeric features used by the recommender.

This module knows nothing about user preferences or ranking.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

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
TRAVEL_MODES = ("walk", "bike", "car")
_OSRM_TABLE = {
    "walk": "https://routing.openstreetmap.de/routed-foot/table/v1/foot/{coords}",
    "bike": "https://routing.openstreetmap.de/routed-bike/table/v1/bike/{coords}",
    "car": "https://routing.openstreetmap.de/routed-car/table/v1/driving/{coords}",
}
_HEURISTIC = {
    # (detour factor, speed km/h, extra minutes)
    "walk": (1.25, 4.8, 0.0),
    "bike": (1.35, 15.0, 1.0),
    "car": (1.40, 32.0, 3.0),
}
def heuristic_minutes(distance_m, mode: str):
    """Straight-line heuristic, minutes, for one travel mode."""
    detour, speed, extra = _HEURISTIC[mode]
    road_km = np.asarray(distance_m, dtype=float) * detour / 1000
    return np.round(road_km / speed * 60 + extra, 1)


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
    counts = {"supermarkets": 150, "gyms": 80, "stops": 1200}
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
        return json.loads(cache_file.read_text()), "OpenStreetMap (cached)"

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


def add_features(listings: pd.DataFrame, use_osm: bool = True) -> tuple[pd.DataFrame, str]:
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

    route_bits = []
    if use_osm:
        for mode in TRAVEL_MODES:
            minutes, how = route_minutes(lat, lon, mode)
            df[f"{mode}_min"] = minutes
            route_bits.append(f"{mode}:{how}")
    else:
        for mode in TRAVEL_MODES:
            df[f"{mode}_min"] = heuristic_minutes(df["dist_dtu_m"], mode)
        route_bits.append("walk/bike/car:heuristic")

    # Default ranking column. The UI overwrites this from the selected mode.
    df["commute_min"] = df["bike_min"]
    return df, source + " · " + ", ".join(route_bits)
