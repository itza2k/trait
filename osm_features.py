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

    PLACEHOLDER: replace with a call to a routing engine (OSRM,
    OpenRouteService, Rejseplanen API, ...) for real travel times.
    Takes the faster of a cycling and a public-transport heuristic.
    """
    road_km = distance_m * 1.35 / 1000  # detour factor over straight line
    bike = road_km / 14 * 60 + 2
    transit = 6 + nearest_stop_m / 80 + road_km / 24 * 60 + 4
    return float(round(min(bike, transit), 1))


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
    df["commute_min"] = [
        estimate_commute_minutes(d, s) for d, s in zip(df["dist_dtu_m"], df["nearest_stop_m"])
    ]
    return df, source
