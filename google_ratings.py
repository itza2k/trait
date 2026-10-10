"""Google Places ratings for listings.

Matches each listing to a nearby place with the Places API (New) text search.
Stores google_rating, google_rating_n, and google_rating_missing.
A missing place stays missing. It is not filled with a nearby shop's score.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

from osm_features import CACHE_DIR, haversine_m

PLACES_URL = "https://places.googleapis.com/v1/places:searchText"
MAX_MATCH_M = 250.0
_FIELD_MASK = "places.id,places.rating,places.userRatingCount,places.location"


def api_key_from_env() -> str:
    return os.environ.get("GOOGLE_MAPS_API_KEY", "").strip()


def match_place(payload, lat: float, lon: float, max_m: float = MAX_MATCH_M):
    """(rating, review count) for the first place close enough to the listing."""
    if not isinstance(payload, dict):
        return None
    places = payload.get("places") or []
    if not places or not isinstance(places[0], dict):
        return None
    place = places[0]
    loc = place.get("location") or {}
    plat, plon = loc.get("latitude"), loc.get("longitude")
    rating = place.get("rating")
    if plat is None or plon is None or rating is None:
        return None
    if float(haversine_m(lat, lon, float(plat), float(plon))) > max_m:
        return None
    return float(rating), int(place.get("userRatingCount") or 0)


def _cache_path() -> Path:
    return CACHE_DIR / "google_places.json"


def _load_cache() -> dict:
    path = _cache_path()
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _save_cache(cache: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _cache_path().write_text(json.dumps(cache))


def _query(row) -> str:
    title = "" if pd.isna(row.get("title")) else str(row.get("title"))
    address = "" if pd.isna(row.get("address")) else str(row.get("address"))
    return " ".join(part for part in (title, address) if part).strip()


def _lookup(api_key: str, query: str, lat: float, lon: float):
    """Return (match or None, cacheable). Network errors are not cacheable."""
    try:
        resp = requests.post(
            PLACES_URL,
            json={
                "textQuery": query,
                "pageSize": 1,
                "languageCode": "en",
                "regionCode": "DK",
                "locationBias": {
                    "circle": {
                        "center": {"latitude": lat, "longitude": lon},
                        "radius": MAX_MATCH_M,
                    }
                },
            },
            headers={
                "Content-Type": "application/json",
                "X-Goog-Api-Key": api_key,
                "X-Goog-FieldMask": _FIELD_MASK,
                "User-Agent": "student-accommodation-recommender/0.1",
            },
            timeout=20,
        )
        resp.raise_for_status()
        return match_place(resp.json(), lat, lon), True
    except (requests.RequestException, ValueError):
        return None, False


def _cache_key(query: str, lat: float, lon: float) -> str:
    return f"{lat:.4f},{lon:.4f}|{query.casefold()}"


def attach_google_ratings(listings: pd.DataFrame, api_key: str) -> tuple[pd.DataFrame, str]:
    """Add Google rating columns. Without a key every row is missing."""
    df = listings.copy()
    n = len(df)
    ratings = [float("nan")] * n
    counts = [0] * n
    missing = [1] * n
    if n == 0 or not api_key:
        df["google_rating"] = ratings
        df["google_rating_n"] = counts
        df["google_rating_missing"] = missing
        return df, "google:none"

    cache = _load_cache()
    pending = []
    hits = 0
    for pos, (_, row) in enumerate(df.iterrows()):
        lat, lon = row.get("lat"), row.get("lon")
        query = _query(row)
        if pd.isna(lat) or pd.isna(lon) or not query:
            continue
        key = _cache_key(query, float(lat), float(lon))
        if key in cache and isinstance(cache[key], dict):
            hits += 1
            _apply(cache[key], pos, ratings, counts, missing)
        else:
            pending.append((pos, query, float(lat), float(lon), key))

    if pending:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {
                pool.submit(_lookup, api_key, query, lat, lon): (pos, key)
                for pos, query, lat, lon, key in pending
            }
            for fut in as_completed(futures):
                pos, key = futures[fut]
                found, cacheable = fut.result()
                if not cacheable:
                    continue
                stored = (
                    {"rating": None, "n": 0}
                    if found is None
                    else {"rating": found[0], "n": found[1]}
                )
                cache[key] = stored
                _apply(stored, pos, ratings, counts, missing)
                hits += 1
        _save_cache(cache)

    df["google_rating"] = ratings
    df["google_rating_n"] = counts
    df["google_rating_missing"] = missing
    if hits == 0:
        how = "google:unavailable"
    elif hits == n:
        how = "google:places"
    else:
        how = "google:partial"
    return df, how


def _apply(stored: dict, pos: int, ratings: list, counts: list, missing: list) -> None:
    rating = stored.get("rating")
    if rating is None:
        return
    ratings[pos] = float(rating)
    counts[pos] = int(stored.get("n") or 0)
    missing[pos] = 0
