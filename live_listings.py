"""Live student-housing listings via the Firecrawl scrape API.

Sources
-------
* pks.dk  — Polyteknisk Kollegieselskab (DTU kollegier)
* s.dk    — mit.s.dk studiebolig search / building pages
* KKIK    — Kollegiernes Kontor i København

Markdown is parsed locally. JSON extraction is not used: several of these
pages are JavaScript-rendered, and a model fill-in invented rents.

Requires FIRECRAWL_API_KEY. Successful fetches are cached on disk for 6 hours.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import requests

from osm_features import DTU, haversine_m

DATA_DIR = Path(__file__).parent / "data"
CACHE_FILE = DATA_DIR / "cache" / "live_listings.json"
GEO_CACHE = DATA_DIR / "cache" / "geocode.json"
TTL_SECONDS = 6 * 3600

FIRECRAWL_ENDPOINTS = (
    "https://api.firecrawl.dev/v2/scrape",
    "https://api.firecrawl.dev/v1/scrape",
)

PKS_INDEX = "https://pks.dk/se-og-soeg-bolig/kollegier/"
KKIK_INDEX = "https://www.kollegierneskontor.dk/se-vores-kollegier/"
SDK_SEARCH = (
    "https://mit.s.dk/studiebolig/search-result/"
    "?search=&min_zipcode=2800&max_zipcode=2930"
)
# Building pages linked from s.dk when the search shell has no cards yet.
SDK_SEEDS = (
    "https://mit.s.dk/studiebolig/building/170/",
    "https://mit.s.dk/studiebolig/building/353909/",
    "https://mit.s.dk/studiebolig/building/143/",
    "https://mit.s.dk/studiebolig/building/108/",
    "https://mit.s.dk/studiebolig/building/138/",
    "https://mit.s.dk/studiebolig/building/26/",
)

MAX_SDK_DETAILS = 8
MAX_KKIK_DETAILS = 8

_DKK_RE = re.compile(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?")


def api_key_from_env() -> str:
    return os.environ.get("FIRECRAWL_API_KEY", "").strip()


def parse_dkk(raw: str) -> float | None:
    """Danish amounts: '4.385', '3.211,00', '2209'."""
    match = _DKK_RE.search(raw.replace(" ", ""))
    if not match:
        return None
    token = match.group(0)
    if "," in token and "." in token:
        token = token.replace(".", "").replace(",", ".")
    elif "," in token:
        token = token.replace(",", ".")
    elif token.count(".") >= 1 and len(token.split(".")[-1]) == 3:
        token = token.replace(".", "")
    try:
        value = float(token)
    except ValueError:
        return None
    return value if value > 0 else None


def _first_dkk(text: str) -> float | None:
    match = _DKK_RE.search(text)
    return parse_dkk(match.group(0)) if match else None


# --------------------------------------------------------------------------
# Page parsers
# --------------------------------------------------------------------------
def parse_pks_index(markdown: str) -> list[dict]:
    """Kollegium cards on pks.dk/se-og-soeg-bolig/kollegier/."""
    rows = []
    parts = re.split(r"\n### ", "\n" + markdown)
    for part in parts[1:]:
        name = part.split("\n", 1)[0].strip()
        if not name or name.lower().startswith("cookies"):
            continue
        address_m = re.search(r"#### Afd \d+\s*\\?\|\s*(.+)", part)
        km_m = re.search(r"Afstand fra DTU:\s*([\d,.]+)\s*km", part)
        size_m = re.search(r"(\d+)\s*m²", part)
        url_m = re.search(r"\((https://pks\.dk/se-og-soeg-bolig/find-bolig/kollegieside/\?key=[^)]+)\)", part)
        if not url_m:
            continue
        rows.append(
            {
                "title": name,
                "address": address_m.group(1).strip() if address_m else "",
                "area": "",
                "room_size_m2": int(size_m.group(1)) if size_m else None,
                "monthly_rent_dkk": None,
                "url": url_m.group(1),
                "source": "pks.dk",
                "dtu_km_hint": float(km_m.group(1).replace(",", ".")) if km_m else None,
            }
        )
    return rows


def parse_pks_detail(markdown: str) -> dict:
    """Rent, size and postal address from one PKS kollegium page."""
    name_m = re.search(r"^#\s+(.+)$", markdown, re.M)
    rent_m = re.search(r"([\d.][\d.]*)\s*DKK/mdr", markdown)
    size_m = re.search(r"\|\s*(\d+)\s*m2\s*\|", markdown, re.I)
    addr_m = re.search(
        r"### Adresse\s*\n+\s*([^\n]+)\s*\n+\s*(\d{4})\s+([^\n]+)",
        markdown,
    )
    out: dict = {}
    if name_m:
        out["title"] = name_m.group(1).strip()
    if rent_m:
        out["monthly_rent_dkk"] = parse_dkk(rent_m.group(1))
    if size_m:
        out["room_size_m2"] = int(size_m.group(1))
    if addr_m:
        street, postal, city = addr_m.group(1).strip(), addr_m.group(2), addr_m.group(3).strip()
        out["address"] = f"{street}, {postal} {city}"
        out["area"] = city
    return out


def parse_kkik_index(markdown: str) -> list[dict]:
    rows = []
    parts = re.split(r"\n### ", "\n" + markdown)
    for part in parts[1:]:
        name = part.split("\n", 1)[0].strip()
        url_m = re.search(
            r"\((https://mit\.kollegierneskontor\.dk/PortalFrontEnd/kkikportal/boligsoeger/kollegium/\d+)\)",
            part,
        )
        if not url_m or not name:
            continue
        area_m = re.search(r"\]\([^)]+\)\s*([^*\n][^\n*]*)", part)
        area = area_m.group(1).strip(" *") if area_m else ""
        rows.append(
            {
                "title": name,
                "address": area,
                "area": area.split(" - ")[-1].strip() if area else "",
                "room_size_m2": None,
                "monthly_rent_dkk": None,
                "url": url_m.group(1),
                "source": "kkik",
            }
        )
    return rows


def parse_kkik_detail(markdown: str) -> dict:
    """Cheapest 1-room offer on a KKIK kollegium page."""
    parts = markdown.split("kr./md")
    offers = []
    for i in range(len(parts) - 1):
        rent = _first_dkk(parts[i][-48:])
        nxt = parts[i + 1][:700]
        size_m = re.search(r"(\d+)\s*m²", nxt)
        rooms_m = re.search(r"door\\?_front\s+(\d+)", nxt)
        if rent and size_m:
            rooms = int(rooms_m.group(1)) if rooms_m else 1
            offers.append((rent, int(size_m.group(1)), rooms))
    if not offers:
        return {}
    one_room = [o for o in offers if o[2] == 1] or offers
    rent, size, _ = min(one_room, key=lambda o: o[0])
    return {"monthly_rent_dkk": rent, "room_size_m2": size}


def parse_sdk_search(markdown: str) -> list[str]:
    urls = re.findall(
        r"https://mit\.s\.dk/studiebolig/(?:app/)?buildings?/(\d+)",
        markdown,
    )
    seen = []
    for building_id in urls:
        url = f"https://mit.s.dk/studiebolig/building/{building_id}/"
        if url not in seen:
            seen.append(url)
    return seen


def parse_sdk_building(markdown: str, url: str) -> dict | None:
    name_m = re.search(
        r"Name\s*([A-Za-zÆØÅæøå0-9 .,'’\-]+?)\s*Municipality",
        markdown,
    )
    if not name_m:
        name_m = re.search(r"^#\s+(.+)$", markdown, re.M)
    title = name_m.group(1).strip() if name_m else ""
    if not title or title.lower().startswith("cookie"):
        return None

    rent_m = re.search(r"(\d[\d.]*)\s*(?:-\s*(\d[\d.]*))?\s*kr", markdown, re.I)
    size_m = re.search(r"(\d+)\s*(?:-\s*(\d+))?\s*m2", markdown, re.I)
    addr_m = re.search(r"\[([^\]\n]+,\s*\d{4}\s[^\]\n]+)\]", markdown)
    if not rent_m:
        return None
    rent = parse_dkk(rent_m.group(1))
    if not rent:
        return None
    address = addr_m.group(1).strip() if addr_m else ""
    area = ""
    postal = re.search(r"\b(\d{4})\s+([^,\]]+)", address)
    if postal:
        area = postal.group(2).strip()
    return {
        "title": title,
        "address": address,
        "area": area,
        "monthly_rent_dkk": rent,
        "room_size_m2": int(size_m.group(1)) if size_m else None,
        "url": url,
        "source": "s.dk",
    }


# --------------------------------------------------------------------------
# Firecrawl + geocoding
# --------------------------------------------------------------------------
def scrape_markdown(url: str, api_key: str, wait_for: int = 4000) -> str:
    payload = {
        "url": url,
        "formats": ["markdown"],
        "onlyMainContent": False,
        "waitFor": wait_for,
        "timeout": 60000,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    errors: list[str] = []
    for endpoint in FIRECRAWL_ENDPOINTS:
        try:
            resp = requests.post(endpoint, json=payload, headers=headers, timeout=90)
        except requests.RequestException as exc:
            errors.append(str(exc))
            continue
        if resp.status_code >= 400:
            errors.append(f"{endpoint} HTTP {resp.status_code}")
            continue
        body = resp.json()
        data = body.get("data", body)
        markdown = data.get("markdown") if isinstance(data, dict) else None
        if markdown:
            return markdown
        errors.append(f"{endpoint} returned no markdown")
    raise RuntimeError("; ".join(errors) or f"Firecrawl failed for {url}")


def _geo_cache() -> dict:
    if GEO_CACHE.exists():
        try:
            return json.loads(GEO_CACHE.read_text())
        except ValueError:
            return {}
    return {}


def geocode(query: str, cache: dict) -> tuple[float, float] | None:
    key = " ".join(query.split()).lower()
    if key in cache:
        hit = cache[key]
        return None if hit is None else (hit[0], hit[1])
    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": query, "format": "jsonv2", "limit": 1, "countrycodes": "dk"},
            headers={"User-Agent": "student-accommodation-recommender/0.1"},
            timeout=20,
        )
        resp.raise_for_status()
        results = resp.json()
    except (requests.RequestException, ValueError):
        return None
    time.sleep(1.05)
    if not results:
        cache[key] = None
        return None
    point = (float(results[0]["lat"]), float(results[0]["lon"]))
    cache[key] = point
    return point


def _save_geo(cache: dict) -> None:
    GEO_CACHE.parent.mkdir(parents=True, exist_ok=True)
    GEO_CACHE.write_text(json.dumps(cache))


def _nearest_kkik(rows: list[dict], cache: dict) -> list[dict]:
    ranked = []
    for row in rows:
        query = f"{row['title']}, {row['area'] or row['address']}, Denmark"
        point = geocode(query, cache)
        if not point:
            continue
        dist = float(haversine_m(point[0], point[1], DTU[0], DTU[1]))
        ranked.append((dist, row))
    ranked.sort(key=lambda item: item[0])
    return [row for _, row in ranked[:MAX_KKIK_DETAILS]]


def collect_listings(api_key: str) -> list[dict]:
    """Scrape the three sites and return listing dicts (no coordinates yet)."""
    listings: list[dict] = []

    pks_rows = parse_pks_index(scrape_markdown(PKS_INDEX, api_key, wait_for=4000))
    for row in pks_rows:
        try:
            detail = parse_pks_detail(scrape_markdown(row["url"], api_key, wait_for=5000))
        except RuntimeError:
            detail = {}
        merged = {**row, **{k: v for k, v in detail.items() if v not in (None, "")}}
        merged["source"] = "pks.dk"
        listings.append(merged)

    sdk_urls = []
    try:
        sdk_urls = parse_sdk_search(scrape_markdown(SDK_SEARCH, api_key, wait_for=4000))
    except RuntimeError:
        sdk_urls = []
    for url in list(SDK_SEEDS) + sdk_urls:
        if sum(1 for r in listings if r["source"] == "s.dk") >= MAX_SDK_DETAILS:
            break
        if any(r["url"].rstrip("/") == url.rstrip("/") for r in listings):
            continue
        try:
            parsed = parse_sdk_building(scrape_markdown(url, api_key, wait_for=3000), url)
        except RuntimeError:
            parsed = None
        if parsed:
            listings.append(parsed)

    try:
        kkik_rows = parse_kkik_index(scrape_markdown(KKIK_INDEX, api_key, wait_for=3000))
    except RuntimeError:
        kkik_rows = []
    cache = _geo_cache()
    try:
        for row in _nearest_kkik(kkik_rows, cache):
            try:
                detail = parse_kkik_detail(scrape_markdown(row["url"], api_key, wait_for=3000))
            except RuntimeError:
                detail = {}
            merged = {**row, **{k: v for k, v in detail.items() if v not in (None, "")}}
            listings.append(merged)
    finally:
        _save_geo(cache)

    return listings


def listings_to_frame(rows: list[dict]) -> pd.DataFrame:
    cache = _geo_cache()
    out = []
    try:
        for i, row in enumerate(rows, start=1):
            rent = row.get("monthly_rent_dkk")
            if not rent or float(rent) <= 0:
                continue
            query = ", ".join(
                bit for bit in (row.get("title"), row.get("address"), "Denmark") if bit
            )
            point = geocode(query, cache)
            if not point:
                continue
            area = row.get("area") or ""
            address = row.get("address") or area
            out.append(
                {
                    "id": i,
                    "title": row["title"],
                    "area": area or "Copenhagen",
                    "address": address,
                    "lat": round(point[0], 6),
                    "lon": round(point[1], 6),
                    "monthly_rent_dkk": int(round(float(rent))),
                    "room_size_m2": int(row["room_size_m2"] or 15),
                    "type": "Student dorm",
                    "available_from": "see listing",
                    "source": row.get("source") or "",
                    "url": row.get("url") or "",
                }
            )
    finally:
        _save_geo(cache)
    return pd.DataFrame(out)


def _read_cache() -> tuple[pd.DataFrame, str] | None:
    if not CACHE_FILE.exists():
        return None
    try:
        payload = json.loads(CACHE_FILE.read_text())
    except ValueError:
        return None
    rows = payload.get("rows") or []
    if not rows:
        return None
    age_min = max(0, int((time.time() - payload.get("fetched_at", 0)) / 60))
    return pd.DataFrame(rows), f"Firecrawl cache ({age_min} min old)"


def fetch_live_listings(api_key: str, force: bool = False) -> tuple[pd.DataFrame, str]:
    """Return (listings, source label). Uses the on-disk cache inside the TTL."""
    if not force:
        cached = _read_cache()
        if cached and (time.time() - json.loads(CACHE_FILE.read_text()).get("fetched_at", 0) < TTL_SECONDS):
            return cached
    if not api_key:
        cached = _read_cache()
        if cached:
            return cached[0], cached[1] + " · set FIRECRAWL_API_KEY to refresh"
        raise RuntimeError("FIRECRAWL_API_KEY is not set")

    frame = listings_to_frame(collect_listings(api_key))
    if frame.empty:
        cached = _read_cache()
        if cached:
            return cached[0], cached[1] + " · live scrape returned no listings"
        raise RuntimeError("Firecrawl returned no usable listings")

    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(
        json.dumps({"fetched_at": time.time(), "rows": frame.to_dict(orient="records")})
    )
    return frame, "Firecrawl live · pks.dk, s.dk, KKIK"
