"""Generate a synthetic (mock) accommodation dataset around DTU, Lyngby.

The listings are NOT real. Replace data/listings.csv with real data once a
legitimate source (API / dataset with suitable terms of use) is available.
Run:  python generate_data.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

# area -> (centre lat, centre lon, number of listings, rent multiplier, spread in degrees)
AREAS: dict[str, tuple[float, float, int, float, float]] = {
    "Kgs. Lyngby": (55.7704, 12.5038, 10, 1.00, 0.007),
    "Sorgenfri": (55.7830, 12.5420, 5, 1.00, 0.005),
    "Virum": (55.7961, 12.4685, 6, 0.95, 0.007),
    "Bagsværd": (55.7600, 12.4600, 6, 0.95, 0.007),
    "Holte": (55.8120, 12.4730, 4, 1.05, 0.006),
    "Nørrebro": (55.6960, 12.5440, 5, 1.15, 0.006),
    "Frederiksberg": (55.6761, 12.5333, 4, 1.20, 0.005),
}

# type -> (rent min, rent max, size min, size max)
TYPES: dict[str, tuple[int, int, int, int]] = {
    "Student dorm": (2800, 4200, 10, 18),
    "Shared flat": (3500, 5500, 12, 22),
    "Studio": (5500, 9500, 22, 45),
}

STREETS: dict[str, list[str]] = {
    "Kgs. Lyngby": ["Lyngby Hovedgade", "Klampenborgvej", "Studentervænget", "Firskovvej", "Kollegiebakken"],
    "Sorgenfri": ["Sorgenfri Torv", "Jægersborg Allé", "Stationsvej", "Fuglebakken"],
    "Virum": ["Virum Torv", "Frederiksborgvej", "Virumgårdsvej", "Søllerødvej"],
    "Bagsværd": ["Bagsværd Hovedgade", "Bagsværd Møllevej", "Frederiksborgvej", "Værebrovej"],
    "Holte": ["Gammel Holte Vej", "Holte Stationsvej", "Kongevejen", "Attemosevej"],
    "Nørrebro": ["Nørrebrogade", "Jagtvej", "Stengade", "Fælledvej"],
    "Frederiksberg": ["Falkoner Allé", "Åboulevard", "Smallegade", "Gammel Kongevej"],
}


def build_listings(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    listing_id = 1
    for area, (lat0, lon0, n, rent_mult, spread) in AREAS.items():
        for _ in range(n):
            ltype = str(rng.choice(list(TYPES), p=[0.35, 0.35, 0.30]))
            rmin, rmax, smin, smax = TYPES[ltype]
            street = str(rng.choice(STREETS[area]))
            number = int(rng.integers(1, 80))
            rent = int(round(rng.uniform(rmin, rmax) * rent_mult / 50) * 50)
            available = pd.Timestamp("2026-11-01") + pd.Timedelta(days=int(rng.integers(0, 120)))
            rows.append(
                {
                    "id": listing_id,
                    "title": f"{ltype} - {street}",
                    "area": area,
                    "address": f"{street} {number}, {area}",
                    "lat": round(lat0 + rng.normal(0, spread), 6),
                    "lon": round(lon0 + rng.normal(0, spread * 1.6), 6),
                    "monthly_rent_dkk": rent,
                    "room_size_m2": int(rng.integers(smin, smax + 1)),
                    "type": ltype,
                    "available_from": available.date().isoformat(),
                }
            )
            listing_id += 1
    return pd.DataFrame(rows)


def main() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / "listings.csv"
    build_listings().to_csv(path, index=False)
    return path


if __name__ == "__main__":
    print(f"Wrote {main()}")
