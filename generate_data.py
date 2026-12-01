"""Generate a synthetic (mock) accommodation dataset around DTU, Lyngby.

The listings are NOT real. Replace data/listings.csv with real data once a
legitimate source (API / dataset with suitable terms of use) is available.
Run:  python generate_data.py

The schema matches the project's 40-row listings.csv exactly:

    id, title, area, address, lat, lon, monthly_rent_dkk, room_size_m2,
    type, available_from

n was scaled from 40 to 300 (seed=42) so ranking, XGBoost and LambdaMART
have enough variety. The original seven areas are kept, with higher counts,
tighter spreads, and more streets. Further Greater Copenhagen areas that a
DTU student might actually live in are added. Student dorms can cluster
around known campus / kollegium streets. Coordinates are resampled if they
drift outside the neighbourhood or into the Øresund.

Commute times, POIs and Google ratings are NOT written here. The app adds
those later via osm_features.add_features and google_ratings.attach_google_ratings.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

# Greater Copenhagen bounds used to reject drifted / water points.
LAT_MIN, LAT_MAX = 55.620, 55.850
LON_MIN, LON_MAX = 12.320, 12.600
# East of this is typically the Øresund for the coastal suburbs below.
COASTAL_LON_MAX = 12.585
COASTAL_AREAS = {"Hellerup", "Charlottenlund", "Østerbro"}

# area -> (centre lat, centre lon, number of listings, rent multiplier, spread in degrees)
# Rent multipliers: inner-city and Hellerup/Charlottenlund are pricier;
# Ballerup, Herlev and Gladsaxe are cheaper. Spreads are tight so points
# stay in the neighbourhood (~300-500 m), not in the sea or a neighbouring town.
AREAS: dict[str, tuple[float, float, int, float, float]] = {
    "Kgs. Lyngby": (55.7704, 12.5038, 26, 1.00, 0.0040),
    "Sorgenfri": (55.7813, 12.4825, 16, 1.00, 0.0035),
    "Virum": (55.7956, 12.4733, 16, 1.00, 0.0040),
    "Bagsværd": (55.7618, 12.4536, 16, 0.95, 0.0040),
    "Holte": (55.8115, 12.4683, 12, 1.08, 0.0035),
    "Nørrebro": (55.6994, 12.5486, 20, 1.15, 0.0038),
    "Frederiksberg": (55.6780, 12.5340, 16, 1.22, 0.0035),
    "Lundtofte": (55.7850, 12.5150, 20, 0.95, 0.0030),
    "Gentofte": (55.7505, 12.5415, 14, 1.12, 0.0035),
    "Hellerup": (55.7310, 12.5670, 12, 1.25, 0.0026),
    "Charlottenlund": (55.7515, 12.5730, 10, 1.20, 0.0026),
    "Buddinge": (55.7470, 12.4930, 14, 0.95, 0.0038),
    "Søborg": (55.7365, 12.5080, 14, 0.95, 0.0038),
    "Gladsaxe": (55.7355, 12.4780, 14, 0.90, 0.0038),
    "Ballerup": (55.7296, 12.3578, 14, 0.85, 0.0045),
    "Herlev": (55.7235, 12.4420, 12, 0.88, 0.0038),
    "Østerbro": (55.7070, 12.5770, 16, 1.18, 0.0032),
    "Nordvest": (55.7035, 12.5270, 14, 0.95, 0.0038),
    "Vanløse": (55.6870, 12.4815, 12, 1.00, 0.0038),
    "Valby": (55.6638, 12.5158, 12, 0.98, 0.0038),
}

# type -> (rent min, rent max, size min, size max)
TYPES: dict[str, tuple[int, int, int, int]] = {
    "Student dorm": (2800, 4200, 10, 18),
    "Shared flat": (3500, 5500, 12, 22),
    "Studio": (5500, 9500, 22, 45),
}

# P(Student dorm, Shared flat, Studio). Campus-adjacent areas have more dorms;
# inner-city areas have more shared flats.
DEFAULT_TYPE_P = (0.35, 0.35, 0.30)
TYPE_P: dict[str, tuple[float, float, float]] = {
    "Lundtofte": (0.55, 0.30, 0.15),
    "Kgs. Lyngby": (0.45, 0.35, 0.20),
    "Sorgenfri": (0.40, 0.35, 0.25),
    "Nørrebro": (0.20, 0.50, 0.30),
    "Østerbro": (0.18, 0.47, 0.35),
    "Frederiksberg": (0.15, 0.45, 0.40),
    "Hellerup": (0.15, 0.35, 0.50),
    "Charlottenlund": (0.15, 0.35, 0.50),
    "Nordvest": (0.30, 0.45, 0.25),
    "Ballerup": (0.40, 0.40, 0.20),
    "Herlev": (0.40, 0.40, 0.20),
}

STREETS: dict[str, list[str]] = {
    "Kgs. Lyngby": [
        "Lyngby Hovedgade", "Klampenborgvej", "Studentervænget", "Firskovvej",
        "Kollegiebakken", "Lundtoftevej", "Nørgaardsvej", "Toftebæksvej",
        "Buddingevej", "Lyngby Torv", "Jernbanepladsen", "Helsingørvej",
        "Christianshvilevej", "Lyngby Søndre Vej", "Akademivej",
    ],
    "Sorgenfri": [
        "Sorgenfri Torv", "Jægersborg Allé", "Stationsvej", "Fuglebakken",
        "Hummeltoftevej", "Lottenborgvej", "Vangeledet", "Sorgenfrivej",
        "Bredevej",
    ],
    "Virum": [
        "Virum Torv", "Frederiksborgvej", "Virumgårdsvej", "Søllerødvej",
        "Virumvej", "Geelsvej", "Furesøvej", "Kongevejen", "Søndervangsvej",
    ],
    "Bagsværd": [
        "Bagsværd Hovedgade", "Bagsværd Møllevej", "Frederiksborgvej",
        "Værebrovej", "Bindeledet", "Skovalléen", "Bagsværdvej",
        "Klausdalsbrovej", "Hovedgaden",
    ],
    "Holte": [
        "Gammel Holte Vej", "Holte Stationsvej", "Kongevejen", "Attemosevej",
        "Øverødvej", "Vejlesøvej", "Rude Vang", "Holte Midtpunkt",
    ],
    "Nørrebro": [
        "Nørrebrogade", "Jagtvej", "Stengade", "Fælledvej", "Stefansgade",
        "Mimersgade", "Lundtoftegade", "Nørre Allé", "Rantzausgade",
        "Griffenfeldsgade", "Elmegade", "Blågårdsgade",
    ],
    "Frederiksberg": [
        "Falkoner Allé", "Åboulevard", "Smallegade", "Gammel Kongevej",
        "Godthåbsvej", "Frederiksberg Allé", "Pile Allé", "Finsensvej",
        "Howitzvej", "Peter Bangs Vej",
    ],
    "Lundtofte": [
        "Lundtoftevej", "Anker Engelunds Vej", "Akademivej", "Diplomvej",
        "Rævehøjvej", "Lundtoftegårdsvej", "Fortunen", "Bredevej",
        "Ørholmvej",
    ],
    "Gentofte": [
        "Gentoftegade", "Gentofte Stationsvej", "Bernstorffsvej", "Hellerupvej",
        "Jægersborgvej", "Baunegårdsvej", "Ordrupvej", "Gentoftevej",
    ],
    "Hellerup": [
        "Hellerupvej", "Strandvejen", "Hellerup Stationsvej", "Callisensvej",
        "Rygaards Allé", "Onsgårdsvej", "Hartmannsvej", "Tuborgvej",
    ],
    "Charlottenlund": [
        "Charlottenlund Stationsvej", "Ordrupvej", "Strandvejen",
        "Skovgårdsvej", "Traverbanevej", "Bernstorffsvej", "Jægersborg Allé",
        "Charlottenlundvej",
    ],
    "Buddinge": [
        "Buddinge Hovedgade", "Buddingevej", "Gladsaxevej", "Klausdalsbrovej",
        "Vadgårdsvej", "Søborg Hovedgade", "Tingkærvej", "Buddinge Torv",
    ],
    "Søborg": [
        "Søborg Hovedgade", "Søborg Torv", "Gyngemose Parkvej",
        "Kildebakkegårds Allé", "Marielundvej", "Vandtårnsvej",
        "Høje Gladsaxe", "Søborghus Park",
    ],
    "Gladsaxe": [
        "Gladsaxe Møllevej", "Gladsaxevej", "Skovbrynet", "Hovedvejen",
        "Dynamovej", "Rosenkæret", "Søborg Hovedgade", "Klausdalsbrovej",
    ],
    "Ballerup": [
        "Banegårdspladsen", "Hold-An Vej", "Baltorpvej", "Telegrafvej",
        "Park Alle", "Lautrupvej", "Måløvvej", "Linde Allé",
    ],
    "Herlev": [
        "Herlev Hovedgade", "Herlev Ringvej", "Mileparken", "Herlev Stationsvej",
        "Tvedvangen", "Hørkær", "Herlev Bygade", "Turkisvej",
    ],
    "Østerbro": [
        "Østerbrogade", "Nordre Frihavnsgade", "Øster Allé", "Jagtvej",
        "Århusgade", "Strandboulevarden", "Classensgade", "Trianglen",
        "Løgstørgade", "Øster Farimagsgade",
    ],
    "Nordvest": [
        "Frederikssundsvej", "Tomsgårdsvej", "Hulgårdsvej", "Rentemestervej",
        "Bispevej", "Lygten", "Glasvej", "Hejrevej",
    ],
    "Vanløse": [
        "Vanløse Allé", "Jernbane Allé", "Ålekistevej", "Grøndals Parkvej",
        "Vanløse Stationsvej", "Jydeholmen", "Bogholder Allé", "Flintingvej",
    ],
    "Valby": [
        "Valby Langgade", "Toftegårds Allé", "Lyshøjgårdsvej", "Annexstræde",
        "Gammel Køge Landevej", "Vigerslevvej", "Carl Jacobsens Vej",
        "Valby Torv",
    ],
}

# Optional tighter dorm clusters: (lat, lon, preferred streets, spread).
DORM_CLUSTERS: dict[str, list[tuple[float, float, tuple[str, ...], float]]] = {
    "Lundtofte": [
        (55.7855, 12.5158, ("Akademivej", "Diplomvej", "Anker Engelunds Vej", "Rævehøjvej"), 0.0016),
        (55.7878, 12.5085, ("Lundtoftevej", "Lundtoftegårdsvej", "Fortunen"), 0.0018),
    ],
    "Kgs. Lyngby": [
        (55.7718, 12.5085, ("Studentervænget", "Kollegiebakken", "Firskovvej"), 0.0018),
    ],
    "Nørrebro": [
        (55.7038, 12.5480, ("Lundtoftegade", "Mimersgade", "Nørre Allé"), 0.0018),
    ],
}


def _valid_point(lat: float, lon: float, area: str) -> bool:
    if not (LAT_MIN <= lat <= LAT_MAX and LON_MIN <= lon <= LON_MAX):
        return False
    if area in COASTAL_AREAS and lon > COASTAL_LON_MAX:
        return False
    return True


def _sample_point(
    rng: np.random.Generator,
    lat0: float,
    lon0: float,
    spread: float,
    area: str,
) -> tuple[float, float]:
    for _ in range(30):
        lat = float(lat0 + rng.normal(0, spread))
        lon = float(lon0 + rng.normal(0, spread * 1.6))
        if _valid_point(lat, lon, area):
            return round(lat, 6), round(lon, 6)
    return round(lat0, 6), round(lon0, 6)


def build_listings(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    type_names = list(TYPES)
    rows = []
    listing_id = 1
    for area, (lat0, lon0, n, rent_mult, spread) in AREAS.items():
        type_p = TYPE_P.get(area, DEFAULT_TYPE_P)
        dorm_clusters = DORM_CLUSTERS.get(area, [])
        for _ in range(n):
            ltype = str(rng.choice(type_names, p=type_p))
            rmin, rmax, smin, smax = TYPES[ltype]
            if ltype == "Student dorm" and dorm_clusters:
                cluster = dorm_clusters[int(rng.integers(0, len(dorm_clusters)))]
                clat, clon, cstreets, cspread = cluster
                street = str(rng.choice(cstreets))
                lat, lon = _sample_point(rng, clat, clon, cspread, area)
            else:
                street = str(rng.choice(STREETS[area]))
                lat, lon = _sample_point(rng, lat0, lon0, spread, area)
            used = {row["address"] for row in rows}
            for _try in range(40):
                number = int(rng.integers(1, 201))
                address = f"{street} {number}, {area}"
                if address not in used:
                    break
            rent = int(round(rng.uniform(rmin, rmax) * rent_mult / 50) * 50)
            available = pd.Timestamp("2026-11-01") + pd.Timedelta(
                days=int(rng.integers(0, 120))
            )
            rows.append(
                {
                    "id": listing_id,
                    "title": f"{ltype} - {street}",
                    "area": area,
                    "address": address,
                    "lat": lat,
                    "lon": lon,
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
    path = main()
    frame = pd.read_csv(path)
    print(f"Wrote {path} ({len(frame)} synthetic listings)")
