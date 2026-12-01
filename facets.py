"""Discover filters from the housing screen.

Nearby facilities are OpenStreetMap counts within 1 km.
Neighbourhood, room type, and property facilities come from the listing text.
An empty selection does not filter. Within one group, any checked option matches.
"""
from __future__ import annotations

import pandas as pd

NEIGHBOURHOODS: dict[str, tuple[str, ...]] = {
    "Lyngby": ("lyngby", "virum", "holte", "sorgenfri"),
    "Nærum": ("nærum", "naerum"),
    "Copenhagen": (
        "copenhagen", "københavn", "kobenhavn", "nørrebro", "norrebro",
        "frederiksberg", "østerbro", "osterbro", "vesterbro", "amager",
    ),
    "Hellerup": ("hellerup",),
    "Bagsværd": ("bagsværd", "bagsvaerd", "gladsaxe"),
}

ROOM_TYPES: dict[str, tuple[str, ...]] = {
    "Single room": ("single room", "single-room", "enkeltværelse", "enkeltvaerelse", "1-room", "1 room"),
    "Shared flat": ("shared flat", "shared", "delelejlighed"),
    "Studio": ("studio",),
    "Student dorm": ("student dorm", "dorm", "kolleg", "student"),
}

PROPERTY_FACILITIES: dict[str, tuple[str, ...]] = {
    "Heating": ("heating", "fjernvarme", "varme"),
    "Washing Machine": ("washing machine", "vaskemaskine", "washer"),
    "Dishwasher": ("dishwasher", "opvaskemaskine"),
    "Private Bathroom": ("private bathroom", "private bath", "eget bad"),
}

NEARBY_FACILITIES: dict[str, str] = {
    "Supermarkets": "n_supermarkets_1km",
    "Gyms": "n_gyms_1km",
    "Cafes": "n_cafes_1km",
    "Parks": "n_parks_1km",
}


def _text(row: pd.Series) -> str:
    parts = [
        row.get("title"), row.get("type"), row.get("area"),
        row.get("address"),
    ]
    return " ".join("" if part is None or (isinstance(part, float) and pd.isna(part)) else str(part) for part in parts).casefold()


def _hits(text: str, needles: tuple[str, ...]) -> bool:
    return any(needle in text for needle in needles)


def neighbourhoods_of(row: pd.Series) -> set[str]:
    text = _text(row)
    return {name for name, needles in NEIGHBOURHOODS.items() if _hits(text, needles)}


def room_types_of(row: pd.Series) -> set[str]:
    text = _text(row)
    return {name for name, needles in ROOM_TYPES.items() if _hits(text, needles)}


def property_flags(row: pd.Series) -> dict[str, bool]:
    text = _text(row)
    return {name: _hits(text, needles) for name, needles in PROPERTY_FACILITIES.items()}


def nearby_flags(row: pd.Series) -> dict[str, bool]:
    flags = {}
    for name, column in NEARBY_FACILITIES.items():
        value = row.get(column, 0)
        try:
            flags[name] = float(value) > 0
        except (TypeError, ValueError):
            flags[name] = False
    return flags


def _group_mask(df: pd.DataFrame, selected: list[str], membership) -> pd.Series:
    if not selected:
        return pd.Series(True, index=df.index)
    wanted = set(selected)
    return df.apply(lambda row: bool(membership(row) & wanted), axis=1)


def facet_mask(
    df: pd.DataFrame,
    neighbourhoods: list[str],
    room_types: list[str],
    property_facilities: list[str],
    nearby_facilities: list[str],
) -> pd.Series:
    """True for listings that satisfy every checked group."""
    mask = _group_mask(df, neighbourhoods, neighbourhoods_of)
    mask &= _group_mask(df, room_types, room_types_of)
    mask &= _group_mask(df, property_facilities, lambda row: {k for k, on in property_flags(row).items() if on})
    mask &= _group_mask(df, nearby_facilities, lambda row: {k for k, on in nearby_flags(row).items() if on})
    return mask


def facet_ids(
    df: pd.DataFrame,
    neighbourhoods: list[str],
    room_types: list[str],
    property_facilities: list[str],
    nearby_facilities: list[str],
) -> set | None:
    """None when nothing is checked, so ranking stays unfiltered."""
    if not any((neighbourhoods, room_types, property_facilities, nearby_facilities)):
        return None
    return set(df.loc[facet_mask(
        df, neighbourhoods, room_types, property_facilities, nearby_facilities,
    ), "id"])


def facet_counts(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """How many loaded listings match each checkbox."""
    neighbourhood = {name: 0 for name in NEIGHBOURHOODS}
    rooms = {name: 0 for name in ROOM_TYPES}
    facilities = {name: 0 for name in PROPERTY_FACILITIES}
    nearby = {name: 0 for name in NEARBY_FACILITIES}
    for _, row in df.iterrows():
        for name in neighbourhoods_of(row):
            neighbourhood[name] += 1
        for name in room_types_of(row):
            rooms[name] += 1
        for name, on in property_flags(row).items():
            facilities[name] += int(on)
        for name, on in nearby_flags(row).items():
            nearby[name] += int(on)
    return {
        "Neighbourhood": neighbourhood,
        "Room type": rooms,
        "Property Facilities": facilities,
        "Nearby Facilities": nearby,
    }
