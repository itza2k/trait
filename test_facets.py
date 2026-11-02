"""Discover checkbox matching. No network."""
import pandas as pd

from facets import facet_counts, facet_ids
from osm_features import _classify


def test_osm_classifies_cafes_and_parks():
    assert _classify({"amenity": "cafe"}) == "cafes"
    assert _classify({"amenity": "coffee_shop"}) == "cafes"
    assert _classify({"leisure": "park"}) == "parks"
    assert _classify({"shop": "supermarket"}) == "supermarkets"


def test_facet_counts_and_filter():
    df = pd.DataFrame([
        {
            "id": 1, "title": "Studio on Nørrebrogade", "type": "Studio",
            "area": "Nørrebro", "address": "Nørrebrogade 1, Copenhagen",
            "n_supermarkets_1km": 2, "n_gyms_1km": 0, "n_cafes_1km": 3, "n_parks_1km": 0,
        },
        {
            "id": 2, "title": "Student dorm Kollegiebakken", "type": "Student dorm",
            "area": "Kgs. Lyngby", "address": "Kollegiebakken 9, Kgs. Lyngby",
            "n_supermarkets_1km": 0, "n_gyms_1km": 1, "n_cafes_1km": 0, "n_parks_1km": 1,
        },
    ])
    counts = facet_counts(df)
    assert counts["Neighbourhood"]["Lyngby"] == 1
    assert counts["Neighbourhood"]["Copenhagen"] == 1
    assert counts["Room type"]["Studio"] == 1
    assert counts["Room type"]["Student dorm"] == 1
    assert counts["Nearby Facilities"]["Cafes"] == 1
    assert counts["Nearby Facilities"]["Parks"] == 1
    assert facet_ids(df, [], [], [], []) is None
    assert facet_ids(df, ["Lyngby"], [], [], ["Parks"]) == {2}
    assert facet_ids(df, ["Lyngby"], ["Studio"], [], []) == set()
