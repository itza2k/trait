"""Rejseplanen trip duration parsing. No network."""
from collections import Counter

import numpy as np
import pandas as pd

import osm_features
from osm_features import add_features, transit_minutes, trip_minutes


def test_iso_and_clock_durations():
    assert trip_minutes({"Trip": [{"duration": "PT27M"}]}) == 27
    assert trip_minutes({"Trip": [{"duration": "PT1H5M"}]}) == 65
    assert trip_minutes({"Trip": [{"duration": "00:45:30"}]}) == 45.5
    assert trip_minutes({"Trip": [{"dur": "010500"}]}) == 65


def test_span_when_duration_missing():
    payload = {
        "TripList": {
            "Trip": {
                "LegList": {
                    "Leg": [
                        {"Origin": {"date": "2026-10-12", "time": "08:04:00"}},
                        {"Destination": {"date": "2026-10-12", "time": "08:31:00"}},
                    ]
                }
            }
        }
    }
    assert trip_minutes(payload) == 27


def test_shortest_trip_wins_and_errors_are_empty():
    payload = {"Trip": [{"duration": "PT40M"}, {"duration": "PT25M"}]}
    assert trip_minutes(payload) == 25
    assert trip_minutes({"errorCode": "API_AUTH", "errorText": "denied"}) is None
    assert trip_minutes({}) is None


def test_no_access_id_skips_the_api(monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("trip API should not be called")

    monkeypatch.setattr(osm_features.requests, "get", boom)
    minutes, how = transit_minutes(
        np.array([55.77]), np.array([12.50]), "", np.array([200.0]), np.array([1500.0]),
    )
    assert how == "heuristic"
    assert minutes[0] > 0


def test_api_results_are_cached(monkeypatch, tmp_path):
    monkeypatch.setattr(osm_features, "CACHE_DIR", tmp_path)
    calls = []

    def fake(_access_id, lat, lon, _day):
        calls.append((round(lat, 5), round(lon, 5)))
        return None if lat < 55.75 else 18.0

    monkeypatch.setattr(osm_features, "_one_trip", fake)
    lat = np.array([55.77, 55.70])
    lon = np.array([12.50, 12.55])
    stop = np.array([100.0, 100.0])
    dist = np.array([2000.0, 8000.0])
    minutes, how = transit_minutes(lat, lon, "key", stop, dist)
    assert how == "Rejseplanen+heuristic"
    assert minutes[0] == 18.0
    assert minutes[1] != 18.0
    transit_minutes(lat, lon, "key", stop, dist)
    assert Counter(calls) == Counter({(55.77, 12.50): 1, (55.70, 12.55): 2})


def test_offline_features_include_transit(tmp_path, monkeypatch):
    monkeypatch.setattr(osm_features, "CACHE_DIR", tmp_path)
    listings = pd.DataFrame([{"id": 1, "lat": 55.77, "lon": 12.50}])
    df, source = add_features(listings, use_osm=False)
    assert "transit_min" in df.columns
    assert df.loc[0, "transit_min"] > 0
    assert "transit:heuristic" in source
