"""Google place matching. No network."""
import pandas as pd

import google_ratings
from google_ratings import attach_google_ratings, match_place
from recommender import rank_listings


NEAR = {
    "places": [{
        "id": "abc",
        "rating": 4.4,
        "userRatingCount": 28,
        "location": {"latitude": 55.7704, "longitude": 12.5038},
    }]
}


def test_match_accepts_a_nearby_place():
    assert match_place(NEAR, 55.7705, 12.5039) == (4.4, 28)


def test_match_rejects_a_far_place_and_an_empty_body():
    assert match_place(NEAR, 55.80, 12.60) is None
    assert match_place({}, 55.77, 12.50) is None
    assert match_place({"places": [{"rating": 5, "location": {}}]}, 55.77, 12.50) is None


def test_no_key_marks_every_row_missing(monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("Places API should not be called")

    monkeypatch.setattr(google_ratings.requests, "post", boom)
    df = pd.DataFrame([{"title": "Dorm", "address": "Street 1", "lat": 55.77, "lon": 12.50}])
    out, source = attach_google_ratings(df, "")
    assert source == "google:none"
    assert out.loc[0, "google_rating_missing"] == 1
    assert out.loc[0, "google_rating_n"] == 0
    assert pd.isna(out.loc[0, "google_rating"])


def test_confirmed_miss_is_cached(monkeypatch, tmp_path):
    monkeypatch.setattr(google_ratings, "CACHE_DIR", tmp_path)
    calls = []

    def lookup(_key, _query, _lat, _lon):
        calls.append(1)
        return None, True

    monkeypatch.setattr(google_ratings, "_lookup", lookup)
    df = pd.DataFrame([{"title": "Dorm", "address": "Street 1", "lat": 55.77, "lon": 12.50}])
    attach_google_ratings(df, "key")
    attach_google_ratings(df, "key")
    assert calls == [1]


def test_rank_treats_a_missing_rating_as_neutral():
    df = pd.DataFrame([
        {
            "id": 1, "title": "Rated", "area": "A", "monthly_rent_dkk": 4000,
            "commute_min": 20, "commute_mode": "bike", "nearest_stop_m": 100,
            "n_supermarkets_1km": 1, "n_gyms_1km": 1,
            "google_rating": 4.8, "google_rating_n": 40, "google_rating_missing": 0,
        },
        {
            "id": 2, "title": "Unrated", "area": "A", "monthly_rent_dkk": 4000,
            "commute_min": 20, "commute_mode": "bike", "nearest_stop_m": 100,
            "n_supermarkets_1km": 1, "n_gyms_1km": 1,
            "google_rating": float("nan"), "google_rating_n": 0, "google_rating_missing": 1,
        },
    ])
    weights = {c: 0 for c in ("rent", "commute", "transport", "supermarkets", "gyms")}
    weights["google"] = 5
    ranked = rank_listings(df, weights, max_rent=9000, max_commute=60)
    assert ranked.iloc[0]["title"] == "Rated"
    assert "no Google rating" in ranked.loc[ranked["title"] == "Unrated", "explanation"].iloc[0]
