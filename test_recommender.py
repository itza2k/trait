import json

import pandas as pd

from recommender import MODEL_FEATURES, rank_listings


def sample_listings() -> pd.DataFrame:
    rows = []
    for index in range(12):
        rent = 3000 + index * 300
        commute = 10 + index * 4
        rows.append(
            {
                "id": index + 1,
                "title": f"Listing {index + 1}",
                "area": "Lyngby",
                "source": "test",
                "monthly_rent_dkk": rent,
                "commute_min": commute,
                "commute_mode": "bike",
                "nearest_stop_m": 100 + index * 30,
                "n_supermarkets_1km": 5 - index // 3,
                "n_gyms_1km": 4 - index // 4,
                "room_size_m2": 15 + index,
                "dist_dtu_m": 1000 + index * 500,
            }
        )
    return pd.DataFrame(rows)


def feedback_for(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for index, listing in df.iterrows():
        features = {key: float(listing[key]) for key in MODEL_FEATURES}
        rows.append(
            {
                "user_id": "test-user",
                "listing_key": f"listing-{index}",
                "action": "save" if index < 6 else "reject",
                "feature_snapshot": json.dumps(features),
            }
        )
    return pd.DataFrame(rows)


def test_weighted_remains_default_and_xgboost_cold_starts_safely():
    df = sample_listings()
    weights = {"rent": 1, "commute": 1, "transport": 1, "supermarkets": 1, "gyms": 1}

    ranked = rank_listings(df, weights, 12000, 120, algorithm="xgboost")

    assert set(ranked["algorithm_used"]) == {"weighted"}
    assert "using weighted ranking" in ranked["ranking_status"].iloc[0].lower()
    assert "0 saves, 0 rejects" in ranked["ranking_status"].iloc[0]
    assert ranked["score"].between(0, 100).all()


def test_xgboost_trains_from_feedback_and_scores_preference():
    df = sample_listings()
    weights = {"rent": 1, "commute": 1, "transport": 1, "supermarkets": 1, "gyms": 1}

    ranked = rank_listings(
        df,
        weights,
        12000,
        120,
        algorithm="xgboost",
        feedback=feedback_for(df),
    )

    assert set(ranked["algorithm_used"]) == {"xgboost"}
    assert ranked["score"].between(0, 100).all()
    assert ranked.iloc[0]["id"] <= 6
    assert "save preference" in ranked.iloc[0]["explanation"]
    assert "12 saved/rejected feedback examples" in ranked["ranking_status"].iloc[0]


def test_xgboost_ignores_feedback_without_feature_snapshots():
    df = sample_listings()
    weights = {"rent": 1, "commute": 1, "transport": 1, "supermarkets": 1, "gyms": 1}
    legacy_feedback = pd.DataFrame(
        [{"user_id": "old-user", "listing_id": 1, "action": "save"}]
    )

    ranked = rank_listings(
        df,
        weights,
        12000,
        120,
        algorithm="xgboost",
        feedback=legacy_feedback,
    )

    assert set(ranked["algorithm_used"]) == {"weighted"}


def test_pareto_ranks_non_dominated_listings_before_weighted_ordering():
    df = sample_listings().iloc[:3].copy()
    df["monthly_rent_dkk"] = [4000, 5000, 3000]
    df["commute_min"] = [10, 20, 30]
    df["nearest_stop_m"] = 100
    df["n_supermarkets_1km"] = 3
    df["n_gyms_1km"] = 2
    weights = {"rent": 0, "commute": 10, "transport": 0, "supermarkets": 0, "gyms": 0}

    ranked = rank_listings(df, weights, 12000, 120, algorithm="pareto")

    assert ranked["id"].tolist() == [1, 3, 2]
    assert ranked["pareto_tier"].tolist() == [1, 1, 2]
    assert ranked["score"].tolist() == [100.0, 0.0, 50.0]
    assert set(ranked["algorithm_used"]) == {"pareto"}