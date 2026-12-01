import json

import pandas as pd

from recommender import MODEL_FEATURES, google_rating_fill, model_feature_dict, rank_listings, sensitivity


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
                "google_rating": 4.0,
                "google_rating_n": 10,
                "google_rating_missing": 0,
            }
        )
    return pd.DataFrame(rows)


def feedback_for(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for index, listing in df.iterrows():
        features = model_feature_dict(listing, google_rating_fill(df))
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


def test_xgboost_skips_snapshots_from_before_google_features():
    df = sample_listings()
    weights = {"rent": 1, "commute": 1, "transport": 1, "supermarkets": 1, "gyms": 1}
    old_keys = [key for key in MODEL_FEATURES if not key.startswith("google_")]
    rows = []
    for index in range(12):
        rows.append(
            {
                "user_id": "old-user",
                "listing_key": f"old-{index}",
                "action": "save" if index < 6 else "reject",
                "feature_snapshot": json.dumps({key: 1.0 for key in old_keys}),
            }
        )

    ranked = rank_listings(
        df,
        weights,
        12000,
        120,
        algorithm="xgboost",
        feedback=pd.DataFrame(rows),
    )

    assert set(ranked["algorithm_used"]) == {"weighted"}
    assert "0 saves, 0 rejects" in ranked["ranking_status"].iloc[0]


def test_missing_google_rating_uses_median_and_keeps_missing_flag():
    df = sample_listings().iloc[:3].copy()
    df["google_rating"] = [4.0, 5.0, float("nan")]
    df["google_rating_missing"] = [0, 0, 1]
    fill = google_rating_fill(df)

    features = model_feature_dict(df.iloc[2], fill)

    assert fill == 4.5
    assert features["google_rating"] == 4.5
    assert features["google_rating_missing"] == 1.0


def test_xgboost_learns_a_preference_for_higher_google_ratings():
    df = sample_listings()
    df["monthly_rent_dkk"] = 8000
    df["commute_min"] = 30
    df["nearest_stop_m"] = 200
    df["n_supermarkets_1km"] = 2
    df["n_gyms_1km"] = 1
    df["room_size_m2"] = 20
    df["dist_dtu_m"] = 3000
    df["google_rating"] = [5, 4.8, 4.6, 4.5, 4.4, 4.2, 3.0, 2.8, 2.5, 2.2, 2.0, 1.5]
    df["google_rating_missing"] = 0
    weights = {"rent": 1, "commute": 1, "transport": 1, "supermarkets": 1, "gyms": 1, "google": 1}

    ranked = rank_listings(
        df,
        weights,
        12000,
        120,
        algorithm="xgboost",
        feedback=feedback_for(df),
    )

    assert set(ranked["algorithm_used"]) == {"xgboost"}
    assert ranked.iloc[0]["id"] <= 6
    assert ranked.iloc[0]["id"] < ranked.iloc[-1]["id"]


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


def test_lambdamart_cold_starts_safely():
    df = sample_listings()
    weights = {"rent": 1, "commute": 1, "transport": 1, "supermarkets": 1, "gyms": 1}

    ranked = rank_listings(df, weights, 12000, 120, algorithm="lambdamart")

    assert set(ranked["algorithm_used"]) == {"weighted"}
    assert "using weighted ranking" in ranked["ranking_status"].iloc[0].lower()
    assert "0 saves, 0 rejects" in ranked["ranking_status"].iloc[0]
    assert ranked["score"].between(0, 100).all()


def test_lambdamart_trains_from_feedback_and_prefers_saved_listings():
    df = sample_listings()
    weights = {"rent": 1, "commute": 1, "transport": 1, "supermarkets": 1, "gyms": 1}

    ranked = rank_listings(
        df,
        weights,
        12000,
        120,
        algorithm="lambdamart",
        feedback=feedback_for(df),
    )

    assert set(ranked["algorithm_used"]) == {"lambdamart"}
    assert ranked["score"].between(0, 100).all()
    assert ranked.iloc[0]["id"] <= 6
    assert "LambdaMART" in ranked.iloc[0]["explanation"]
    assert "12 saved/rejected feedback examples" in ranked["ranking_status"].iloc[0]

    assert ranked["score"].nunique() > 1


def test_lambdamart_follows_feedback_not_just_rent():
    df = sample_listings()
    weights = {"rent": 1, "commute": 1, "transport": 1, "supermarkets": 1, "gyms": 1}
    feedback = feedback_for(df)
    feedback["action"] = ["reject"] * 6 + ["save"] * 6

    ranked = rank_listings(
        df,
        weights,
        12000,
        120,
        algorithm="lambdamart",
        feedback=feedback,
    )

    assert set(ranked["algorithm_used"]) == {"lambdamart"}
    assert ranked.iloc[0]["id"] >= 7
    assert ranked["score"].nunique() > 1


def test_lambdamart_ignores_feedback_without_feature_snapshots():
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
        algorithm="lambdamart",
        feedback=legacy_feedback,
    )

    assert set(ranked["algorithm_used"]) == {"weighted"}


def test_all_missing_google_ratings_are_left_out_of_weighted_scoring():
    df = sample_listings()
    df["google_rating"] = float("nan")
    df["google_rating_missing"] = 1
    weights_with_google = {
        "rent": 1, "commute": 1, "transport": 1, "supermarkets": 1, "gyms": 1, "google": 10,
    }
    weights_without_google = {
        "rent": 1, "commute": 1, "transport": 1, "supermarkets": 1, "gyms": 1, "google": 0,
    }

    ranked_with = rank_listings(df, weights_with_google, 12000, 120, algorithm="weighted")
    ranked_without = rank_listings(df, weights_without_google, 12000, 120, algorithm="weighted")

    assert ranked_with["id"].tolist() == ranked_without["id"].tolist()
    assert ranked_with["score"].tolist() == ranked_without["score"].tolist()
    assert ranked_with["contrib_google"].eq(0).all()
    status = ranked_with["ranking_status"].iloc[0].lower()
    assert "google" in status and "missing" in status


def test_partial_google_ratings_still_use_median_fill_and_can_change_ranking():
    df = sample_listings().copy()
    df["monthly_rent_dkk"] = 5000
    df["commute_min"] = 20
    df["nearest_stop_m"] = 200
    df["n_supermarkets_1km"] = 2
    df["n_gyms_1km"] = 1
    df["google_rating"] = [5.0, 4.8, 4.6, 4.4, 4.2, 4.0, 2.0, 1.8, 1.6, 1.4, 1.2, float("nan")]
    df["google_rating_missing"] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
    equal_weights = {"rent": 1, "commute": 1, "transport": 1, "supermarkets": 1, "gyms": 1, "google": 0}
    google_weights = {"rent": 1, "commute": 1, "transport": 1, "supermarkets": 1, "gyms": 1, "google": 10}

    fill = google_rating_fill(df)
    features = model_feature_dict(df.iloc[11], fill)
    assert features["google_rating_missing"] == 1.0
    assert features["google_rating"] == fill

    ranked_equal = rank_listings(df, equal_weights, 12000, 120, algorithm="weighted")
    ranked_google = rank_listings(df, google_weights, 12000, 120, algorithm="weighted")
    assert ranked_google.iloc[0]["id"] == 1
    assert ranked_equal["score"].tolist() != ranked_google["score"].tolist()
    assert "Google ratings are all missing" not in ranked_google["ranking_status"].iloc[0]


def _filter_listings() -> pd.DataFrame:
    df = sample_listings()
    df["address"] = [f"{i} Testvej" for i in range(1, 13)]
    df["type"] = ["Studio"] * 6 + ["Shared flat"] * 6
    df["available_from"] = [
        "2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01",
        "2026-05-01", "2026-06-01", "2026-07-01", "2026-08-01",
        "2026-09-01", "2026-10-01", "2026-11-01", "2026-12-01",
    ]
    df.loc[df["id"] == 3, "title"] = "Sunny attic in Virum"
    df.loc[df["id"] == 3, "area"] = "Virum"
    return df


def _weights() -> dict[str, float]:
    return {"rent": 1, "commute": 1, "transport": 1, "supermarkets": 1, "gyms": 1, "google": 0}


def test_min_rent_filters_out_cheaper_listings():
    ranked = rank_listings(_filter_listings(), _weights(), 12000, 120, min_rent=4000)
    assert (ranked["monthly_rent_dkk"] >= 4000).all()
    assert 1 not in set(ranked["id"])


def test_query_matches_title_area_address_and_type_casefold():
    df = _filter_listings()
    weights = _weights()
    assert list(rank_listings(df, weights, 12000, 120, query="SUNNY ATTIC")["id"]) == [3]
    assert list(rank_listings(df, weights, 12000, 120, query="virum")["id"]) == [3]
    assert list(rank_listings(df, weights, 12000, 120, query="5 testvej")["id"]) == [5]
    ranked = rank_listings(df, weights, 12000, 120, query="shared flat")
    assert set(ranked["type"].unique()) == {"Shared flat"}
    assert set(ranked["id"]) == {7, 8, 9, 10, 11, 12}


def test_available_from_and_to_compare_listing_dates_as_strings():
    ranked = rank_listings(
        _filter_listings(), _weights(), 12000, 120,
        available_from="2026-04-01", available_to="2026-06-01",
    )
    assert set(ranked["id"]) == {4, 5, 6}


def test_missing_available_from_column_ignores_date_filters():
    ranked = rank_listings(
        sample_listings(), _weights(), 12000, 120,
        available_from="2026-01-01", available_to="2026-12-31",
    )
    assert len(ranked) == 12


def test_facet_ids_restricts_to_selected_listings():
    weights = _weights()
    df = _filter_listings()
    ranked = rank_listings(df, weights, 12000, 120, facet_ids={2, 8})
    assert set(ranked["id"]) == {2, 8}
    assert rank_listings(df, weights, 12000, 120, facet_ids=set()).empty


def test_sensitivity_accepts_the_new_filter_kwargs():
    table = sensitivity(
        _filter_listings(), _weights(), "rent",
        max_rent=12000, max_commute=120, min_rent=3500, query=None, facet_ids=None,
    )
    assert not table.empty
    assert "overlap with current top-N" in table.columns
