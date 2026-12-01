"""Transparent weighted-heuristic recommendation engine.

Pipeline: hard constraints -> min-max normalisation -> weighted sum ->
ranking + natural-language explanation.

`rank_listings` is the single entry point used by the UI. Supported algorithms:
weighted sum, Pareto + weighted, XGBoost (save/reject classifier) and
LambdaMART via xgboost `rank:pairwise` (`algorithm="lambdamart"`). Learned models replace
the suitability score but keep the same inputs and outputs. They fall back to
the weighted score until there are enough Save/Reject examples.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from math import isfinite

import pandas as pd


@dataclass(frozen=True)
class Criterion:
    key: str
    label: str
    column: str
    higher_is_better: bool


CRITERIA: tuple[Criterion, ...] = (
    Criterion("rent", "Rent", "monthly_rent_dkk", False),
    Criterion("commute", "Commute time", "commute_min", False),
    Criterion("transport", "Public transport access", "nearest_stop_m", False),
    Criterion("supermarkets", "Supermarkets nearby", "n_supermarkets_1km", True),
    Criterion("gyms", "Gyms nearby", "n_gyms_1km", True),
    Criterion("google", "Google rating", "google_rating", True),
)

WEAK_LABELS = {
    "rent": "rent",
    "commute": "commute time",
    "transport": "public transport distance",
    "supermarkets": "supermarket access",
    "gyms": "gym access",
    "google": "Google rating",
}

MODEL_FEATURES = (
    "monthly_rent_dkk",
    "room_size_m2",
    "commute_min",
    "dist_dtu_m",
    "nearest_stop_m",
    "n_supermarkets_1km",
    "n_gyms_1km",
    "google_rating",
    "google_rating_missing",
)
MIN_FEEDBACK_EXAMPLES = 10
MIN_FEEDBACK_PER_CLASS = 4
GOOGLE_ALL_MISSING_NOTE = (
    "Google ratings are all missing, so the Google rating criterion is left "
    "out of weighted and Pareto scoring."
)


# --------------------------------------------------------------------------
# Normalisation & scoring
# --------------------------------------------------------------------------
def normalise_weights(weights: dict[str, float]) -> dict[str, float]:
    """Scale weights to sum to 1. All-zero input falls back to equal weights."""
    total = sum(max(w, 0) for w in weights.values())
    if total == 0:
        return {c.key: 1 / len(CRITERIA) for c in CRITERIA}
    return {c.key: max(weights.get(c.key, 0), 0) / total for c in CRITERIA}


def google_ratings_all_missing(df: pd.DataFrame) -> bool:
    """True when no listing has a usable Google rating."""
    if "google_rating" not in df.columns:
        return True
    ratings = pd.to_numeric(df["google_rating"], errors="coerce")
    if "google_rating_missing" in df.columns:
        flags = pd.to_numeric(df["google_rating_missing"], errors="coerce").fillna(1)
        ratings = ratings[flags.eq(0)]
    return ratings.dropna().empty


def scoring_weights(weights: dict[str, float], df: pd.DataFrame) -> dict[str, float]:
    """Normalised weights, with Google dropped when every rating is missing."""
    effective = dict(weights)
    if google_ratings_all_missing(df):
        effective["google"] = 0
    return normalise_weights(effective)


def add_normalised(df: pd.DataFrame) -> pd.DataFrame:
    """Add norm_<key> columns in [0, 1], where 1 is always 'best'.

    Statistics are computed on the full dataset (not the filtered one) so that
    scores stay comparable when the user changes filters.
    """
    out = df.copy()
    for c in CRITERIA:
        col = out[c.column].astype(float)
        known = col.dropna()
        if known.empty:
            scaled = pd.Series(0.5, index=out.index)
        elif known.max() == known.min():
            scaled = pd.Series(1.0, index=out.index)
        else:
            scaled = (col - known.min()) / (known.max() - known.min())
        scaled = scaled.fillna(0.5)
        out[f"norm_{c.key}"] = scaled if c.higher_is_better else 1 - scaled
    return out


def score_listings(df_norm: pd.DataFrame, w: dict[str, float]) -> pd.DataFrame:
    """Weighted-sum suitability score (0-100) with per-criterion contributions."""
    out = df_norm.copy()
    for c in CRITERIA:
        out[f"contrib_{c.key}"] = w[c.key] * out[f"norm_{c.key}"] * 100
    out["score"] = out[[f"contrib_{c.key}" for c in CRITERIA]].sum(axis=1)
    return out


def _pareto_tiers(df: pd.DataFrame) -> pd.Series:
    """Assign non-dominated listings to successive Pareto fronts."""
    columns = [f"norm_{criterion.key}" for criterion in CRITERIA]
    values = df[columns].to_numpy(dtype=float)
    remaining = set(range(len(values)))
    tiers = [0] * len(values)
    tier = 1

    while remaining:
        front = [
            candidate
            for candidate in remaining
            if not any(
                all(values[other][i] >= values[candidate][i] for i in range(len(columns)))
                and any(values[other][i] > values[candidate][i] for i in range(len(columns)))
                for other in remaining
                if other != candidate
            )
        ]
        for position in front:
            tiers[position] = tier
        remaining.difference_update(front)
        tier += 1

    return pd.Series(tiers, index=df.index, dtype=int)


def _finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


def google_rating_fill(df: pd.DataFrame) -> float:
    """Median of known Google ratings. Missing ratings use this instead of 0."""
    if "google_rating" not in df.columns:
        return 0.0
    ratings = pd.to_numeric(df["google_rating"], errors="coerce")
    if "google_rating_missing" in df.columns:
        flags = pd.to_numeric(df["google_rating_missing"], errors="coerce").fillna(1)
        ratings = ratings[flags.eq(0)]
    ratings = ratings.dropna()
    if ratings.empty:
        return 0.0
    return float(ratings.median())


def _google_is_missing(row: pd.Series) -> bool:
    if "google_rating_missing" in row.index and pd.notna(row["google_rating_missing"]):
        return bool(int(row["google_rating_missing"]))
    return _finite(row["google_rating"]) is None if "google_rating" in row.index else True


def model_feature_dict(row: pd.Series, rating_fill: float) -> dict[str, float]:
    """Finite XGBoost features. A missing Google rating keeps its missing flag."""
    missing = _google_is_missing(row)
    features: dict[str, float] = {}
    for key in MODEL_FEATURES:
        if key == "google_rating":
            raw = _finite(row["google_rating"]) if "google_rating" in row.index else None
            features[key] = rating_fill if missing or raw is None else raw
        elif key == "google_rating_missing":
            features[key] = 1.0 if missing else 0.0
        else:
            raw = _finite(row[key]) if key in row.index else None
            features[key] = 0.0 if raw is None else raw
    return features


def _feature_rows(df: pd.DataFrame) -> tuple[tuple[float, ...], ...]:
    fill = google_rating_fill(df)
    rows = [
        tuple(model_feature_dict(row, fill)[key] for key in MODEL_FEATURES)
        for _, row in df.iterrows()
    ]
    return tuple(rows)


def _latest_feedback_map(
    feedback: pd.DataFrame | None,
) -> dict[tuple[str, str], tuple[tuple[float, ...], int]]:
    if feedback is None or not {"action", "feature_snapshot"}.issubset(feedback.columns):
        return {}

    latest: dict[tuple[str, str], tuple[tuple[float, ...], int]] = {}
    for _, record in feedback.iterrows():
        action = str(record.get("action", "")).lower()
        if action not in {"save", "reject"}:
            continue
        try:
            snapshot = json.loads(record["feature_snapshot"])
            row = tuple(float(snapshot[column]) for column in MODEL_FEATURES)
        except (TypeError, ValueError, KeyError, json.JSONDecodeError):
            continue
        if not all(isfinite(value) for value in row):
            continue
        user_id = str(record.get("user_id", ""))
        listing_key = str(record.get("listing_key", record.get("listing_id", "")))
        latest[(user_id, listing_key)] = (row, int(action == "save"))
    return latest


def _training_examples(feedback: pd.DataFrame | None) -> tuple[
    tuple[tuple[float, ...], ...], tuple[int, ...]
]:
    examples = tuple(_latest_feedback_map(feedback).values())
    return tuple(row for row, _ in examples), tuple(label for _, label in examples)


def _grouped_training_examples(feedback: pd.DataFrame | None) -> tuple[
    tuple[tuple[float, ...], ...], tuple[int, ...], tuple[int, ...]
]:
    """Feedback rows grouped by user, for LambdaMART query groups."""
    items = [
        (user_id, row, label)
        for (user_id, _key), (row, label) in _latest_feedback_map(feedback).items()
    ]
    items.sort(key=lambda item: item[0])
    rows: list[tuple[float, ...]] = []
    labels: list[int] = []
    groups: list[int] = []
    index = 0
    while index < len(items):
        user_id = items[index][0]
        end = index
        while end < len(items) and items[end][0] == user_id:
            rows.append(items[end][1])
            labels.append(items[end][2])
            end += 1
        groups.append(end - index)
        index = end
    return tuple(rows), tuple(labels), tuple(groups)


def _enough_feedback(labels: tuple[int, ...]) -> bool:
    saved = sum(labels)
    rejected = len(labels) - saved
    return (
        len(labels) >= MIN_FEEDBACK_EXAMPLES
        and min(saved, rejected) >= MIN_FEEDBACK_PER_CLASS
    )


def _cold_start_status(name: str, labels: tuple[int, ...]) -> str:
    saved = sum(labels)
    rejected = len(labels) - saved
    return (
        f"Using weighted ranking: {name} has {len(labels)}/{MIN_FEEDBACK_EXAMPLES} "
        f"feedback examples ({saved} saves, {rejected} rejects); it needs "
        f"at least {MIN_FEEDBACK_PER_CLASS} of each."
    )


@lru_cache(maxsize=8)
def _fit_xgboost(
    rows: tuple[tuple[float, ...], ...], labels: tuple[int, ...]
):
    import xgboost as xgb

    training = xgb.DMatrix(rows, label=labels)
    return xgb.train(
        {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "max_depth": 2,
            "eta": 0.05,
            "min_child_weight": 2,
            "lambda": 4,
            "nthread": 1,
            "seed": 42,
            "verbosity": 0,
        },
        training,
        num_boost_round=80,
    )


@lru_cache(maxsize=8)
def _fit_lambdamart(
    rows: tuple[tuple[float, ...], ...],
    labels: tuple[int, ...],
    group_sizes: tuple[int, ...],
):
    # Native xgboost API so LambdaMART does not need scikit-learn (XGBRanker does).
    import xgboost as xgb

    training = xgb.DMatrix(rows, label=labels)
    training.set_group(list(group_sizes))
    return xgb.train(
        {
            # rank:pairwise is the robust LambdaRank/LambdaMART objective on
            # small binary Save/Reject sets. rank:ndcg often yields constant
            # scores with only a few feedback examples.
            "objective": "rank:pairwise",
            "max_depth": 3,
            "eta": 0.1,
            "min_child_weight": 1,
            "lambda": 1,
            "nthread": 1,
            "seed": 42,
            "verbosity": 0,
        },
        training,
        num_boost_round=100,
    )


def _scale_rank_scores(values) -> tuple[float, ...]:
    """Min-max scale unbounded ranker scores to 0-100 for the existing UI."""
    import numpy as np

    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return ()
    lo, hi = float(arr.min()), float(arr.max())
    if hi == lo:
        return tuple(50.0 for _ in arr)
    return tuple(float(score) for score in (arr - lo) / (hi - lo) * 100)


def _learned_scores(
    df: pd.DataFrame, feedback: pd.DataFrame | None
) -> tuple[tuple[float, ...] | None, str]:
    rows, labels = _training_examples(feedback)
    if not _enough_feedback(labels):
        return None, _cold_start_status("XGBoost", labels)

    try:
        model = _fit_xgboost(rows, labels)
        import xgboost as xgb

        predictions = model.predict(xgb.DMatrix(_feature_rows(df)))
        scores = tuple(float(value) * 100 for value in predictions)
    except Exception:
        return None, "XGBoost could not train; using weighted ranking for now."
    return scores, f"XGBoost trained from {len(labels)} saved/rejected feedback examples."


def _lambdamart_scores(
    df: pd.DataFrame, feedback: pd.DataFrame | None
) -> tuple[tuple[float, ...] | None, str]:
    rows, labels, groups = _grouped_training_examples(feedback)
    if not _enough_feedback(labels):
        return None, _cold_start_status("LambdaMART", labels)

    try:
        import xgboost as xgb

        model = _fit_lambdamart(rows, labels, groups)
        predictions = model.predict(xgb.DMatrix(_feature_rows(df)))
        scores = _scale_rank_scores(predictions)
    except Exception:
        return None, "LambdaMART could not train; using weighted ranking for now."
    return scores, (
        f"LambdaMART (xgboost rank:pairwise) trained from {len(labels)} "
        f"saved/rejected feedback examples. Saved listings are preferred to rejected ones."
    )


# --------------------------------------------------------------------------
# Explanations
# --------------------------------------------------------------------------
def _strength_phrase(key: str, row: pd.Series, max_rent: float) -> str:
    if key == "rent":
        pct = (max_rent - row["monthly_rent_dkk"]) / max_rent * 100
        base = f"rent {row['monthly_rent_dkk']:,.0f} DKK"
        return f"{base}, {pct:.0f}% below your budget" if pct >= 1 else f"{base}, within budget"
    if key == "commute":
        mode = str(row.get("commute_mode") or "bike")
        return f"{row['commute_min']:.0f}-minute {mode} to DTU"
    if key == "transport":
        return f"public transport {row['nearest_stop_m']:.0f} m away"
    if key == "google":
        if row.get("google_rating_missing"):
            return "no Google rating"
        return f"Google rating {row['google_rating']:.1f} from {int(row['google_rating_n'])} reviews"
    if key == "supermarkets":
        n = int(row["n_supermarkets_1km"])
        return f"{n} supermarket{'s' if n != 1 else ''} within 1 km"
    n = int(row["n_gyms_1km"])
    return f"{n} gym{'s' if n != 1 else ''} within 1 km"


def explain(
    row: pd.Series, w: dict[str, float], max_rent: float, model_used: bool = False
) -> str:
    if model_used:
        if row.get("algorithm_used") == "lambdamart":
            return (
                f"Ranked #{int(row['rank'])}: LambdaMART ranks this from previous "
                f"Save/Reject preferences (score {row['score']:.0f}/100)."
            )
        return (
            f"Ranked #{int(row['rank'])}: XGBoost estimates a "
            f"{row['score']:.0f}% save preference from previous feedback."
        )

    active = [c.key for c in CRITERIA if w[c.key] > 0]
    strong = sorted(
        (k for k in active if row[f"norm_{k}"] >= 0.6),
        key=lambda k: row[f"contrib_{k}"],
        reverse=True,
    )[:3]
    weak = [k for k in active if row[f"norm_{k}"] < 0.35 and w[k] >= 0.15][:2]

    text = f"Ranked #{int(row['rank'])}: "
    text += (
        ", ".join(_strength_phrase(k, row, max_rent) for k in strong)
        if strong
        else "balanced option with no standout strengths"
    )
    if weak:
        text += "; weaker on " + " and ".join(WEAK_LABELS[k] for k in weak)
    return text + "."


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def rank_listings(
    df: pd.DataFrame,
    weights: dict[str, float],
    max_rent: float,
    max_commute: float,
    areas: list[str] | None = None,
    sources: list[str] | None = None,
    exclude_ids: set[int] | None = None,
    algorithm: str = "weighted",
    feedback: pd.DataFrame | None = None,
    min_rent: float | None = None,
    query: str | None = None,
    available_from: str | None = None,
    available_to: str | None = None,
    facet_ids: set | None = None,
) -> pd.DataFrame:
    """Filter, score and rank listings; returns a DataFrame sorted best-first."""
    all_google_missing = google_ratings_all_missing(df)
    w = scoring_weights(weights, df)
    scored = score_listings(add_normalised(df), w)
    algorithm_used = "weighted"
    ranking_status = "Weighted sum ranking."
    if algorithm == "xgboost":
        learned_scores, ranking_status = _learned_scores(scored, feedback)
        if learned_scores is not None:
            scored["score"] = learned_scores
            algorithm_used = "xgboost"
    elif algorithm == "lambdamart":
        learned_scores, ranking_status = _lambdamart_scores(scored, feedback)
        if learned_scores is not None:
            scored["score"] = learned_scores
            algorithm_used = "lambdamart"
    elif algorithm == "pareto":
        algorithm_used = "pareto"
        ranking_status = "Pareto fronts ranked by weighted suitability within each front."
    if all_google_missing:
        ranking_status = ranking_status.rstrip(".") + ". " + GOOGLE_ALL_MISSING_NOTE
    scored["algorithm_used"] = algorithm_used
    scored["ranking_status"] = ranking_status

    mask = (scored["monthly_rent_dkk"] <= max_rent) & (scored["commute_min"] <= max_commute)
    if areas:
        mask &= scored["area"].isin(areas)
    if sources and "source" in scored.columns:
        mask &= scored["source"].isin(sources)
    if exclude_ids:
        mask &= ~scored["id"].isin(exclude_ids)
    if min_rent is not None:
        mask &= scored["monthly_rent_dkk"] >= min_rent
    if query:
        q = str(query).casefold()
        text_cols = (
            scored["title"].fillna("").astype(str)
            + " " + scored.get("area", pd.Series("", index=scored.index)).fillna("").astype(str)
            + " " + scored.get("address", pd.Series("", index=scored.index)).fillna("").astype(str)
            + " " + scored.get("type", pd.Series("", index=scored.index)).fillna("").astype(str)
        )
        mask &= text_cols.str.casefold().str.contains(q, regex=False)
    if available_from and "available_from" in scored.columns:
        mask &= scored["available_from"].fillna("").astype(str) >= str(available_from)
    if available_to and "available_from" in scored.columns:
        mask &= scored["available_from"].fillna("").astype(str) <= str(available_to)
    if facet_ids is not None:
        mask &= scored["id"].isin(facet_ids)

    out = scored[mask].copy()
    if algorithm_used == "pareto":
        out["pareto_tier"] = _pareto_tiers(out)
        sort_columns = ["pareto_tier", "score", "monthly_rent_dkk"]
        ascending = [True, False, True]
    else:
        sort_columns = ["score", "monthly_rent_dkk"]
        ascending = [False, True]
    out = out.sort_values(sort_columns, ascending=ascending).reset_index(drop=True)
    out.insert(0, "rank", out.index + 1)
    out["explanation"] = [
        explain(r, w, max_rent, r["algorithm_used"] in {"xgboost", "lambdamart"})
        for _, r in out.iterrows()
    ]
    return out


def sensitivity(
    df: pd.DataFrame,
    weights: dict[str, float],
    key: str,
    grid: tuple[float, ...] = (0, 2.5, 5, 7.5, 10),
    top_n: int = 5,
    **filters,
) -> pd.DataFrame:
    """Show how the top-N changes as one criterion's weight is varied."""
    base_ids = set(rank_listings(df, weights, **filters).head(top_n)["id"])
    rows = []
    for value in grid:
        top = rank_listings(df, {**weights, key: value}, **filters).head(top_n)
        row: dict[str, object] = {"weight": value}
        for i, (_, r) in enumerate(top.iterrows(), 1):
            row[f"#{i}"] = f"{r['title']} (id {r['id']})"
        row["overlap with current top-N"] = len(set(top["id"]) & base_ids)
        rows.append(row)
    return pd.DataFrame(rows).set_index("weight")
