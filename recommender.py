"""Transparent weighted-heuristic recommendation engine.

Pipeline: hard constraints -> min-max normalisation -> weighted sum ->
ranking + natural-language explanation.

`rank_listings` is the single entry point used by the UI. A learning-to-rank
model (LambdaMART / CatBoostRanker) can later replace `score_listings` while
keeping the same inputs and outputs.
"""
from __future__ import annotations

from dataclasses import dataclass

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


# --------------------------------------------------------------------------
# Normalisation & scoring
# --------------------------------------------------------------------------
def normalise_weights(weights: dict[str, float]) -> dict[str, float]:
    """Scale weights to sum to 1. All-zero input falls back to equal weights."""
    total = sum(max(w, 0) for w in weights.values())
    if total == 0:
        return {c.key: 1 / len(CRITERIA) for c in CRITERIA}
    return {c.key: max(weights.get(c.key, 0), 0) / total for c in CRITERIA}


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


def explain(row: pd.Series, w: dict[str, float], max_rent: float) -> str:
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
) -> pd.DataFrame:
    """Filter, score and rank listings; returns a DataFrame sorted best-first."""
    w = normalise_weights(weights)
    scored = score_listings(add_normalised(df), w)

    mask = (scored["monthly_rent_dkk"] <= max_rent) & (scored["commute_min"] <= max_commute)
    if areas:
        mask &= scored["area"].isin(areas)
    if sources and "source" in scored.columns:
        mask &= scored["source"].isin(sources)
    if exclude_ids:
        mask &= ~scored["id"].isin(exclude_ids)

    out = (
        scored[mask]
        .sort_values(["score", "monthly_rent_dkk"], ascending=[False, True])
        .reset_index(drop=True)
    )
    out.insert(0, "rank", out.index + 1)
    out["explanation"] = [explain(r, w, max_rent) for _, r in out.iterrows()]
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
