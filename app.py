"""Streamlit UI for the Student Accommodation Recommender (prototype).

Run:  streamlit run app.py
"""
from __future__ import annotations

import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import pydeck as pdk
import streamlit as st

from generate_data import main as generate_listings
from google_ratings import api_key_from_env as google_key_from_env
from google_ratings import attach_google_ratings
from live_listings import api_key_from_env, fetch_live_listings
from osm_features import DTU, TRAVEL_MODES, access_id_from_env, add_features
from recommender import CRITERIA, google_rating_fill, google_ratings_all_missing, model_feature_dict, rank_listings, sensitivity

DATA_DIR = Path(__file__).parent / "data"
LISTINGS_CSV = DATA_DIR / "listings.csv"
FEEDBACK_CSV = DATA_DIR / "feedback.csv"

DEFAULTS = {
    "max_rent": 7000,
    "max_commute": 45,
    "w_rent": 8,
    "w_commute": 8,
    "w_transport": 5,
    "w_supermarkets": 4,
    "w_gyms": 2,
    "w_google": 3,
    "areas": [],
    "top_n": 5,
    "commute_mode": "bike",
    "algorithm": "weighted",
    "use_live": True,
    "sources": [],
}

MODE_LABEL = {"walk": "Walk", "bike": "Bike", "car": "Car", "transit": "Transit"}
_MAPS_TRAVEL = {"walk": "walking", "bike": "bicycling", "car": "driving", "transit": "transit"}
ALGORITHMS = ("weighted", "pareto", "xgboost", "lambdamart")
ALGO_LABEL = {
    "weighted": "Weighted sum",
    "pareto": "Pareto + weighted",
    "xgboost": "XGBoost (learn from feedback)",
    "lambdamart": "LambdaMART (learn to rank)",
}
LEARNED_ALGORITHMS = {"xgboost", "lambdamart"}
PLATFORM = {
    "pks.dk": ("PKS", "blue"),
    "s.dk": ("s.dk", "green"),
    "kkik": ("KKIK", "violet"),
    "synthetic": ("Synthetic", "gray"),
}


def platform_of(source) -> tuple[str, str]:
    """Friendly rental-site name and badge color. Empty when unknown."""
    if source is None or (isinstance(source, float) and pd.isna(source)):
        return "", "gray"
    key = str(source).strip()
    if key.lower() in ("", "nan", "none"):
        return "", "gray"
    return PLATFORM.get(key.lower(), (key, "gray"))

st.set_page_config(page_title="Student Accommodation Recommender", layout="wide")


# --------------------------------------------------------------------------
# State & data
# --------------------------------------------------------------------------
def init_state() -> None:
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
    st.session_state.setdefault("user_id", uuid.uuid4().hex[:8])
    st.session_state.setdefault("saved", set())
    st.session_state.setdefault("rejected", set())


def reset_controls() -> None:
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


def clear_feedback() -> None:
    if FEEDBACK_CSV.exists():
        feedback = pd.read_csv(FEEDBACK_CSV)
        if "user_id" in feedback.columns:
            feedback = feedback[
                feedback["user_id"].astype(str) != str(st.session_state["user_id"])
            ]
            feedback.to_csv(FEEDBACK_CSV, index=False)
    st.session_state["saved"] = set()
    st.session_state["rejected"] = set()


def _synthetic_listings() -> pd.DataFrame:
    if not LISTINGS_CSV.exists():
        generate_listings()
    df = pd.read_csv(LISTINGS_CSV)
    df["source"] = "synthetic"
    df["url"] = ""
    return df


@st.cache_data(ttl=6 * 3600, show_spinner="Fetching KKIK, s.dk and pks.dk via Firecrawl...")
def load_live(api_key: str, force: bool = False) -> tuple[str, str]:
    frame, source = fetch_live_listings(api_key, force=force)
    return frame.to_json(orient="records"), source


@st.cache_data(show_spinner="Computing routes and nearby places...")
def load_features(
    listings_json: str, use_osm: bool, access_id: str, google_key: str,
) -> tuple[str, str]:
    frame, source = add_features(
        pd.read_json(io.StringIO(listings_json)),
        use_osm=use_osm,
        access_id=access_id,
    )
    frame, google_source = attach_google_ratings(frame, google_key)
    return frame.to_json(orient="records"), source + " · " + google_source


def log_feedback(
    listing_id: int,
    listing_key: str,
    features: dict[str, float],
    action: str,
) -> None:
    """Record a Save/Reject action with the listing features at that time."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    row = {
        "user_id": st.session_state["user_id"],
        "listing_id": listing_id,
        "listing_key": listing_key,
        "action": action,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "feature_snapshot": json.dumps(features, sort_keys=True),
    }
    if FEEDBACK_CSV.exists():
        history = pd.read_csv(FEEDBACK_CSV)
        updated = pd.concat([history, pd.DataFrame([row])], ignore_index=True)
        updated.to_csv(FEEDBACK_CSV, index=False)
    else:
        pd.DataFrame([row]).to_csv(FEEDBACK_CSV, index=False)
    if action == "save":
        st.session_state["saved"].add(listing_id)
        st.session_state["rejected"].discard(listing_id)
    elif action == "reject":
        st.session_state["rejected"].add(listing_id)
        st.session_state["saved"].discard(listing_id)


# --------------------------------------------------------------------------
# UI pieces
# --------------------------------------------------------------------------
def score_color(score: float) -> list[int]:
    t = max(0.0, min(1.0, score / 100))
    return [int(220 * (1 - t)), int(40 + 150 * t), 70, 210]


def maps_directions_url(lat, lon, mode: str) -> str:
    """Google Maps directions to this listing. Origin is the user's location."""
    query = urlencode({
        "api": "1",
        "destination": f"{float(lat):.6f},{float(lon):.6f}",
        "travelmode": _MAPS_TRAVEL.get(mode, "transit"),
    })
    return f"https://www.google.com/maps/dir/?{query}"


def render_card(r: pd.Series, rating_fill: float) -> None:
    with st.container(border=True):
        left, mid, right = st.columns([5, 3, 2])
        with left:
            saved = "  ·  Saved" if r["id"] in st.session_state["saved"] else ""
            name, color = platform_of(r.get("source"))
            st.markdown(f"**#{int(r['rank'])} · {r['title']}**{saved}")
            if "pareto_tier" in r:
                st.caption(f"Pareto tier {int(r['pareto_tier'])}")
            if name:
                st.badge(name, color=color, help="Rental platform")
            st.caption(
                f"{r['address']} · {r['type']} · {r['room_size_m2']} m² · "
                f"available {r['available_from']}"
            )
            mode_cols = st.columns(len(TRAVEL_MODES))
            active = st.session_state["commute_mode"]
            for col, mode in zip(mode_cols, TRAVEL_MODES):
                label = MODE_LABEL[mode] + (" · commute" if mode == active else "")
                col.metric(label, f"{r[f'{mode}_min']:.0f} min")
            url = r.get("url")
            if isinstance(url, str) and url.startswith("http") and name:
                st.caption(f"[Open on {name}]({url})")
            st.write(r["explanation"])
        with mid:
            used = r["algorithm_used"]
            if used == "xgboost":
                score_label = "Save likelihood"
                score_help = "Model estimate from previous Save/Reject feedback, not a guarantee."
            elif used == "lambdamart":
                score_label = "Ranking score"
                score_help = "LambdaMART ranking score from previous Save/Reject preferences, scaled to 0-100. Not a guarantee."
            else:
                score_label = "Suitability"
                score_help = None
            st.metric(
                score_label,
                f"{r['score']:.0f} / 100",
                help=score_help,
            )
            if r.get("google_rating_missing"):
                google = "Google rating: —"
            else:
                google = f"Google {r['google_rating']:.1f} ({int(r['google_rating_n'])} reviews)"
            st.write(
                f"**{r['monthly_rent_dkk']:,.0f} DKK**/month  \n"
                f"{r['commute_min']:.0f} min to DTU · {r['dist_dtu_m'] / 1000:.1f} km  \n"
                f"{google}"
            )
        with right:
            features = model_feature_dict(r, rating_fill)
            listing_key = str(r.get("url") or f"{r.get('source', '')}:{int(r['id'])}")
            feedback_args = (int(r["id"]), listing_key, features)
            st.button("Save", key=f"save_{r['id']}", on_click=log_feedback,
                      args=(*feedback_args, "save"), width="stretch")
            st.button("Reject", key=f"reject_{r['id']}", on_click=log_feedback,
                      args=(*feedback_args, "reject"), width="stretch")
            if pd.notna(r.get("lat")) and pd.notna(r.get("lon")):
                st.link_button(
                    "Google Maps",
                    maps_directions_url(r["lat"], r["lon"], st.session_state["commute_mode"]),
                    width="stretch",
                    help="Directions to this listing. Travel mode follows the commute factor.",
                )


def render_map(ranked: pd.DataFrame) -> None:
    m = ranked.copy()
    m["color"] = m["score"].apply(score_color)
    m["score_r"] = m["score"].round(0).astype(int)
    m["platform"] = m["source"].map(lambda s: platform_of(s)[0])
    listings_layer = pdk.Layer(
        "ScatterplotLayer", m, get_position="[lon, lat]", get_fill_color="color",
        get_radius=40, radius_min_pixels=3, radius_max_pixels=8, pickable=True,
    )
    dtu = pd.DataFrame([{"lat": DTU[0], "lon": DTU[1], "title": "DTU"}])
    dtu_layer = pdk.Layer(
        "ScatterplotLayer", dtu, get_position="[lon, lat]",
        get_fill_color=[30, 90, 220, 255], get_radius=50,
        radius_min_pixels=4, radius_max_pixels=10, pickable=True,
    )
    labels = pd.concat([m[["lon", "lat", "title"]], dtu], ignore_index=True)
    label_layer = pdk.Layer(
        "TextLayer", labels, get_position="[lon, lat]", get_text="title",
        get_size=12, get_color=[255, 255, 255, 230],
        get_alignment_baseline="'bottom'", get_text_anchor="'middle'",
        get_pixel_offset=[0, -10],
        background=True, get_background_color=[0, 0, 0, 160], background_padding=[3, 1],
    )
    view = pdk.ViewState(latitude=float(m["lat"].mean()), longitude=float(m["lon"].mean()), zoom=10.5)
    times = " · ".join(f"{MODE_LABEL[mode]}: {{{mode}_min}} min" for mode in TRAVEL_MODES)
    tooltip = {"html": "<b>{title}</b><br/>Platform: {platform}<br/>Score: {score_r}"
                       "<br/>Rent: {monthly_rent_dkk} DKK"
                       f"<br/>{times}"}
    st.pydeck_chart(pdk.Deck(
        layers=[listings_layer, dtu_layer, label_layer],
        initial_view_state=view, tooltip=tooltip,
    ))
    st.caption("Blue = DTU. Listings: green = high score, red = low score.")


def render_table(ranked: pd.DataFrame) -> None:
    cols = ["rank", "title", "platform", "area", "type", "monthly_rent_dkk",
            *[f"{mode}_min" for mode in TRAVEL_MODES],
            "nearest_stop_m", "n_supermarkets_1km", "n_gyms_1km",
            "google_rating", "google_rating_n", "google_rating_missing", "score"]
    show = ranked.copy()
    if "pareto_tier" in show:
        cols.insert(1, "pareto_tier")
    show["platform"] = show["source"].map(lambda s: platform_of(s)[0])
    st.dataframe(
        show[cols], hide_index=True, width="stretch",
        column_config={
            "pareto_tier": "Pareto tier",
            "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f"),
            "monthly_rent_dkk": "Rent (DKK)",
            **{f"{mode}_min": f"{MODE_LABEL[mode]} (min)" for mode in TRAVEL_MODES},
            "nearest_stop_m": "Nearest stop (m)", "n_supermarkets_1km": "Supermarkets ≤1 km",
            "n_gyms_1km": "Gyms ≤1 km", "platform": "Platform",
            "google_rating": "Google rating",
            "google_rating_n": "Google reviews",
            "google_rating_missing": "Google rating missing",
        },
    )


def render_breakdown(top: pd.DataFrame) -> None:
    st.write("Each bar shows how many of a listing's score points come from each criterion "
             "(weight × normalised value).")
    chart = top.copy()
    chart.index = [f"#{int(r)} {t[:28]}" for r, t in zip(chart["rank"], chart["title"])]
    chart = chart[[f"contrib_{c.key}" for c in CRITERIA]]
    chart.columns = [c.label for c in CRITERIA]
    st.bar_chart(chart)


def render_compare(ranked: pd.DataFrame) -> None:
    titles = dict(zip(ranked["id"], ranked["title"] + " (id " + ranked["id"].astype(str) + ")"))
    picked = st.multiselect("Pick 2-3 listings to compare", list(titles), format_func=titles.get,
                            max_selections=3)
    if len(picked) < 2:
        st.info("Select at least two listings.")
        return
    sel = ranked[ranked["id"].isin(picked)].set_index("id")
    table = pd.DataFrame(
        {
            "Rank": sel["rank"], "Score": sel["score"].round(0).astype(int),
            "Rent (DKK/month)": sel["monthly_rent_dkk"], "Room size (m²)": sel["room_size_m2"],
            "Type": sel["type"], "Area": sel["area"],
            "Platform": sel["source"].map(lambda s: platform_of(s)[0]),
            **{f"{MODE_LABEL[mode]} (min)": sel[f"{mode}_min"] for mode in TRAVEL_MODES},
            "Distance to DTU (km)": (sel["dist_dtu_m"] / 1000).round(1),
            "Nearest stop (m)": sel["nearest_stop_m"].astype(int),
            "Supermarkets ≤1 km": sel["n_supermarkets_1km"], "Gyms ≤1 km": sel["n_gyms_1km"],
            "Google rating": sel["google_rating"],
            "Google reviews": sel["google_rating_n"],
            "Google rating missing": sel["google_rating_missing"],
        }
    ).T
    table.columns = [titles[i] for i in table.columns]
    st.dataframe(table.astype(str), width="stretch")


def render_sensitivity(weights: dict[str, float], filters: dict) -> None:
    st.write("Vary one importance weight and see how the top-N changes. "
             "Stable rankings should only change gradually.")
    label_to_key = {c.label: c.key for c in CRITERIA}
    label = st.selectbox("Criterion to vary", list(label_to_key))
    n = st.session_state["top_n"]
    table = sensitivity(st.session_state["df"], weights, label_to_key[label], top_n=n, **filters)
    st.dataframe(table, width="stretch")


def load_frame(
    use_live: bool,
    api_key: str,
    use_osm: bool,
    access_id: str,
    google_key: str,
    force_live: bool = False,
) -> tuple[pd.DataFrame, str, str]:
    """Listings plus route features. Live scrape falls back to the synthetic set."""
    if use_live and api_key:
        try:
            raw, listing_source = load_live(api_key, force_live)
        except Exception as exc:
            raw = _synthetic_listings().to_json(orient="records")
            listing_source = f"Synthetic fallback · {exc}"
    elif use_live:
        try:
            frame, listing_source = fetch_live_listings("", force=False)
            raw = frame.to_json(orient="records")
        except RuntimeError as exc:
            raw = _synthetic_listings().to_json(orient="records")
            listing_source = f"Synthetic fallback · {exc}"
    else:
        raw = _synthetic_listings().to_json(orient="records")
        listing_source = "Synthetic listings"

    featured_json, feature_source = load_features(raw, use_osm, access_id, google_key)
    df = pd.read_json(io.StringIO(featured_json))
    mode = st.session_state["commute_mode"]
    df["commute_min"] = df[f"{mode}_min"]
    df["commute_mode"] = mode
    return df, listing_source, feature_source


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    init_state()

    with st.sidebar:
        st.header("Your preferences")
        st.subheader("Algorithm")
        st.radio(
            "Ranking algorithm",
            list(ALGORITHMS),
            format_func=ALGO_LABEL.get,
            key="algorithm",
            help="Pareto ranks non-dominated listings first, then uses the weights below within each tier. "
                 "XGBoost learns a save/reject classifier from feedback. "
                 "LambdaMART (xgboost rank:pairwise) learns pairwise ranking: saved listings are preferred to rejected ones. "
                 "Both learned methods use weighted ranking until enough feedback is available.",
        )
        st.subheader("Get to DTU")
        st.checkbox(
            "Live listings from KKIK, s.dk, pks.dk",
            key="use_live",
            help="Firecrawl scrapes those sites. Set FIRECRAWL_API_KEY, or paste a key below.",
        )
        if "firecrawl_key" not in st.session_state:
            st.session_state["firecrawl_key"] = api_key_from_env()
        st.text_input("Firecrawl API key", type="password", key="firecrawl_key")
        if "rejseplanen_key" not in st.session_state:
            st.session_state["rejseplanen_key"] = access_id_from_env()
        st.text_input(
            "Rejseplanen accessId",
            type="password",
            key="rejseplanen_key",
            help="Trip search from each listing to DTU, departing 08:00 on the next weekday. "
                 "Set REJSEPLANEN_ACCESS_ID, or paste the accessId from labs.rejseplanen.dk.",
        )
        if "google_key" not in st.session_state:
            st.session_state["google_key"] = google_key_from_env()
        st.text_input(
            "Google Maps API key",
            type="password",
            key="google_key",
            help="Places API (New) text search for each listing's star rating and review count. "
                 "Set GOOGLE_MAPS_API_KEY, or paste a key here. Enable billing on the key.",
        )
        if st.button("Refresh live listings", width="stretch"):
            st.session_state["force_live"] = True
            load_live.clear()
            st.rerun()

        use_osm = st.checkbox("Use live route data (OSRM + Rejseplanen)", value=True,
                              help="Walk, bike and car times come from OSRM. "
                                   "Transit times come from Rejseplanen when an accessId is set. "
                                   "POIs come from Overpass.")
        force_live = st.session_state.pop("force_live", False)
        df, listing_source, feature_source = load_frame(
            st.session_state["use_live"],
            st.session_state["firecrawl_key"],
            use_osm,
            st.session_state["rejseplanen_key"],
            st.session_state["google_key"],
            force_live,
        )
        st.session_state["df"] = df
        st.caption(listing_source)
        st.caption(feature_source)

        st.subheader("Factors")
        st.radio(
            "Commute",
            list(TRAVEL_MODES),
            format_func=MODE_LABEL.get,
            horizontal=True,
            key="commute_mode",
            help="Which travel time the commute factor and the time limit use.",
        )
        if google_ratings_all_missing(df):
            st.caption("No Google ratings are available, so that criterion is left out of weighted and Pareto ranking.")
        if st.session_state["algorithm"] in ("weighted", "pareto"):
            if st.session_state["algorithm"] == "pareto":
                st.caption("Weights order listings within each Pareto tier (0-10).")
            else:
                st.caption("Weights for weighted sum (0-10). Edit any of them.")
            for c in CRITERIA:
                st.slider(c.label, 0, 10, key=f"w_{c.key}")

        st.subheader("Hard constraints")
        st.slider("Max monthly rent (DKK)", 2000, 12000, step=100, key="max_rent")
        mode_label = MODE_LABEL[st.session_state["commute_mode"]]
        st.slider(f"Max {mode_label.lower()} to DTU (min)", 10, 120, step=5, key="max_commute")
        st.multiselect("Areas (empty = all)", sorted(df["area"].dropna().unique()), key="areas")
        st.multiselect(
            "Platforms (empty = all)",
            sorted(df["source"].dropna().unique()),
            format_func=lambda s: platform_of(s)[0],
            key="sources",
        )

        st.slider("Shortlist size", 3, 10, key="top_n")
        st.button("Reset preferences", on_click=reset_controls, width="stretch")

        st.divider()
        st.caption(f"Saved: {len(st.session_state['saved'])} · "
                   f"Rejected: {len(st.session_state['rejected'])}")
        st.button("Clear saved / rejected", on_click=clear_feedback, width="stretch")
        if st.session_state["saved"]:
            with st.expander("Saved listings"):
                for _, r in df[df["id"].isin(st.session_state["saved"])].iterrows():
                    st.write(
                        f"{r['title']} · {platform_of(r.get('source'))[0]}"
                        f" · {r['monthly_rent_dkk']:,} DKK"
                    )

    weights = {c.key: st.session_state[f"w_{c.key}"] for c in CRITERIA}
    filters = {
        "max_rent": st.session_state["max_rent"],
        "max_commute": st.session_state["max_commute"],
        "areas": st.session_state["areas"] or None,
        "sources": st.session_state["sources"] or None,
        "exclude_ids": set(st.session_state["rejected"]) or None,
    }
    feedback = pd.read_csv(FEEDBACK_CSV) if FEEDBACK_CSV.exists() else None
    ranked = rank_listings(
        df,
        weights,
        algorithm=st.session_state["algorithm"],
        feedback=feedback,
        **filters,
    )

    st.title("Student Accommodation Recommender")
    st.caption("Housing near DTU. Walk, bike, car and transit times are on each card. "
               "Ranking uses the selected algorithm. Commute is one factor: "
               "the sidebar choice picks which time that factor and the time limit use.")

    if ranked.empty:
        if st.session_state["algorithm"] in LEARNED_ALGORITHMS:
            st.caption("Learned ranking uses the weighted score until enough saved/rejected feedback is available.")
        st.warning("No listings match your constraints. Try raising the rent or commute limits.")
        return

    used = ranked["algorithm_used"].iloc[0]
    status = ranked["ranking_status"].iloc[0]
    if st.session_state["algorithm"] in LEARNED_ALGORITHMS or st.session_state["algorithm"] == "pareto" or "Google ratings are all missing" in status:
        if used in LEARNED_ALGORITHMS:
            st.success(status)
        else:
            st.info(status)

    mode = st.session_state["commute_mode"]
    mode_metrics = st.columns(len(TRAVEL_MODES))
    for col, name in zip(mode_metrics, TRAVEL_MODES):
        label = f"Median {MODE_LABEL[name].lower()}"
        if name == mode:
            label += " · commute factor"
        col.metric(
            label,
            f"{ranked[f'{name}_min'].median():.0f} min",
            help="Median over listings that pass the current filters. A single room is shown on its card.",
        )
    st.caption(
        f"Median to DTU among the {len(ranked)} listings that pass your filters, not the time of one room."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Matching listings", f"{len(ranked)} / {len(df)}", help="Passed filters / all loaded listings.")
    c2.metric("Median rent (matches)", f"{ranked['monthly_rent_dkk'].median():,.0f} DKK")
    c3.metric(
        f"Commute factor median ({MODE_LABEL[mode].lower()})",
        f"{ranked['commute_min'].median():.0f} min",
        help="Same number as the commute-factor median above.",
    )

    top = ranked.head(st.session_state["top_n"])
    st.subheader(f"Top {len(top)} recommendations")
    rating_fill = google_rating_fill(df)
    for _, r in top.iterrows():
        render_card(r, rating_fill)

    tab_map, tab_table, tab_why, tab_cmp, tab_sens = st.tabs(
        ["Map", "All matches", "Why this ranking?", "Compare", "Weighted sensitivity"]
    )
    with tab_map:
        render_map(ranked)
    with tab_table:
        render_table(ranked)
    with tab_why:
        if top["algorithm_used"].iloc[0] == "xgboost":
            st.write("XGBoost estimates save preference from feedback; it does not produce weighted factor contributions.")
        elif top["algorithm_used"].iloc[0] == "lambdamart":
            st.write("LambdaMART ranks listings from Save/Reject preferences; it does not produce weighted factor contributions.")
        else:
            render_breakdown(top)
    with tab_cmp:
        render_compare(ranked)
    with tab_sens:
        render_sensitivity(weights, filters)


main()
