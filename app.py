"""Streamlit UI for the Student Accommodation Recommender (prototype).

Run:  streamlit run app.py
"""
from __future__ import annotations

import io
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

from generate_data import main as generate_listings
from live_listings import api_key_from_env, fetch_live_listings
from osm_features import DTU, TRAVEL_MODES, add_features
from recommender import CRITERIA, rank_listings, sensitivity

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
    "areas": [],
    "top_n": 5,
    "commute_mode": "bike",
    "use_live": True,
    "sources": [],
}

MODE_LABEL = {"walk": "Walk", "bike": "Bike", "car": "Car"}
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
def load_features(listings_json: str, use_osm: bool) -> tuple[str, str]:
    frame, source = add_features(pd.read_json(io.StringIO(listings_json)), use_osm=use_osm)
    return frame.to_json(orient="records"), source


def log_feedback(listing_id: int, action: str) -> None:
    """Record a Save/Reject action (training data for future learning-to-rank)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame(
        [
            {
                "user_id": st.session_state["user_id"],
                "listing_id": listing_id,
                "action": action,
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        ]
    )
    row.to_csv(FEEDBACK_CSV, mode="a", header=not FEEDBACK_CSV.exists(), index=False)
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


def render_card(r: pd.Series) -> None:
    with st.container(border=True):
        left, mid, right = st.columns([5, 3, 2])
        with left:
            saved = "  ·  Saved" if r["id"] in st.session_state["saved"] else ""
            name, color = platform_of(r.get("source"))
            st.markdown(f"**#{int(r['rank'])} · {r['title']}**{saved}")
            if name:
                st.badge(name, color=color, help="Rental platform")
            st.caption(
                f"{r['address']} · {r['type']} · {r['room_size_m2']} m² · "
                f"available {r['available_from']}"
            )
            walk_c, bike_c, car_c = st.columns(3)
            active = st.session_state["commute_mode"]
            for col, mode in zip((walk_c, bike_c, car_c), TRAVEL_MODES):
                label = MODE_LABEL[mode] + (" · ranking" if mode == active else "")
                col.metric(label, f"{r[f'{mode}_min']:.0f} min")
            url = r.get("url")
            if isinstance(url, str) and url.startswith("http") and name:
                st.caption(f"[Open on {name}]({url})")
            st.write(r["explanation"])
        with mid:
            st.metric("Suitability", f"{r['score']:.0f} / 100")
            st.write(
                f"**{r['monthly_rent_dkk']:,.0f} DKK**/month  \n"
                f"{r['commute_min']:.0f} min to DTU · {r['dist_dtu_m'] / 1000:.1f} km"
            )
        with right:
            st.button("Save", key=f"save_{r['id']}", on_click=log_feedback,
                      args=(int(r["id"]), "save"), width="stretch")
            st.button("Reject", key=f"reject_{r['id']}", on_click=log_feedback,
                      args=(int(r["id"]), "reject"), width="stretch")


def render_map(ranked: pd.DataFrame) -> None:
    m = ranked.copy()
    m["color"] = m["score"].apply(score_color)
    m["score_r"] = m["score"].round(0).astype(int)
    m["platform"] = m["source"].map(lambda s: platform_of(s)[0])
    listings_layer = pdk.Layer(
        "ScatterplotLayer", m, get_position="[lon, lat]", get_fill_color="color",
        get_radius=160, pickable=True,
    )
    dtu_layer = pdk.Layer(
        "ScatterplotLayer", pd.DataFrame([{"lat": DTU[0], "lon": DTU[1], "name": "DTU"}]),
        get_position="[lon, lat]", get_fill_color=[30, 90, 220, 255], get_radius=260,
        pickable=True,
    )
    view = pdk.ViewState(latitude=float(m["lat"].mean()), longitude=float(m["lon"].mean()), zoom=10.5)
    tooltip = {"html": "<b>{title}</b><br/>Platform: {platform}<br/>Score: {score_r}"
                       "<br/>Rent: {monthly_rent_dkk} DKK"
                       "<br/>Walk: {walk_min} min · Bike: {bike_min} min · Car: {car_min} min"}
    st.pydeck_chart(pdk.Deck(layers=[listings_layer, dtu_layer], initial_view_state=view, tooltip=tooltip))
    st.caption("Blue = DTU. Listings: green = high score, red = low score.")


def render_table(ranked: pd.DataFrame) -> None:
    cols = ["rank", "title", "platform", "area", "type", "monthly_rent_dkk",
            "walk_min", "bike_min", "car_min",
            "nearest_stop_m", "n_supermarkets_1km", "n_gyms_1km", "score"]
    show = ranked.copy()
    show["platform"] = show["source"].map(lambda s: platform_of(s)[0])
    st.dataframe(
        show[cols], hide_index=True, width="stretch",
        column_config={
            "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f"),
            "monthly_rent_dkk": "Rent (DKK)",
            "walk_min": "Walk (min)", "bike_min": "Bike (min)", "car_min": "Car (min)",
            "nearest_stop_m": "Nearest stop (m)", "n_supermarkets_1km": "Supermarkets ≤1 km",
            "n_gyms_1km": "Gyms ≤1 km", "platform": "Platform",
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
            "Walk (min)": sel["walk_min"], "Bike (min)": sel["bike_min"], "Car (min)": sel["car_min"],
            "Distance to DTU (km)": (sel["dist_dtu_m"] / 1000).round(1),
            "Nearest stop (m)": sel["nearest_stop_m"].astype(int),
            "Supermarkets ≤1 km": sel["n_supermarkets_1km"], "Gyms ≤1 km": sel["n_gyms_1km"],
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


def load_frame(use_live: bool, api_key: str, use_osm: bool, force_live: bool = False) -> tuple[pd.DataFrame, str, str]:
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

    featured_json, feature_source = load_features(raw, use_osm)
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
        st.subheader("Get to DTU")
        st.radio(
            "Mode used for ranking",
            list(TRAVEL_MODES),
            format_func=MODE_LABEL.get,
            horizontal=True,
            key="commute_mode",
        )
        st.checkbox(
            "Live listings from KKIK, s.dk, pks.dk",
            key="use_live",
            help="Firecrawl scrapes those sites. Set FIRECRAWL_API_KEY, or paste a key below.",
        )
        if "firecrawl_key" not in st.session_state:
            st.session_state["firecrawl_key"] = api_key_from_env()
        st.text_input("Firecrawl API key", type="password", key="firecrawl_key")
        if st.button("Refresh live listings", width="stretch"):
            st.session_state["force_live"] = True
            load_live.clear()
            st.rerun()

        use_osm = st.checkbox("Use OpenStreetMap data (Overpass + OSRM)", value=True,
                              help="Walk, bike and car times come from OSRM. POIs come from Overpass.")
        force_live = st.session_state.pop("force_live", False)
        df, listing_source, feature_source = load_frame(
            st.session_state["use_live"], st.session_state["firecrawl_key"], use_osm, force_live,
        )
        st.session_state["df"] = df
        st.caption(listing_source)
        st.caption(feature_source)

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

        st.subheader("Importance (0-10)")
        for c in CRITERIA:
            st.slider(c.label, 0, 10, key=f"w_{c.key}")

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
    ranked = rank_listings(df, weights, **filters)

    st.title("Student Accommodation Recommender")
    st.caption("Housing near DTU. Walk, bike and car times are on each card. "
               "The sidebar mode is what the ranking and the time limit use.")

    if ranked.empty:
        st.warning("No listings match your constraints. Try raising the rent or commute limits.")
        return

    mode = st.session_state["commute_mode"]
    walk_m, bike_m, car_m = st.columns(3)
    for col, name in zip((walk_m, bike_m, car_m), TRAVEL_MODES):
        label = MODE_LABEL[name] + (" · ranking" if name == mode else "")
        col.metric(label, f"{ranked[f'{name}_min'].median():.0f} min")

    c1, c2, c3 = st.columns(3)
    c1.metric("Matching listings", f"{len(ranked)} / {len(df)}")
    c2.metric("Median rent (matches)", f"{ranked['monthly_rent_dkk'].median():,.0f} DKK")
    c3.metric(f"Median {MODE_LABEL[mode].lower()} (matches)", f"{ranked['commute_min'].median():.0f} min")

    top = ranked.head(st.session_state["top_n"])
    st.subheader(f"Top {len(top)} recommendations")
    for _, r in top.iterrows():
        render_card(r)

    tab_map, tab_table, tab_why, tab_cmp, tab_sens = st.tabs(
        ["Map", "All matches", "Why this ranking?", "Compare", "Sensitivity"]
    )
    with tab_map:
        render_map(ranked)
    with tab_table:
        render_table(ranked)
    with tab_why:
        render_breakdown(top)
    with tab_cmp:
        render_compare(ranked)
    with tab_sens:
        render_sensitivity(weights, filters)


main()
