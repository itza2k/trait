"""Streamlit UI for the Student Accommodation Recommender (prototype).

Run:  streamlit run app.py
"""
from __future__ import annotations

import html
import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import pydeck as pdk
import streamlit as st

from facets import (
    NEARBY_FACILITIES,
    NEIGHBOURHOODS,
    PROPERTY_FACILITIES,
    ROOM_TYPES,
    facet_counts,
    facet_ids,
    neighbourhoods_of,
    property_flags,
    room_types_of,
)
from generate_data import main as generate_listings
from google_ratings import api_key_from_env as google_key_from_env
from google_ratings import attach_google_ratings
from osm_features import DTU, TRAVEL_MODES, access_id_from_env, add_features
from recommender import CRITERIA, google_rating_fill, model_feature_dict, rank_listings, sensitivity

DATA_DIR = Path(__file__).parent / "data"
LISTINGS_CSV = DATA_DIR / "listings.csv"
FEEDBACK_CSV = DATA_DIR / "feedback.csv"

DEFAULTS = {
    "rent_range": (1500, 7000),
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
    "discover_query": "",
    "page": "discover",
    "algorithm": "weighted",
    "use_live": False,
    "sources": [],
}

MODE_LABEL = {"walk": "Walk", "bike": "Bike", "car": "Car", "transit": "Public"}
COMMUTE_ORDER = ("bike", "transit", "walk", "car")
DARK_MAP = "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json"
_MAPS_TRAVEL = {"walk": "walking", "bike": "bicycling", "car": "driving", "transit": "transit"}
ALGORITHMS = ("weighted", "pareto", "lambdamart")
ALGO_LABEL = {
    "weighted": "Weighted sum",
    "pareto": "Pareto + weighted",
    "lambdamart": "LambdaMART (learn to rank)",
}
LEARNED_ALGORITHMS = {"lambdamart"}
PLATFORM = {
    "pks.dk": ("PKS", "blue"),
    "s.dk": ("s.dk", "green"),
    "kkik": ("KKIK", "violet"),
    "synthetic": ("Synthetic", "gray"),
    "community": ("Community", "violet"),
}
HOUSE_IMAGES = (
    "https://images.unsplash.com/photo-1600210492486-724fe5c67fb0?auto=format&fit=crop&w=900&q=80",
    "https://images.unsplash.com/photo-1600607687939-ce8a6c25118c?auto=format&fit=crop&w=900&q=80",
    "https://images.unsplash.com/photo-1600566753086-00f18fb6b3ea?auto=format&fit=crop&w=900&q=80",
)


def platform_of(source) -> tuple[str, str]:
    """Friendly rental-site name and badge color. Empty when unknown."""
    if source is None or (isinstance(source, float) and pd.isna(source)):
        return "", "gray"
    key = str(source).strip()
    if key.lower() in ("", "nan", "none"):
        return "", "gray"
    return PLATFORM.get(key.lower(), (key, "gray"))


def listing_image(row: pd.Series) -> str:
    """Use a listing's photo when available, otherwise a representative interior."""
    image_url = row.get("image_url")
    if image_url is not None and pd.notna(image_url) and str(image_url).strip():
        return str(image_url).strip()
    return HOUSE_IMAGES[(int(row.get("id", 0)) - 1) % len(HOUSE_IMAGES)]


st.set_page_config(
    page_title="NEST Copenhagen",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# --------------------------------------------------------------------------
# State & data
# --------------------------------------------------------------------------
def init_state() -> None:
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
    st.session_state.setdefault("user_id", uuid.uuid4().hex[:8])
    st.session_state.setdefault("saved", set())
    st.session_state.setdefault("rejected", set())


def _clear_facet_checks() -> None:
    for key in list(st.session_state):
        if key.startswith("discover_") and key != "discover_query":
            st.session_state[key] = False
    st.session_state.pop("date_from", None)
    st.session_state.pop("date_to", None)


def reset_controls() -> None:
    for k, v in DEFAULTS.items():
        st.session_state[k] = tuple(v) if isinstance(v, tuple) else v
    _clear_facet_checks()
    st.session_state.pop("compare_ids", None)


def reset_filters() -> None:
    st.session_state["rent_range"] = (1500, 7000)
    st.session_state["max_commute"] = 45
    st.session_state["commute_mode"] = "bike"
    st.session_state["discover_query"] = ""
    st.session_state["areas"] = []
    _clear_facet_checks()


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
    if "source" not in df:
        df["source"] = "synthetic"
    else:
        df["source"] = df["source"].fillna("synthetic")
    if "url" not in df:
        df["url"] = ""
    else:
        df["url"] = df["url"].fillna("")
    return df


def append_listing(listing: dict) -> int:
    """Append a user-submitted listing to the CSV and return its assigned ID."""
    if not LISTINGS_CSV.exists():
        generate_listings()
    existing = pd.read_csv(LISTINGS_CSV)
    if "id" not in existing:
        raise ValueError(f"{LISTINGS_CSV} is missing the required id column")
    existing_ids = pd.to_numeric(existing["id"], errors="coerce").dropna()
    listing_id = int(existing_ids.max()) + 1 if not existing_ids.empty else 1
    row = {
        **listing,
        "id": listing_id,
        "source": "community",
        "url": "",
    }
    pd.concat([existing, pd.DataFrame([row])], ignore_index=True).to_csv(
        LISTINGS_CSV, index=False,
    )
    return listing_id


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
    elif action == "clear":
        st.session_state["saved"].discard(listing_id)
        st.session_state["rejected"].discard(listing_id)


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



def current_map_style() -> str:
    return DARK_MAP


def inject_css() -> None:
    bg, bg2, text, muted = "#1c1917", "#292524", "#f5f5f4", "#a8a29e"
    line, chip, chip_text, card = "#44403c", "#44403c", "#e7e5e4", "#292524"
    swatch_bg, swatch_fg = "#44403c", "#f5f5f4"
    cmp_label_bg = "#1c1917"

    st.markdown(
        f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,520;8..60,600&family=Inter:wght@400;500;600&display=swap');
html, body, .stApp {{
  color-scheme: dark;
}}
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"],
[data-testid="stMain"], .main, .block-container,
[data-testid="stSidebar"], [data-testid="stSidebar"] > div, section[data-testid="stSidebar"] {{
  background-color: {bg} !important;
  color: {text} !important;
}}
html, body, [class*="css"] {{ font-family: Inter, sans-serif; }}
.block-container {{ padding-top: 1.1rem; max-width: 1240px; }}
h1.nest-title, .nest-title {{
  font-family: "Source Serif 4", Georgia, serif !important;
  font-weight: 520; font-size: 2.35rem; letter-spacing: -0.02em;
  margin: 0 0 0.25rem 0; color: {text} !important;
}}
.nest-brand {{ font-weight: 700; letter-spacing: 0.14em; font-size: 1.15rem; color: {text} !important; }}
.nest-city {{ font-weight: 500; letter-spacing: 0.18em; font-size: 0.68rem; color: {muted}; margin-left: 0.45rem; }}
.nest-kicker {{ color: #e15a4a; font-size: 0.68rem; letter-spacing: 0.08em; font-weight: 650; text-transform: uppercase; }}
.nest-muted {{ color: {muted} !important; font-size: 0.92rem; }}
.nest-chip {{
  display: inline-block; background: {chip}; color: {chip_text};
  border-radius: 999px; padding: 0.15rem 0.55rem; font-size: 0.75rem; margin: 0 0.2rem 0.2rem 0;
}}
.nest-swatch {{
  background: {swatch_bg}; color: {swatch_fg}; border-radius: 12px;
  min-height: 132px; display: flex; align-items: flex-end; padding: 0.8rem 1rem;
  font-size: 0.75rem; letter-spacing: 0.08em;
}}
.nest-price {{ font-family: "Source Serif 4", Georgia, serif; font-size: 1.35rem; color: {text} !important; }}
.nest-count {{ text-align: right; color: {muted}; font-size: 0.85rem; padding-top: 0.45rem; }}
.cmp {{ border: 1px solid {line}; border-radius: 18px; overflow: hidden; background: {card}; margin-top: 0.6rem; }}
.cmp-row {{ display: grid; border-top: 1px solid {line}; }}
.cmp-row:first-child {{ border-top: 0; }}
.cmp-label {{
  background: {cmp_label_bg}; color: {muted}; font-size: 0.72rem; letter-spacing: 0.08em;
  font-weight: 650; text-transform: uppercase; padding: 1.15rem 1rem;
  display: flex; align-items: center;
}}
.cmp-cell {{ padding: 1.05rem 0.9rem; text-align: center; border-left: 1px solid {line}; color: {text}; }}
.cmp-home {{ text-align: left; }}
.cmp-home-image {{ width: 100%; height: 112px; object-fit: cover; border-radius: 12px; margin-bottom: 0.7rem; }}
.cmp-name {{ font-weight: 650; font-size: 1.02rem; color: {text}; margin-top: 0.15rem; }}
.cmp-score, .cmp-rent {{ font-family: "Source Serif 4", Georgia, serif; color: {text}; }}
.cmp-score {{ font-size: 2rem; }}
.cmp-rent {{ font-size: 1.45rem; }}
.cmp-rent small {{ font-family: Inter, sans-serif; font-size: 0.75rem; color: {muted}; font-weight: 500; }}
.cmp-label.cmp-amenity-label {{ display: block; }}
.cmp-section {{ margin-bottom: 0.85rem; }}
.cmp-amenity-pad {{ height: 0.72rem; margin-bottom: 0.85rem; }}
.cmp-amenity-name {{
  text-transform: none; letter-spacing: 0; font-weight: 500; font-size: 0.92rem;
  color: {muted}; line-height: 1.9rem;
}}
.cmp-mark {{ font-size: 1.05rem; line-height: 1.9rem; }}
.cmp-yes {{ color: #1f9d55; }}
.cmp-no {{ color: #d6d3d1; }}
.cmp-loc {{ min-height: 220px; border-radius: 0 0 0 18px; }}
[data-testid="stDeckGlJsonChart"] {{ border-radius: 18px; overflow: hidden; }}
[data-testid="stDecoration"] {{ background: transparent !important; }}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
[data-testid="stMain"] p, [data-testid="stMain"] label,
[data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3 {{
  color: {text};
}}
[data-testid="stCaption"], .stCaption {{ color: {muted} !important; }}
[data-testid="stTextInput"] input,
[data-testid="stDateInput"] input,
[data-testid="stNumberInput"] input {{
  background-color: {card} !important;
  color: {text} !important;
}}
[data-testid="stExpander"] {{
  background-color: {card} !important;
  border-color: {line} !important;
}}
[data-testid="stAlert"] {{ background-color: {bg2} !important; }}
hr {{ border-color: {line} !important; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{
  background-color: {card};
  border-color: {line};
}}
</style>
        """,
        unsafe_allow_html=True,
    )


def _iso(value) -> str | None:
    if value is None or value == "":
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    text = str(value).strip()
    return text or None


def checked_options(prefix: str, options: list[str]) -> list[str]:
    return [option for option in options if st.session_state.get(f"discover_{prefix}_{option}")]


def current_filters(frame: pd.DataFrame) -> dict:
    low, high = st.session_state["rent_range"]
    return {
        "min_rent": low,
        "max_rent": high,
        "max_commute": st.session_state["max_commute"],
        "areas": st.session_state["areas"] or None,
        "sources": st.session_state["sources"] or None,
        "exclude_ids": set(st.session_state["rejected"]) or None,
        "query": st.session_state.get("discover_query") or None,
        "available_from": _iso(st.session_state.get("date_from")),
        "available_to": _iso(st.session_state.get("date_to")),
        "facet_ids": facet_ids(
            frame,
            checked_options("area", list(NEIGHBOURHOODS)),
            checked_options("room", list(ROOM_TYPES)),
            checked_options("property", list(PROPERTY_FACILITIES)),
            checked_options("nearby", list(NEARBY_FACILITIES)),
        ),
    }


def commute_chips(row: pd.Series) -> str:
    return "".join(
        f"<span class='nest-chip'>{MODE_LABEL[mode]} {row[f'{mode}_min']:.0f} min</span>"
        for mode in COMMUTE_ORDER
    )


def badge_for(row: pd.Series, cheapest_id) -> str:
    rank = int(row["rank"])
    if rank == 1:
        return "Top match"
    if row["id"] == cheapest_id:
        return "Best price"
    if rank == 2:
        return "Great value"
    if rank == 3:
        return "Popular"
    return ""


def google_line(row: pd.Series) -> str:
    if row.get("google_rating_missing") or pd.isna(row.get("google_rating")):
        return "Google rating: —"
    return f"Google {float(row['google_rating']):.1f} ({int(row['google_rating_n'])} reviews)"


def feedback_args(row: pd.Series, rating_fill: float) -> tuple:
    features = model_feature_dict(row, rating_fill)
    listing_key = str(row.get("url") or f"{row.get('source', '')}:{int(row['id'])}")
    return int(row["id"]), listing_key, features


def render_actions(row: pd.Series, rating_fill: float, suffix: str) -> None:
    args = feedback_args(row, rating_fill)
    saved = int(row["id"]) in st.session_state["saved"]
    page = st.session_state["page"]
    st.button(
        "Saved" if saved else "Save",
        key=f"save_{page}_{suffix}_{int(row['id'])}",
        on_click=log_feedback,
        args=(*args, "clear" if saved else "save"),
        width="stretch",
    )
    st.button(
        "Reject",
        key=f"reject_{page}_{suffix}_{int(row['id'])}",
        on_click=log_feedback,
        args=(*args, "reject"),
        width="stretch",
    )
    if pd.notna(row.get("lat")) and pd.notna(row.get("lon")):
        st.link_button(
            "Google Maps",
            maps_directions_url(row["lat"], row["lon"], st.session_state["commute_mode"]),
            width="stretch",
            help="Directions to this listing. Travel mode follows the commute factor.",
        )


def render_place_card(row: pd.Series, rating_fill: float, cheapest_id) -> None:
    badge = badge_for(row, cheapest_id)
    area = str(row.get("area") or "")
    kind = str(row.get("type") or "")
    available = row.get("available_from")
    if available is None or (isinstance(available, float) and pd.isna(available)):
        avail = ""
    else:
        avail = f"Available from {available}"
    with st.container(border=True):
        st.image(listing_image(row), width="stretch")
        if badge:
            st.markdown(f"<div class='nest-kicker'>{badge}</div>", unsafe_allow_html=True)
        st.markdown(f"**{row['title']}**")
        st.caption(" · ".join(part for part in (kind, area, avail) if part))
        st.markdown(commute_chips(row), unsafe_allow_html=True)
        st.markdown(
            f"<div class='nest-price'>{row['monthly_rent_dkk']:,.0f} DKK</div>"
            f"<div class='nest-muted'>/ month · {row['room_size_m2']} m² · score {row['score']:.0f}</div>",
            unsafe_allow_html=True,
        )
        with st.expander("See detail"):
            name, color = platform_of(row.get("source"))
            if name:
                st.badge(name, color=color)
            st.write(google_line(row))
            st.write(row["explanation"])
            render_actions(row, rating_fill, "card")


def render_featured(row: pd.Series, rating_fill: float) -> None:
    area = str(row.get("area") or "")
    kind = str(row.get("type") or "")
    with st.container(border=True):
        photo, body, actions = st.columns([1.1, 2.4, 1])
        with photo:
            st.image(listing_image(row), width="stretch")
        with body:
            st.markdown(f"<div class='nest-kicker'>{kind} · {area}</div>", unsafe_allow_html=True)
            st.markdown(
                f"<div class='nest-title' style='font-size:1.55rem'>{row['title']}</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<div class='nest-price'>{row['monthly_rent_dkk']:,.0f} DKK/month</div>"
                f"<div class='nest-muted'>{row['room_size_m2']} m² · score {row['score']:.0f}</div>",
                unsafe_allow_html=True,
            )
            st.markdown(commute_chips(row), unsafe_allow_html=True)
            st.caption(google_line(row))
        with actions:
            st.caption("Best match" if int(row["rank"]) == 1 else f"Rank {int(row['rank'])}")
            render_actions(row, rating_fill, "feature")


def render_map(ranked: pd.DataFrame) -> None:
    m = ranked.copy()
    m["color"] = m["score"].apply(score_color)
    m["score_r"] = m["score"].round(0).astype(int)
    m["platform"] = m["source"].map(lambda s: platform_of(s)[0])
    listings_layer = pdk.Layer(
        "ScatterplotLayer", m, get_position="[lon, lat]", get_fill_color="color",
        get_radius=40, radius_min_pixels=4, radius_max_pixels=8, pickable=True,
    )
    dtu = pd.DataFrame([{"lat": DTU[0], "lon": DTU[1], "title": "DTU"}])
    dtu_layer = pdk.Layer(
        "ScatterplotLayer", dtu, get_position="[lon, lat]",
        get_fill_color=[225, 90, 74, 255], get_radius=70,
        radius_min_pixels=5, radius_max_pixels=12, pickable=True,
    )
    labelled = m.nsmallest(6, "rank")[["lon", "lat", "title"]]
    labels = pd.concat([labelled, dtu], ignore_index=True)
    label_layer = pdk.Layer(
        "TextLayer", labels, get_position="[lon, lat]", get_text="title",
        get_size=12, get_color=[255, 255, 255, 235],
        get_alignment_baseline="'bottom'", get_text_anchor="'middle'",
        get_pixel_offset=[0, -12],
        background=True, get_background_color=[40, 32, 28, 210], background_padding=[6, 3],
    )
    view = pdk.ViewState(
        latitude=float(m["lat"].mean()), longitude=float(m["lon"].mean()), zoom=11,
    )
    tooltip = {
        "text": (
            "{title}\n{type} · {area}\nPlatform: {platform}\n"
            "Rent: {monthly_rent_dkk} DKK/month · {room_size_m2} m²\n"
            "Score: {score_r}\n"
            + " · ".join(
                f"{MODE_LABEL[mode]}: {{{mode}_min}} min"
                for mode in TRAVEL_MODES
            )
        ),
    }
    st.pydeck_chart(
        pdk.Deck(
            layers=[listings_layer, dtu_layer, label_layer],
            initial_view_state=view, tooltip=tooltip, map_style=current_map_style(),
        ),
        height=420,
    )


def render_check_group(title: str, options: list[str], counts: dict[str, int], prefix: str) -> None:
    st.markdown(f"**{title}**")
    for option in options:
        left, right = st.columns([5, 1], vertical_alignment="center")
        with left:
            st.checkbox(option, key=f"discover_{prefix}_{option}")
        with right:
            st.markdown(
                f"<div class='nest-count'>{counts.get(option, 0)}</div>",
                unsafe_allow_html=True,
            )


def _date_input(column, label: str, key: str) -> None:
    extra = {}
    if key not in st.session_state:
        extra["value"] = None
    column.date_input(label, key=key, format="DD/MM/YYYY", **extra)


def render_filters(counts: dict) -> None:
    title, reset = st.columns([3, 1], vertical_alignment="bottom")
    title.markdown("### Filters")
    reset.button("Reset", on_click=reset_filters, width="stretch")
    st.text_input(
        "Search", key="discover_query", placeholder="Search listings",
        label_visibility="collapsed",
    )
    st.markdown("**Monthly Budget**")
    low, high = st.session_state["rent_range"]
    left, right = st.columns(2)
    left.caption("Minimum DKK")
    left.markdown(f"**{int(low):,}**")
    right.caption("Maximum DKK")
    right.markdown(f"**{int(high):,}**")
    st.slider(
        "Monthly budget", 1500, 15000, step=50, key="rent_range",
        label_visibility="collapsed",
    )
    st.markdown("**Dates**")
    from_col, to_col = st.columns(2)
    _date_input(from_col, "From", "date_from")
    _date_input(to_col, "To", "date_to")
    st.markdown("**Commute to DTU (min)**")
    if st.session_state.get("commute_mode") not in COMMUTE_ORDER:
        st.session_state["commute_mode"] = "bike"
    st.pills(
        "Commute to DTU",
        list(COMMUTE_ORDER),
        format_func=MODE_LABEL.get,
        key="commute_mode",
        required=True,
        label_visibility="collapsed",
    )
    st.markdown(
        f"**Max Duration** <span class='nest-muted' style='float:right'>"
        f"{int(st.session_state['max_commute'])} min</span>",
        unsafe_allow_html=True,
    )
    st.slider(
        "Max duration", 10, 120, step=5, key="max_commute",
        label_visibility="collapsed",
    )
    render_check_group("Neighbourhood", list(NEIGHBOURHOODS), counts["Neighbourhood"], "area")
    render_check_group("Room type", list(ROOM_TYPES), counts["Room type"], "room")
    render_check_group(
        "Property Facilities", list(PROPERTY_FACILITIES), counts["Property Facilities"], "property",
    )
    render_check_group(
        "Nearby Facilities", list(NEARBY_FACILITIES), counts["Nearby Facilities"], "nearby",
    )
    st.caption(
        "Each number counts homes that also pass the budget, dates and commute limit. "
        "Nearby means at least one OpenStreetMap place within 1 km. "
        "Property facilities match words in the listing text. "
        "Leave a group unchecked to keep every listing."
    )


def render_table(ranked: pd.DataFrame) -> None:
    cols = [
        "rank", "title", "platform", "area", "type", "monthly_rent_dkk",
        *[f"{mode}_min" for mode in TRAVEL_MODES],
        "nearest_stop_m", "n_supermarkets_1km", "n_gyms_1km", "n_cafes_1km", "n_parks_1km",
        "google_rating", "google_rating_n", "google_rating_missing", "score",
    ]
    show = ranked.copy()
    if "pareto_tier" in show:
        cols.insert(1, "pareto_tier")
    show["platform"] = show["source"].map(lambda s: platform_of(s)[0])
    present = [col for col in cols if col in show.columns]
    st.dataframe(
        show[present], hide_index=True, width="stretch",
        column_config={
            "pareto_tier": "Pareto tier",
            "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f"),
            "monthly_rent_dkk": "Rent (DKK)",
            **{f"{mode}_min": f"{MODE_LABEL[mode]} (min)" for mode in TRAVEL_MODES},
            "nearest_stop_m": "Nearest stop (m)",
            "n_supermarkets_1km": "Supermarkets ≤1 km",
            "n_gyms_1km": "Gyms ≤1 km",
            "n_cafes_1km": "Cafes ≤1 km",
            "n_parks_1km": "Parks ≤1 km",
            "platform": "Platform",
            "google_rating": "Google rating",
            "google_rating_n": "Google reviews",
            "google_rating_missing": "Google rating missing",
        },
    )


def render_breakdown(top: pd.DataFrame) -> None:
    st.write(
        "Each bar shows how many of a listing's score points come from each criterion "
        "(weight × normalised value)."
    )
    chart = top.copy()
    chart.index = [f"#{int(r)} {t[:28]}" for r, t in zip(chart["rank"], chart["title"])]
    chart = chart[[f"contrib_{c.key}" for c in CRITERIA]]
    chart.columns = [c.label for c in CRITERIA]
    st.bar_chart(chart)


COMPARE_AMENITIES: dict[str, tuple[str, ...]] = {
    "Private bathroom": ("private bathroom", "private bath", "eget bad"),
    "Washing machine": ("washing machine", "vaskemaskine", "washer"),
    "Air conditioning": ("air conditioning", "aircondition", "klimaanlæg", "klima"),
    "Furnished": ("furnished", "møbleret", "moebleret"),
    "Outdoor space": ("outdoor", "balcony", "altan", "terrace", "terrasse"),
}


def _compare_amenity_flags(row: pd.Series) -> dict[str, bool]:
    parts = [row.get("title"), row.get("type"), row.get("area"), row.get("address")]
    text = " ".join(
        "" if part is None or (isinstance(part, float) and pd.isna(part)) else str(part)
        for part in parts
    ).casefold()
    return {name: any(needle in text for needle in needles) for name, needles in COMPARE_AMENITIES.items()}


def _first_named(found: set[str], order: dict) -> str:
    for name in order:
        if name in found:
            return name
    return ""


def _room_chips(row: pd.Series) -> str:
    chips = []
    kind = _first_named(room_types_of(row), ROOM_TYPES) or str(row.get("type") or "")
    if kind:
        chips.append(kind)
    size = row.get("room_size_m2")
    if size is not None and not (isinstance(size, float) and pd.isna(size)):
        chips.append(f"{int(size)} m²")
    if property_flags(row).get("Private Bathroom"):
        chips.append("Private bath")
    return "".join(f"<span class='nest-chip'>{html.escape(chip)}</span>" for chip in chips)


def _compare_map(rows: list[pd.Series]) -> None:
    """Dark map of the picked homes. Identical addresses are nudged apart for reading."""
    records = []
    seen: dict[tuple[float, float], int] = {}
    for row in rows:
        if pd.isna(row.get("lat")) or pd.isna(row.get("lon")):
            continue
        key = (round(float(row["lat"]), 4), round(float(row["lon"]), 4))
        slot = seen.get(key, 0)
        seen[key] = slot + 1
        records.append({
            "lat": float(row["lat"]),
            "lon": float(row["lon"]),
            "title": str(row["title"]),
            "oy": -18 - slot * 28,
        })
    if not records:
        st.caption("These listings have no coordinates.")
        return
    homes = pd.DataFrame(records)
    homes["color"] = [[225, 90, 74, 255]] * len(homes)
    dtu = pd.DataFrame([{"lat": DTU[0], "lon": DTU[1], "title": "DTU"}])
    lat_span = max(homes["lat"].max(), DTU[0]) - min(homes["lat"].min(), DTU[0])
    lon_span = max(homes["lon"].max(), DTU[1]) - min(homes["lon"].min(), DTU[1])
    span = max(lat_span, lon_span * 1.6, 0.004)
    zoom = min(14.5, max(12.0, 13.2 - (span - 0.004) * 80))
    view = pdk.ViewState(
        latitude=float(pd.concat([homes["lat"], dtu["lat"]]).mean()),
        longitude=float(pd.concat([homes["lon"], dtu["lon"]]).mean()),
        zoom=zoom,
    )
    st.pydeck_chart(
        pdk.Deck(
            layers=[
                pdk.Layer(
                    "ScatterplotLayer", homes, get_position="[lon, lat]",
                    get_fill_color="color", get_radius=60,
                    radius_min_pixels=5, radius_max_pixels=8,
                ),
                pdk.Layer(
                    "ScatterplotLayer", dtu, get_position="[lon, lat]",
                    get_fill_color=[37, 99, 235, 255], get_radius=70,
                    radius_min_pixels=5, radius_max_pixels=9,
                ),
                pdk.Layer(
                    "TextLayer", homes, get_position="[lon, lat]", get_text="title",
                    get_size=13, get_color=[255, 255, 255, 255],
                    get_alignment_baseline="'center'", get_text_anchor="'middle'",
                    get_pixel_offset="[0, oy]",
                    background=True, get_background_color=[225, 90, 74, 235],
                    background_padding=[8, 4],
                ),
                pdk.Layer(
                    "TextLayer", dtu, get_position="[lon, lat]", get_text="title",
                    get_size=13, get_color=[255, 255, 255, 255],
                    get_alignment_baseline="'center'", get_text_anchor="'middle'",
                    get_pixel_offset=[0, -16],
                    background=True, get_background_color=[37, 99, 235, 235],
                    background_padding=[8, 4],
                ),
            ],
            initial_view_state=view,
            map_style=current_map_style(),
            tooltip={"text": "{title}"},
        ),
        height=280,
    )


def render_compare(ranked: pd.DataFrame, rating_fill: float) -> None:
    del rating_fill
    st.markdown("<h1 class='nest-title'>Compare your picks</h1>", unsafe_allow_html=True)
    if ranked.empty:
        st.warning("No listings match the current filters.")
        return
    titles = dict(zip(ranked["id"], ranked["title"]))
    valid = set(titles)
    saved_ids = [i for i in ranked["id"] if i in st.session_state["saved"]]
    if "compare_ids" not in st.session_state:
        st.session_state["compare_ids"] = (saved_ids or ranked["id"].tolist())[:3]
    else:
        st.session_state["compare_ids"] = [i for i in st.session_state["compare_ids"] if i in valid][:3]
    picked = st.multiselect(
        "Selected homes",
        list(titles),
        format_func=titles.get,
        max_selections=3,
        key="compare_ids",
    )
    chosen = [i for i in picked if i in set(ranked["id"])]
    if len(chosen) < 2:
        st.info("Select at least two listings.")
        return
    rows = [ranked[ranked["id"] == i].iloc[0] for i in chosen]
    grid = "grid-template-columns: 168px " + " ".join(["1fr"] * len(rows))

    def cells(label: str, values: list[str], label_class: str = "") -> str:
        body = "".join(f"<div class='cmp-cell'>{value}</div>" for value in values)
        extra = f" {label_class}" if label_class else ""
        return (
            f"<div class='cmp-row' style='{grid}'>"
            f"<div class='cmp-label{extra}'>{label}</div>{body}</div>"
        )

    heads = []
    for row in rows:
        kind = _first_named(room_types_of(row), ROOM_TYPES) or str(row.get("type") or "")
        place = _first_named(neighbourhoods_of(row), NEIGHBOURHOODS) or str(row.get("area") or "")
        kicker = " · ".join(part for part in (kind, place) if part)
        heads.append(
            "<div class='cmp-home'>"
            f"<img class='cmp-home-image' src='{html.escape(listing_image(row), quote=True)}' "
            "alt='Accommodation interior'>"
            f"<div class='nest-kicker'>{html.escape(kicker)}</div>"
            f"<div class='cmp-name'>{html.escape(str(row['title']))}</div>"
            "</div>"
        )
    score = [f"<div class='cmp-score'>{row['score']:.0f}</div>" for row in rows]
    rent = [
        f"<div class='cmp-rent'>{row['monthly_rent_dkk']:,.0f} DKK <small>/ month</small></div>"
        for row in rows
    ]
    commute = [
        "".join(
            f"<span class='nest-chip'>{MODE_LABEL[mode]} {row[f'{mode}_min']:.0f} min</span>"
            for mode in ("walk", "bike", "transit")
        )
        for row in rows
    ]
    rooms = [_room_chips(row) for row in rows]
    parts = [
        "<div class='cmp'>",
        cells(f"<span class='nest-kicker'>{len(rows)} selected homes</span>", heads),
        cells("Match score", score),
        cells("Monthly rent", rent),
        cells("Commute to DTU", commute),
        cells("Room details", rooms),
    ]
    names = "".join(
        f"<div class='cmp-amenity-name'>{html.escape(name)}</div>" for name in COMPARE_AMENITIES
    )
    mark_cols = []
    for row in rows:
        on = _compare_amenity_flags(row)
        marks = "".join(
            f"<div class='cmp-mark {'cmp-yes' if on[name] else 'cmp-no'}'>{'✓' if on[name] else '×'}</div>"
            for name in COMPARE_AMENITIES
        )
        mark_cols.append(f"<div class='cmp-amenity-pad'></div>{marks}")
    parts.append(cells(
        f"<div class='cmp-section'>Amenities</div>{names}",
        mark_cols,
        "cmp-amenity-label",
    ))
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)
    label, board = st.columns([0.72, 3.2], gap="small")
    with label:
        st.markdown("<div class='cmp-label cmp-loc'>Locations</div>", unsafe_allow_html=True)
    with board:
        _compare_map(rows)


def render_sensitivity(weights: dict[str, float], filters: dict) -> None:
    st.write("Vary one importance weight and see how the top-N changes. "
             "Stable rankings should only change gradually.")
    label_to_key = {c.label: c.key for c in CRITERIA}
    label = st.selectbox("Criterion to vary", list(label_to_key))
    table = sensitivity(
        st.session_state["df"], weights, label_to_key[label],
        top_n=st.session_state["top_n"], **filters,
    )
    st.dataframe(table, width="stretch")


def render_nav() -> None:
    saved_n = len(st.session_state["saved"])
    st.markdown(
        "<div class='nest-brand'>NEST<span class='nest-city'>COPENHAGEN</span></div>",
        unsafe_allow_html=True,
    )
    discover, compare, saved, add_listing = st.columns([1, 1, 1, 1])
    pages = (
        (discover, "discover", "Discover"),
        (compare, "compare", "Compare"),
        (saved, "saved", f"Saved {saved_n}"),
        (add_listing, "add_listing", "Add listing"),
    )
    for column, key, label in pages:
        with column:
            column.button(
                label,
                key=f"nav_{key}",
                type="primary" if st.session_state["page"] == key else "secondary",
                on_click=lambda page=key: st.session_state.__setitem__("page", page),
                width="stretch",
            )


def load_frame(
    use_osm: bool,
    access_id: str,
    google_key: str,
) -> tuple[pd.DataFrame, str, str]:
    """Listings plus route features from the CSV."""
    raw = _synthetic_listings().to_json(orient="records")
    listing_source = "Listings CSV"

    featured_json, feature_source = load_features(raw, use_osm, access_id, google_key)
    frame = pd.read_json(io.StringIO(featured_json))
    mode = st.session_state.get("commute_mode", "bike")
    if mode not in TRAVEL_MODES:
        mode = "bike"
    frame["commute_min"] = frame[f"{mode}_min"]
    frame["commute_mode"] = mode
    return frame, listing_source, feature_source


def render_settings(df_holder: dict) -> None:
    st.header("Settings")
    st.caption("API keys, ranking algorithm, and weights. The Discover page keeps the housing filters.")
    st.subheader("Algorithm")
    if st.session_state.get("algorithm") not in ALGORITHMS:
        st.session_state["algorithm"] = "weighted"
    st.radio(
        "Ranking algorithm",
        list(ALGORITHMS),
        format_func=ALGO_LABEL.get,
        key="algorithm",
        help="Pareto ranks non-dominated listings first, then uses the weights below within each tier. "
             "LambdaMART (xgboost rank:pairwise) learns to put saved listings above rejected ones. "
             "It uses weighted ranking until there are at least 10 feedback rows, with at least 4 saves and 4 rejects.",
    )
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
    use_osm = st.checkbox(
        "Use live route data (OSRM + Rejseplanen)",
        value=True,
        help="Walk, bike and car times come from OSRM. "
             "Transit times come from Rejseplanen when an accessId is set. "
             "POIs come from Overpass.",
    )
    df, listing_source, feature_source = load_frame(
        use_osm,
        st.session_state["rejseplanen_key"],
        st.session_state["google_key"],
    )
    st.session_state["df"] = df
    df_holder["df"] = df
    st.caption(listing_source)
    st.caption(feature_source)
    if st.session_state["algorithm"] not in LEARNED_ALGORITHMS:
        st.subheader("Weights")
        if st.session_state["algorithm"] == "pareto":
            st.caption("Weights order listings within each Pareto tier (0-10).")
        else:
            st.caption("Weights for weighted sum (0-10). Edit any of them.")
        for criterion in CRITERIA:
            st.slider(criterion.label, 0, 10, key=f"w_{criterion.key}")
    st.multiselect(
        "Platforms (empty = all)",
        sorted(df["source"].dropna().unique()),
        format_func=lambda s: platform_of(s)[0],
        key="sources",
    )
    st.slider(
        "Chart size", 3, 10, key="top_n",
        help="How many listings the ranking chart compares. The cards list every home that passes the filters.",
    )
    st.button("Reset preferences", on_click=reset_controls, width="stretch")
    st.divider()
    st.caption(
        f"Saved: {len(st.session_state['saved'])} · "
        f"Rejected: {len(st.session_state['rejected'])}"
    )
    st.button("Clear saved / rejected", on_click=clear_feedback, width="stretch")


def _median_caption(ranked: pd.DataFrame) -> None:
    mode = st.session_state["commute_mode"]
    bits = [
        f"{MODE_LABEL[name].lower()} {ranked[f'{name}_min'].median():.0f} min"
        for name in TRAVEL_MODES
    ]
    st.caption(
        f"Medians among these {len(ranked)} matches, not one room: "
        + ", ".join(bits)
        + f". Rent {ranked['monthly_rent_dkk'].median():,.0f} DKK. "
        + f"Commute factor: {MODE_LABEL[mode].lower()}."
    )


def render_discover(df: pd.DataFrame, ranked: pd.DataFrame, weights: dict, filters: dict) -> None:
    counts = facet_counts(rank_listings(df, weights, **{**filters, "facet_ids": None}))
    filters_col, content_col = st.columns([1, 2.6], gap="large")
    with filters_col:
        render_filters(counts)
    with content_col:
        if ranked.empty:
            st.markdown("<h1 class='nest-title'>0 places that fit your life</h1>", unsafe_allow_html=True)
            st.warning("No listings match these filters. Widen the budget or the commute limit.")
            return
        st.markdown(
            f"<h1 class='nest-title'>{len(ranked)} places that fit your life</h1>",
            unsafe_allow_html=True,
        )
        status = str(ranked["ranking_status"].iloc[0])
        if status and status != "Weighted sum ranking.":
            st.caption(status)
        _median_caption(ranked)
        render_map(ranked)
        rating_fill = google_rating_fill(df)
        render_featured(ranked.iloc[0], rating_fill)
        head, count = st.columns([3, 1], vertical_alignment="bottom")
        head.markdown("<h2 class='nest-title' style='font-size:1.7rem'>Recommended for you</h2>", unsafe_allow_html=True)
        count.markdown(
            f"<div class='nest-muted' style='text-align:right'>{len(ranked)} homes</div>",
            unsafe_allow_html=True,
        )
        cheapest = ranked.loc[ranked["monthly_rent_dkk"].idxmin(), "id"]
        records = list(ranked.iterrows())
        top = ranked.head(st.session_state["top_n"])
        for start in range(0, len(records), 3):
            columns = st.columns(3)
            for column, (_, row) in zip(columns, records[start:start + 3]):
                with column:
                    render_place_card(row, rating_fill, cheapest)
        with st.expander("Why this ranking?"):
            used = top["algorithm_used"].iloc[0]
            if used == "lambdamart":
                st.write("LambdaMART ranks listings from Save/Reject preferences; it does not produce weighted factor contributions.")
            else:
                render_breakdown(top)
        with st.expander("All matches"):
            render_table(ranked)
        with st.expander("Weighted sensitivity"):
            render_sensitivity(weights, filters)


def render_saved(df: pd.DataFrame) -> None:
    st.markdown("<h1 class='nest-title'>Saved homes</h1>", unsafe_allow_html=True)
    saved = df[df["id"].isin(st.session_state["saved"])]
    if saved.empty:
        st.info("No saved homes yet. Save a listing from Discover.")
        return
    rating_fill = google_rating_fill(df)
    records = list(saved.iterrows())
    for start in range(0, len(records), 3):
        columns = st.columns(3)
        for column, (_, row) in zip(columns, records[start:start + 3]):
            with column:
                with st.container(border=True):
                    st.image(listing_image(row), width="stretch")
                    st.markdown(f"**{row['title']}**")
                    st.caption(f"{row.get('type', '')} · {row.get('area', '')}")
                    st.markdown(
                        f"<div class='nest-price'>{row['monthly_rent_dkk']:,.0f} DKK</div>",
                        unsafe_allow_html=True,
                    )
                    render_actions(row, rating_fill, "saved")


def render_add_listing() -> None:
    st.markdown("<h1 class='nest-title'>Add a listing</h1>", unsafe_allow_html=True)
    st.caption("Share a student home near Copenhagen. Submitted details are saved to the listings CSV.")
    submitted_id = st.session_state.pop("listing_submission_id", None)
    if submitted_id is not None:
        st.success(f"Listing added successfully (ID {submitted_id}).")

    with st.container(border=True):
        with st.form("add_listing_form"):
            title = st.text_input("Listing title", placeholder="Bright room near campus")
            address = st.text_input("Street address", placeholder="Street and house number")
            area = st.text_input("Area / neighbourhood", placeholder="Lyngby")
            left, right = st.columns(2)
            with left:
                listing_type = st.selectbox(
                    "Type", ["Student dorm", "Shared flat", "Studio"],
                )
                rent = st.number_input(
                    "Monthly rent (DKK)", min_value=1, max_value=50000,
                    value=4500, step=100,
                )
            with right:
                room_size = st.number_input(
                    "Room size (m²)", min_value=1, max_value=500, value=20, step=1,
                )
                available_from = st.date_input(
                    "Available from (optional)", value=None, format="DD/MM/YYYY",
                )
            st.markdown("**Map location**")
            st.caption("Enter the coordinates for the address so it can appear on the map and get commute estimates.")
            lat_col, lon_col = st.columns(2)
            with lat_col:
                latitude = st.number_input(
                    "Latitude", min_value=55.620, max_value=55.850, value=None,
                    format="%.6f",
                )
            with lon_col:
                longitude = st.number_input(
                    "Longitude", min_value=12.320, max_value=12.600, value=None,
                    format="%.6f",
                )
            submitted = st.form_submit_button(
                "Publish listing", type="primary", width="stretch",
            )

    if not submitted:
        return
    if not title.strip() or not address.strip() or not area.strip():
        st.error("Please enter a title, address, and neighbourhood.")
        return
    if latitude is None or longitude is None:
        st.error("Please enter both map coordinates.")
        return

    listing = {
        "title": title.strip(),
        "area": area.strip(),
        "address": address.strip(),
        "lat": latitude,
        "lon": longitude,
        "monthly_rent_dkk": int(rent),
        "room_size_m2": int(room_size),
        "type": listing_type,
        "available_from": available_from.isoformat() if available_from else "",
    }
    st.session_state["listing_submission_id"] = append_listing(listing)
    st.rerun()


def main() -> None:
    init_state()
    inject_css()
    holder: dict = {}
    with st.sidebar:
        render_settings(holder)
    df = holder["df"]
    mode = st.session_state["commute_mode"]
    if mode not in TRAVEL_MODES:
        mode = "bike"
        st.session_state["commute_mode"] = mode
    df = df.copy()
    df["commute_min"] = df[f"{mode}_min"]
    df["commute_mode"] = mode
    st.session_state["df"] = df
    render_nav()
    weights = {c.key: st.session_state[f"w_{c.key}"] for c in CRITERIA}
    filters = current_filters(df)
    if st.session_state["page"] == "saved":
        render_saved(df)
        return
    if st.session_state["page"] == "add_listing":
        render_add_listing()
        return
    feedback = pd.read_csv(FEEDBACK_CSV) if FEEDBACK_CSV.exists() else None
    ranked = rank_listings(
        df, weights, algorithm=st.session_state["algorithm"], feedback=feedback, **filters,
    )
    if st.session_state["page"] == "compare":
        render_compare(ranked, google_rating_fill(df))
        return
    render_discover(df, ranked, weights, filters)


main()
