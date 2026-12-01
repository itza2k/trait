# Student Accommodation Recommender (prototype)

Streamlit app (NEST Copenhagen UI) that ranks synthetic student housing near DTU. It has three pages: Discover, Compare and Saved. The app uses a dark theme and dark map style.

## Setup

```bash
pip install -r requirements.txt
python generate_data.py          # writes data/listings.csv if you need a fresh set
streamlit run app.py
```

`python -m pytest -q` runs the ranking tests.

## Data

Listings come from `data/listings.csv`. There is no live scrape and no Firecrawl. If the CSV is missing, the app runs `generate_data.py`. Generated listings are synthetic and use representative Unsplash interior photos; entries submitted on the **Add listing** page are appended to the same CSV.

The CSV must be writable by the app. A published deployment also needs persistent storage for `data/listings.csv`, or submissions may be lost when its container restarts.

The generator writes 300 synthetic rows (seed 42) with this schema:

`id, title, area, address, lat, lon, monthly_rent_dkk, room_size_m2, type, available_from`

Types are Student dorm, Shared flat and Studio. The listings are not real. Commute times, POIs and Google ratings are added later, not stored in the CSV.

## Ranking

Hard filters run first, then the chosen algorithm. The sidebar offers three algorithms:

- **Weighted sum.** Min-max normalisation of each criterion on the full dataset. Weights are editable (0–10) and scaled to sum to 1. Score is the weighted sum times 100.
- **Pareto + weighted.** Non-dominated listings are ranked first, in successive tiers. Weights order listings within each tier.
- **LambdaMART.** Learn-to-rank with XGBoost `rank:pairwise`, grouped by user. It uses Save/Reject from `data/feedback.csv`. Until there are at least 10 feedback rows, with at least 4 saves and 4 rejects, it uses weighted ranking. Scores are scaled to 0–100.

Criteria: rent, commute time, public transport (nearest stop), supermarkets within 1 km, gyms within 1 km, Google rating. If every Google rating is missing, that criterion is dropped and the other weights are renormalised. If only some are missing, the median fills the gap and a flag records that.

Discover filters: search text, rent range, commute limit, commute mode, areas, availability dates, and facet checkboxes (neighbourhood, room type, property facilities from listing text; nearby supermarkets, gyms, cafes and parks from OSM counts). An empty group does not filter. Within a group, any checked option matches.

Commute is one factor. Walk, bike, car or public transport picks which time the factor and the time limit use. Each card shows all four. Walk, bike and car times come from the public OSRM server. Transit times come from Rejseplanen (set `REJSEPLANEN_ACCESS_ID`, or paste the accessId in the sidebar), departing 08:00 on the next weekday. A speed heuristic fills in if a request fails. POIs come from OpenStreetMap Overpass within 1 km of each listing. If OSM is unavailable, the app uses a local fallback.

Google Places API (New) is optional (`GOOGLE_MAPS_API_KEY`, or paste a key in the sidebar). Sensitivity analysis still describes the weighted algorithm.

## Files

- `app.py`: Streamlit UI. Save/Reject is logged to `data/feedback.csv`.
- `facets.py`: Discover filter groups.
- `generate_data.py`: synthetic listings (`data/listings.csv`).
- `osm_features.py`: OSM POIs (including cafes and parks), OSRM walk/bike/car, Rejseplanen transit, offline fallback.
- `google_ratings.py`: optional Google Places ratings.
- `recommender.py`: filters, normalisation, weighted score, Pareto, LambdaMART, explanations, sensitivity.
- `.streamlit/config.toml`: dark theme.
- `test_recommender.py`: ranking tests.

`live_listings.py` and `test_live_listings.py` are unused leftover from the Firecrawl version. They can be deleted. If you delete the module and leave the tests, those tests will fail.

## Limitations

The listings are synthetic. Geocoding and route times are approximate. LambdaMART only becomes personal once there is enough Save/Reject feedback. Nothing beyond that feedback is modelled. Weighted ranking stays available as a transparent fallback.
