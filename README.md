# Student Accommodation Recommender (prototype)

Streamlit prototype that ranks student housing near DTU by rent, commute time,
public transport and nearby amenities.

Setup: pip install -r requirements.txt, then streamlit run app.py

Live listings: set FIRECRAWL_API_KEY (or paste it in the sidebar). The app
scrapes pks.dk, s.dk (mit.s.dk) and KKIK (kollegierneskontor.dk) through the
Firecrawl scrape API, geocodes the addresses, and caches the result for 6 hours.
Without a key it keeps the last cache, or falls back to synthetic listings.
The first live fetch follows detail pages, so it takes a few minutes.

Commute: the sidebar mode (walk, bike, car) is what ranking and the time limit
use. Each card shows all three. Times come from the public OSRM server, with a
speed heuristic if that request fails.

Files:
- generate_data.py: creates mock listings (data/listings.csv)
- live_listings.py: Firecrawl fetch and page parsers for pks.dk, s.dk, KKIK
- osm_features.py: OpenStreetMap POIs, OSRM walk/bike/car times, offline fallback
- recommender.py: constraints, normalisation, weighted score, explanations, sensitivity
- app.py: Streamlit UI; Save/Reject actions are logged to data/feedback.csv

Limitations: sites expose kollegium catalogues more often than vacant rooms,
geocoding is approximate, subjective factors are not modelled.
Next steps: LambdaMART/CatBoostRanker, small user study.
