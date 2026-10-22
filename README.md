# Student Accommodation Recommender (prototype)

Streamlit prototype that ranks student housing near DTU by rent, commute time,
public transport and nearby amenities.

Setup: pip install -r requirements.txt, then streamlit run app.py

Live listings: set FIRECRAWL_API_KEY (or paste it in the sidebar). The app
scrapes pks.dk, s.dk (mit.s.dk) and KKIK (kollegierneskontor.dk) through the
Firecrawl scrape API, geocodes the addresses, and caches the result for 6 hours.
Without a key it keeps the last cache, or falls back to synthetic listings.
The first live fetch follows detail pages, so it takes a few minutes.

Ranking algorithms: weighted sum, Pareto + weighted, and XGBoost. The weighted
algorithm uses editable factor weights. Pareto ranks non-dominated listings in
successive tiers, then uses the editable weights to order listings within each
tier. XGBoost learns save preference from saved/rejected feedback and uses
weighted ranking until it has at least 10 examples, with at least 4 of each
outcome. Feedback stores the feature values seen at the time of the action, so
training remains valid when live listings later change. Sensitivity analysis
continues to describe the weighted algorithm.
Commute is one factor: walk, bike, car or transit picks which time that factor
and the time limit use. Each card shows all four. Walk, bike and car times come from
the public OSRM server. Transit times come from the Rejseplanen trip API
(set REJSEPLANEN_ACCESS_ID, or paste the accessId in the sidebar); departure
is 08:00 on the next weekday. A speed heuristic fills in if a request fails.

Files:
- generate_data.py: creates mock listings (data/listings.csv)
- live_listings.py: Firecrawl fetch and page parsers for pks.dk, s.dk, KKIK
- osm_features.py: OpenStreetMap POIs, OSRM walk/bike/car times, Rejseplanen transit times, offline fallback
- recommender.py: constraints, normalisation, weighted score, explanations, sensitivity
- app.py: Streamlit UI; Save/Reject actions are logged to data/feedback.csv

Limitations: sites expose kollegium catalogues more often than vacant rooms,
geocoding is approximate, and XGBoost recommendations need enough user feedback
to become personalized. Subjective factors beyond Save/Reject are not modelled.
The weighted algorithm remains available as a transparent fallback.
