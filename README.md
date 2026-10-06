# Student Accommodation Recommender (prototype)

Streamlit prototype that ranks student housing near DTU by rent, commute time,
public transport and nearby amenities. Listings are synthetic.

Setup: pip install -r requirements.txt, then streamlit run app.py

Files:
- generate_data.py: creates mock listings (data/listings.csv)
- osm_features.py: OpenStreetMap POIs (cached, offline fallback) and feature extraction
- recommender.py: constraints, normalisation, weighted score, explanations, sensitivity
- app.py: Streamlit UI; Save/Reject actions are logged to data/feedback.csv

Limitations: mock data, heuristic commute times, subjective factors not modelled.
Next steps: real data, routing API, LambdaMART/CatBoostRanker, small user study.
