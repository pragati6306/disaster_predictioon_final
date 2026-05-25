# Multi-Hazard Prediction System

## Setup & Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Model files required (place in same directory):
- `flood_model.pkl` — GBM Classifier (sklearn Pipeline)
- `earthquake_model__1_.pkl` — GBM Regressor (sklearn Pipeline)
- `cyclone_model.pkl` — XGBRegressor

## Features
- 🌊 Flood Prediction (13 features, binary classification)
- 🌋 Earthquake Magnitude Estimation (7 seismic features)
- 🌀 Cyclone Intensity (18 wind/pressure features, XGBoost)
- Interactive EDA with Plotly charts
- Real map visualizations using lat/lon
- Manual + Auto-Fetch input modes
- Color-coded risk cards (Red/Orange/Green)
