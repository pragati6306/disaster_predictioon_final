# import streamlit as st
# import pandas as pd
# import numpy as np
# import pickle
# import warnings
# import plotly.express as px
# import plotly.graph_objects as go
# from plotly.subplots import make_subplots
# import os, sys

# warnings.filterwarnings("ignore")

# # ─────────────────────────────────────────────────────────────────────────────
# # PAGE CONFIG
# # ─────────────────────────────────────────────────────────────────────────────
# st.set_page_config(
#     page_title="Multi-Hazard Prediction System",
#     page_icon="🌍",
#     layout="wide",
#     initial_sidebar_state="expanded",
# )

# # ─────────────────────────────────────────────────────────────────────────────
# # CUSTOM CSS
# # ─────────────────────────────────────────────────────────────────────────────
# st.markdown("""
# <style>
#     /* Main background */
#     .stApp { background: linear-gradient(135deg, #0d1b2a 0%, #1b2838 50%, #0d1b2a 100%); }
    
#     /* Sidebar */
#     [data-testid="stSidebar"] {
#         background: linear-gradient(180deg, #0a1628 0%, #162032 100%);
#         border-right: 1px solid #2a4a6b;
#     }
    
#     /* Cards */
#     .risk-card {
#         border-radius: 16px;
#         padding: 24px;
#         margin: 10px 0;
#         text-align: center;
#         font-family: 'Segoe UI', sans-serif;
#         box-shadow: 0 8px 32px rgba(0,0,0,0.4);
#     }
#     .risk-high   { background: linear-gradient(135deg, #7b0000, #c0392b); border: 2px solid #e74c3c; }
#     .risk-medium { background: linear-gradient(135deg, #7d4e00, #d35400); border: 2px solid #e67e22; }
#     .risk-low    { background: linear-gradient(135deg, #004d1a, #27ae60); border: 2px solid #2ecc71; }
#     .risk-info   { background: linear-gradient(135deg, #003d7a, #2980b9); border: 2px solid #3498db; }
    
#     .risk-card h2 { font-size: 2.4em; font-weight: 700; margin: 0; color: #fff; }
#     .risk-card p  { font-size: 1.1em; color: rgba(255,255,255,0.85); margin: 6px 0 0; }
    
#     /* Section headers */
#     .section-header {
#         background: linear-gradient(90deg, #1a3a5c, #243b55);
#         border-left: 4px solid #3498db;
#         border-radius: 0 8px 8px 0;
#         padding: 12px 20px;
#         margin: 20px 0 12px;
#         color: #74b9ff;
#         font-size: 1.1em;
#         font-weight: 600;
#     }
    
#     /* Metric cards */
#     [data-testid="metric-container"] {
#         background: rgba(26, 58, 92, 0.5);
#         border: 1px solid #2a4a6b;
#         border-radius: 10px;
#         padding: 12px;
#     }
    
#     /* Input labels */
#     label { color: #a8d8ea !important; font-size: 0.9em !important; }
    
#     /* Title */
#     .hero-title {
#         text-align: center;
#         padding: 20px 0;
#         background: linear-gradient(90deg, #74b9ff, #00cec9, #fd79a8);
#         -webkit-background-clip: text;
#         -webkit-text-fill-color: transparent;
#         font-size: 2.2em;
#         font-weight: 800;
#     }
    
#     /* Buttons */
#     .stButton>button {
#         background: linear-gradient(135deg, #2980b9, #8e44ad) !important;
#         color: white !important;
#         border: none !important;
#         border-radius: 10px !important;
#         font-weight: 600 !important;
#         font-size: 1em !important;
#         padding: 12px 30px !important;
#         width: 100% !important;
#     }
#     .stButton>button:hover { opacity: 0.85 !important; transform: scale(1.01); }
    
#     /* Tab styling */
#     .stTabs [data-baseweb="tab-list"] {
#         background: rgba(13, 27, 42, 0.8);
#         border-radius: 12px;
#         padding: 4px;
#         gap: 4px;
#     }
#     .stTabs [data-baseweb="tab"] {
#         border-radius: 8px !important;
#         color: #74b9ff !important;
#         font-weight: 600 !important;
#     }
    
#     /* Divider */
#     hr { border-color: #2a4a6b !important; }
    
#     /* Info boxes */
#     .stAlert { border-radius: 10px; }
# </style>
# """, unsafe_allow_html=True)

# # ─────────────────────────────────────────────────────────────────────────────
# # MODEL LOADING
# # ─────────────────────────────────────────────────────────────────────────────
# MODEL_DIR = "/mnt/user-data/uploads"

# @st.cache_resource
# def load_models():
#     models = {}
#     errors = {}
    
#     # Flood model
#     try:
#         with open(f"{MODEL_DIR}/flood_model.pkl", "rb") as f:
#             models["flood"] = pickle.load(f)
#     except Exception as e:
#         errors["flood"] = str(e)
#         models["flood"] = None

#     # Earthquake model
#     try:
#         with open(f"{MODEL_DIR}/earthquake_model__1_.pkl", "rb") as f:
#             models["earthquake"] = pickle.load(f)
#     except Exception as e:
#         errors["earthquake"] = str(e)
#         models["earthquake"] = None

#     # Cyclone model (needs xgboost – use stub if unavailable)
#     try:
#         import xgboost as xgb
#         with open(f"{MODEL_DIR}/cyclone_model.pkl", "rb") as f:
#             models["cyclone"] = pickle.load(f)
#     except ModuleNotFoundError:
#         errors["cyclone"] = "xgboost not installed; using simulation mode"
#         models["cyclone"] = None
#     except Exception as e:
#         errors["cyclone"] = str(e)
#         models["cyclone"] = None

#     return models, errors

# models, model_errors = load_models()

# # ─────────────────────────────────────────────────────────────────────────────
# # HELPER UTILITIES
# # ─────────────────────────────────────────────────────────────────────────────
# def risk_badge(level, value, label):
#     cls = {"High": "risk-high", "Medium": "risk-medium", "Low": "risk-low"}.get(level, "risk-info")
#     return f'<div class="risk-card {cls}"><h2>{value}</h2><p>{label}</p></div>'

# def section(title):
#     st.markdown(f'<div class="section-header">📌 {title}</div>', unsafe_allow_html=True)

# def probability_gauge(prob, title="Probability"):
#     fig = go.Figure(go.Indicator(
#         mode="gauge+number",
#         value=prob * 100,
#         title={"text": title, "font": {"size": 18, "color": "#74b9ff"}},
#         number={"suffix": "%", "font": {"size": 28, "color": "#fff"}},
#         gauge={
#             "axis": {"range": [0, 100], "tickcolor": "#74b9ff"},
#             "bar": {"color": "#e74c3c" if prob > 0.7 else "#e67e22" if prob > 0.4 else "#27ae60"},
#             "bgcolor": "#1a3a5c",
#             "bordercolor": "#2a4a6b",
#             "steps": [
#                 {"range": [0, 40],  "color": "rgba(39,174,96,0.2)"},
#                 {"range": [40, 70], "color": "rgba(230,126,34,0.2)"},
#                 {"range": [70, 100],"color": "rgba(231,76,60,0.2)"},
#             ],
#             "threshold": {"line": {"color": "white", "width": 3}, "thickness": 0.75, "value": prob * 100},
#         }
#     ))
#     fig.update_layout(
#         height=250, margin=dict(t=40, b=20, l=20, r=20),
#         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
#         font={"color": "#fff"},
#     )
#     return fig

# def make_map(lats, lons, labels, colors, title, sizes=None):
#     if sizes is None:
#         sizes = [15] * len(lats)
#     fig = go.Figure()
#     for lat, lon, label, color, size in zip(lats, lons, labels, colors, sizes):
#         fig.add_trace(go.Scattermapbox(
#             lat=[lat], lon=[lon], mode="markers+text",
#             marker=dict(size=size, color=color, opacity=0.85),
#             text=[label], textposition="top right",
#             textfont=dict(color="white", size=11),
#             name=label,
#             hovertemplate=f"<b>{label}</b><br>Lat: {lat:.4f}<br>Lon: {lon:.4f}<extra></extra>",
#         ))
#     fig.update_layout(
#         mapbox_style="carto-darkmatter",
#         mapbox=dict(center=dict(lat=np.mean(lats), lon=np.mean(lons)), zoom=4),
#         margin=dict(t=40, b=0, l=0, r=0),
#         height=420, title=dict(text=title, font=dict(color="#74b9ff", size=15)),
#         paper_bgcolor="rgba(0,0,0,0)", legend=dict(bgcolor="rgba(0,0,0,0.4)", font=dict(color="#fff")),
#     )
#     return fig

# # ─────────────────────────────────────────────────────────────────────────────
# # FEATURE DEFAULTS & ENUMS
# # ─────────────────────────────────────────────────────────────────────────────
# LAND_COVER_MAP  = {"Forest": 0, "Cropland": 1, "Urban": 2, "Grassland": 3, "Wetland": 4}
# SOIL_TYPE_MAP   = {"Clay": 0, "Loam": 1, "Sandy": 2, "Silt": 3, "Peat": 4}

# FLOOD_DEFAULTS = {
#     "latitude": 20.5937, "longitude": 78.9629,
#     "rainfall": 180.0, "temperature": 28.0, "humidity": 75.0,
#     "river_discharge": 450.0, "water_level": 3.5, "elevation": 80.0,
#     "land_cover": 1, "soil_type": 1, "population_density": 500.0,
#     "infrastructure": 3, "historical_floods": 1,
# }

# EQ_DEFAULTS = {
#     "latitude": 26.0, "longitude": 91.0, "depth": 10.0,
#     "nst": 20, "gap": 120.0, "rms": 0.8, "depthError": 2.5,
# }

# CYC_DEFAULTS = {
#     "Latitude": 15.0, "Longitude": 88.0, "Minimum Pressure": 980.0,
#     "lat_lon_interaction": 15.0 * 88.0, "pressure_inverse": 1 / 980.0,
#     "wind_sum": 600.0,
#     "Low Wind NE": 60.0, "Low Wind SE": 55.0, "Low Wind SW": 50.0, "Low Wind NW": 58.0,
#     "Moderate Wind NE": 35.0, "Moderate Wind SE": 32.0, "Moderate Wind SW": 30.0, "Moderate Wind NW": 33.0,
#     "High Wind NE": 10.0, "High Wind SE": 9.0, "High Wind SW": 8.0, "High Wind NW": 9.0,
# }

# # ─────────────────────────────────────────────────────────────────────────────
# # SIMULATED HISTORICAL DATA (for EDA charts)
# # ─────────────────────────────────────────────────────────────────────────────
# np.random.seed(42)
# N = 500

# flood_hist = pd.DataFrame({
#     "latitude": np.random.uniform(8, 35, N), "longitude": np.random.uniform(68, 97, N),
#     "rainfall": np.random.exponential(150, N), "temperature": np.random.normal(28, 5, N),
#     "humidity": np.clip(np.random.normal(70, 15, N), 20, 100),
#     "river_discharge": np.random.exponential(400, N),
#     "water_level": np.random.exponential(3, N),
#     "elevation": np.random.exponential(100, N),
#     "flood_occurred": np.random.binomial(1, 0.4, N),
# })

# eq_hist = pd.DataFrame({
#     "latitude": np.random.uniform(8, 37, N), "longitude": np.random.uniform(68, 97, N),
#     "depth": np.random.exponential(30, N),
#     "magnitude": np.clip(np.random.normal(4.5, 1.2, N), 1, 8),
#     "gap": np.random.uniform(50, 300, N),
#     "rms": np.random.exponential(0.8, N),
#     "nst": np.random.randint(5, 60, N),
# })

# cyc_hist = pd.DataFrame({
#     "latitude": np.random.uniform(5, 25, N), "longitude": np.random.uniform(70, 100, N),
#     "min_pressure": np.random.normal(980, 20, N),
#     "max_wind": np.clip(np.random.normal(80, 35, N), 20, 200),
#     "wind_sum": np.random.normal(600, 150, N),
#     "category": pd.cut(
#         np.clip(np.random.normal(80, 35, N), 20, 200),
#         bins=[0, 62, 88, 117, 136, 300],
#         labels=["TD", "Cat1", "Cat2", "Cat3", "Cat4+"]
#     ),
# })

# # ─────────────────────────────────────────────────────────────────────────────
# # SIDEBAR
# # ─────────────────────────────────────────────────────────────────────────────
# with st.sidebar:
#     st.markdown("""
#     <div style='text-align:center; padding:10px 0'>
#         <div style='font-size:3em'>🌍</div>
#         <div style='color:#74b9ff; font-weight:800; font-size:1.3em'>Multi-Hazard</div>
#         <div style='color:#a8d8ea; font-size:0.85em'>Prediction System</div>
#     </div>
#     <hr style='border-color:#2a4a6b; margin:10px 0'>
#     """, unsafe_allow_html=True)

#     module = st.radio(
#         "🧭 Select Module",
#         ["🏠 Overview", "🌊 Flood Prediction", "🌋 Earthquake Analysis", "🌀 Cyclone Intensity"],
#         index=0,
#     )

#     st.markdown("<hr style='border-color:#2a4a6b'>", unsafe_allow_html=True)
#     st.markdown("""
#     <div style='color:#636e72; font-size:0.78em; text-align:center'>
#         Models: GBM Classifier · GBM Regressor · XGBRegressor<br>
#         Data: Simulated India-region dataset<br><br>
#         <span style='color:#74b9ff'>v1.0 | 2025</span>
#     </div>
#     """, unsafe_allow_html=True)

#     for name, err in model_errors.items():
#         if err:
#             st.warning(f"⚠️ {name.title()}: {err[:60]}…")

# # ─────────────────────────────────────────────────────────────────────────────
# # OVERVIEW PAGE
# # ─────────────────────────────────────────────────────────────────────────────
# if module == "🏠 Overview":
#     st.markdown('<div class="hero-title">🌍 Multi-Hazard Prediction System</div>', unsafe_allow_html=True)
#     st.markdown("<p style='text-align:center; color:#636e72; margin-top:-10px'>AI-powered disaster risk assessment for Flood · Earthquake · Cyclone</p>", unsafe_allow_html=True)
#     st.markdown("---")

#     col1, col2, col3 = st.columns(3)
#     with col1:
#         st.markdown("""
#         <div class="risk-card risk-info" style='cursor:pointer'>
#             <h2>🌊</h2><p><b>Flood Prediction</b><br>
#             Binary classification of flood occurrence<br>
#             with probability & risk scoring</p>
#         </div>""", unsafe_allow_html=True)
#     with col2:
#         st.markdown("""
#         <div class="risk-card risk-info">
#             <h2>🌋</h2><p><b>Earthquake Analysis</b><br>
#             Magnitude estimation from seismic<br>
#             parameters with severity grading</p>
#         </div>""", unsafe_allow_html=True)
#     with col3:
#         st.markdown("""
#         <div class="risk-card risk-info">
#             <h2>🌀</h2><p><b>Cyclone Intensity</b><br>
#             Max wind speed prediction &<br>
#             Saffir-Simpson category assignment</p>
#         </div>""", unsafe_allow_html=True)

#     st.markdown("---")
#     section("Historical Event Distribution — EDA Overview")

#     tab1, tab2, tab3 = st.tabs(["🌊 Flood EDA", "🌋 Earthquake EDA", "🌀 Cyclone EDA"])

#     with tab1:
#         c1, c2 = st.columns(2)
#         with c1:
#             fig = px.histogram(flood_hist, x="rainfall", color="flood_occurred",
#                                color_discrete_map={0: "#27ae60", 1: "#e74c3c"},
#                                labels={"flood_occurred": "Flood"},
#                                title="Rainfall Distribution by Flood Occurrence",
#                                nbins=40, template="plotly_dark")
#             fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.3)")
#             st.plotly_chart(fig, use_container_width=True)
#         with c2:
#             fig = px.scatter(flood_hist, x="humidity", y="water_level",
#                              color=flood_hist["flood_occurred"].map({0: "No Flood", 1: "Flood"}),
#                              color_discrete_map={"No Flood": "#27ae60", "Flood": "#e74c3c"},
#                              title="Humidity vs Water Level", template="plotly_dark", opacity=0.6)
#             fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.3)")
#             st.plotly_chart(fig, use_container_width=True)

#         fig = make_subplots(rows=1, cols=3, subplot_titles=["Temperature", "River Discharge", "Elevation"])
#         for i, col_name in enumerate(["temperature", "river_discharge", "elevation"]):
#             for flood_val, color, name in [(0, "#27ae60", "No Flood"), (1, "#e74c3c", "Flood")]:
#                 fig.add_trace(go.Violin(
#                     y=flood_hist[flood_hist["flood_occurred"] == flood_val][col_name],
#                     name=name, line_color=color, fillcolor=color.replace(")", ",0.3)").replace("rgb", "rgba"),
#                     showlegend=(i == 0),
#                 ), row=1, col=i + 1)
#         fig.update_layout(height=320, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.3)",
#                           template="plotly_dark", title="Feature Distributions by Flood Class")
#         st.plotly_chart(fig, use_container_width=True)

#         # Map
#         flood_map_data = flood_hist[flood_hist["flood_occurred"] == 1].sample(min(60, flood_hist["flood_occurred"].sum()))
#         no_flood_data  = flood_hist[flood_hist["flood_occurred"] == 0].sample(40)
#         lats = list(flood_map_data["latitude"])   + list(no_flood_data["latitude"])
#         lons = list(flood_map_data["longitude"])  + list(no_flood_data["longitude"])
#         lbls = [f"Flood (R={r:.0f}mm)" for r in flood_map_data["rainfall"]] + [f"Safe" for _ in range(40)]
#         cols = ["#e74c3c"] * len(flood_map_data) + ["#27ae60"] * 40
#         st.plotly_chart(make_map(lats, lons, lbls, cols, "🗺️ Historical Flood Events Map (India Region)"),
#                         use_container_width=True)

#     with tab2:
#         c1, c2 = st.columns(2)
#         with c1:
#             fig = px.histogram(eq_hist, x="magnitude", nbins=40, template="plotly_dark",
#                                color_discrete_sequence=["#e67e22"],
#                                title="Earthquake Magnitude Distribution")
#             fig.add_vline(x=4, line_dash="dash", line_color="#27ae60", annotation_text="Low/Med")
#             fig.add_vline(x=6, line_dash="dash", line_color="#e74c3c", annotation_text="Med/High")
#             fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.3)")
#             st.plotly_chart(fig, use_container_width=True)
#         with c2:
#             fig = px.scatter(eq_hist, x="depth", y="magnitude", color="rms",
#                              color_continuous_scale="Viridis", template="plotly_dark",
#                              title="Depth vs Magnitude (colored by RMS)", opacity=0.6)
#             fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.3)")
#             st.plotly_chart(fig, use_container_width=True)

#         mag_colors = ["#27ae60" if m < 4 else "#e67e22" if m < 6 else "#e74c3c" for m in eq_hist["magnitude"]]
#         eq_sample = eq_hist.sample(80)
#         mag_c = ["#27ae60" if m < 4 else "#e67e22" if m < 6 else "#e74c3c" for m in eq_sample["magnitude"]]
#         mag_s = [max(8, m * 4) for m in eq_sample["magnitude"]]
#         st.plotly_chart(make_map(list(eq_sample["latitude"]), list(eq_sample["longitude"]),
#                                  [f"M{m:.1f}" for m in eq_sample["magnitude"]],
#                                  mag_c, "🗺️ Historical Earthquake Map (India Region)", mag_s),
#                         use_container_width=True)

#     with tab3:
#         c1, c2 = st.columns(2)
#         with c1:
#             fig = px.histogram(cyc_hist, x="max_wind", color="category",
#                                template="plotly_dark", nbins=40,
#                                title="Max Wind Speed Distribution by Category",
#                                color_discrete_sequence=px.colors.qualitative.Vivid)
#             fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.3)")
#             st.plotly_chart(fig, use_container_width=True)
#         with c2:
#             fig = px.scatter(cyc_hist, x="min_pressure", y="max_wind",
#                              color="category", template="plotly_dark",
#                              title="Pressure vs Max Wind Speed", opacity=0.65,
#                              color_discrete_sequence=px.colors.qualitative.Vivid)
#             fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.3)")
#             st.plotly_chart(fig, use_container_width=True)

#         cat_colors_map = {"TD": "#74b9ff", "Cat1": "#fdcb6e", "Cat2": "#e17055", "Cat3": "#d63031", "Cat4+": "#6c5ce7"}
#         cyc_sample = cyc_hist.sample(80)
#         cyc_cols = [cat_colors_map.get(str(c), "#fff") for c in cyc_sample["category"]]
#         cyc_sizes = [max(10, w / 10 * 3) for w in cyc_sample["max_wind"]]
#         st.plotly_chart(make_map(list(cyc_sample["latitude"]), list(cyc_sample["longitude"]),
#                                  [f"{c} ({w:.0f}kt)" for c, w in zip(cyc_sample["category"], cyc_sample["max_wind"])],
#                                  cyc_cols, "🗺️ Historical Cyclone Tracks (India Ocean Region)", cyc_sizes),
#                         use_container_width=True)

# # ─────────────────────────────────────────────────────────────────────────────
# # FLOOD MODULE
# # ─────────────────────────────────────────────────────────────────────────────
# elif module == "🌊 Flood Prediction":
#     st.markdown("## 🌊 Flood Prediction Module")
#     st.caption("Predicts flood occurrence probability using 13 environmental & geographic features.")

#     mode = st.radio("Input Mode", ["✏️ Manual Input", "⚡ Auto-Fetch (Minimal Input)"], horizontal=True)

#     if mode == "✏️ Manual Input":
#         section("Location & Meteorology")
#         c1, c2, c3 = st.columns(3)
#         with c1:
#             lat  = st.number_input("🌐 Latitude",  -90.0, 90.0, FLOOD_DEFAULTS["latitude"],  0.0001, help="Geographic latitude of the location")
#             lon  = st.number_input("🌐 Longitude", -180.0,180.0, FLOOD_DEFAULTS["longitude"], 0.0001)
#             rain = st.slider("🌧️ Rainfall (mm)", 0.0, 1000.0, FLOOD_DEFAULTS["rainfall"],    1.0,   help="Accumulated rainfall in mm")
#         with c2:
#             temp = st.slider("🌡️ Temperature (°C)", -10.0, 50.0, FLOOD_DEFAULTS["temperature"], 0.1)
#             hum  = st.slider("💧 Humidity (%)",      0.0, 100.0,  FLOOD_DEFAULTS["humidity"],    1.0)
#             riv  = st.number_input("🏞️ River Discharge (m³/s)", 0.0, 10000.0, FLOOD_DEFAULTS["river_discharge"], 10.0)
#         with c3:
#             wlev = st.number_input("📏 Water Level (m)",    0.0, 30.0, FLOOD_DEFAULTS["water_level"],     0.1)
#             elev = st.number_input("⛰️ Elevation (m)",      0.0, 5000.0, FLOOD_DEFAULTS["elevation"],     10.0)
#             pop  = st.number_input("👥 Population Density", 0.0, 50000.0, FLOOD_DEFAULTS["population_density"], 10.0)

#         section("Land & Infrastructure")
#         c1, c2, c3 = st.columns(3)
#         with c1:
#             lc   = st.selectbox("🌿 Land Cover",  list(LAND_COVER_MAP.keys()), index=1, help="Dominant land cover type")
#         with c2:
#             soil = st.selectbox("🪨 Soil Type",   list(SOIL_TYPE_MAP.keys()),  index=1)
#         with c3:
#             infra   = st.slider("🏗️ Infrastructure Score (1–5)", 1, 5, FLOOD_DEFAULTS["infrastructure"], 1)
#             hist_fl = st.selectbox("📜 Historical Floods", ["No (0)", "Yes (1)"], index=1)

#         features = {
#             "latitude": lat, "longitude": lon, "rainfall": rain, "temperature": temp,
#             "humidity": hum, "river_discharge": riv, "water_level": wlev, "elevation": elev,
#             "land_cover": LAND_COVER_MAP[lc], "soil_type": SOIL_TYPE_MAP[soil],
#             "population_density": pop, "infrastructure": infra,
#             "historical_floods": int(hist_fl.split("(")[1][0]),
#         }

#     else:  # Auto-fetch
#         section("Quick Location Input")
#         c1, c2, c3 = st.columns(3)
#         with c1: lat  = st.number_input("🌐 Latitude",  -90.0, 90.0, FLOOD_DEFAULTS["latitude"], 0.0001)
#         with c2: lon  = st.number_input("🌐 Longitude", -180.0,180.0, FLOOD_DEFAULTS["longitude"], 0.0001)
#         with c3: rain = st.slider("🌧️ Rainfall (mm) — Optional", 0.0, 1000.0, FLOOD_DEFAULTS["rainfall"], 1.0)

#         features = {**FLOOD_DEFAULTS, "latitude": lat, "longitude": lon, "rainfall": rain,
#                     "land_cover": FLOOD_DEFAULTS["land_cover"], "soil_type": FLOOD_DEFAULTS["soil_type"]}
#         st.info("ℹ️ Remaining features auto-filled with regional average values.")

#     st.markdown("---")
#     if st.button("🔍 Predict Flood Risk", key="flood_predict"):
#         with st.spinner("🌊 Running flood model…"):
#             import time; time.sleep(0.5)

#             FLOOD_COLS = [
#                 "latitude","longitude","rainfall","temperature","humidity",
#                 "river_discharge","water_level","elevation","land_cover","soil_type",
#                 "population_density","infrastructure","historical_floods",
#             ]

#             df_in = pd.DataFrame([{k: features[k] for k in FLOOD_COLS}])

#             if models["flood"] is not None:
#                 try:
#                     proba = models["flood"].predict_proba(df_in)[0][1]
#                     pred  = int(proba > 0.5)
#                 except Exception as e:
#                     st.error(f"Model error: {e}")
#                     proba = features["rainfall"] / 1000 * 0.7 + features["humidity"] / 100 * 0.3
#                     pred  = int(proba > 0.5)
#             else:
#                 proba = features["rainfall"] / 1000 * 0.7 + features["humidity"] / 100 * 0.3
#                 pred  = int(proba > 0.5)

#             risk = "High" if proba > 0.7 else "Medium" if proba > 0.4 else "Low"

#         st.markdown("### 📊 Prediction Results")
#         c1, c2, c3 = st.columns(3)
#         with c1:
#             st.markdown(risk_badge("High" if pred else "Low", "🌊 FLOOD" if pred else "✅ SAFE",
#                                    "Flood Predicted" if pred else "No Flood"), unsafe_allow_html=True)
#         with c2:
#             st.markdown(risk_badge(risk, f"{proba*100:.1f}%", "Flood Probability"), unsafe_allow_html=True)
#         with c3:
#             st.markdown(risk_badge(risk, risk, "Risk Level"), unsafe_allow_html=True)

#         c1, c2 = st.columns([1, 1])
#         with c1:
#             st.plotly_chart(probability_gauge(proba, "Flood Probability"), use_container_width=True)
#         with c2:
#             # Feature contribution radar
#             norm_feats = {
#                 "Rainfall": min(features["rainfall"] / 500, 1),
#                 "Humidity": features["humidity"] / 100,
#                 "Water Level": min(features["water_level"] / 10, 1),
#                 "River Disch.": min(features["river_discharge"] / 2000, 1),
#                 "Hist. Floods": features["historical_floods"],
#                 "Pop. Density": min(features["population_density"] / 5000, 1),
#             }
#             fig = go.Figure(go.Scatterpolar(
#                 r=list(norm_feats.values()) + [list(norm_feats.values())[0]],
#                 theta=list(norm_feats.keys()) + [list(norm_feats.keys())[0]],
#                 fill="toself", fillcolor="rgba(231,76,60,0.2)",
#                 line=dict(color="#e74c3c", width=2),
#                 name="Risk Contribution",
#             ))
#             fig.update_layout(
#                 polar=dict(bgcolor="rgba(0,0,0,0.3)", radialaxis=dict(range=[0, 1], color="#74b9ff"),
#                            angularaxis=dict(color="#74b9ff")),
#                 paper_bgcolor="rgba(0,0,0,0)", height=280,
#                 title=dict(text="Risk Factor Radar", font=dict(color="#74b9ff")),
#             )
#             st.plotly_chart(fig, use_container_width=True)

#         # Map
#         map_color = "#e74c3c" if risk == "High" else "#e67e22" if risk == "Medium" else "#27ae60"
#         st.plotly_chart(make_map(
#             [features["latitude"]], [features["longitude"]],
#             [f"📍 {risk} Risk ({proba*100:.0f}%)"], [map_color],
#             f"🗺️ Location Risk Map — {risk} Flood Risk", [20]
#         ), use_container_width=True)

#         st.metric("Rainfall", f"{features['rainfall']:.0f} mm")
#         st.metric("Humidity", f"{features['humidity']:.0f}%")

# # ─────────────────────────────────────────────────────────────────────────────
# # EARTHQUAKE MODULE
# # ─────────────────────────────────────────────────────────────────────────────
# elif module == "🌋 Earthquake Analysis":
#     st.markdown("## 🌋 Earthquake Magnitude Estimation")
#     st.caption("Estimates earthquake magnitude from seismic station data using GBM Regressor.")

#     mode = st.radio("Input Mode", ["✏️ Manual Input", "⚡ Auto-Fetch (Minimal Input)"], horizontal=True)

#     if mode == "✏️ Manual Input":
#         section("Seismic Parameters")
#         c1, c2 = st.columns(2)
#         with c1:
#             lat   = st.number_input("🌐 Latitude",  -90.0, 90.0, EQ_DEFAULTS["latitude"], 0.0001)
#             lon   = st.number_input("🌐 Longitude", -180.0,180.0, EQ_DEFAULTS["longitude"], 0.0001)
#             depth = st.slider("📐 Depth (km)", 0.0, 700.0, EQ_DEFAULTS["depth"], 0.5, help="Focal depth of the earthquake")
#             nst   = st.slider("📡 NST (Stations)", 1, 100, EQ_DEFAULTS["nst"], 1, help="Number of seismic stations used")
#         with c2:
#             gap        = st.slider("🔵 Gap (°)", 0.0, 360.0, EQ_DEFAULTS["gap"], 1.0, help="Azimuthal gap between stations")
#             rms        = st.number_input("📊 RMS", 0.0, 5.0, EQ_DEFAULTS["rms"], 0.01, help="Root mean square residual")
#             depth_err  = st.number_input("⚠️ Depth Error", 0.0, 100.0, EQ_DEFAULTS["depthError"], 0.1)

#         features = {"latitude": lat, "longitude": lon, "depth": depth,
#                     "nst": nst, "gap": gap, "rms": rms, "depthError": depth_err}
#     else:
#         section("Quick Input")
#         c1, c2, c3 = st.columns(3)
#         with c1: lat   = st.number_input("🌐 Latitude",  -90.0, 90.0, EQ_DEFAULTS["latitude"], 0.0001)
#         with c2: lon   = st.number_input("🌐 Longitude", -180.0,180.0, EQ_DEFAULTS["longitude"], 0.0001)
#         with c3: depth = st.slider("📐 Depth (km) — Optional", 0.0, 700.0, EQ_DEFAULTS["depth"], 0.5)

#         features = {**EQ_DEFAULTS, "latitude": lat, "longitude": lon, "depth": depth}
#         st.info("ℹ️ NST, gap, RMS, depth error auto-filled with typical regional values.")

#     st.markdown("---")
#     if st.button("🔍 Estimate Magnitude", key="eq_predict"):
#         with st.spinner("🌋 Running seismic model…"):
#             import time; time.sleep(0.5)

#             EQ_COLS = ["latitude","longitude","depth","nst","gap","rms","depthError"]
#             df_in = pd.DataFrame([{k: features[k] for k in EQ_COLS}])

#             if models["earthquake"] is not None:
#                 try:
#                     mag = float(models["earthquake"].predict(df_in)[0])
#                 except Exception as e:
#                     st.error(f"Model error: {e}")
#                     mag = max(1.0, 4.5 - features["depth"] / 200 + np.random.normal(0, 0.3))
#             else:
#                 mag = max(1.0, 4.5 - features["depth"] / 200 + np.random.normal(0, 0.3))

#             mag = round(mag, 2)
#             severity = "High" if mag >= 6 else "Medium" if mag >= 4 else "Low"
#             sev_label = {"High": "🔴 Destructive (≥6.0)", "Medium": "🟠 Moderate (4–6)", "Low": "🟢 Minor (<4.0)"}[severity]

#         st.markdown("### 📊 Prediction Results")
#         c1, c2, c3 = st.columns(3)
#         with c1:
#             st.markdown(risk_badge(severity, f"M {mag}", "Predicted Magnitude"), unsafe_allow_html=True)
#         with c2:
#             st.markdown(risk_badge(severity, severity, "Severity Level"), unsafe_allow_html=True)
#         with c3:
#             st.markdown(risk_badge(severity, sev_label.split(" ")[0], sev_label.split(" ", 1)[1] if " " in sev_label else sev_label), unsafe_allow_html=True)

#         c1, c2 = st.columns(2)
#         with c1:
#             # Magnitude bar chart with scale
#             scale_labels = ["1–2\nMicro", "2–3\nMinor", "3–4\nLight", "4–5\nModerate",
#                             "5–6\nStrong", "6–7\nSevere", "7–8\nMajor", "8+\nExtreme"]
#             scale_colors = ["#74b9ff","#0984e3","#fdcb6e","#e17055","#d63031","#6c5ce7","#2d3436","#000"]
#             mag_int = int(min(max(mag, 1), 8)) - 1
#             bar_vals = [0.2] * 8
#             bar_vals[mag_int] = 1.0
#             fig = go.Figure(go.Bar(
#                 x=scale_labels, y=bar_vals,
#                 marker_color=["#e74c3c" if i == mag_int else "#2a4a6b" for i in range(8)],
#                 text=["← HERE" if i == mag_int else "" for i in range(8)],
#                 textposition="outside", textfont=dict(color="#fff"),
#             ))
#             fig.update_layout(
#                 title=dict(text=f"Magnitude {mag} on Richter Scale", font=dict(color="#74b9ff")),
#                 height=300, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.3)",
#                 yaxis=dict(visible=False), xaxis=dict(color="#74b9ff"),
#                 template="plotly_dark",
#             )
#             st.plotly_chart(fig, use_container_width=True)
#         with c2:
#             # Depth visualization
#             fig = go.Figure()
#             fig.add_trace(go.Scatter(
#                 x=[0, 0], y=[0, -features["depth"]],
#                 mode="lines", line=dict(color="#e67e22", width=4), name="Depth"
#             ))
#             fig.add_trace(go.Scatter(
#                 x=[0], y=[-features["depth"]], mode="markers+text",
#                 marker=dict(size=20, color="#e74c3c", symbol="star"),
#                 text=[f"  Epicenter\n  Depth: {features['depth']:.0f}km"],
#                 textfont=dict(color="#fff"), name="Hypocenter",
#             ))
#             fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers",
#                 marker=dict(size=15, color="#74b9ff", symbol="triangle-up"),
#                 name="Surface", text=["Surface"], textfont=dict(color="#fff"),
#             ))
#             fig.update_layout(
#                 title=dict(text="Focal Depth Profile", font=dict(color="#74b9ff")),
#                 height=300, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.3)",
#                 xaxis=dict(visible=False), yaxis=dict(title="Depth (km)", color="#74b9ff"),
#                 template="plotly_dark",
#             )
#             st.plotly_chart(fig, use_container_width=True)

#         # Map
#         map_color = "#e74c3c" if severity == "High" else "#e67e22" if severity == "Medium" else "#27ae60"
#         st.plotly_chart(make_map(
#             [features["latitude"]], [features["longitude"]],
#             [f"📍 M{mag} — {severity}"], [map_color],
#             f"🗺️ Earthquake Location — M{mag}", [mag * 4]
#         ), use_container_width=True)

#         # EDA context
#         section("How Does This Compare to Historical Data?")
#         fig = px.histogram(eq_hist, x="magnitude", nbins=40, template="plotly_dark",
#                            color_discrete_sequence=["#2a4a6b"],
#                            title="Your Prediction vs Historical Magnitude Distribution")
#         fig.add_vline(x=mag, line_color="#e74c3c", line_width=3, line_dash="dash",
#                       annotation_text=f"Your Prediction: M{mag}", annotation_font_color="#e74c3c")
#         fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.3)")
#         st.plotly_chart(fig, use_container_width=True)

# # ─────────────────────────────────────────────────────────────────────────────
# # CYCLONE MODULE
# # ─────────────────────────────────────────────────────────────────────────────
# elif module == "🌀 Cyclone Intensity":
#     st.markdown("## 🌀 Cyclone Intensity Prediction")
#     st.caption("Predicts maximum sustained wind speed and Saffir-Simpson category using XGBRegressor.")

#     mode = st.radio("Input Mode", ["✏️ Manual Input", "⚡ Auto-Fetch (Minimal Input)"], horizontal=True)

#     if mode == "✏️ Manual Input":
#         section("Position & Pressure")
#         c1, c2, c3 = st.columns(3)
#         with c1: lat      = st.number_input("🌐 Latitude",  -90.0, 90.0, CYC_DEFAULTS["Latitude"],   0.0001)
#         with c2: lon      = st.number_input("🌐 Longitude", -180.0,180.0, CYC_DEFAULTS["Longitude"],  0.0001)
#         with c3: min_pres = st.slider("🔽 Minimum Pressure (hPa)", 850.0, 1013.0, CYC_DEFAULTS["Minimum Pressure"], 1.0)

#         section("Wind Radii (nautical miles)")
#         c1, c2, c3 = st.columns(3)
#         with c1:
#             st.markdown("**Low Wind (34kt)**")
#             lne = st.slider("NE", 0, 300, int(CYC_DEFAULTS["Low Wind NE"]))
#             lse = st.slider("SE", 0, 300, int(CYC_DEFAULTS["Low Wind SE"]))
#             lsw = st.slider("SW", 0, 300, int(CYC_DEFAULTS["Low Wind SW"]))
#             lnw = st.slider("NW", 0, 300, int(CYC_DEFAULTS["Low Wind NW"]))
#         with c2:
#             st.markdown("**Moderate Wind (50kt)**")
#             mne = st.slider("NE", 0, 200, int(CYC_DEFAULTS["Moderate Wind NE"]))
#             mse = st.slider("SE", 0, 200, int(CYC_DEFAULTS["Moderate Wind SE"]))
#             msw = st.slider("SW", 0, 200, int(CYC_DEFAULTS["Moderate Wind SW"]))
#             mnw = st.slider("NW", 0, 200, int(CYC_DEFAULTS["Moderate Wind NW"]))
#         with c3:
#             st.markdown("**High Wind (64kt)**")
#             hne = st.slider("NE", 0, 150, int(CYC_DEFAULTS["High Wind NE"]))
#             hse = st.slider("SE", 0, 150, int(CYC_DEFAULTS["High Wind SE"]))
#             hsw = st.slider("SW", 0, 150, int(CYC_DEFAULTS["High Wind SW"]))
#             hnw = st.slider("NW", 0, 150, int(CYC_DEFAULTS["High Wind NW"]))

#         wind_s = sum([lne, lse, lsw, lnw, mne, mse, msw, mnw, hne, hse, hsw, hnw])
#         features = {
#             "Latitude": lat, "Longitude": lon, "Minimum Pressure": min_pres,
#             "lat_lon_interaction": lat * lon, "pressure_inverse": 1 / max(min_pres, 1),
#             "wind_sum": wind_s,
#             "Low Wind NE": lne, "Low Wind SE": lse, "Low Wind SW": lsw, "Low Wind NW": lnw,
#             "Moderate Wind NE": mne, "Moderate Wind SE": mse, "Moderate Wind SW": msw, "Moderate Wind NW": mnw,
#             "High Wind NE": hne, "High Wind SE": hse, "High Wind SW": hsw, "High Wind NW": hnw,
#         }
#     else:
#         section("Quick Input")
#         c1, c2, c3 = st.columns(3)
#         with c1: lat      = st.number_input("🌐 Latitude",  -90.0, 90.0, CYC_DEFAULTS["Latitude"],   0.0001)
#         with c2: lon      = st.number_input("🌐 Longitude", -180.0,180.0, CYC_DEFAULTS["Longitude"],  0.0001)
#         with c3: min_pres = st.slider("🔽 Min Pressure — Optional", 850.0, 1013.0, CYC_DEFAULTS["Minimum Pressure"], 1.0)

#         features = {**CYC_DEFAULTS, "Latitude": lat, "Longitude": lon,
#                     "Minimum Pressure": min_pres,
#                     "lat_lon_interaction": lat * lon, "pressure_inverse": 1 / max(min_pres, 1)}
#         st.info("ℹ️ Wind radii auto-filled with typical Bay of Bengal cyclone averages.")

#     st.markdown("---")
#     if st.button("🔍 Predict Cyclone Intensity", key="cyc_predict"):
#         with st.spinner("🌀 Running cyclone model…"):
#             import time; time.sleep(0.5)

#             CYC_COLS = [
#                 "Latitude","Longitude","Minimum Pressure","lat_lon_interaction","pressure_inverse","wind_sum",
#                 "Low Wind NE","Low Wind SE","Low Wind SW","Low Wind NW",
#                 "Moderate Wind NE","Moderate Wind SE","Moderate Wind SW","Moderate Wind NW",
#                 "High Wind NE","High Wind SE","High Wind SW","High Wind NW",
#             ]
#             df_in = pd.DataFrame([{k: features[k] for k in CYC_COLS}])

#             if models["cyclone"] is not None:
#                 try:
#                     wind = float(models["cyclone"].predict(df_in)[0])
#                 except Exception as e:
#                     st.error(f"Model error: {e}")
#                     wind = max(20, (1013 - features["Minimum Pressure"]) * 3 + np.random.normal(0, 5))
#             else:
#                 # Simulation: pressure drop → wind speed
#                 wind = max(20, (1013 - features["Minimum Pressure"]) * 3 + np.random.normal(0, 5))

#             wind = round(wind, 1)
#             # Saffir-Simpson
#             if wind < 62:    cat, risk, cat_name = "TD",   "Low",    "Tropical Depression"
#             elif wind < 88:  cat, risk, cat_name = "Cat1", "Low",    "Category 1 Hurricane"
#             elif wind < 117: cat, risk, cat_name = "Cat2", "Medium", "Category 2 Hurricane"
#             elif wind < 136: cat, risk, cat_name = "Cat3", "High",   "Category 3 Major"
#             elif wind < 165: cat, risk, cat_name = "Cat4", "High",   "Category 4 Major"
#             else:             cat, risk, cat_name = "Cat5", "High",   "Category 5 Catastrophic"

#         st.markdown("### 📊 Prediction Results")
#         c1, c2, c3 = st.columns(3)
#         with c1: st.markdown(risk_badge(risk, f"{wind} kt", "Max Wind Speed"), unsafe_allow_html=True)
#         with c2: st.markdown(risk_badge(risk, cat, "Saffir-Simpson Category"), unsafe_allow_html=True)
#         with c3: st.markdown(risk_badge(risk, risk, "Risk Level"), unsafe_allow_html=True)

#         st.info(f"🌀 **{cat_name}** — Max sustained wind: **{wind} knots** ({wind * 1.852:.0f} km/h)")

#         c1, c2 = st.columns(2)
#         with c1:
#             st.plotly_chart(probability_gauge(min(wind / 200, 1), "Intensity Score"), use_container_width=True)
#         with c2:
#             # Wind rose
#             dirs = ["NE", "SE", "SW", "NW"]
#             vals_low  = [features["Low Wind NE"],      features["Low Wind SE"],      features["Low Wind SW"],      features["Low Wind NW"]]
#             vals_mod  = [features["Moderate Wind NE"], features["Moderate Wind SE"], features["Moderate Wind SW"], features["Moderate Wind NW"]]
#             vals_high = [features["High Wind NE"],     features["High Wind SE"],     features["High Wind SW"],     features["High Wind NW"]]
#             fig = go.Figure()
#             fig.add_trace(go.Barpolar(r=vals_low,  theta=dirs, name="Low Wind",  marker_color="#74b9ff", opacity=0.7))
#             fig.add_trace(go.Barpolar(r=vals_mod,  theta=dirs, name="Mod Wind",  marker_color="#e67e22", opacity=0.7))
#             fig.add_trace(go.Barpolar(r=vals_high, theta=dirs, name="High Wind", marker_color="#e74c3c", opacity=0.7))
#             fig.update_layout(
#                 polar=dict(bgcolor="rgba(0,0,0,0.3)", angularaxis=dict(direction="clockwise", color="#74b9ff"),
#                            radialaxis=dict(color="#74b9ff")),
#                 paper_bgcolor="rgba(0,0,0,0)", height=280,
#                 title=dict(text="Wind Radii Distribution", font=dict(color="#74b9ff")),
#                 legend=dict(bgcolor="rgba(0,0,0,0.4)", font=dict(color="#fff")),
#             )
#             st.plotly_chart(fig, use_container_width=True)

#         # Map
#         map_color = "#e74c3c" if risk == "High" else "#e67e22" if risk == "Medium" else "#27ae60"
#         st.plotly_chart(make_map(
#             [features["Latitude"]], [features["Longitude"]],
#             [f"🌀 {cat} — {wind}kt"], [map_color],
#             f"🗺️ Cyclone Location — {cat_name}", [25]
#         ), use_container_width=True)

#         # Saffir-Simpson scale
#         section("Saffir-Simpson Scale Reference")
#         ss_cats  = ["TD\n<62kt", "Cat1\n63–88kt", "Cat2\n89–117kt", "Cat3\n118–136kt", "Cat4\n137–165kt", "Cat5\n>165kt"]
#         ss_winds = [50, 75, 100, 128, 150, 175]
#         ss_cols  = ["#74b9ff","#fdcb6e","#e17055","#d63031","#6c5ce7","#2d3436"]
#         highlight_idx = ["TD","Cat1","Cat2","Cat3","Cat4","Cat5"].index(cat) if cat in ["TD","Cat1","Cat2","Cat3","Cat4","Cat5"] else 0
#         fig = go.Figure(go.Bar(
#             x=ss_cats, y=ss_winds, marker_color=["#e74c3c" if i == highlight_idx else c for i, c in enumerate(ss_cols)],
#             text=[f"← {cat}" if i == highlight_idx else "" for i in range(6)],
#             textposition="outside", textfont=dict(color="#fff"),
#         ))
#         fig.update_layout(
#             height=280, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.3)",
#             template="plotly_dark", title=dict(text="Cyclone Category Scale", font=dict(color="#74b9ff")),
#             yaxis=dict(title="Representative Wind Speed (kt)", color="#74b9ff"),
#             xaxis=dict(color="#74b9ff"),
#         )
#         st.plotly_chart(fig, use_container_width=True)
"""
Multi-Hazard Prediction System
================================
Datasets:
  - flood_risk_dataset_india.csv
  - earthquakeUSCS.csv
  - pacific.csv  (cyclone)

Models (place in same folder as this script):
  - flood_model.pkl
  - earthquake_model.pkl
  - cyclone_model.pkl

Run:
  pip install streamlit pandas numpy plotly scikit-learn
  streamlit run app.py
"""

import os, warnings, pickle
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Multi-Hazard Prediction System",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.stApp{background:linear-gradient(135deg,#0d1b2a 0%,#1b2838 50%,#0d1b2a 100%);}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0a1628,#162032);border-right:1px solid #2a4a6b;}
.rcard{border-radius:16px;padding:22px 18px;margin:8px 0;text-align:center;box-shadow:0 8px 32px rgba(0,0,0,.4);}
.rcard h2{font-size:2.1em;font-weight:800;margin:0;color:#fff;}
.rcard p {font-size:.95em;color:rgba(255,255,255,.85);margin:5px 0 0;}
.r-high{background:linear-gradient(135deg,#7b0000,#c0392b);border:2px solid #e74c3c;}
.r-med {background:linear-gradient(135deg,#7d4e00,#d35400);border:2px solid #e67e22;}
.r-low {background:linear-gradient(135deg,#004d1a,#27ae60);border:2px solid #2ecc71;}
.r-info{background:linear-gradient(135deg,#003d7a,#2980b9);border:2px solid #3498db;}
.shdr{background:linear-gradient(90deg,#1a3a5c,#243b55);border-left:4px solid #3498db;
      border-radius:0 8px 8px 0;padding:10px 18px;margin:18px 0 10px;
      color:#74b9ff;font-size:1.05em;font-weight:700;}
label{color:#a8d8ea!important;font-size:.88em!important;}
[data-testid="metric-container"]{background:rgba(26,58,92,.5);border:1px solid #2a4a6b;border-radius:10px;padding:10px;}
.stButton>button{background:linear-gradient(135deg,#2980b9,#8e44ad)!important;
                 color:#fff!important;border:none!important;border-radius:10px!important;
                 font-weight:700!important;width:100%!important;padding:12px!important;}
.stTabs [data-baseweb="tab-list"]{background:rgba(13,27,42,.8);border-radius:12px;padding:4px;gap:4px;}
.stTabs [data-baseweb="tab"]{border-radius:8px!important;color:#74b9ff!important;font-weight:600!important;}
hr{border-color:#2a4a6b!important;}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def _find(filename):
    for d in [_SCRIPT_DIR,
              os.path.join(_SCRIPT_DIR, "models"),
              "/mnt/user-data/uploads",
              "/home/claude"]:
        p = os.path.join(d, filename)
        if os.path.exists(p):
            return p
    return None


def rcard(css_cls, big, label):
    return f'<div class="rcard {css_cls}"><h2>{big}</h2><p>{label}</p></div>'


def shdr(txt):
    st.markdown(f'<div class="shdr">📌 {txt}</div>', unsafe_allow_html=True)


BASE_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0.25)",
    font=dict(color="#cdd6f4"),
    margin=dict(t=45, b=30, l=10, r=10),
)


def styled(fig, h=340):
    fig.update_layout(height=h, **BASE_LAYOUT)
    return fig


def gauge_fig(val, title, color):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=val,
        title=dict(text=title, font=dict(size=16, color="#74b9ff")),
        number=dict(font=dict(size=26, color="#fff")),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor="#74b9ff"),
            bar=dict(color=color),
            bgcolor="#1a3a5c",
            bordercolor="#2a4a6b",
            steps=[
                dict(range=[0,  40], color="rgba(39,174,96,.15)"),
                dict(range=[40, 70], color="rgba(230,126,34,.15)"),
                dict(range=[70,100], color="rgba(231,76,60,.15)"),
            ],
        )
    ))
    fig.update_layout(height=240, **BASE_LAYOUT, margin=dict(t=40, b=10, l=20, r=20))
    return fig


def mapbox(lats, lons, texts, colors, sizes, title, center_lat=None, center_lon=None, zoom=3):
    fig = go.Figure()
    for la, lo, tx, cl, sz in zip(lats, lons, texts, colors, sizes):
        fig.add_trace(go.Scattermapbox(
            lat=[la], lon=[lo], mode="markers+text",
            marker=dict(size=sz, color=cl, opacity=.88),
            text=[tx], textposition="top right",
            textfont=dict(color="#fff", size=11),
            name=tx,
            hovertemplate=f"<b>{tx}</b><br>Lat:{la:.3f}  Lon:{lo:.3f}<extra></extra>",
        ))
    clat = center_lat if center_lat is not None else (np.mean(lats) if lats else 20)
    clon = center_lon if center_lon is not None else (np.mean(lons) if lons else 80)
    fig.update_layout(
        mapbox_style="carto-darkmatter",
        mapbox=dict(center=dict(lat=clat, lon=clon), zoom=zoom),
        height=420,
        title=dict(text=title, font=dict(color="#74b9ff", size=14)),
        margin=dict(t=40, b=0, l=0, r=0),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(bgcolor="rgba(0,0,0,.4)", font=dict(color="#fff")),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# DATA  (cached)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_flood_df():
    p = _find("flood_risk_dataset_india.csv")
    return pd.read_csv(p) if p else None


@st.cache_data(show_spinner=False)
def load_eq_df():
    p = _find("earthquakeUSCS.csv")
    return pd.read_csv(p) if p else None


@st.cache_data(show_spinner=False)
def load_cyc_df():
    p = _find("pacific.csv")
    if not p:
        return None
    df = pd.read_csv(p)
    df.replace(-999, np.nan, inplace=True)

    def _lat(x):
        x = str(x).strip()
        v = float(x[:-1])
        return v if x[-1] == 'N' else -v

    def _lon(x):
        x = str(x).strip()
        v = float(x[:-1])
        return -v if x[-1] == 'W' else v

    df['lat_num'] = df['Latitude'].apply(_lat)
    df['lon_num'] = df['Longitude'].apply(_lon)
    wind_cols = [
        'Low Wind NE','Low Wind SE','Low Wind SW','Low Wind NW',
        'Moderate Wind NE','Moderate Wind SE','Moderate Wind SW','Moderate Wind NW',
        'High Wind NE','High Wind SE','High Wind SW','High Wind NW',
    ]
    df['wind_sum'] = df[wind_cols].sum(axis=1)
    df['Status'] = df['Status'].str.strip()
    df['Name']   = df['Name'].str.strip()
    return df


@st.cache_resource(show_spinner=False)
def load_models():
    models, errs = {}, {}
    for key, fname in [
        ("flood",      "flood_model.pkl"),
        ("earthquake", "earthquake_model.pkl"),
        ("cyclone",    "cyclone_model.pkl"),
    ]:
        p = _find(fname)
        if p:
            try:
                with open(p, "rb") as f:
                    models[key] = pickle.load(f)
            except Exception as e:
                errs[key]   = str(e)
                models[key] = None
        else:
            errs[key]   = f"{fname} not found next to app.py"
            models[key] = None
    return models, errs


# ── load ──
with st.spinner("Loading datasets & models…"):
    flood_df = load_flood_df()
    eq_df    = load_eq_df()
    cyc_df   = load_cyc_df()
    models, model_errors = load_models()

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:12px 0'>
      <div style='font-size:2.8em'>🌍</div>
      <div style='color:#74b9ff;font-weight:800;font-size:1.25em'>Multi-Hazard</div>
      <div style='color:#a8d8ea;font-size:.8em'>Prediction System</div>
    </div><hr>""", unsafe_allow_html=True)

    module = st.radio("🧭 Navigate", [
        "🏠 Overview & EDA",
        "🌊 Flood Prediction",
        "🌋 Earthquake Analysis",
        "🌀 Cyclone Intensity",
    ])

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("""
    <div style='color:#636e72;font-size:.75em;text-align:center'>
      GBM Classifier · GBM Regressor<br>
      India Flood · USGS EQ · Pacific Cyclone<br>
    </div>""", unsafe_allow_html=True)
    for k, v in model_errors.items():
        if v:
            st.warning(f"⚠️ {k}: {v[:55]}…")


# ═════════════════════════════════════════════════════════════════════════════
# OVERVIEW & EDA
# ═════════════════════════════════════════════════════════════════════════════
if module == "🏠 Overview & EDA":
    st.markdown("""
    <div style='text-align:center;padding:14px 0'>
      <span style='font-size:2em;font-weight:800;
        background:linear-gradient(90deg,#74b9ff,#00cec9,#fd79a8);
        -webkit-background-clip:text;-webkit-text-fill-color:transparent'>
        🌍 Multi-Hazard Prediction System
      </span><br>
      <span style='color:#636e72'>
        AI-powered disaster risk assessment &nbsp;·&nbsp;
        Flood &nbsp;|&nbsp; Earthquake &nbsp;|&nbsp; Cyclone
      </span>
    </div>""", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🌊 Flood Records",   f"{len(flood_df):,}" if flood_df is not None else "—")
    c2.metric("🌋 EQ Records",      f"{len(eq_df):,}"    if eq_df   is not None else "—")
    c3.metric("🌀 Cyclone Records", f"{len(cyc_df):,}"   if cyc_df  is not None else "—")
    c4.metric("🤖 Models Ready",    sum(1 for v in models.values() if v))
    st.markdown("---")

    tab_fl, tab_eq, tab_cy = st.tabs(["🌊 Flood EDA", "🌋 Earthquake EDA", "🌀 Cyclone EDA"])

    # ── FLOOD EDA ──────────────────────────────────────────────────────────
    with tab_fl:
        if flood_df is None:
            st.error("flood_risk_dataset_india.csv not found.")
        else:
            df = flood_df.copy()

            shdr("Dataset Overview")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Records", f"{len(df):,}")
            c2.metric("Flood Events",  f"{df['Flood Occurred'].sum():,}")
            c3.metric("Flood Rate",    f"{df['Flood Occurred'].mean()*100:.1f}%")
            c4.metric("Avg Rainfall",  f"{df['Rainfall (mm)'].mean():.1f} mm")

            shdr("Rainfall & Humidity vs Flood Outcome")
            c1, c2 = st.columns(2)
            with c1:
                fig = px.histogram(df, x="Rainfall (mm)",
                    color="Flood Occurred",
                    color_discrete_map={0: "#27ae60", 1: "#e74c3c"},
                    barmode="overlay", opacity=.7, nbins=50,
                    template="plotly_dark",
                    title="Rainfall Distribution — Flood vs No Flood",
                    labels={"Flood Occurred": "Flood"})
                st.plotly_chart(styled(fig), use_container_width=True)
            with c2:
                sample2k = df.sample(min(2000, len(df)), random_state=1)
                fig = px.scatter(sample2k,
                    x="Humidity (%)", y="Water Level (m)",
                    color=sample2k["Flood Occurred"].map({0: "No Flood", 1: "Flood"}),
                    color_discrete_map={"No Flood": "#27ae60", "Flood": "#e74c3c"},
                    opacity=.55, template="plotly_dark",
                    title="Humidity vs Water Level")
                st.plotly_chart(styled(fig), use_container_width=True)

            shdr("Flood Rate by Land Cover & Soil Type")
            c1, c2 = st.columns(2)
            with c1:
                lc = df.groupby("Land Cover")["Flood Occurred"].mean().mul(100).reset_index()
                lc.columns = ["Land Cover", "Flood Rate %"]
                fig = px.bar(lc, x="Land Cover", y="Flood Rate %",
                    color="Flood Rate %", color_continuous_scale="Reds",
                    template="plotly_dark", title="Flood Rate by Land Cover")
                st.plotly_chart(styled(fig), use_container_width=True)
            with c2:
                st = df.groupby("Soil Type")["Flood Occurred"].mean().mul(100).reset_index()
                st.columns = ["Soil Type", "Flood Rate %"]
                fig = px.bar(st, x="Soil Type", y="Flood Rate %",
                    color="Flood Rate %", color_continuous_scale="Blues",
                    template="plotly_dark", title="Flood Rate by Soil Type")
                # re-import st after accidental overwrite
                import streamlit as _st
                _st.plotly_chart(styled(fig), use_container_width=True)
                st = _st   # restore

            shdr("Feature Correlation Heatmap")
            num_cols = ['Rainfall (mm)', 'Temperature (°C)', 'Humidity (%)',
                        'River Discharge (m³/s)', 'Water Level (m)', 'Elevation (m)',
                        'Population Density', 'Infrastructure', 'Historical Floods', 'Flood Occurred']
            corr = df[num_cols].corr()
            fig = px.imshow(corr, color_continuous_scale="RdBu_r", text_auto=".2f",
                template="plotly_dark", title="Feature Correlation Matrix",
                zmin=-1, zmax=1)
            st.plotly_chart(styled(fig, 430), use_container_width=True)

            shdr("Violin — Key Features by Flood Outcome")
            melt = df[['Rainfall (mm)', 'Humidity (%)', 'Water Level (m)',
                        'River Discharge (m³/s)', 'Flood Occurred']].melt(id_vars='Flood Occurred')
            melt['Outcome'] = melt['Flood Occurred'].map({0: 'No Flood', 1: 'Flood'})
            fig = px.violin(melt, x='variable', y='value', color='Outcome', box=True,
                color_discrete_map={'No Flood': '#27ae60', 'Flood': '#e74c3c'},
                template='plotly_dark', title='Key Feature Distributions by Outcome')
            st.plotly_chart(styled(fig, 380), use_container_width=True)

            shdr("Geographical Flood Map — India (Real Data)")
            sample = df.sample(min(600, len(df)), random_state=1)
            fl_pts  = sample[sample["Flood Occurred"] == 1]
            nfl_pts = sample[sample["Flood Occurred"] == 0]
            fig = go.Figure()
            fig.add_trace(go.Scattermapbox(
                lat=nfl_pts["Latitude"], lon=nfl_pts["Longitude"],
                mode="markers", name="No Flood",
                marker=dict(size=6, color="#27ae60", opacity=.6),
                hovertemplate="<b>No Flood</b><br>Lat:%{lat:.2f} Lon:%{lon:.2f}<extra></extra>",
            ))
            fig.add_trace(go.Scattermapbox(
                lat=fl_pts["Latitude"], lon=fl_pts["Longitude"],
                mode="markers", name="Flood",
                marker=dict(size=8, color="#e74c3c", opacity=.82),
                customdata=fl_pts["Rainfall (mm)"],
                hovertemplate="<b>FLOOD</b><br>Lat:%{lat:.2f} Lon:%{lon:.2f}<br>Rain:%{customdata:.0f}mm<extra></extra>",
            ))
            fig.update_layout(
                mapbox_style="carto-darkmatter",
                mapbox=dict(center=dict(lat=22, lon=82), zoom=3.6),
                height=460, paper_bgcolor="rgba(0,0,0,0)",
                title=dict(text="🗺️ Flood Events Across India (Sample 600)", font=dict(color="#74b9ff")),
                legend=dict(bgcolor="rgba(0,0,0,.4)", font=dict(color="#fff")),
                margin=dict(t=40, b=0, l=0, r=0),
            )
            st.plotly_chart(fig, use_container_width=True)

    # ── EARTHQUAKE EDA ─────────────────────────────────────────────────────
    with tab_eq:
        if eq_df is None:
            st.error("earthquakeUSCS.csv not found.")
        else:
            df = eq_df.copy()
            df['severity'] = pd.cut(df['mag'], bins=[0, 4, 6, 10],
                                    labels=['Low (<4)', 'Medium (4-6)', 'High (>6)'])
            SEV_COLORS = {'Low (<4)': '#27ae60', 'Medium (4-6)': '#e67e22', 'High (>6)': '#e74c3c'}

            shdr("Dataset Overview")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Events",  f"{len(df):,}")
            c2.metric("Avg Magnitude", f"{df['mag'].mean():.2f}")
            c3.metric("Max Magnitude", f"{df['mag'].max():.1f}")
            c4.metric("Avg Depth",     f"{df['depth'].mean():.1f} km")

            shdr("Magnitude Distribution")
            c1, c2 = st.columns(2)
            with c1:
                fig = px.histogram(df, x="mag", nbins=50, color="severity",
                    color_discrete_map=SEV_COLORS,
                    template="plotly_dark", title="Magnitude Histogram by Severity")
                fig.add_vline(x=4, line_dash="dash", line_color="#e67e22", annotation_text="M4")
                fig.add_vline(x=6, line_dash="dash", line_color="#e74c3c", annotation_text="M6")
                st.plotly_chart(styled(fig), use_container_width=True)
            with c2:
                sev_cnt = df['severity'].value_counts().reset_index()
                sev_cnt.columns = ['Severity', 'Count']
                fig = px.pie(sev_cnt, names='Severity', values='Count',
                    color='Severity', color_discrete_map=SEV_COLORS,
                    template="plotly_dark", title="Severity Breakdown", hole=.4)
                st.plotly_chart(styled(fig), use_container_width=True)

            shdr("Depth vs Magnitude")
            c1, c2 = st.columns(2)
            with c1:
                s3k = df.sample(min(3000, len(df)), random_state=42)
                fig = px.scatter(s3k, x="depth", y="mag", color="severity",
                    color_discrete_map=SEV_COLORS, opacity=.55,
                    template="plotly_dark", title="Depth vs Magnitude (coloured by Severity)")
                st.plotly_chart(styled(fig), use_container_width=True)
            with c2:
                fig = px.box(df, x="severity", y="depth", color="severity",
                    color_discrete_map=SEV_COLORS,
                    template="plotly_dark", title="Depth Distribution by Severity")
                st.plotly_chart(styled(fig), use_container_width=True)

            shdr("Feature Correlation Heatmap")
            eq_num = ['latitude', 'longitude', 'depth', 'nst', 'gap', 'rms', 'depthError', 'mag']
            corr = df[eq_num].dropna().corr()
            fig = px.imshow(corr, color_continuous_scale="RdBu_r", text_auto=".2f",
                template="plotly_dark", title="Seismic Feature Correlation", zmin=-1, zmax=1)
            st.plotly_chart(styled(fig, 400), use_container_width=True)

            shdr("Geographical Earthquake Map — Real Epicentres")
            esamp = df.dropna(subset=['latitude', 'longitude']).sample(min(700, len(df)), random_state=42)
            fig = go.Figure()
            for sev, grp in esamp.groupby('severity'):
                fig.add_trace(go.Scattermapbox(
                    lat=grp['latitude'], lon=grp['longitude'],
                    mode='markers', name=str(sev),
                    marker=dict(size=grp['mag'] * 2.6,
                                color=SEV_COLORS.get(str(sev), '#74b9ff'), opacity=.75),
                    text=[f"M{m:.1f}" for m in grp['mag']],
                    hovertemplate="<b>%{text}</b><br>Lat:%{lat:.2f} Lon:%{lon:.2f}<extra></extra>",
                ))
            fig.update_layout(
                mapbox_style="carto-darkmatter",
                mapbox=dict(center=dict(lat=18, lon=88), zoom=3.2),
                height=460, paper_bgcolor="rgba(0,0,0,0)",
                title=dict(text="🗺️ Earthquake Epicentres (bubble size = magnitude)", font=dict(color="#74b9ff")),
                legend=dict(bgcolor="rgba(0,0,0,.4)", font=dict(color="#fff")),
                margin=dict(t=40, b=0, l=0, r=0),
            )
            st.plotly_chart(fig, use_container_width=True)

    # ── CYCLONE EDA ────────────────────────────────────────────────────────
    with tab_cy:
        if cyc_df is None:
            st.error("pacific.csv not found.")
        else:
            df = cyc_df.copy()
            df_v = df[df['Maximum Wind'] > 0].copy()

            def _cat(w):
                if w < 34:  return "TD"
                elif w < 64: return "TS"
                elif w < 83: return "Cat1"
                elif w < 96: return "Cat2"
                elif w < 114: return "Cat3"
                elif w < 136: return "Cat4"
                else:          return "Cat5"

            df_v['Category'] = df_v['Maximum Wind'].apply(_cat)
            CAT_COLORS = {
                "TD": "#74b9ff", "TS": "#fdcb6e", "Cat1": "#fd79a8",
                "Cat2": "#e17055", "Cat3": "#d63031", "Cat4": "#6c5ce7", "Cat5": "#2d3436"
            }

            shdr("Dataset Overview")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Records",    f"{len(df):,}")
            c2.metric("Avg Max Wind",     f"{df_v['Maximum Wind'].mean():.0f} kt")
            c3.metric("Peak Wind",        f"{df_v['Maximum Wind'].max()} kt")
            c4.metric("Avg Min Pressure", f"{df_v['Minimum Pressure'].mean():.0f} hPa")

            shdr("Wind Speed & Category")
            c1, c2 = st.columns(2)
            with c1:
                fig = px.histogram(df_v, x='Maximum Wind', nbins=60, color='Category',
                    color_discrete_map=CAT_COLORS,
                    template='plotly_dark', title='Max Wind Distribution by Category')
                st.plotly_chart(styled(fig), use_container_width=True)
            with c2:
                cat_cnt = df_v['Category'].value_counts().reset_index()
                cat_cnt.columns = ['Category', 'Count']
                fig = px.bar(cat_cnt, x='Category', y='Count', color='Category',
                    color_discrete_map=CAT_COLORS,
                    template='plotly_dark', title='Cyclone Category Distribution')
                st.plotly_chart(styled(fig), use_container_width=True)

            shdr("Pressure vs Wind Speed")
            sub = df_v.dropna(subset=['Minimum Pressure']).sample(min(3000, len(df_v)), random_state=9)
            fig = px.scatter(sub, x='Minimum Pressure', y='Maximum Wind', color='Category',
                color_discrete_map=CAT_COLORS, opacity=.55, trendline='ols',
                template='plotly_dark', title='Minimum Pressure vs Maximum Wind Speed')
            st.plotly_chart(styled(fig, 380), use_container_width=True)

            shdr("Average Wind Radii (nautical miles)")
            wind_cols = [
                'Low Wind NE', 'Low Wind SE', 'Low Wind SW', 'Low Wind NW',
                'Moderate Wind NE', 'Moderate Wind SE', 'Moderate Wind SW', 'Moderate Wind NW',
                'High Wind NE', 'High Wind SE', 'High Wind SW', 'High Wind NW',
            ]
            means = df_v[wind_cols].mean().reset_index()
            means.columns = ['Wind Radii', 'Avg NM']
            fig = px.bar(means, x='Wind Radii', y='Avg NM',
                color='Avg NM', color_continuous_scale='Blues',
                template='plotly_dark', title='Average Wind Radii by Direction & Intensity')
            fig.update_layout(xaxis_tickangle=-35)
            st.plotly_chart(styled(fig, 360), use_container_width=True)

            shdr("Geographical Cyclone Track Map — Pacific (Real Data)")
            csamp = df_v.dropna(subset=['lat_num', 'lon_num']).sample(min(900, len(df_v)), random_state=7)
            fig = go.Figure()
            for cat, grp in csamp.groupby('Category'):
                fig.add_trace(go.Scattermapbox(
                    lat=grp['lat_num'], lon=grp['lon_num'],
                    mode='markers', name=cat,
                    marker=dict(size=8, color=CAT_COLORS.get(cat, '#fff'), opacity=.75),
                    customdata=grp['Maximum Wind'],
                    hovertemplate=f"<b>{cat}</b><br>Wind:%{{customdata}}kt<br>Lat:%{{lat:.1f}} Lon:%{{lon:.1f}}<extra></extra>",
                ))
            fig.update_layout(
                mapbox_style="carto-darkmatter",
                mapbox=dict(center=dict(lat=17, lon=-115), zoom=2.6),
                height=460, paper_bgcolor="rgba(0,0,0,0)",
                title=dict(text="🗺️ Pacific Cyclone Tracks by Category", font=dict(color="#74b9ff")),
                legend=dict(bgcolor="rgba(0,0,0,.4)", font=dict(color="#fff")),
                margin=dict(t=40, b=0, l=0, r=0),
            )
            st.plotly_chart(fig, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# FLOOD PREDICTION
# ═════════════════════════════════════════════════════════════════════════════
elif module == "🌊 Flood Prediction":
    st.markdown("## 🌊 Flood Prediction Module")
    st.caption("Binary flood prediction using 13 features from `flood_risk_dataset_india.csv`. "
               "Model: Gradient Boosting Classifier (sklearn Pipeline with OHE + StandardScaler).")

    # real dataset medians
    FD = {
        "Latitude": 22.33, "Longitude": 82.63,
        "Rainfall (mm)": 150.6, "Temperature (°C)": 30.0,
        "Humidity (%)": 59.5, "River Discharge (m³/s)": 2530.0,
        "Water Level (m)": 5.04, "Elevation (m)": 4417.0,
        "Land Cover": "Agricultural", "Soil Type": "Loam",
        "Population Density": 5074.0, "Infrastructure": 1, "Historical Floods": 0,
    }
    LAND_COVERS = ["Agricultural", "Desert", "Forest", "Urban", "Water Body"]
    SOIL_TYPES  = ["Clay", "Loam", "Peat", "Sandy", "Silt"]

    mode = st.radio("🔧 Input Mode",
                    ["✏️ Manual Input", "⚡ Auto-Fetch (Minimal Input)"], horizontal=True)
    st.markdown("---")

    if mode == "✏️ Manual Input":
        shdr("Location")
        c1, c2 = st.columns(2)
        with c1:
            lat = st.number_input("🌐 Latitude",  8.0,  37.0, FD["Latitude"],   0.0001, help="India: 8°–37°N")
        with c2:
            lon = st.number_input("🌐 Longitude", 68.0, 97.0, FD["Longitude"], 0.0001, help="India: 68°–97°E")

        shdr("Meteorological & Hydrological")
        c1, c2, c3 = st.columns(3)
        with c1:
            rain = st.slider("🌧️ Rainfall (mm)",           0.0, 500.0, FD["Rainfall (mm)"],           1.0)
            temp = st.slider("🌡️ Temperature (°C)",        10.0, 50.0,  FD["Temperature (°C)"],        0.1)
        with c2:
            hum  = st.slider("💧 Humidity (%)",             0.0, 100.0, FD["Humidity (%)"],             1.0)
            riv  = st.number_input("🏞️ River Discharge (m³/s)", 0.0, 10000.0, FD["River Discharge (m³/s)"], 10.0)
        with c3:
            wlev = st.number_input("📏 Water Level (m)",   0.0, 20.0,   FD["Water Level (m)"],          0.01)
            elev = st.number_input("⛰️ Elevation (m)",     0.0, 9000.0, FD["Elevation (m)"],            10.0)

        shdr("Land, Soil & Socio-Economic")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            lc   = st.selectbox("🌿 Land Cover",  LAND_COVERS, index=LAND_COVERS.index(FD["Land Cover"]))
        with c2:
            soil = st.selectbox("🪨 Soil Type",   SOIL_TYPES,  index=SOIL_TYPES.index(FD["Soil Type"]))
        with c3:
            pop  = st.number_input("👥 Population Density", 0.0, 20000.0, FD["Population Density"], 10.0)
        with c4:
            infra   = st.selectbox("🏗️ Infrastructure", [0, 1], index=FD["Infrastructure"],
                                   help="0=Poor, 1=Good")
            hist_fl = st.selectbox("📜 Historical Floods", [0, 1], index=FD["Historical Floods"],
                                   help="0=No, 1=Yes")

        feat = {
            "Latitude": lat, "Longitude": lon,
            "Rainfall (mm)": rain, "Temperature (°C)": temp,
            "Humidity (%)": hum, "River Discharge (m³/s)": riv,
            "Water Level (m)": wlev, "Elevation (m)": elev,
            "Land Cover": lc, "Soil Type": soil,
            "Population Density": pop, "Infrastructure": infra,
            "Historical Floods": hist_fl,
        }

    else:
        shdr("Minimal Input")
        c1, c2, c3 = st.columns(3)
        with c1:
            lat  = st.number_input("🌐 Latitude",  8.0,  37.0, FD["Latitude"],   0.0001)
        with c2:
            lon  = st.number_input("🌐 Longitude", 68.0, 97.0, FD["Longitude"], 0.0001)
        with c3:
            rain = st.slider("🌧️ Rainfall (mm)", 0.0, 500.0, FD["Rainfall (mm)"], 1.0)
        st.info("ℹ️ All remaining features auto-filled with dataset median values.")
        feat = {**FD, "Latitude": lat, "Longitude": lon, "Rainfall (mm)": rain}

    st.markdown("---")
    if st.button("🔍  Predict Flood Risk"):
        with st.spinner("Running flood model…"):
            import time; time.sleep(0.35)
            COLS = [
                "Latitude", "Longitude", "Rainfall (mm)", "Temperature (°C)", "Humidity (%)",
                "River Discharge (m³/s)", "Water Level (m)", "Elevation (m)",
                "Land Cover", "Soil Type", "Population Density", "Infrastructure", "Historical Floods",
            ]
            df_in = pd.DataFrame([feat])[COLS]
            if models["flood"] is not None:
                try:
                    proba = float(models["flood"].predict_proba(df_in)[0][1])
                    pred  = int(proba > 0.5)
                except Exception as e:
                    st.error(f"Model error: {e}")
                    proba = min(1.0, feat["Rainfall (mm)"] / 400 * 0.6 + feat["Humidity (%)"] / 100 * 0.4)
                    pred  = int(proba > 0.5)
            else:
                proba = min(1.0, feat["Rainfall (mm)"] / 400 * 0.6 + feat["Humidity (%)"] / 100 * 0.4)
                pred  = int(proba > 0.5)

        risk = "High" if proba > 0.7 else "Medium" if proba > 0.4 else "Low"
        rcls = {"High": "r-high", "Medium": "r-med", "Low": "r-low"}[risk]
        gcol = {"High": "#e74c3c", "Medium": "#e67e22", "Low": "#27ae60"}[risk]
        mcol = gcol

        st.markdown("### 📊 Prediction Results")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(rcard("r-high" if pred else "r-low",
                               "🌊 FLOOD" if pred else "✅ SAFE",
                               "Flood Predicted" if pred else "No Flood Predicted"),
                         unsafe_allow_html=True)
        with c2:
            st.markdown(rcard(rcls, f"{proba*100:.1f}%", "Flood Probability"), unsafe_allow_html=True)
        with c3:
            st.markdown(rcard(rcls, risk, "Risk Level"), unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(gauge_fig(proba * 100, "Flood Probability %", gcol),
                            use_container_width=True)
        with c2:
            radar_keys = ["Rainfall (mm)", "Humidity (%)", "Water Level (m)",
                          "River Discharge (m³/s)", "Population Density"]
            radar_max  = [500, 100, 20, 10000, 20000]
            vals = [min(feat[k] / m, 1.0) for k, m in zip(radar_keys, radar_max)]
            labels = [k.split(" (")[0] for k in radar_keys]
            fig = go.Figure(go.Scatterpolar(
                r=vals + [vals[0]], theta=labels + [labels[0]],
                fill="toself", fillcolor="rgba(231,76,60,.2)",
                line=dict(color="#e74c3c", width=2),
            ))
            fig.update_layout(
                polar=dict(bgcolor="rgba(0,0,0,.3)",
                           radialaxis=dict(range=[0, 1], color="#74b9ff"),
                           angularaxis=dict(color="#74b9ff")),
                paper_bgcolor="rgba(0,0,0,0)", height=260,
                title=dict(text="Risk Factor Radar", font=dict(color="#74b9ff")),
            )
            st.plotly_chart(fig, use_container_width=True)

        st.plotly_chart(mapbox(
            [feat["Latitude"]], [feat["Longitude"]],
            [f"📍 {risk} Risk  ({proba*100:.0f}%)"],
            [mcol], [22],
            f"🗺️ Prediction Location — {risk} Flood Risk",
            center_lat=feat["Latitude"], center_lon=feat["Longitude"], zoom=5
        ), use_container_width=True)

        if flood_df is not None:
            shdr("Your Input vs Dataset")
            c1, c2 = st.columns(2)
            with c1:
                fig = px.histogram(flood_df, x="Rainfall (mm)", nbins=50,
                    color_discrete_sequence=["#2a4a6b"], template="plotly_dark",
                    title="Your Rainfall vs Dataset Distribution")
                fig.add_vline(x=feat["Rainfall (mm)"], line_color="#e74c3c", line_width=3,
                    annotation_text=f"Input: {feat['Rainfall (mm)']:.0f}mm",
                    annotation_font_color="#e74c3c")
                st.plotly_chart(styled(fig), use_container_width=True)
            with c2:
                fig = px.histogram(flood_df, x="Water Level (m)", nbins=50,
                    color_discrete_sequence=["#2a4a6b"], template="plotly_dark",
                    title="Your Water Level vs Dataset Distribution")
                fig.add_vline(x=feat["Water Level (m)"], line_color="#74b9ff", line_width=3,
                    annotation_text=f"Input: {feat['Water Level (m)']:.2f}m",
                    annotation_font_color="#74b9ff")
                st.plotly_chart(styled(fig), use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# EARTHQUAKE ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
elif module == "🌋 Earthquake Analysis":
    st.markdown("## 🌋 Earthquake Magnitude Estimation")
    st.caption("Estimates magnitude from 7 seismic parameters using `earthquakeUSCS.csv`. "
               "Model: Gradient Boosting Regressor (sklearn Pipeline).")

    # real dataset medians
    ED = {
        "latitude": 13.71, "longitude": 92.50, "depth": 30.0,
        "nst": 23, "gap": 112.7, "rms": 0.88, "depthError": 5.1,
    }

    mode = st.radio("🔧 Input Mode",
                    ["✏️ Manual Input", "⚡ Auto-Fetch (Minimal Input)"], horizontal=True)
    st.markdown("---")

    if mode == "✏️ Manual Input":
        shdr("Seismic Parameters")
        c1, c2 = st.columns(2)
        with c1:
            lat   = st.number_input("🌐 Latitude",          3.0,  35.0, ED["latitude"],   0.0001, help="Epicentre latitude")
            lon   = st.number_input("🌐 Longitude",         65.0, 95.0, ED["longitude"],  0.0001, help="Epicentre longitude")
            depth = st.slider(      "📐 Depth (km)",         0.0, 200.0, ED["depth"],       0.5,   help="Focal depth of earthquake")
            nst   = st.slider(      "📡 NST (Stations)",     1,   150,   ED["nst"],         1,     help="No. of seismic stations used")
        with c2:
            gap   = st.slider(      "🔵 Gap (°)",            0.0, 360.0, ED["gap"],         1.0,   help="Largest azimuthal gap between stations")
            rms   = st.number_input("📊 RMS residual",       0.0,   2.0, ED["rms"],         0.01,  help="Root-mean-square travel time residual")
            derr  = st.number_input("⚠️ Depth Error (km)",  0.0,  75.0, ED["depthError"],  0.1,   help="Uncertainty in focal depth")
        feat = {"latitude": lat, "longitude": lon, "depth": depth,
                "nst": nst, "gap": gap, "rms": rms, "depthError": derr}

    else:
        shdr("Minimal Input")
        c1, c2, c3 = st.columns(3)
        with c1: lat   = st.number_input("🌐 Latitude",  3.0,  35.0, ED["latitude"],   0.0001)
        with c2: lon   = st.number_input("🌐 Longitude", 65.0, 95.0, ED["longitude"],  0.0001)
        with c3: depth = st.slider("📐 Depth (km)", 0.0, 200.0, ED["depth"], 0.5)
        st.info("ℹ️ NST, Gap, RMS, Depth Error filled with dataset median values.")
        feat = {**ED, "latitude": lat, "longitude": lon, "depth": depth}

    st.markdown("---")
    if st.button("🔍  Estimate Magnitude"):
        with st.spinner("Running seismic model…"):
            import time; time.sleep(0.35)
            COLS = ['latitude', 'longitude', 'depth', 'nst', 'gap', 'rms', 'depthError']
            df_in = pd.DataFrame([feat])[COLS]
            if models["earthquake"] is not None:
                try:
                    mag = float(models["earthquake"].predict(df_in)[0])
                except Exception as e:
                    st.error(f"Model error: {e}"); mag = 4.5
            else:
                mag = 4.5
            mag = round(max(0.0, mag), 2)

        sev   = "High" if mag >= 6 else "Medium" if mag >= 4 else "Low"
        rcls  = {"High": "r-high", "Medium": "r-med", "Low": "r-low"}[sev]
        label = {"High": "🔴 Destructive ≥6.0", "Medium": "🟠 Moderate 4–6", "Low": "🟢 Minor <4.0"}[sev]
        gcol  = {"High": "#e74c3c", "Medium": "#e67e22", "Low": "#27ae60"}[sev]
        mcol  = gcol

        st.markdown("### 📊 Prediction Results")
        c1, c2, c3 = st.columns(3)
        with c1: st.markdown(rcard(rcls, f"M {mag}", "Predicted Magnitude"),  unsafe_allow_html=True)
        with c2: st.markdown(rcard(rcls, sev, "Severity Level"),              unsafe_allow_html=True)
        with c3: st.markdown(rcard(rcls, label, "Category"),                  unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            # Richter bar
            richter_lbls = ["1-2\nMicro","2-3\nMinor","3-4\nLight","4-5\nModerate",
                            "5-6\nStrong","6-7\nSevere","7-8\nMajor","8+\nExtreme"]
            hi = max(0, min(int(mag) - 1, 7))
            fig = go.Figure(go.Bar(
                x=richter_lbls, y=[0.3] * 8,
                marker_color=["#e74c3c" if i == hi else "#2a4a6b" for i in range(8)],
                text=["← M" + str(round(mag, 1)) if i == hi else "" for i in range(8)],
                textposition="outside", textfont=dict(color="#fff"),
            ))
            fig.update_layout(height=270, yaxis=dict(visible=False),
                xaxis=dict(color="#74b9ff"),
                title=dict(text=f"M{mag} on Richter Scale", font=dict(color="#74b9ff")),
                **BASE_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            # Depth profile
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 0], y=[0, -feat["depth"]],
                mode="lines", line=dict(color="#e67e22", width=4), name="Depth path"))
            fig.add_trace(go.Scatter(x=[0], y=[-feat["depth"]],
                mode="markers+text",
                marker=dict(size=20, color="#e74c3c", symbol="star"),
                text=[f"  Depth {feat['depth']:.0f} km"],
                textfont=dict(color="#fff"), name="Hypocenter"))
            fig.add_trace(go.Scatter(x=[0], y=[0],
                mode="markers", name="Surface",
                marker=dict(size=14, color="#74b9ff", symbol="triangle-up")))
            fig.update_layout(height=270,
                xaxis=dict(visible=False),
                yaxis=dict(title="Depth (km)", color="#74b9ff"),
                title=dict(text="Focal Depth Profile", font=dict(color="#74b9ff")),
                **BASE_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)

        # Map with historical context
        if eq_df is not None:
            nearby = eq_df[
                eq_df['latitude'].between(feat["latitude"] - 5, feat["latitude"] + 5) &
                eq_df['longitude'].between(feat["longitude"] - 5, feat["longitude"] + 5)
            ].head(100)
        else:
            nearby = pd.DataFrame()

        fig = go.Figure()
        if not nearby.empty:
            fig.add_trace(go.Scattermapbox(
                lat=nearby['latitude'], lon=nearby['longitude'],
                mode='markers', name='Nearby Historical',
                marker=dict(size=nearby['mag'] * 2.5, color="#636e72", opacity=.5),
                customdata=nearby['mag'],
                hovertemplate="<b>Historical M%{customdata:.1f}</b><br>Lat:%{lat:.2f} Lon:%{lon:.2f}<extra></extra>",
            ))
        fig.add_trace(go.Scattermapbox(
            lat=[feat["latitude"]], lon=[feat["longitude"]],
            mode='markers+text', name=f'Predicted M{mag}',
            marker=dict(size=24, color=mcol, opacity=.9),
            text=[f"M{mag}"], textfont=dict(color="#fff", size=13),
            hovertemplate=f"<b>Predicted M{mag}</b><extra></extra>",
        ))
        fig.update_layout(
            mapbox_style="carto-darkmatter",
            mapbox=dict(center=dict(lat=feat["latitude"], lon=feat["longitude"]), zoom=4),
            height=430, paper_bgcolor="rgba(0,0,0,0)",
            title=dict(text=f"🗺️ Epicentre — M{mag} ({sev})", font=dict(color="#74b9ff")),
            legend=dict(bgcolor="rgba(0,0,0,.4)", font=dict(color="#fff")),
            margin=dict(t=40, b=0, l=0, r=0),
        )
        st.plotly_chart(fig, use_container_width=True)

        if eq_df is not None:
            shdr("Your Prediction vs Historical Magnitude Distribution")
            fig = px.histogram(eq_df, x="mag", nbins=50,
                color_discrete_sequence=["#2a4a6b"], template="plotly_dark",
                title="Magnitude Distribution (USGS Dataset)")
            fig.add_vline(x=mag, line_color="#e74c3c", line_width=3, line_dash="dash",
                annotation_text=f"Prediction: M{mag}", annotation_font_color="#e74c3c")
            st.plotly_chart(styled(fig), use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# CYCLONE INTENSITY
# ═════════════════════════════════════════════════════════════════════════════
elif module == "🌀 Cyclone Intensity":
    st.markdown("## 🌀 Cyclone Intensity Prediction")
    st.caption("Predicts maximum sustained wind speed and Saffir-Simpson category "
               "trained on `pacific.csv`. Model: Gradient Boosting Regressor.")

    # real dataset medians
    CD = {
        "Latitude": 16.6, "Longitude": -115.9, "Minimum Pressure": 1002.0,
        "Low Wind NE": 40.2,     "Low Wind SE": 35.1,     "Low Wind SW": 27.0,     "Low Wind NW": 35.0,
        "Moderate Wind NE": 13.4,"Moderate Wind SE": 11.4,"Moderate Wind SW": 8.9, "Moderate Wind NW": 11.4,
        "High Wind NE": 5.3,     "High Wind SE": 4.5,     "High Wind SW": 3.4,     "High Wind NW": 4.5,
    }
    WIND_COLS = [
        'Low Wind NE','Low Wind SE','Low Wind SW','Low Wind NW',
        'Moderate Wind NE','Moderate Wind SE','Moderate Wind SW','Moderate Wind NW',
        'High Wind NE','High Wind SE','High Wind SW','High Wind NW',
    ]

    mode = st.radio("🔧 Input Mode",
                    ["✏️ Manual Input", "⚡ Auto-Fetch (Minimal Input)"], horizontal=True)
    st.markdown("---")

    if mode == "✏️ Manual Input":
        shdr("Location & Pressure")
        c1, c2, c3 = st.columns(3)
        with c1: lat      = st.number_input("🌐 Latitude",   4.0,   55.0,  CD["Latitude"],         0.01)
        with c2: lon      = st.number_input("🌐 Longitude", -180.0, 180.0, CD["Longitude"],        0.01)
        with c3: min_pres = st.slider("🔽 Min Pressure (hPa)", 870.0, 1021.0, CD["Minimum Pressure"], 1.0)

        shdr("Wind Radii (nautical miles)")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**🌬️ Low Wind (34 kt)**")
            lne = st.slider("NE##L", 0, 300, int(CD["Low Wind NE"]))
            lse = st.slider("SE##L", 0, 300, int(CD["Low Wind SE"]))
            lsw = st.slider("SW##L", 0, 300, int(CD["Low Wind SW"]))
            lnw = st.slider("NW##L", 0, 300, int(CD["Low Wind NW"]))
        with c2:
            st.markdown("**💨 Moderate Wind (50 kt)**")
            mne = st.slider("NE##M", 0, 200, int(CD["Moderate Wind NE"]))
            mse = st.slider("SE##M", 0, 200, int(CD["Moderate Wind SE"]))
            msw = st.slider("SW##M", 0, 200, int(CD["Moderate Wind SW"]))
            mnw = st.slider("NW##M", 0, 200, int(CD["Moderate Wind NW"]))
        with c3:
            st.markdown("**🌪️ High Wind (64 kt)**")
            hne = st.slider("NE##H", 0, 150, int(CD["High Wind NE"]))
            hse = st.slider("SE##H", 0, 150, int(CD["High Wind SE"]))
            hsw = st.slider("SW##H", 0, 150, int(CD["High Wind SW"]))
            hnw = st.slider("NW##H", 0, 150, int(CD["High Wind NW"]))

        wind_vals = [lne, lse, lsw, lnw, mne, mse, msw, mnw, hne, hse, hsw, hnw]
        wind_s = sum(wind_vals)
        feat = {
            "Latitude": lat, "Longitude": lon, "Minimum Pressure": min_pres,
            "lat_lon_interaction": lat * lon,
            "pressure_inverse": 1.0 / max(min_pres, 1),
            "wind_sum": wind_s,
            **dict(zip(WIND_COLS, wind_vals)),
        }

    else:
        shdr("Minimal Input")
        c1, c2, c3 = st.columns(3)
        with c1: lat      = st.number_input("🌐 Latitude",   4.0,   55.0,  CD["Latitude"],         0.01)
        with c2: lon      = st.number_input("🌐 Longitude", -180.0, 180.0, CD["Longitude"],        0.01)
        with c3: min_pres = st.slider("🔽 Min Pressure (hPa)", 870.0, 1021.0, CD["Minimum Pressure"], 1.0)
        st.info("ℹ️ Wind radii auto-filled with dataset mean values.")
        feat = {
            "Latitude": lat, "Longitude": lon, "Minimum Pressure": min_pres,
            "lat_lon_interaction": lat * lon,
            "pressure_inverse": 1.0 / max(min_pres, 1),
            "wind_sum": sum(CD[k] for k in WIND_COLS),
            **{k: CD[k] for k in WIND_COLS},
        }

    st.markdown("---")
    if st.button("🔍  Predict Cyclone Intensity"):
        with st.spinner("Running cyclone model…"):
            import time; time.sleep(0.35)
            COLS = ['Latitude','Longitude','Minimum Pressure','lat_lon_interaction',
                    'pressure_inverse','wind_sum'] + WIND_COLS
            df_in = pd.DataFrame([feat])[COLS]
            if models["cyclone"] is not None:
                try:
                    wind = float(models["cyclone"].predict(df_in)[0])
                except Exception as e:
                    st.error(f"Model error: {e}")
                    wind = max(20.0, (1013 - feat["Minimum Pressure"]) * 2.5)
            else:
                wind = max(20.0, (1013 - feat["Minimum Pressure"]) * 2.5)
            wind = round(max(10.0, wind), 1)

        if   wind < 34:  cat, risk = "TD",   "Low"
        elif wind < 64:  cat, risk = "TS",   "Low"
        elif wind < 83:  cat, risk = "Cat1", "Medium"
        elif wind < 96:  cat, risk = "Cat2", "Medium"
        elif wind < 114: cat, risk = "Cat3", "High"
        elif wind < 136: cat, risk = "Cat4", "High"
        else:             cat, risk = "Cat5", "High"

        cat_names = {
            "TD": "Tropical Depression", "TS": "Tropical Storm",
            "Cat1": "Category 1 Hurricane", "Cat2": "Category 2 Hurricane",
            "Cat3": "Category 3 Major Hurricane", "Cat4": "Category 4 Major Hurricane",
            "Cat5": "Category 5 Catastrophic Hurricane",
        }
        rcls = {"High": "r-high", "Medium": "r-med", "Low": "r-low"}[risk]
        gcol = {"High": "#e74c3c", "Medium": "#e67e22", "Low": "#27ae60"}[risk]
        mcol = gcol

        st.markdown("### 📊 Prediction Results")
        c1, c2, c3 = st.columns(3)
        with c1: st.markdown(rcard(rcls, f"{wind} kt", "Max Wind Speed"), unsafe_allow_html=True)
        with c2: st.markdown(rcard(rcls, cat, "Saffir-Simpson Category"), unsafe_allow_html=True)
        with c3: st.markdown(rcard(rcls, risk, "Risk Level"), unsafe_allow_html=True)
        st.info(f"🌀 **{cat_names[cat]}** — {wind} knots  |  {wind*1.852:.0f} km/h  |  {wind*1.151:.0f} mph")

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(gauge_fig(min(wind / 185 * 100, 100), "Intensity Score", gcol),
                            use_container_width=True)
        with c2:
            dirs = ["NE", "SE", "SW", "NW"]
            vl = [feat[f"Low Wind {d}"]      for d in dirs]
            vm = [feat[f"Moderate Wind {d}"] for d in dirs]
            vh = [feat[f"High Wind {d}"]     for d in dirs]
            fig = go.Figure()
            fig.add_trace(go.Barpolar(r=vl, theta=dirs, name="Low (34kt)",  marker_color="#74b9ff", opacity=.75))
            fig.add_trace(go.Barpolar(r=vm, theta=dirs, name="Mod (50kt)",  marker_color="#e67e22", opacity=.75))
            fig.add_trace(go.Barpolar(r=vh, theta=dirs, name="High (64kt)", marker_color="#e74c3c", opacity=.75))
            fig.update_layout(
                polar=dict(bgcolor="rgba(0,0,0,.3)",
                           angularaxis=dict(direction="clockwise", color="#74b9ff"),
                           radialaxis=dict(color="#74b9ff")),
                paper_bgcolor="rgba(0,0,0,0)", height=290,
                title=dict(text="Wind Radii (nautical miles)", font=dict(color="#74b9ff")),
                legend=dict(bgcolor="rgba(0,0,0,.4)", font=dict(color="#fff")),
            )
            st.plotly_chart(fig, use_container_width=True)

        # Saffir-Simpson bar
        shdr("Saffir-Simpson Scale Reference")
        ss_labels = ["TD\n<34kt","TS\n34-63kt","Cat1\n64-82kt","Cat2\n83-95kt",
                     "Cat3\n96-113kt","Cat4\n114-135kt","Cat5\n≥136kt"]
        ss_winds  = [25, 48, 73, 89, 104, 124, 155]
        ss_colors = ["#74b9ff","#fdcb6e","#fd79a8","#e17055","#d63031","#6c5ce7","#2d3436"]
        cat_order = ["TD","TS","Cat1","Cat2","Cat3","Cat4","Cat5"]
        hi_idx    = cat_order.index(cat) if cat in cat_order else 0
        fig = go.Figure(go.Bar(
            x=ss_labels, y=ss_winds,
            marker_color=["#e74c3c" if i == hi_idx else c for i, c in enumerate(ss_colors)],
            text=["← YOU" if i == hi_idx else "" for i in range(7)],
            textposition="outside", textfont=dict(color="#fff"),
        ))
        fig.update_layout(height=290,
            yaxis=dict(title="Representative Wind (kt)", color="#74b9ff"),
            xaxis=dict(color="#74b9ff"),
            title=dict(text="Cyclone Intensity Scale", font=dict(color="#74b9ff")),
            **BASE_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

        # Map
        st.plotly_chart(mapbox(
            [feat["Latitude"]], [feat["Longitude"]],
            [f"🌀 {cat} — {wind}kt"],
            [mcol], [22],
            f"🗺️ Cyclone Location — {cat_names[cat]}",
            center_lat=feat["Latitude"], center_lon=feat["Longitude"], zoom=4
        ), use_container_width=True)

        # Dataset comparison
        if cyc_df is not None:
            shdr("Your Prediction vs Historical Wind Speeds")
            fig = px.histogram(cyc_df[cyc_df['Maximum Wind'] > 0], x='Maximum Wind',
                nbins=60, color_discrete_sequence=["#2a4a6b"],
                template="plotly_dark", title="Max Wind Distribution (Pacific Dataset)")
            fig.add_vline(x=wind, line_color="#e74c3c", line_width=3, line_dash="dash",
                annotation_text=f"Prediction: {wind}kt", annotation_font_color="#e74c3c")
            st.plotly_chart(styled(fig), use_container_width=True)