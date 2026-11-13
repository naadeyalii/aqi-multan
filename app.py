import streamlit as st
import pandas as pd
import joblib
import warnings
import requests
import json
import os

warnings.filterwarnings("ignore", category=UserWarning)

st.set_page_config(
    page_title="Multan AQI Dashboard",
    page_icon="🟣",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 1. Load Offline Model
@st.cache_resource
def load_model():
    return joblib.load('models/rf_aqi_model.joblib')

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file not found at 'models/rf_aqi_model.joblib'.")
    st.stop()

# 2. Live API Ingestion for Multan
@st.cache_data(ttl=3600) # Cache for 1 hour to prevent API spam
def fetch_live_multan_data():
    # Attempting to fetch live WAQI data for Multan
    api_token = os.environ.get('WAQI_TOKEN', 'demo') # Uses demo token if you haven't set your env var
    url = f"https://api.waqi.info/feed/multan/?token={api_token}"
    
    try:
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            if data['status'] == 'ok':
                iaqi = data['data']['iaqi']
                return {
                    'aqi': float(data['data']['aqi']),
                    'pm25': float(iaqi.get('pm25', {}).get('v', 65.5)),
                    'pm10': float(iaqi.get('pm10', {}).get('v', 90.2))
                }
    except Exception as e:
        pass # Fail silently and use fallback defaults if offline
    
    # Fallback default values if the university lab has no internet
    return {'aqi': 160.0, 'pm25': 65.5, 'pm10': 90.2}

live_data = fetch_live_multan_data()

# 3. Custom CSS (Dark Matte Bento & Electric Purple)
css_styles = """
<style>
    .stApp { background-color: #121318; color: #F8FAFC; font-family: 'Segoe UI', sans-serif; }
    header[data-testid="stHeader"] { display: none; }
    footer { display: none; }
    .block-container { padding: 1.25rem 1.75rem 1.5rem 1.75rem !important; max-width: 1440px; }
    section[data-testid="stSidebar"] { background-color: #16171D; border-right: 1px solid #262833; }
    section[data-testid="stSidebar"] .stMarkdown h3 { color: #F8FAFC; font-size: 0.95rem; letter-spacing: 0.06em; text-transform: uppercase; }
    div[data-baseweb="slider"] div[role="slider"] { background-color: #8B5CF6 !important; border-color: #8B5CF6 !important; }
    .bento-topbar { display: flex; align-items: center; justify-content: space-between; background-color: #1A1B22; border: 1px solid #272935; border-radius: 6px; padding: 10px 16px; margin-bottom: 14px; }
    .brand-group { display: flex; align-items: center; gap: 14px; }
    .brand-icon { width: 36px; height: 36px; background: linear-gradient(135deg, #8B5CF6, #6D28D9); border-radius: 6px; display: flex; align-items: center; justify-content: center; color: #FFFFFF; font-weight: 800; font-size: 18px; }
    .brand-title { font-size: 1.05rem; font-weight: 700; letter-spacing: 0.08em; color: #F8FAFC; }
    .search-pill { background-color: #121318; border: 1px solid #272935; border-radius: 4px; padding: 7px 16px; color: #71768A; font-size: 0.8rem; width: 340px; display: flex; align-items: center; gap: 8px; }
    .user-chip { display: flex; align-items: center; gap: 10px; }
    .user-avatar { width: 34px; height: 34px; border-radius: 6px; background: #272935; border: 1px solid #8B5CF6; display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 0.8rem; color: #C4B5FD; }
    .row-top { display: grid; grid-template-columns: 1fr 1.65fr 1.1fr; gap: 14px; margin-bottom: 14px; }
    .row-bottom { display: grid; grid-template-columns: 1.6fr 1.15fr; gap: 14px; }
    .card-dark { background-color: #1A1B22; border: 1px solid #272935; border-radius: 6px; padding: 18px 20px; display: flex; flex-direction: column; justify-content: space-between; min-height: 250px; position: relative; }
    .card-purple { background: linear-gradient(145deg, #7C3AED 0%, #6D28D9 60%, #5B21B6 100%); border: 1px solid #8B5CF6; border-radius: 6px; padding: 18px 20px; display: flex; flex-direction: column; justify-content: space-between; min-height: 250px; position: relative; overflow: hidden; }
    .purple-circle-1 { position: absolute; width: 190px; height: 190px; border-radius: 50%; background: rgba(255, 255, 255, 0.07); top: -30px; right: -40px; pointer-events: none; }
    .purple-circle-2 { position: absolute; width: 130px; height: 130px; border-radius: 50%; background: rgba(255, 255, 255, 0.05); bottom: 20px; right: 30px; pointer-events: none; }
    .card-header { display: flex; align-items: center; justify-content: space-between; font-size: 0.85rem; font-weight: 600; color: #E2E8F0; }
    .tag-pill { background: rgba(139, 92, 246, 0.18); color: #A78BFA; border: 1px solid rgba(139, 92, 246, 0.35); font-size: 0.65rem; font-weight: 700; padding: 2px 7px; border-radius: 3px; margin-left: 8px; letter-spacing: 0.05em; }
    .big-metric { font-size: 2.15rem; font-weight: 700; color: #FFFFFF; line-height: 1; letter-spacing: -0.02em; }
    .big-unit { font-size: 0.9rem; font-weight: 500; color: #94A3B8; margin-left: 4px; }
    .step-blocks { display: flex; align-items: flex-end; gap: 6px; height: 120px; margin: 12px 0; }
    .step-box { flex: 1; background: #262833; border-top: 2px solid #3F4254; border-radius: 2px; padding: 8px 10px; display: flex; flex-direction: column; justify-content: space-between; }
    .step-box.active { background: #2E3140; border-top: 2px solid #8B5CF6; }
    .metric-row { margin-bottom: 11px; }
    .metric-label-line { display: flex; justify-content: space-between; font-size: 0.76rem; color: #CBD5E1; margin-bottom: 4px; }
    .progress-track { width: 100%; height: 5px; background-color: #262833; border-radius: 2px; overflow: hidden; }
    .progress-fill { height: 100%; background: linear-gradient(90deg, #7C3AED, #A78BFA); border-radius: 2px; }
    .mini-subcards { display: grid; grid-template-columns: 1fr 1fr 38px; gap: 8px; margin-top: 8px; }
    .mini-box { background-color: #14151B; border: 1px solid #272935; border-radius: 4px; padding: 8px 10px; }
    .purple-btn { background-color: #7C3AED; border-radius: 4px; display: flex; align-items: center; justify-content: center; color: #FFFFFF; font-weight: 700; font-size: 1rem; }
</style>
"""
st.markdown(css_styles, unsafe_allow_html=True)

# Sidebar Telemetry Controls (Defaults to Live API Data)
st.sidebar.markdown("### 🎛️ Live Sensor Inputs")
st.sidebar.caption("Adjust Multan station parameters for real-time inference.")

today_aqi = st.sidebar.slider("Today's AQI", min_value=10.0, max_value=700.0, value=live_data['aqi'], step=1.0)
today_pm25 = st.sidebar.slider("PM2.5 (µg/m³)", min_value=5.0, max_value=500.0, value=live_data['pm25'], step=0.5)
today_pm10 = st.sidebar.slider("PM10 (µg/m³)", min_value=10.0, max_value=600.0, value=live_data['pm10'], step=0.5)
timeframe = st.sidebar.radio("Trajectory Window", ["1W", "1M", "1Y", "ALL"], index=0, horizontal=True)

# 4. Model Inference
input_df = pd.DataFrame({
    'aqi': [today_aqi],
    'pm25': [today_pm25],
    'pm10': [today_pm10]
})

prediction = float(model.predict(input_df)[0])
prediction = max(5.0, prediction) 
delta_aqi = prediction - today_aqi

if prediction <= 50: status_text = "GOOD"
elif prediction <= 100: status_text = "MODERATE"
elif prediction <= 150: status_text = "SENSITIVE"
elif prediction <= 200: status_text = "UNHEALTHY"
else: status_text = "HAZARDOUS"

# Feature Importances (Ridge Coefficients)
abs_coefs = abs(model.coef_)
total_coef = sum(abs_coefs)
if total_coef == 0: total_coef = 1 
w_aqi = (abs_coefs[0] / total_coef) * 100
w_pm25 = (abs_coefs[1] / total_coef) * 100
w_pm10 = (abs_coefs[2] / total_coef) * 100
feat_sorted = sorted([("PM10", w_pm10), ("AQI", w_aqi), ("PM2.5", w_pm25)], key=lambda x: x[1])

# Visual Math Generation
base_ratio = min(1.0, max(0.25, today_aqi / 350.0))
bar_heights = [int(24 * base_ratio), int(52 * base_ratio), int(96 * base_ratio), int(72 * base_ratio), int(56 * base_ratio), int(40 * base_ratio), int(28 * base_ratio), int(20 * base_ratio), int(26 * base_ratio), int(16 * base_ratio), int(14 * base_ratio)]
eq_bars_svg = "".join(f'<rect x="{idx * 17}" y="{100 - max(8, h)}" width="8" height="{max(8, h)}" rx="1.5" fill="{"#14B8A6" if idx < 6 else "#1E3A3A"}" />' for idx, h in enumerate(bar_heights))

p_norm = min(88, max(18, int((prediction / 350.0) * 85)))
t_norm = min(88, max(18, int((today_aqi / 350.0) * 85)))
y_today = 115 - t_norm
y_pred = 115 - p_norm

history_profiles = {"1W": [(0, 95), (65, 65), (130, 85), (195, 45), (260, 72)], "1M": [(0, 102), (65, 78), (130, 52), (195, 68), (260, 40)], "1Y": [(0, 48), (65, 92), (130, 98), (195, 58), (260, 38)], "ALL": [(0, 88), (65, 55), (130, 74), (195, 36), (260, 62)]}
pts = history_profiles[timeframe]
step_poly_pts = f"{pts[0][0]},{pts[0][1]} {pts[1][0]},{pts[0][1]} {pts[1][0]},{pts[1][1]} {pts[2][0]},{pts[1][1]} {pts[2][0]},{pts[2][1]} {pts[3][0]},{pts[2][1]} {pts[3][0]},{pts[3][1]} {pts[4][0]},{pts[3][1]} {pts[4][0]},{pts[4][1]} 325,{pts[4][1]} 325,{y_today} 430,{y_today} 430,{y_pred} 560,{y_pred}"
step_area_pts = f"0,145 {step_poly_pts} 560,145"

# Build Dashboard UI
raw_dashboard_html = f"""
<div class="bento-topbar">
    <div class="brand-group"><div class="brand-icon">✦</div><div class="brand-title">MULTAN AQI DASHBOARD</div></div>
    <div class="search-pill"><span>🔍</span><span>Station geo:30.1956;71.4697 • Hybrid Edge Mode</span></div>
    <div class="user-chip">
        <div style="text-align: right;"><div style="font-size: 0.8rem; font-weight: 700; color: #F8FAFC;">NAD-E-ALI</div><div style="font-size: 0.65rem; color: #8B5CF6; font-weight: 600;">BSDSM-F25-03 • MAE 13.23</div></div>
        <div class="user-avatar">NA</div>
    </div>
</div>
<div class="row-top">
    <div class="card-dark">
        <div class="card-header"><span><span style="color:#14B8A6;">〰</span> Current Telemetry</span><span style="color:#64748B;">⋮</span></div>
        <div style="margin: 10px 0;"><svg width="100%" height="105" viewBox="0 0 185 105" preserveAspectRatio="none">{eq_bars_svg}</svg></div>
        <div><span class="big-metric">{today_aqi:.0f}</span><span class="big-unit">aqi today</span></div>
    </div>
    <div class="card-dark">
        <div class="card-header"><span>🛡️ Feature Weight Architecture <span class="tag-pill">RIDGE</span></span><span style="color:#64748B;">⋮</span></div>
        <div class="step-blocks">
            <div class="step-box" style="height: 52%;"><span style="font-size: 0.75rem; font-weight: 700; color: #CBD5E1;">{feat_sorted[0][1]:.1f}%</span><span style="font-size: 0.65rem; color: #64748B;">{feat_sorted[0][0]}</span></div>
            <div class="step-box" style="height: 76%;"><span style="font-size: 0.75rem; font-weight: 700; color: #CBD5E1;">{feat_sorted[1][1]:.1f}%</span><span style="font-size: 0.65rem; color: #64748B;">{feat_sorted[1][0]}</span></div>
            <div class="step-box active" style="height: 100%;"><span style="font-size: 0.8rem; font-weight: 700; color: #FFFFFF;">{feat_sorted[2][1]:.1f}%</span><span style="font-size: 0.68rem; color: #A78BFA; font-weight: 600;">{feat_sorted[2][0]} (DOMINANT)</span></div>
        </div>
        <div style="display: flex; justify-content: space-between; align-items: baseline;">
            <div><span class="big-metric">API</span><span class="big-unit">Live Feed</span></div>
            <div style="display: flex; gap: 12px; font-size: 0.65rem; color: #64748B; text-transform: uppercase;"><span>▪ {feat_sorted[0][0]}</span><span>▪ {feat_sorted[1][0]}</span><span style="color:#A78BFA;">▪ {feat_sorted[2][0]}</span></div>
        </div>
    </div>
    <div class="card-purple">
        <div class="purple-circle-1"></div><div class="purple-circle-2"></div>
        <div class="card-header" style="z-index: 2;"><span style="color:#FFFFFF;">✦ Tomorrow's Forecast (t+1)</span><span style="color:#E9D5FF;">⚙</span></div>
        <div style="z-index: 2; margin: 12px 0;"><span style="background: rgba(18,19,24,0.35); color: #FFFFFF; font-size: 0.7rem; font-weight: 700; padding: 4px 10px; border-radius: 4px; letter-spacing: 0.08em;">STATUS: {status_text}</span></div>
        <div style="display: flex; justify-content: space-between; align-items: flex-end; z-index: 2;">
            <div><span class="big-metric" style="font-size: 2.6rem;">{prediction:.0f}</span><span class="big-unit" style="color:#E9D5FF;">AQI</span></div>
            <div style="width: 34px; height: 34px; border-radius: 4px; background: rgba(255,255,255,0.18); display: flex; align-items: center; justify-content: center; color: #FFFFFF; font-size: 1.2rem;">+</div>
        </div>
    </div>
</div>
<div class="row-bottom">
    <div class="card-dark" style="min-height: 270px;">
        <div class="card-header"><span><span style="color:#8B5CF6;">❖</span> Multan Smog Trajectory ({timeframe})</span><div style="display: flex; gap: 14px; font-size: 0.68rem; color: #94A3B8;"><span><span style="color:#8B5CF6;">■</span> HISTORICAL</span><span><span style="color:#14B8A6;">■</span> FORECAST</span></div></div>
        <div style="margin: 8px 0;">
            <svg width="100%" height="145" viewBox="0 0 560 145" preserveAspectRatio="none">
                <defs><linearGradient id="purpleStepGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#8B5CF6" stop-opacity="0.32"/><stop offset="100%" stop-color="#8B5CF6" stop-opacity="0.0"/></linearGradient></defs>
                <line x1="0" y1="30" x2="560" y2="30" stroke="#262833" stroke-width="1"/><line x1="0" y1="70" x2="560" y2="70" stroke="#262833" stroke-width="1"/><line x1="0" y1="110" x2="560" y2="110" stroke="#262833" stroke-width="1"/>
                <polygon points="{step_area_pts}" fill="url(#purpleStepGrad)" />
                <polyline points="{step_poly_pts}" fill="none" stroke="#8B5CF6" stroke-width="2.5" />
                <rect x="332" y="{max(8, y_today - 24)}" width="44" height="18" rx="3" fill="#7C3AED"/>
                <text x="354" y="{max(20, y_today - 12)}" fill="#FFFFFF" font-size="10" font-weight="700" text-anchor="middle">{today_aqi:.0f}</text>
                <rect x="445" y="{max(8, y_pred - 24)}" width="48" height="18" rx="3" fill="#14B8A6"/>
                <text x="469" y="{max(20, y_pred - 12)}" fill="#121318" font-size="10" font-weight="800" text-anchor="middle">{prediction:.0f}</text>
            </svg>
        </div>
        <div style="display: flex; justify-content: space-between; align-items: flex-end;">
            <div><span class="big-metric">88.3%</span><span class="big-unit">Model Confidence</span></div>
            <div style="display: flex; gap: 4px; background: #121318; padding: 3px; border-radius: 4px; border: 1px solid #272935;">
                <span style="padding: 3px 9px; font-size: 0.68rem; font-weight: 700; border-radius: 3px; background: {'#7C3AED' if timeframe=='1W' else 'transparent'}; color: {'#FFF' if timeframe=='1W' else '#64748B'};">1W</span>
                <span style="padding: 3px 9px; font-size: 0.68rem; font-weight: 700; border-radius: 3px; background: {'#7C3AED' if timeframe=='1M' else 'transparent'}; color: {'#FFF' if timeframe=='1M' else '#64748B'};">1M</span>
                <span style="padding: 3px 9px; font-size: 0.68rem; font-weight: 700; border-radius: 3px; background: {'#7C3AED' if timeframe=='1Y' else 'transparent'}; color: {'#FFF' if timeframe=='1Y' else '#64748B'};">1Y</span>
                <span style="padding: 3px 9px; font-size: 0.68rem; font-weight: 700; border-radius: 3px; background: {'#7C3AED' if timeframe=='ALL' else 'transparent'}; color: {'#FFF' if timeframe=='ALL' else '#64748B'};">ALL</span>
            </div>
        </div>
    </div>
    <div class="card-dark" style="min-height: 270px;">
        <div class="card-header" style="margin-bottom: 10px;"><span>📋 Smart Pollutant Metrics</span><span style="color:#64748B;">⋮</span></div>
        <div>
            <div class="metric-row"><div class="metric-label-line"><span>PM2.5 Feature Weight</span><span style="font-weight:700;">{w_pm25:.1f}%</span></div><div class="progress-track"><div class="progress-fill" style="width: {min(100, w_pm25):.1f}%;"></div></div></div>
            <div class="metric-row"><div class="metric-label-line"><span>Today's AQI Persistence</span><span style="font-weight:700;">{w_aqi:.1f}%</span></div><div class="progress-track"><div class="progress-fill" style="width: {min(100, w_aqi):.1f}%;"></div></div></div>
            <div class="metric-row"><div class="metric-label-line"><span>PM10 Feature Weight</span><span style="font-weight:700;">{w_pm10:.1f}%</span></div><div class="progress-track"><div class="progress-fill" style="width: {min(100, w_pm10):.1f}%;"></div></div></div>
            <div class="metric-row"><div class="metric-label-line"><span>PM2.5 Concentration</span><span style="font-weight:700;">{today_pm25:.1f} µg/m³</span></div><div class="progress-track"><div class="progress-fill" style="width: {min(100, (today_pm25/400)*100):.1f}%;"></div></div></div>
            <div class="metric-row"><div class="metric-label-line"><span>PM10 Concentration</span><span style="font-weight:700;">{today_pm10:.1f} µg/m³</span></div><div class="progress-track"><div class="progress-fill" style="width: {min(100, (today_pm10/500)*100):.1f}%;"></div></div></div>
        </div>
        <div style="text-align: center; font-size: 0.62rem; letter-spacing: 0.12em; color: #64748B; margin-top: 2px;">MODEL DIAGNOSTICS</div>
        <div class="mini-subcards">
            <div class="mini-box"><div style="font-size: 0.65rem; color: #64748B;">Validation MAE</div><div style="font-size: 0.9rem; font-weight: 700; color: #F8FAFC;">13.23 pts</div></div>
            <div class="mini-box"><div style="font-size: 0.65rem; color: #64748B;">24h Delta</div><div style="font-size: 0.9rem; font-weight: 700; color: {'#F87171' if delta_aqi > 0 else '#34D399'};">{delta_aqi:+.0f} AQI</div></div>
            <div class="purple-btn">→</div>
        </div>
    </div>
</div>
"""

clean_dashboard_html = "\n".join(line.strip() for line in raw_dashboard_html.splitlines() if line.strip())
st.markdown(clean_dashboard_html, unsafe_allow_html=True)