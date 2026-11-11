import streamlit as st
import pandas as pd
import joblib
import warnings

# Hide minor scikit-learn version warnings
warnings.filterwarnings("ignore", category=UserWarning)

# 1. Page Configuration
st.set_page_config(page_title="Multan AQI Predictor", page_icon="🌫️", layout="centered")
st.title("🌫️ Multan AQI Prediction System")
st.markdown("### Offline Machine Learning Inference Dashboard")
st.divider()

# 2. Load the Offline Model
@st.cache_resource
def load_model():
    return joblib.load('models/rf_aqi_model.joblib')

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file not found. Please ensure 'rf_aqi_model.joblib' is in the 'models' folder.")
    st.stop()

# 3. Sidebar: Interactive Sliders for Live Demo
st.sidebar.header("📡 Live Sensor Data Input")
st.sidebar.markdown("Adjust today's metrics to see how the model reacts.")
today_aqi = st.sidebar.slider("Today's AQI", min_value=0.0, max_value=500.0, value=160.0, step=1.0)
today_pm25 = st.sidebar.slider("PM2.5 Level (µg/m³)", min_value=0.0, max_value=300.0, value=65.5, step=0.5)
today_pm10 = st.sidebar.slider("PM10 Level (µg/m³)", min_value=0.0, max_value=400.0, value=90.2, step=0.5)

# 4. Prepare Data & Predict
input_data = pd.DataFrame({
    'aqi': [today_aqi],
    'pm25': [today_pm25],
    'pm10': [today_pm10]
})
prediction = model.predict(input_data)[0]

# 5. Dashboard Layout: Prediction & Explainability
col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🔮 Tomorrow's Forecast")
    st.metric(label="Predicted AQI", value=f"{prediction:.0f}")
    
    # Dynamic Color Coding
    if prediction <= 50:
        st.success("Status: **Good** 🟢")
    elif prediction <= 100:
        st.info("Status: **Moderate** 🟡")
    elif prediction <= 150:
        st.warning("Status: **Unhealthy for Sensitive Groups** 🟠")
    elif prediction <= 200:
        st.error("Status: **Unhealthy** 🔴")
    else:
        st.error("Status: **Hazardous** 🟪")

with col2:
    st.markdown("### 🧠 AI Explainability")
    st.markdown("Which factor is driving this prediction?")
    
    # Extract Feature Importances from the Random Forest
    importances = model.feature_importances_
    importance_df = pd.DataFrame({
        'Weight %': [x * 100 for x in importances]
    }, index=['Today\'s AQI', 'PM2.5', 'PM10'])
    
    # Render a clean bar chart
    st.bar_chart(importance_df, color="#ff4b4b")

st.divider()
st.caption("Built for the Data Science Semester Project | Department of Computer Science")