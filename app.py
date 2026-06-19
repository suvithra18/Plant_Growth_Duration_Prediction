import streamlit as st

# -------------------------------------------------------
# Page Configuration
# -------------------------------------------------------

st.set_page_config(
    page_title="🌱 Plant Growth Prediction System",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------------------------------
# Initialize Session State
# -------------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

# -------------------------------------------------------
# Home Page
# -------------------------------------------------------

st.title("🌱 Plant Growth Duration Prediction System")

st.markdown("""
Predict the **number of days required for a plant to reach maturity**
using **Machine Learning (XGBoost Regression)**.

This application helps farmers, gardeners, agricultural researchers,
and home growers estimate plant growth duration based on environmental
and cultivation conditions.
""")

st.divider()

st.header("📌 Project Overview")

st.info("""
Plant growth depends on multiple environmental and cultivation factors:

- 🌡 Temperature
- 💧 Humidity
- 🌧 Rainfall
- 🌍 Soil Type
- ☀ Sunlight Hours
- 🪴 Soil Moisture
- 🌾 Fertilizer
- 🚿 Water Per Day

The trained XGBoost Regression model predicts the expected growth duration
from these inputs.
""")

st.divider()

st.header("🎯 Features")

col1, col2 = st.columns(2)

with col1:
    st.success("""
✅ Plant Growth Prediction

✅ Prediction History

✅ Growth Analytics

✅ Download Prediction History
""")

with col2:
    st.success("""
✅ XGBoost Regression

✅ Interactive Dashboard

✅ User-Friendly Interface

✅ Real-Time Prediction
""")

st.divider()

st.header("⚙️ Machine Learning Workflow")

st.code("""
Dataset
   ↓
Data Cleaning
   ↓
Preprocessing
   ↓
Label Encoding
   ↓
Train/Test Split
   ↓
XGBoost Regression
   ↓
Model Evaluation
   ↓
Prediction
""")

st.divider()

st.header("📂 Application Pages")

st.markdown("""
Use the **left sidebar** to navigate between pages:

🏠 Home

🌱 Prediction

📊 Analytics

📝 Prediction History

ℹ️ About
""")

st.divider()

st.header("🚀 Future Enhancements")

st.markdown("""
- 🌦 Live Weather API
- 📍 Location-based Prediction
- 🌱 Fertilizer Recommendation
- 💧 Irrigation Recommendation
- 🦠 Plant Disease Detection
- 📈 Growth Trend Analysis
- 📄 PDF Report Generation
""")

st.divider()

col1, col2, col3 = st.columns(3)

col1.metric("Algorithm", "XGBoost")
col2.metric("Problem", "Regression")
col3.metric("Prediction", "Growth Days")

st.divider()

st.caption("Developed using Python • Streamlit • Scikit-Learn • XGBoost")