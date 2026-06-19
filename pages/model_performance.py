import os
import joblib
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Model Performance", page_icon="📈")

st.title("📈 Model Performance")

required_files = [
    "models/model_metrics.pkl",
    "models/feature_importance.pkl",
    "models/y_test.pkl",
    "models/predictions.pkl"
]

missing_files = [f for f in required_files if not os.path.exists(f)]

if missing_files:
    st.warning("⚠️ Model performance data not found.")
    st.write("Missing files:")
    for file in missing_files:
        st.write(f"- {file}")
    st.info("Please train the model first by running train_model.py.")
    st.stop()

# Load files
metrics = joblib.load("models/model_metrics.pkl")
importance = joblib.load("models/feature_importance.pkl")
y_test = joblib.load("models/y_test.pkl")
predictions = joblib.load("models/predictions.pkl")

# -----------------------------
# Evaluation Metrics
# -----------------------------
st.subheader("📊 Evaluation Metrics")

col1, col2, col3, col4 = st.columns(4)

col1.metric("MAE", f"{metrics['MAE']:.2f}")
col2.metric("MSE", f"{metrics['MSE']:.2f}")
col3.metric("RMSE", f"{metrics['RMSE']:.2f}")
col4.metric("R² Score", f"{metrics['R2']:.3f}")

st.divider()

# -----------------------------
# Feature Importance
# -----------------------------
st.subheader("🌿 Feature Importance")

fig, ax = plt.subplots(figsize=(8, 5))

ax.barh(
    importance["Feature"],
    importance["Importance"]
)

ax.invert_yaxis()
ax.set_xlabel("Importance Score")
ax.set_ylabel("Features")

st.pyplot(fig)

st.divider()

# -----------------------------
# Actual vs Predicted
# -----------------------------
st.subheader("🎯 Actual vs Predicted")

fig, ax = plt.subplots(figsize=(6, 6))

ax.scatter(
    y_test,
    predictions,
    alpha=0.7
)

min_val = min(min(y_test), min(predictions))
max_val = max(max(y_test), max(predictions))

ax.plot(
    [min_val, max_val],
    [min_val, max_val],
    "--"
)

ax.set_xlabel("Actual Growth Days")
ax.set_ylabel("Predicted Growth Days")
ax.set_title("Actual vs Predicted")

st.pyplot(fig)

st.success("✅ Model performance loaded successfully.")