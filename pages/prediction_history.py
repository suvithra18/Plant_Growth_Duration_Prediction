import streamlit as st
import pandas as pd

st.title("📝 Prediction History")

# Initialize history
if "history" not in st.session_state:
    st.session_state.history = []

# Check if history exists
if len(st.session_state.history) == 0:
    st.info("No prediction history available.")
    st.stop()

# Convert to DataFrame
history = pd.DataFrame(st.session_state.history)

# ==========================
# Summary
# ==========================
st.subheader("📊 Summary")

col1, col2 = st.columns(2)

col1.metric("Total Predictions", len(history))

if "Predicted Growth Days" in history.columns:
    avg_prediction = history["Predicted Growth Days"].mean()
    col2.metric("Average Growth Days", f"{avg_prediction:.1f}")
else:
    col2.metric("Average Growth Days", "-")

st.divider()

# ==========================
# Prediction Records
# ==========================
st.subheader("📋 Prediction Records")

st.dataframe(
    history,
    use_container_width=True,
    hide_index=True
)

# ==========================
# Download
# ==========================
csv = history.to_csv(index=False).encode("utf-8")

st.download_button(
    "⬇ Download History",
    data=csv,
    file_name="prediction_history.csv",
    mime="text/csv",
    use_container_width=True
)

# ==========================
# Clear History
# ==========================
if st.button(
    "🗑 Clear History",
    use_container_width=True,
    type="secondary"
):
    st.session_state.history = []
    st.success("Prediction history cleared successfully.")
    st.rerun()