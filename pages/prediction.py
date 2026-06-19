import streamlit as st
import pandas as pd
import joblib
from datetime import datetime, timedelta


def show_prediction():

    st.title("🌱 Plant Growth Prediction")

    st.write(
        "Enter the plant and environmental details to predict "
        "the estimated number of growth days."
    )

    # --------------------------------------------------------
    # Load Model
    # --------------------------------------------------------

    try:
        model = joblib.load("models/plant_growth_model.pkl")
        encoders = joblib.load("models/label_encoders.pkl")

    except Exception:
        st.error("Model files not found.")
        st.info("Run train_model.py first.")
        return

    st.divider()

    # --------------------------------------------------------
    # User Inputs
    # --------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        plant = st.selectbox(
            "🌱 Plant",
            list(encoders["Plant"].classes_)
        )

        soil = st.selectbox(
            "🌍 Soil Type",
            list(encoders["Soil_Type"].classes_)
        )

        fertilizer = st.selectbox(
            "🌾 Fertilizer",
            list(encoders["Fertilizer"].classes_)
        )

        season = st.selectbox(
            "🍂 Season",
            list(encoders["Season"].classes_)
        )

        temperature = st.number_input(
            "🌡 Temperature (°C)",
            0.0,
            60.0,
            28.0
        )

        humidity = st.slider(
            "💧 Humidity (%)",
            0,
            100,
            70
        )

    with col2:

        rainfall = st.number_input(
            "🌧 Rainfall (mm)",
            0.0,
            500.0,
            120.0
        )

        sunlight = st.slider(
            "☀ Sunlight Hours",
            0,
            15,
            8
        )

        soil_moisture = st.slider(
            "🪴 Soil Moisture (%)",
            0,
            100,
            55
        )

        soil_ph = st.number_input(
            "⚗ Soil pH",
            3.0,
            10.0,
            6.5
        )

        water = st.number_input(
            "🚿 Water Per Day (Litres)",
            0.0,
            20.0,
            2.0
        )

    st.divider()

    # --------------------------------------------------------
    # Predict
    # --------------------------------------------------------

    if st.button("🔍 Predict Growth Duration", use_container_width=True):

        # Save original values for history
        plant_name = plant
        soil_name = soil
        fertilizer_name = fertilizer
        season_name = season

        # Encode categorical values
        plant = encoders["Plant"].transform([plant])[0]
        soil = encoders["Soil_Type"].transform([soil])[0]
        fertilizer = encoders["Fertilizer"].transform([fertilizer])[0]
        season = encoders["Season"].transform([season])[0]

        input_df = pd.DataFrame({

            "Plant": [plant],
            "Soil_Type": [soil],
            "Temperature": [temperature],
            "Humidity": [humidity],
            "Rainfall": [rainfall],
            "Sunlight_Hours": [sunlight],
            "Soil_Moisture": [soil_moisture],
            "Soil_pH": [soil_ph],
            "Fertilizer": [fertilizer],
            "Water_Per_Day": [water],
            "Season": [season]

        })

        prediction = model.predict(input_df)[0]

        # ----------------------------------------------------
        # Store Prediction History
        # ----------------------------------------------------

        if "history" not in st.session_state:
            st.session_state.history = []

        st.session_state.history.append({

            "Plant": plant_name,
            "Soil Type": soil_name,
            "Season": season_name,
            "Temperature": temperature,
            "Humidity": humidity,
            "Rainfall": rainfall,
            "Growth Days": round(prediction, 2),
            "Predicted On": datetime.now().strftime("%d-%b-%Y %H:%M")

        })

        growth_days = round(prediction)

        harvest_date = datetime.today() + timedelta(days=growth_days)

        st.divider()

        st.success("✅ Prediction Completed Successfully!")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Estimated Growth",
            f"{growth_days} Days"
        )

        col2.metric(
            "Harvest Date",
            harvest_date.strftime("%d-%b-%Y")
        )

        col3.metric(
            "Model",
            "XGBoost"
        )

        st.info(
            f"""
🌱 **Estimated Growth Duration:** **{growth_days} days**

Based on the environmental conditions provided, your plant is expected to reach maturity in approximately **{growth_days} days**.
"""
        )

        # ----------------------------------------------------
        # Growth Status
        # ----------------------------------------------------

        if growth_days <= 40:

            st.success(
                "🚀 Fast-growing plant under favorable conditions."
            )

        elif growth_days <= 70:

            st.warning(
                "🌿 Average growth duration."
            )

        else:

            st.error(
                "🐢 Long growth duration. Consider improving environmental conditions."
            )

        # ----------------------------------------------------
        # Input Summary
        # ----------------------------------------------------

        with st.expander("📋 View Input Details"):

            st.dataframe(input_df)

        st.divider()

        # ----------------------------------------------------
        # Recommendations
        # ----------------------------------------------------

        st.subheader("💡 General Recommendations")

        st.markdown("""
- 💧 Maintain regular watering.
- ☀ Ensure sufficient sunlight.
- 🌿 Monitor soil moisture.
- 🌾 Apply fertilizer as recommended.
- 🪴 Check soil pH periodically.
- 🌡 Keep temperature within the optimal range.
""")

        # ----------------------------------------------------
        # Prediction History
        # ----------------------------------------------------

        if len(st.session_state.history) > 0:

            st.divider()

            st.subheader("📜 Prediction History")

            history_df = pd.DataFrame(st.session_state.history)

            st.dataframe(
                history_df,
                use_container_width=True
            )


if __name__ == "__main__":
    show_prediction()