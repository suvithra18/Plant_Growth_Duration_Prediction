import streamlit as st
import pandas as pd


def show_dataset():

    st.title("📂 Plant Growth Dataset")

    st.write(
        "Explore the dataset used to train the XGBoost Regression model."
    )

    st.divider()

    # ---------------------------------------------------
    # Load Dataset
    # ---------------------------------------------------

    try:
        df = pd.read_csv("dataset/plant_growth_prediction.csv")

    except Exception:

        st.error("Dataset not found.")

        return

    # ---------------------------------------------------
    # Dataset Information
    # ---------------------------------------------------

    st.header("📋 Dataset Information")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Rows", df.shape[0])

    col2.metric("Columns", df.shape[1])

    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    col4.metric("Duplicate Rows", int(df.duplicated().sum()))

    st.divider()

    # ---------------------------------------------------
    # Preview Dataset
    # ---------------------------------------------------

    st.header("👀 Dataset Preview")

    rows = st.slider(
        "Number of rows",
        5,
        min(100, len(df)),
        10
    )

    st.dataframe(
        df.head(rows),
        use_container_width=True
    )

    st.divider()

    # ---------------------------------------------------
    # Search by Plant
    # ---------------------------------------------------

    st.header("🌱 Filter by Plant")

    if "Plant" in df.columns:

        plants = sorted(df["Plant"].unique())

        selected = st.selectbox(
            "Select Plant",
            ["All"] + plants
        )

        if selected != "All":

            filtered = df[df["Plant"] == selected]

            st.dataframe(
                filtered,
                use_container_width=True
            )

        else:

            st.dataframe(
                df,
                use_container_width=True
            )

    st.divider()

    # ---------------------------------------------------
    # Data Types
    # ---------------------------------------------------

    st.header("🔤 Data Types")

    datatype_df = pd.DataFrame({

        "Column": df.columns,

        "Data Type": df.dtypes.astype(str)

    })

    st.dataframe(
        datatype_df,
        use_container_width=True
    )

    st.divider()

    # ---------------------------------------------------
    # Missing Values
    # ---------------------------------------------------

    st.header("❌ Missing Values")

    missing = pd.DataFrame({

        "Column": df.columns,

        "Missing Values": df.isnull().sum()

    })

    st.dataframe(
        missing,
        use_container_width=True
    )

    st.divider()

    # ---------------------------------------------------
    # Summary Statistics
    # ---------------------------------------------------

    st.header("📊 Statistical Summary")

    st.dataframe(
        df.describe(include="all"),
        use_container_width=True
    )

    st.divider()

    # ---------------------------------------------------
    # Column Information
    # ---------------------------------------------------

    st.header("📑 Column Descriptions")

    descriptions = pd.DataFrame({

        "Column": [

            "Plant",
            "Soil_Type",
            "Temperature",
            "Humidity",
            "Rainfall",
            "Sunlight_Hours",
            "Soil_Moisture",
            "Soil_pH",
            "Fertilizer",
            "Water_Per_Day",
            "Season",
            "Growth_Days"

        ],

        "Description": [

            "Plant Name",

            "Type of Soil",

            "Average Temperature (°C)",

            "Humidity (%)",

            "Rainfall (mm)",

            "Daily Sunlight Hours",

            "Soil Moisture (%)",

            "Soil pH Level",

            "Fertilizer Type",

            "Water Given Per Day (Litres)",

            "Growing Season",

            "Target Variable (Days Required for Growth)"

        ]

    })

    st.dataframe(
        descriptions,
        use_container_width=True
    )

    st.divider()

    # ---------------------------------------------------
    # Download Dataset
    # ---------------------------------------------------

    st.header("📥 Download Dataset")

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(

        label="Download Dataset",

        data=csv,

        file_name="plant_growth.csv",

        mime="text/csv"

    )

    st.divider()

    st.success("Dataset loaded successfully.")


if __name__ == "__main__":
    show_dataset()