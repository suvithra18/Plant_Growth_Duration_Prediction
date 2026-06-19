import streamlit as st
import pandas as pd
import plotly.express as px


def show_analytics():

    st.title("📊 Plant Growth Analytics Dashboard")

    st.write(
        "Explore the dataset through interactive charts and gain insights "
        "into the factors affecting plant growth."
    )

    st.divider()

    # -------------------------------------------------
    # Load Dataset
    # -------------------------------------------------

    try:
        df = pd.read_csv("dataset/plant_growth_prediction.csv")

    except Exception:

        st.error("Dataset not found.")

        return

    # -------------------------------------------------
    # Dataset Overview
    # -------------------------------------------------

    st.header("📋 Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.dataframe(df.head(), use_container_width=True)

    st.divider()

    # -------------------------------------------------
    # Summary Statistics
    # -------------------------------------------------

    st.header("📈 Statistical Summary")

    st.dataframe(df.describe(), use_container_width=True)

    st.divider()

    # -------------------------------------------------
    # Growth Days Distribution
    # -------------------------------------------------

    st.header("🌱 Growth Days Distribution")

    fig = px.histogram(
        df,
        x="Growth_Days",
        nbins=20,
        title="Distribution of Growth Days"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # -------------------------------------------------
    # Plant Count
    # -------------------------------------------------

    st.header("🌿 Plant Distribution")

    fig = px.bar(
        df["Plant"].value_counts().reset_index(),
        x="Plant",
        y="count",
        labels={
            "Plant": "Plant",
            "count": "Count"
        },
        title="Number of Records per Plant"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # -------------------------------------------------
    # Average Growth Days
    # -------------------------------------------------

    st.header("🌼 Average Growth Days by Plant")

    avg_growth = (
        df.groupby("Plant")["Growth_Days"]
        .mean()
        .reset_index()
    )

    fig = px.bar(
        avg_growth,
        x="Plant",
        y="Growth_Days",
        color="Growth_Days",
        title="Average Growth Days"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # -------------------------------------------------
    # Temperature vs Growth
    # -------------------------------------------------

    st.header("🌡 Temperature vs Growth Days")

    fig = px.scatter(
        df,
        x="Temperature",
        y="Growth_Days",
        color="Plant",
        size="Growth_Days",
        hover_data=["Season"],
        title="Temperature Impact"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # -------------------------------------------------
    # Humidity vs Growth
    # -------------------------------------------------

    st.header("💧 Humidity vs Growth Days")

    fig = px.scatter(
        df,
        x="Humidity",
        y="Growth_Days",
        color="Plant",
        title="Humidity Impact"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # -------------------------------------------------
    # Rainfall
    # -------------------------------------------------

    st.header("🌧 Rainfall Analysis")

    fig = px.box(
        df,
        x="Plant",
        y="Rainfall",
        color="Plant",
        title="Rainfall Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # -------------------------------------------------
    # Sunlight
    # -------------------------------------------------

    st.header("☀ Sunlight Hours")

    fig = px.box(
        df,
        x="Plant",
        y="Sunlight_Hours",
        color="Plant",
        title="Sunlight Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # -------------------------------------------------
    # Soil Moisture
    # -------------------------------------------------

    st.header("🪴 Soil Moisture")

    fig = px.violin(
        df,
        x="Plant",
        y="Soil_Moisture",
        color="Plant",
        box=True
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # -------------------------------------------------
    # pH Distribution
    # -------------------------------------------------

    st.header("⚗ Soil pH")

    fig = px.histogram(
        df,
        x="Soil_pH",
        color="Plant",
        nbins=20
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # -------------------------------------------------
    # Correlation Heatmap
    # -------------------------------------------------

    st.header("🔥 Correlation Heatmap")

    numeric_df = df.select_dtypes(include="number")

    corr = numeric_df.corr()

    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="Viridis",
        title="Feature Correlation"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # -------------------------------------------------
    # Feature Selection
    # -------------------------------------------------

    st.header("📊 Compare Any Two Features")

    numeric_columns = numeric_df.columns.tolist()

    col1, col2 = st.columns(2)

    with col1:
        x_axis = st.selectbox("Select X-Axis", numeric_columns)

    with col2:
        y_axis = st.selectbox(
            "Select Y-Axis",
            numeric_columns,
            index=len(numeric_columns) - 1
        )

    fig = px.scatter(
        df,
        x=x_axis,
        y=y_axis,
        color="Plant",
        hover_name="Plant",
        title=f"{x_axis} vs {y_axis}"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # -------------------------------------------------
    # Download Dataset
    # -------------------------------------------------

    st.header("📥 Download Dataset")

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download CSV",
        data=csv,
        file_name="plant_growth.csv",
        mime="text/csv"
    )


if __name__ == "__main__":
    show_analytics()