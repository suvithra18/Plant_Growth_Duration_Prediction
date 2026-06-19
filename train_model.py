import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor


# =====================================
# Load Dataset
# =====================================

df = pd.read_csv("dataset/plant_growth_prediction.csv")

print("Dataset Loaded Successfully\n")

print(df.head())


# =====================================
# Handle Missing Values
# =====================================

# Numeric Columns
numeric_columns = df.select_dtypes(include=["int64", "float64"]).columns

for col in numeric_columns:
    df[col].fillna(df[col].median(), inplace=True)


# Categorical Columns
categorical_columns = df.select_dtypes(include=["object"]).columns

for col in categorical_columns:
    df[col].fillna(df[col].mode()[0], inplace=True)


# =====================================
# Encode Categorical Columns
# =====================================

label_encoders = {}

for col in categorical_columns:

    encoder = LabelEncoder()

    df[col] = encoder.fit_transform(df[col])

    label_encoders[col] = encoder


# =====================================
# Features and Target
# =====================================

X = df.drop("Growth_Days", axis=1)

y = df["Growth_Days"]


# =====================================
# Train Test Split
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# =====================================
# Train XGBoost Model
# =====================================

model = XGBRegressor(

    n_estimators=300,

    learning_rate=0.05,

    max_depth=6,

    subsample=0.8,

    colsample_bytree=0.8,

    objective="reg:squarederror",

    random_state=42
)

model.fit(X_train, y_train)

print("\nModel Training Completed Successfully")


# =====================================
# Prediction
# =====================================

predictions = model.predict(X_test)
new_data = [[
    2,      # Plant
    1,      # Soil
    30,     # Temperature
    70,     # Humidity
    120,    # Rainfall
    8,      # Sunlight
    55,     # Soil Moisture
    6.5,    # pH
    1,      # Fertilizer
    2,      # Water
    0       # Season
]]
days = model.predict(new_data)

print(days,"days")

# =====================================
# Save Test Data
# =====================================

joblib.dump(y_test, "models/y_test.pkl")

joblib.dump(predictions, "models/predictions.pkl")
# =====================================
# Evaluation
# =====================================

mae = mean_absolute_error(y_test, predictions)

mse = mean_squared_error(y_test, predictions)

rmse = mse ** 0.5

r2 = r2_score(y_test, predictions)


print("\n========== Model Performance ==========")

print(f"MAE  : {mae:.2f}")

print(f"MSE  : {mse:.2f}")

print(f"RMSE : {rmse:.2f}")

print(f"R2 Score : {r2:.4f}")

# =====================================
# Save Evaluation Metrics
# =====================================

metrics = {
    "MAE": mae,
    "MSE": mse,
    "RMSE": rmse,
    "R2": r2
}

joblib.dump(
    metrics,
    "models/model_metrics.pkl"
)


# =====================================
# Feature Importance
# =====================================

importance = pd.DataFrame({

    "Feature": X.columns,

    "Importance": model.feature_importances_

})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance\n")

print(importance)

# =====================================
# Save Feature Importance
# =====================================

joblib.dump(
    importance,
    "models/feature_importance.pkl"
)


# Plot

plt.figure(figsize=(10,6))

plt.barh(
    importance["Feature"],
    importance["Importance"]
)

plt.title("Feature Importance")

plt.xlabel("Importance Score")

plt.gca().invert_yaxis()

plt.tight_layout()

plt.show()


# =====================================
# Save Model
# =====================================

os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/plant_growth_model.pkl"
)

joblib.dump(
    label_encoders,
    "models/label_encoders.pkl"
)

print("\nModel Saved Successfully!")

print("Location : models/plant_growth_model.pkl")

print("Label Encoders Saved!")