import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ---------------- UI ----------------
st.set_page_config(page_title="House Price Prediction", layout="centered")

st.title("🏡 California House Price Prediction App")
st.write("Machine Learning model to predict house prices based on user inputs.")

# ---------------- Load model + features ----------------
@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    features = joblib.load("features.pkl")
    return model, features

model, features = load_model()

# ---------------- Inputs ----------------
longitude = st.number_input("Longitude")
latitude = st.number_input("Latitude")
housing_median_age = st.number_input("Housing Median Age")
total_rooms = st.number_input("Total Rooms")
total_bedrooms = st.number_input("Total Bedrooms")
population = st.number_input("Population")
households = st.number_input("Households")
median_income = st.number_input("Median Income")

ocean = st.selectbox(
    "Ocean Proximity",
    ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]
)

# ---------------- Prediction ----------------
if st.button("Predict Price"):

    # Feature engineering
    bedroom_ratio = total_bedrooms / total_rooms if total_rooms else 0
    rooms_per_household = total_rooms / households if households else 0

    # Base data
    data = {
        "longitude": longitude,
        "latitude": latitude,
        "housing_median_age": housing_median_age,
        "total_rooms": total_rooms,
        "total_bedrooms": total_bedrooms,
        "population": population,
        "households": households,
        "median_income": median_income,
        "bedroom_ratio": bedroom_ratio,
        "rooms_per_household": rooms_per_household,
        "<1H OCEAN": 0,
        "INLAND": 0,
        "ISLAND": 0,
        "NEAR BAY": 0,
        "NEAR OCEAN": 0
    }

    # One-hot encoding
    data[ocean] = 1

    # Convert to DataFrame
    df = pd.DataFrame([data])

    # 🔥 CRITICAL FIX: match training features exactly
    df = df.reindex(columns=features, fill_value=0)

    # Prediction
    prediction = model.predict(df)

    st.success(f"🏠 Predicted House Price: ${prediction[0]:,.2f}")

# ---------------- About ----------------
st.subheader("📌 About This Project")
st.write("""
- ML Model: Regression / Random Forest
- Dataset: California Housing Dataset
- Features: Location, income, rooms, population
- Output: House price prediction
""")