import streamlit as st
import pandas as pd
import pickle

# Load model
model = pickle.load(open("house_price_model.pkl", "rb"))

st.title("California House Price Prediction")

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

if st.button("Predict"):

    bedroom_ratio = total_bedrooms / total_rooms if total_rooms else 0
    households_rooms = total_rooms / households if households else 0

    data = {
        "longitude": longitude,
        "latitude": latitude,
        "housing_median_age": housing_median_age,
        "total_rooms": total_rooms,
        "total_bedrooms": total_bedrooms,
        "population": population,
        "households": households,
        "median_income": median_income,
        "<1H OCEAN": 0,
        "INLAND": 0,
        "ISLAND": 0,
        "NEAR BAY": 0,
        "NEAR OCEAN": 0,
        "bedroom_ratio": bedroom_ratio,
        "households_rooms": households_rooms
    }

    data[ocean] = 1

    df = pd.DataFrame([data])

    prediction = model.predict(df)

    st.success(f"Predicted House Price: ${prediction[0]:,.2f}")