import streamlit as st
import pandas as pd
import joblib

# Load trained ML model
artifacts = joblib.load("bike_sharing_model.pkl")
model = artifacts["model"]
feature_columns = artifacts["feature_columns"]

# Application heading
st.title("🚲 Bike Sharing Rental Prediction")
st.write("Predict hourly bike rental demand using Machine Learning.")

# Input form
with st.form("bike_prediction"):

    # Numerical inputs
    hour = st.slider("Hour", 0, 23, 17)
    temp = st.slider("Temperature", 0.0, 1.0, 0.5)
    atemp = st.slider("Feels Like Temperature", 0.0, 1.0, 0.5)
    hum = st.slider("Humidity", 0.0, 1.0, 0.5)
    windspeed = st.slider("Windspeed", 0.0, 1.0, 0.2)

    # Categorical inputs
    season = st.selectbox("Season", ["fall", "springer", "summer", "winter"])
    holiday = st.selectbox("Holiday", ["No", "Yes"])
    workingday = st.selectbox("Working Day", ["No work", "Working Day"])
    weather = st.selectbox("Weather", ["Clear", "Mist", "Light Snow", "Heavy Rain"])

    # Date inputs
    year = st.selectbox("Year", [2011, 2012])
    month = st.selectbox("Month", range(1, 13))
    day = st.selectbox("Day", range(1, 32))

    # Prediction button
    submit = st.form_submit_button("Predict Bike Rentals")

# Generate prediction
if submit:

    # Extract date features
    date = pd.Timestamp(year=year, month=month, day=day)
    dayofweek = date.dayofweek
    is_weekend = int(dayofweek in [5, 6])

    # Create time period
    if 5 <= hour <= 11:
        time_period = "Morning"
    elif 12 <= hour <= 16:
        time_period = "Afternoon"
    elif 17 <= hour <= 20:
        time_period = "Evening"
    else:
        time_period = "Night"

    # Prepare input features
    input_data = pd.DataFrame([{
        "hr": hour,
        "temp": temp,
        "atemp": atemp,
        "hum": hum,
        "windspeed": windspeed,
        "year": year,
        "month": month,
        "day": day,
        "dayofweek": dayofweek,
        "is_weekend": is_weekend,
        "season_springer": int(season == "springer"),
        "season_summer": int(season == "summer"),
        "season_winter": int(season == "winter"),
        "holiday_Yes": int(holiday == "Yes"),
        "workingday_Working Day": int(workingday == "Working Day"),
        "weathersit_Heavy Rain": int(weather == "Heavy Rain"),
        "weathersit_Light Snow": int(weather == "Light Snow"),
        "weathersit_Mist": int(weather == "Mist"),
        "time_period_Evening": int(time_period == "Evening"),
        "time_period_Morning": int(time_period == "Morning"),
        "time_period_Night": int(time_period == "Night")
    }])

    # Match training feature order
    input_data = input_data[feature_columns]

    # Predict bike rentals
    prediction = model.predict(input_data)[0]

    # Display result
    st.success(f"Predicted Bike Rentals: {max(0, round(prediction))} bikes")