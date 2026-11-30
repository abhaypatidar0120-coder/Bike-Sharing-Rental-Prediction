# ==========================================
# BIKE SHARING RENTAL PREDICTION DASHBOARD
# ==========================================

import streamlit as st
import pandas as pd
import joblib
import calendar

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Bike Sharing Analytics",
    page_icon="🚲",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================


st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.block-container {
    padding-top: 2rem;
}
div[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    box-shadow: 0px 2px 8px rgba(0,0,0,0.08);
}
div[data-testid="stMetric"] [data-testid="stMetricValue"],
div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
    color: black !important;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD DATA AND MODEL
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv("Bike_Sharing_Cleaned.csv")

@st.cache_resource
def load_model():
    return joblib.load("bike_sharing_model.pkl")

df = load_data()

artifacts = load_model()
model = artifacts["model"]
feature_columns = artifacts["feature_columns"]

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🚲 Bike Sharing")
st.sidebar.write("Rental Analytics System")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Prediction", "Model Comparison", "About Project"]
)

# ==========================================
# DASHBOARD SECTION
# ==========================================

if page == "Dashboard":

    st.title("🚲 Bike Sharing Analytics Dashboard")
    st.write("Explore bike rental demand and usage patterns.")

    # KPI calculations
    total_rentals = df["cnt"].sum()
    average_rentals = df["cnt"].mean()
    casual_users = df["casual"].sum()
    registered_users = df["registered"].sum()

    # KPI cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Rentals", f"{total_rentals:,.0f}")
    col2.metric("Average Rentals", f"{average_rentals:,.0f}")
    col3.metric("Casual Users", f"{casual_users:,.0f}")
    col4.metric("Registered Users", f"{registered_users:,.0f}")

    st.divider()

    # Hourly rental analysis
    st.subheader("⏰ Hourly Rental Analysis")

    hourly_data = df.groupby("hr")["cnt"].mean()

    st.bar_chart(hourly_data)

    # Monthly and weekday analysis
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📅 Monthly Rentals")

        monthly_data = df.groupby("month")["cnt"].mean()
        monthly_data.index = [
            calendar.month_name[int(m)]
            for m in monthly_data.index
        ]

        st.bar_chart(monthly_data)

    with col2:
        st.subheader("📆 Weekday Rentals")

        weekday_names = [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ]

        weekday_data = df.groupby("dayofweek")["cnt"].mean()
        weekday_data.index = [
            weekday_names[int(d)]
            for d in weekday_data.index
        ]

        st.bar_chart(weekday_data)

    st.divider()

    # Season and weather analysis
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🌤️ Seasonal Rental Analysis")

        season_data = df.groupby("season")["cnt"].mean()
        st.bar_chart(season_data)

    with col2:
        st.subheader("🌧️ Weather Rental Analysis")

        weather_data = df.groupby("weathersit")["cnt"].mean()
        st.bar_chart(weather_data)

    st.divider()

    # User type comparison
    st.subheader("👥 User Type Analysis")

    user_data = pd.DataFrame({
        "Users": [
            casual_users,
            registered_users
        ]
    }, index=["Casual Users", "Registered Users"])

    st.bar_chart(user_data)

# ==========================================
# PREDICTION SECTION
# ==========================================

elif page == "Prediction":

    st.title("🔮 Bike Rental Prediction")
    st.write("Enter the details to predict hourly bike rental demand.")

    with st.form("prediction_form"):

        st.subheader("Weather and Time Information")

        col1, col2 = st.columns(2)

        with col1:
            hour = st.number_input(
                "Hour (0-23)", 0, 23, 17
            )

            temp = st.number_input(
                "Temperature", 0.0, 1.0, 0.5
            )

            atemp = st.number_input(
                "Feels Like Temperature", 0.0, 1.0, 0.5
            )

        with col2:
            hum = st.number_input(
                "Humidity", 0.0, 1.0, 0.5
            )

            windspeed = st.number_input(
                "Windspeed", 0.0, 1.0, 0.2
            )

            season = st.selectbox(
                "Season",
                ["fall", "springer", "summer", "winter"]
            )

        st.subheader("Date and Other Information")

        date = st.date_input(
            "Select Date",
            value=pd.Timestamp("2012-01-01"),
            min_value=pd.Timestamp("2011-01-01"),
            max_value=pd.Timestamp("2012-12-31")
        )

        col1, col2 = st.columns(2)

        with col1:
            holiday = st.selectbox(
                "Holiday", ["No", "Yes"]
            )

            workingday = st.selectbox(
                "Working Day", ["No work", "Working Day"]
            )

        with col2:
            weather = st.selectbox(
                "Weather",
                ["Clear", "Mist", "Light Snow", "Heavy Rain"]
            )

        submit = st.form_submit_button(
            "🚀 Predict Bike Rentals",
            use_container_width=True
        )

    # Generate prediction
    if submit:

        year = date.year
        month = date.month
        day = date.day

        dayofweek = date.weekday()
        is_weekend = int(dayofweek in [5, 6])

        # Determine time period
        if 5 <= hour <= 11:
            time_period = "Morning"
        elif 12 <= hour <= 16:
            time_period = "Afternoon"
        elif 17 <= hour <= 20:
            time_period = "Evening"
        else:
            time_period = "Night"

        # Prepare model input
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

            "workingday_Working Day": int(
                workingday == "Working Day"
            ),

            "weathersit_Heavy Rain": int(
                weather == "Heavy Rain"
            ),

            "weathersit_Light Snow": int(
                weather == "Light Snow"
            ),

            "weathersit_Mist": int(
                weather == "Mist"
            ),

            "time_period_Evening": int(
                time_period == "Evening"
            ),

            "time_period_Morning": int(
                time_period == "Morning"
            ),

            "time_period_Night": int(
                time_period == "Night"
            )
        }])

        # Match training feature order
        input_data = input_data[feature_columns]

        # Predict
        prediction = model.predict(input_data)[0]

        st.divider()

        st.success("Prediction Generated Successfully!")

        st.markdown(
    f"""
    <div style="
        background-color: white;
        padding: 18px;
        border-radius: 12px;
        box-shadow: 0px 2px 8px rgba(0,0,0,0.08);
    ">
        <p style="color: #333333; font-size: 16px;">
            Predicted Bike Rentals
        </p>
        <h1 style="color: black; margin: 0;">
            {max(0, round(prediction))} Bikes
        </h1>
    </div>
    """,
    unsafe_allow_html=True
)
        st.info(
            f"Selected Date: {date.strftime('%d %B %Y')} | "
            f"Time: {hour}:00 | "
            f"Period: {time_period}"
        )
# ==========================================
# MODEL COMPARISON SECTION
# ==========================================

elif page == "Model Comparison":

    st.title("📊 Model Performance Comparison")

    st.write(
        "Compare the performance of different Machine Learning models."
    )

    model_data = pd.DataFrame({
        "Model": [
            "Linear Regression",
            "Decision Tree",
            "Random Forest",
            "Gradient Boosting",
            "Tuned Random Forest"
        ],
        "MAE": [117.33, 58.19, 49.04, 70.41, 47.99],
        "RMSE": [159.80, 91.73, 74.21, 104.51, 73.22],
        "R² Score": [0.4747, 0.8269, 0.8867, 0.7753, 0.8897]
    })

    st.subheader("Model Performance Table")

    st.dataframe(
        model_data,
        use_container_width=True,
        hide_index=True
    )
        st.divider()

    # MAE Comparison
    st.subheader("📉 MAE Comparison")
    st.caption("Lower MAE indicates better performance.")

    mae_data = model_data.set_index("Model")[["MAE"]]
    st.bar_chart(mae_data)

    st.divider()

    # RMSE Comparison
    st.subheader("📉 RMSE Comparison")
    st.caption("Lower RMSE indicates better performance.")

    rmse_data = model_data.set_index("Model")[["RMSE"]]
    st.bar_chart(rmse_data)

    st.divider()

    # R2 Score Comparison
    st.subheader("📈 R² Score Comparison")
    st.caption("Higher R² Score indicates better performance.")

    r2_data = model_data.set_index("Model")[["R² Score"]]
    st.bar_chart(r2_data)
    st.divider()

    # Best Model Selection
    st.subheader("🏆 Best Performing Model")

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", "47.99")
    col2.metric("RMSE", "73.22")
    col3.metric("R² Score", "88.97%")

    st.success(
        "Tuned Random Forest is the best-performing model."
    )

    st.subheader("Why Tuned Random Forest?")

    st.write("""
    - It has the lowest MAE (47.99) among all tested models.
    - It has the lowest RMSE (73.22).
    - It has the highest R² Score (88.97%).
    - Hyperparameter tuning improved its performance.
    - It provides the best overall prediction performance among the tested models.
    """)
# ==========================================
# ABOUT PROJECT SECTION
# ==========================================

elif page == "About Project":

    st.title("📊 About Our Project")

    st.write("""
    **Bike Sharing Rental Prediction** is a Machine Learning
    project designed to predict hourly bike rental demand.

    The project uses historical bike-sharing data and
    weather-related information to estimate rental demand.
    """)


    st.subheader("📌 Technologies Used")

    st.write("""
    - Python
    - Pandas and NumPy
    - Matplotlib and Seaborn
    - Scikit-learn
    - Streamlit
    - Machine Learning
    """)

    st.caption(
        "Bike Sharing Rental Prediction | Machine Learning Project"
    )
