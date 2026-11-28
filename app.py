import streamlit as st
import pandas as pd
import joblib

# Load the saved model
loaded_package = joblib.load("fault_model.joblib")

model = loaded_package["model"]
features = loaded_package["features"]
threshold = loaded_package["threshold"]

# Page configuration
st.set_page_config(
    page_title="Network Fault Prediction",
    page_icon="📡",
    layout="centered"
)

st.title("📡 Mobile Network Fault Prediction")
st.write(
    "Enter the network site information to predict "
    "the probability of a fault next month."
)

st.subheader("1. Site Information")

# Categorical inputs
district = st.selectbox(
    "District",
    ["Rusizi", "Gasabo", "Huye", "Kigali", "Musanze",
     "Rubavu", "Rwamagana", "Other"]
)

technology = st.selectbox(
    "Technology",
    ["2G", "3G", "4G", "5G"]
)

vendor = st.selectbox(
    "Vendor",
    ["VendorA", "VendorB", "VendorC"]
)

backup_power = st.selectbox(
    "Backup Power",
    ["No backup", "Generator", "Battery"]
)

st.subheader("2. Numerical Features")

users = st.number_input(
    "Number of Users",
    min_value=0,
    max_value=100000,
    value=400,
    step=100
)

traffic_gb_day = st.number_input(
    "Daily Traffic (GB)",
    min_value=0.0,
    max_value=100000.0,
    value=25.0,
    step=10.0
)

avg_signal_dbm = st.number_input(
    "Average Signal Strength (dBm)",
    min_value=-150,
    max_value=0,
    value=-92
)

temperature_c = st.number_input(
    "Temperature (°C)",
    min_value=-20,
    max_value=60,
    value=30
)

power_outages_month = st.number_input(
    "Power Outages per Month",
    min_value=0,
    max_value=100,
    value=2
)

site_age_years = st.number_input(
    "Site Age (Years)",
    min_value=0,
    max_value=100,
    value=5
)

st.subheader("3. Fault Prediction")

if st.button("Predict Network Fault", type="primary"):

    # Collect input features
    site_data = pd.DataFrame([{
        "district": district,
        "technology": technology,
        "vendor": vendor,
        "backup_power": backup_power,
        "users": users,
        "traffic_gb_day": traffic_gb_day,
        "avg_signal_dbm": avg_signal_dbm,
        "temperature_c": temperature_c,
        "power_outages_month": power_outages_month,
        "site_age_years": site_age_years
    }])

    # Ensure correct feature order
    site_data = site_data[features]

    # Predict fault probability
    probability = model.predict_proba(site_data)[0][1]

    st.subheader("Prediction Result")

    st.metric(
        "Fault Probability",
        f"{probability * 100:.2f}%"
    )

    # Display action message
    if probability >= threshold:
        st.error(
            "FAULT RISK: This site is predicted to experience a fault. "
            "Schedule a maintenance inspection and check equipment, "
            "power supply, and network performance."
        )
    else:
        st.success(
            "LOWER FAULT RISK: This site is predicted not to experience "
            "a fault. Continue routine preventive maintenance and monitoring."
        )

    st.caption(
        f"Decision threshold: {threshold * 100:.0f}%"
    )
