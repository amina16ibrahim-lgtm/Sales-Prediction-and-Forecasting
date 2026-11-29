
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load trained model
model = joblib.load("sales_prediction_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Sales Prediction System",
    page_icon="📊",
    layout="wide"
)

# App title
st.title("📊 Sales Prediction and Forecasting System")

st.write("""
This application uses Machine Learning to predict monthly sales
based on historical sales information.
""")

st.divider()

st.subheader("Enter Prediction Details")

# Input fields
col1, col2 = st.columns(2)

with col1:
    year = st.number_input(
        "Year",
        min_value=2014,
        max_value=2035,
        value=2018
    )

    month = st.selectbox(
        "Month",
        list(range(1, 13)),
        index=0
    )

    lag_1 = st.number_input(
        "Previous Month Sales",
        min_value=0.0,
        value=83829.32
    )

with col2:
    lag_2 = st.number_input(
        "Sales Two Months Ago",
        min_value=0.0,
        value=118447.83
    )

    lag_3 = st.number_input(
        "Sales Three Months Ago",
        min_value=0.0,
        value=77776.92
    )

    rolling_mean = st.number_input(
        "Three-Month Rolling Average",
        min_value=0.0,
        value=93351.36
    )

# Prediction button
if st.button("Predict Sales", type="primary"):

    input_data = pd.DataFrame([{
        "Year": year,
        "Month": month,
        "Lag_1": lag_1,
        "Lag_2": lag_2,
        "Lag_3": lag_3,
        "Rolling_Mean_3": rolling_mean
    }])

    prediction = model.predict(input_data)[0]

    st.divider()

    st.subheader("Predicted Monthly Sales")

    st.metric(
        label="Predicted Sales",
        value=f"{prediction:,.2f}"
    )

    if prediction < 0:
        st.warning("The model produced a negative sales prediction. Review your inputs.")
    else:
        st.success("Sales prediction generated successfully!")
