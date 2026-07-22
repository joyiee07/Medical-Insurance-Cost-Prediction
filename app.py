import streamlit as st
import joblib
import numpy as np

# Page Configuration
st.set_page_config(
    page_title="Medical Insurance Cost Prediction",
    layout="centered"
)

# Load Model
model = joblib.load("insurance_model.pkl")

# Title
st.title("🏥 Medical Insurance Cost Prediction System")

st.write(
    "This machine learning application predicts a person's "
    "medical insurance cost using a Random Forest Regression model."
)

st.header("Enter Patient Information")

# -----------------------
# User Inputs
# -----------------------

age = st.slider(
    "Age",
    18,
    100,
    30
)

sex_option = st.selectbox(
    "Sex",
    ["Female", "Male"]
)

sex = {
    "Female": 0,
    "Male": 1
}[sex_option]

bmi = st.number_input(
    "Body Mass Index (BMI)",
    min_value=10.0,
    max_value=60.0,
    value=25.0,
    step=0.1
)

children = st.number_input(
    "Number of Children",
    min_value=0,
    max_value=10,
    value=0
)

smoker_option = st.selectbox(
    "Smoker",
    ["No", "Yes"]
)

smoker = {
    "No": 0,
    "Yes": 1
}[smoker_option]

region_option = st.selectbox(
    "Region",
    [
        "Northeast",
        "Northwest",
        "Southeast",
        "Southwest"
    ]
)

region = {
    "Northeast": 0,
    "Northwest": 1,
    "Southeast": 2,
    "Southwest": 3
}[region_option]

# -----------------------
# Prediction
# -----------------------

if st.button("Predict Insurance Cost"):

    input_data = np.array([[
        age,
        sex,
        bmi,
        children,
        smoker,
        region
    ]])

    prediction = model.predict(input_data)

    st.success(
        f"💰 Estimated Medical Insurance Cost: ${prediction[0]:,.2f}"
    )

# Footer
st.write("---")
st.write("Artificial Intelligence 5.0")
st.write("Regression using Random Forest Regressor")