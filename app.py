import streamlit as st
import pandas as pd
import joblib

# Load trained model and feature columns
model = joblib.load("insurance_cost_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.title("Medical Insurance Cost Prediction")

st.write("Enter the details below to estimate insurance cost.")

# User inputs
age = st.slider("Age", 18, 65, 30)

sex = st.selectbox("Sex", ["male", "female"])

bmi = st.number_input("BMI", 15.0, 50.0, 25.0)

children = st.slider("Number of Children", 0, 5, 0)

smoker = st.selectbox("Smoker", ["yes", "no"])

region = st.selectbox(
    "Region",
    ["northeast", "northwest", "southeast", "southwest"]
)

# Encoding inputs (same encoding used during training)
sex = 1 if sex == "male" else 0
smoker = 1 if smoker == "yes" else 0

region_dict = {
    "northeast": 0,
    "northwest": 1,
    "southeast": 2,
    "southwest": 3
}

region = region_dict[region]

# Create dataframe for prediction
input_data = pd.DataFrame(
    [[age, sex, bmi, children, smoker, region]],
    columns=feature_columns
)

# Prediction
if st.button("Predict Insurance Cost"):

    prediction = model.predict(input_data)[0]

    st.success(f"Estimated Insurance Cost: ${prediction:.2f}")