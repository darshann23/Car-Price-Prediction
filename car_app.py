# car_app.py

import streamlit as st
import pickle
import numpy as np

# Load model
model = pickle.load(open("car_model.pkl", "rb"))

st.title("Car Price Prediction System")

st.write("Enter car details:")

# Inputs
year = st.number_input("Manufacturing Year", min_value=2000, max_value=2025, value=2018)
present_price = st.number_input("Present Price (Lakhs)", min_value=0.0, value=5.0)
kms = st.number_input("Kilometers Driven", min_value=0, value=20000)
fuel = st.selectbox("Fuel Type", [0,1], format_func=lambda x: "Petrol" if x==0 else "Diesel")
owner = st.selectbox("Number of Owners", [0,1,2,3])

# Predict
if st.button("Predict Car Price"):

    input_data = np.array([[year, present_price, kms, fuel, owner]])

    prediction = model.predict(input_data)

    st.success(f"Estimated Selling Price: {prediction[0]:.2f} Lakhs")