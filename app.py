import streamlit as st
import numpy as np
import pickle

# Load model
with open('models/knn_model.pkl', 'rb') as file:
    model = pickle.load(file)

# Load scaler
with open('models/scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

# Title
st.title("House Price Prediction using KNN Regressor")

st.write("Enter house details below:")

# Input fields
MedInc = st.number_input("Median Income", min_value=0.0)
HouseAge = st.number_input("House Age", min_value=0.0)
AveRooms = st.number_input("Average Rooms", min_value=0.0)
AveBedrms = st.number_input("Average Bedrooms", min_value=0.0)
Population = st.number_input("Population", min_value=0.0)
AveOccup = st.number_input("Average Occupancy", min_value=0.0)
Latitude = st.number_input("Latitude")
Longitude = st.number_input("Longitude")

# Prediction button
if st.button("Predict House Price"):

    # Input array
    input_data = np.array([[
        MedInc,
        HouseAge,
        AveRooms,
        AveBedrms,
        Population,
        AveOccup,
        Latitude,
        Longitude
    ]])

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)

    # Display output
    st.success(f"Predicted House Price: ${prediction[0] * 100000:.2f}")