import streamlit as st
import numpy as np
import joblib

# Load the trained model, scaler, and PCA
model = joblib.load('fraud_detection_model.pkl')  # Replace with your actual model file
scaler = joblib.load('scaler.pkl')  # Replace with your actual scaler file
pca = joblib.load('pca.pkl')  # Replace with your actual PCA model file

# Streamlit UI for inputs
st.title("Credit Card Fraud Detection")

# Input fields for Time and Amount
time = st.number_input("Time (in seconds):", min_value=0.0, value=3500.0)
amount = st.number_input("Transaction Amount:", min_value=0.0, value=100.75)

# Collect inputs for V1 to V28
v1 = st.number_input("V1:", value=0.12)
v2 = st.number_input("V2:", value=-0.25)
v3 = st.number_input("V3:", value=0.55)
v4 = st.number_input("V4:", value=-0.34)
v5 = st.number_input("V5:", value=0.45)
v6 = st.number_input("V6:", value=0.23)
v7 = st.number_input("V7:", value=-0.1)
v8 = st.number_input("V8:", value=0.15)
v9 = st.number_input("V9:", value=0.5)
v10 = st.number_input("V10:", value=-0.33)
v11 = st.number_input("V11:", value=0.27)
v12 = st.number_input("V12:", value=0.8)
v13 = st.number_input("V13:", value=-0.75)
v14 = st.number_input("V14:", value=0.03)
v15 = st.number_input("V15:", value=0.22)
v16 = st.number_input("V16:", value=-0.18)
v17 = st.number_input("V17:", value=0.9)
v18 = st.number_input("V18:", value=-0.12)
v19 = st.number_input("V19:", value=0.3)
v20 = st.number_input("V20:", value=-0.5)
v21 = st.number_input("V21:", value=0.42)
v22 = st.number_input("V22:", value=-0.19)
v23 = st.number_input("V23:", value=0.05)
v24 = st.number_input("V24:", value=0.28)
v25 = st.number_input("V25:", value=-0.6)
v26 = st.number_input("V26:", value=0.17)
v27 = st.number_input("V27:", value=0.14)
v28 = st.number_input("V28:", value=-0.2)

# Button to trigger the prediction
if st.button("Detect Fraud"):
    # Create a numpy array of all input features
    input_data = np.array([time, amount, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28]).reshape(1, -1)

    # Apply scaling to the input data
    scaled_data = scaler.transform(input_data)

    # Apply PCA transformation (to get the V1 to V28 components)
    transformed_data = pca.transform(scaled_data)

    # Make a prediction with the trained model
    prediction = model.predict(transformed_data)

    # Output the result
    if prediction[0] == 1:
        st.error("Fraudulent Transaction Detected!")
    else:
        st.success("Legitimate Transaction.")
