import streamlit as st
import pandas as pd
import numpy as np
import joblib

model = joblib.load("Wine_Quality_Prediction.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.set_page_config(page_title="Wine Prediction App", layout="centered")

st.title("🏆 Wine Quality App")
st.write(
    "Predict the quality of wine"
)

st.sidebar.header("🧮 Input Wine Features")

Alcohol = st.sidebar.slider("Alcohol", 0.0, 20.0, 8.0)

free_sulfur_dioxide = st.sidebar.slider("Free Sulfur Dioxide", 0.0, 80.0, 35.0)

total_sulfur_dioxide = st.sidebar.slider("Total Sulfur Dioxide", 0.0, 80.0, 300.0)

density = st.sidebar.slider("Density", 0.0, 0.9, 1.0)

pH = st.sidebar.slider("pH", 0.0, 0.9, 1.0)


fixed_acidity = st.sidebar.number_input(
    "Fixed Acidity", 
    min_value=2.0, 
    max_value=30.0, 
    value=7.0, 
    step=0.1
)

volatile_acidity = st.sidebar.number_input(
    "Volatile Acidity", 
    min_value=0.0, 
    max_value=2.0, 
    value=0.5, 
    step=0.1
)

citric_acid = st.sidebar.number_input(
    "Citric Acid", 
    min_value=0.0, 
    max_value=1.0, 
    value=0.3, 
    step=0.1
)

chlorides = st.sidebar.number_input(
    "Chlorides", 
    min_value=0.00, 
    max_value=1.00, 
    value=0.3, 
    step=0.01
)

residual_sugar = st.sidebar.number_input(
    "Residual Sugar", 
    min_value=0.0, 
    max_value=16.0, 
    value=2.3, 
    step=0.1
)

sulphates= st.sidebar.number_input(

    "Sulphates", 
    min_value=0.0, 
    max_value=3.0, 
    value=2.3, 
    step=0.1
)

input_data = pd.DataFrame(
    {
        "fixed acidity": [fixed_acidity],
        "volatile acidity": [volatile_acidity],
        "citric acid": [citric_acid],
        "residual sugar": [residual_sugar],
        "chlorides": [chlorides],
        "free sulfur dioxide": [free_sulfur_dioxide],
        "total sulfur dioxide": [total_sulfur_dioxide],
        "density": [density],
        "pH": [pH],
        "sulphates": [sulphates],

        "alcohol": [Alcohol],   
    
    }
)


scaled_features = scaler.transform(input_data)


if st.button("Predict Wine Quality"):
    
    prediction = model.predict(scaled_features)[0]
    probabilities = model.predict_proba(scaled_features)[0]

    
    predicted_class_index = list(model.classes_).index(prediction)
    confidence = probabilities[predicted_class_index]


    st.success(f"🍷 Predicted Wine Quality: {prediction} (Confidence: {confidence:.2%})")

