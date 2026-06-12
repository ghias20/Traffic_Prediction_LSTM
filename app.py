import streamlit as st
import numpy as np
import pickle

from tensorflow.keras.models import load_model

# Load Model
model = load_model("traffic_lstm.keras")

# Load Scaler
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

st.set_page_config(
    page_title="Traffic Prediction",
    page_icon="🚦"
)

st.title("🚦 Traffic Volume Prediction using LSTM")

st.write(
    "Enter traffic volume of the last 24 hours."
)

inputs = []

for i in range(24):
    value = st.number_input(
        f"Hour {i+1}",
        min_value=0,
        max_value=10000,
        value=5000
    )

    inputs.append(value)

if st.button("Predict Traffic"):

    data = np.array(inputs).reshape(-1,1)

    scaled = scaler.transform(data)

    X = scaled.reshape(1,24,1)

    prediction = model.predict(X)

    predicted_volume = scaler.inverse_transform(
        prediction
    )[0][0]

    st.subheader(
        f"Predicted Traffic Volume: {int(predicted_volume)}"
    )

    if predicted_volume < 2000:
        st.success("🟢 LOW TRAFFIC")

    elif predicted_volume < 5000:
        st.warning("🟡 MEDIUM TRAFFIC")

    else:
        st.error("🔴 HIGH TRAFFIC")