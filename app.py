"""
Streamlit app - Airline Passenger Satisfaction Predictor
Run:  streamlit run app.py      (first run `python train_model.py` to create models/best_model.pkl)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Airline Satisfaction Predictor", page_icon="✈️", layout="wide")
st.title("✈️ Airline Passenger Satisfaction Prediction")
st.write("Enter passenger details and service ratings to predict whether the passenger is satisfied.")

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "best_model.pkl"
INFO_PATH = BASE / "models" / "model_info.json"

# Same column names as the Kaggle dataset (note: 'Checkin service' has no hyphen)
RATING_COLS = ['Inflight wifi service', 'Departure/Arrival time convenient', 'Ease of Online booking',
               'Gate location', 'Food and drink', 'Online boarding', 'Seat comfort',
               'Inflight entertainment', 'On-board service', 'Leg room service', 'Baggage handling',
               'Checkin service', 'Inflight service', 'Cleanliness']


def add_features(data):
    """Must match add_features() in train_model.py (row-wise engineered features)."""
    out = data.copy()
    out["Avg_Service_Rating"] = out[RATING_COLS].replace(0, np.nan).mean(axis=1)   # 0 = not applicable
    out["Delay_Diff"] = out["Arrival Delay in Minutes"] - out["Departure Delay in Minutes"]
    return out


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH), json.loads(INFO_PATH.read_text())


if not MODEL_PATH.exists() or not INFO_PATH.exists():
    st.warning("Model not found. Put train.csv and test.csv in the Dataset folder and run:  python train_model.py")
    st.stop()

try:
    model, info = load_model()
except Exception as e:                                   # e.g. scikit-learn version mismatch
    st.error("Could not load the saved model (probably a scikit-learn version difference). "
             "Run `python train_model.py` once to re-create it.")
    st.exception(e)
    st.stop()


def get_input():
    d = {}
    c1, c2, c3 = st.columns(3)
    with c1:
        d["Gender"] = st.selectbox("Gender", ["Female", "Male"])
        d["Customer Type"] = st.selectbox("Customer Type", ["Loyal Customer", "disloyal Customer"])
        d["Age"] = st.slider("Age", 7, 85, 30)
        d["Type of Travel"] = st.selectbox("Type of Travel", ["Business travel", "Personal Travel"])
        d["Class"] = st.selectbox("Class", ["Business", "Eco", "Eco Plus"])
        d["Flight Distance"] = st.number_input("Flight Distance (miles)", 0, 10000, 1000)
    with c2:
        d["Inflight wifi service"] = st.slider("Inflight WiFi service", 0, 5, 3)
        d["Departure/Arrival time convenient"] = st.slider("Departure/Arrival time convenience", 0, 5, 3)
        d["Ease of Online booking"] = st.slider("Ease of online booking", 0, 5, 3)
        d["Gate location"] = st.slider("Gate location", 0, 5, 3)
        d["Food and drink"] = st.slider("Food and drink", 0, 5, 3)
        d["Online boarding"] = st.slider("Online boarding", 0, 5, 3)
        st.caption("Rating 0 = not applicable, 1 = very poor ... 5 = excellent")
    with c3:
        d["Seat comfort"] = st.slider("Seat comfort", 0, 5, 3)
        d["Inflight entertainment"] = st.slider("Inflight entertainment", 0, 5, 3)
        d["On-board service"] = st.slider("On-board service", 0, 5, 3)
        d["Leg room service"] = st.slider("Leg room service", 0, 5, 3)
        d["Baggage handling"] = st.slider("Baggage handling", 0, 5, 3)
        d["Checkin service"] = st.slider("Check-in service", 0, 5, 3)      # key = dataset column name
        d["Inflight service"] = st.slider("Inflight service", 0, 5, 3)
        d["Cleanliness"] = st.slider("Cleanliness", 0, 5, 3)
    c4, c5 = st.columns(2)
    d["Departure Delay in Minutes"] = c4.number_input("Departure delay (minutes)", 0, 10000, 0)
    d["Arrival Delay in Minutes"] = c5.number_input("Arrival delay (minutes)", 0, 10000, 0)
    return d


with st.form("prediction_form"):
    passenger = get_input()
    submitted = st.form_submit_button("Predict Satisfaction")

if submitted:
    row = pd.DataFrame([passenger])[info["feature_columns"]]          # exact training columns/order
    row = add_features(row)                                           # engineered features
    proba = float(model.predict_proba(row)[0, 1])                     # P(satisfied)
    st.subheader("Prediction Result")
    if proba >= 0.5:
        st.success(f"Predicted passenger status: SATISFIED 😊  (probability {proba:.1%})")
    else:
        st.error(f"Predicted passenger status: NEUTRAL OR DISSATISFIED 😕  (probability of satisfied: {proba:.1%})")
    st.progress(proba)
    m = info.get("test_metrics", {})
    st.caption(f"Model: {info['best_model']}"
               + (f" | test accuracy {m.get('Accuracy', 0):.1%}, F1 {m.get('F1-Score', 0):.3f}, "
                  f"ROC-AUC {m.get('ROC-AUC', 0):.3f}" if m else "")
               + ". A prediction is an estimate based on learned patterns, not a guarantee.")
