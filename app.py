import streamlit as st
import pandas as pd
from joblib import load

# ---------------------------------------------------
# Page settings
# ---------------------------------------------------
st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="centered"
)

st.title("🚢 Titanic Survival Prediction")
st.write("Enter passenger details below to predict whether the passenger survived.")

# ---------------------------------------------------
# Load saved model project
# ---------------------------------------------------
@st.cache_resource
def load_project():
    project = load("titanic_model.joblib")
    return project["model"], project["scaler"], project["columns"]

try:
    model, scaler, model_columns = load_project()
except FileNotFoundError:
    st.error(
        "titanic_model.joblib was not found. "
        "Keep titanic_model.joblib in the same folder as app.py."
    )
    st.stop()

# ---------------------------------------------------
# User inputs
# ---------------------------------------------------
pclass = st.selectbox(
    "Passenger Class",
    options=[1, 2, 3],
    format_func=lambda x: f"{x} Class"
)

sex = st.radio(
    "Sex",
    options=["Female", "Male"],
    horizontal=True
)

age = st.number_input(
    "Age",
    min_value=0.0,
    max_value=100.0,
    value=30.0,
    step=1.0
)

sibsp = st.number_input(
    "Number of Siblings / Spouses aboard",
    min_value=0,
    max_value=10,
    value=0,
    step=1
)

parch = st.number_input(
    "Number of Parents / Children aboard",
    min_value=0,
    max_value=10,
    value=0,
    step=1
)

fare = st.number_input(
    "Fare",
    min_value=0.0,
    value=30.0,
    step=1.0
)

embarked = st.selectbox(
    "Port of Embarkation",
    options=["C", "Q", "S"],
    format_func=lambda x: {
        "C": "Cherbourg (C)",
        "Q": "Queenstown (Q)",
        "S": "Southampton (S)"
    }[x]
)

deck = st.selectbox(
    "Deck",
    options=["A", "B", "C", "D", "E", "F", "G", "T", "U"],
    index=8,
    format_func=lambda x: "Unknown (U)" if x == "U" else f"Deck {x}"
)

# ---------------------------------------------------
# Predict
# ---------------------------------------------------
if st.button("Predict Survival", type="primary"):

    # Same feature engineering used in the notebook
    family_size = sibsp + parch + 1
    is_alone = 1 if family_size == 1 else 0
    fare_per_person = fare / family_size

    # Same LabelEncoder behavior used in the notebook:
    # sex: female=0, male=1
    sex_encoded = 0 if sex == "Female" else 1

    # Titanic deck values encoded alphabetically by LabelEncoder
    deck_classes = ["A", "B", "C", "D", "E", "F", "G", "T", "U"]
    deck_encoded = deck_classes.index(deck)

    # Build one row using the same columns created during training
    passenger = {
        "pclass": pclass,
        "sex": sex_encoded,
        "age": age,
        "sibsp": sibsp,
        "parch": parch,
        "fare": fare,
        "deck": deck_encoded,
        "family_size": family_size,
        "is_alone": is_alone,
        "fare_per_person": fare_per_person,
        "embarked_Q": 1 if embarked == "Q" else 0,
        "embarked_S": 1 if embarked == "S" else 0
    }

    input_df = pd.DataFrame([passenger])

    # Make columns exactly match training columns
    input_df = input_df.reindex(columns=model_columns, fill_value=0)

    # Apply same scaler used during training
    input_scaled = scaler.transform(input_df)

    # Prediction
    prediction = model.predict(input_scaled)[0]

    st.divider()

    if prediction == 1:
        st.success("✅ Prediction: Passenger Survived")
    else:
        st.error("❌ Prediction: Passenger Did Not Survive")

    # Show probability when supported by the model
    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_scaled)[0][1]
        st.metric("Survival Probability", f"{probability * 100:.2f}%")

    with st.expander("See processed input"):
        st.dataframe(input_df, use_container_width=True)
