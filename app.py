import streamlit as st
import pickle
import numpy as np

# -----------------------------
# Load Model
# -----------------------------
with open("mental_health_model.pkl", "rb") as file:
    model = pickle.load(file)

st.set_page_config(
    page_title="Mental Health Treatment Prediction",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Mental Health Treatment Prediction")
st.write("Predict whether a person may require mental health treatment using Machine Learning.")

st.markdown("---")

# -----------------------------
# User Inputs
# -----------------------------

age = st.selectbox(
    "Age Group",
    ["Young", "Adult", "Middle", "Senior"]
)

gender = st.selectbox(
    "Gender",
    ["Female", "Male", "Other"]
)

family_history = st.selectbox(
    "Family History of Mental Illness",
    ["No", "Yes"]
)

work_interfere = st.selectbox(
    "Work Interference",
    ["Don't know", "Never", "Often", "Rarely", "Sometimes"]
)

benefits = st.selectbox(
    "Company Provides Mental Health Benefits",
    ["Don't know", "No", "Yes"]
)

seek_help = st.selectbox(
    "Company Encourages Seeking Help",
    ["Don't know", "No", "Yes"]
)

# -----------------------------
# Encoding Dictionaries
# -----------------------------

age_map = {
    "Adult": 0,
    "Middle": 1,
    "Senior": 2,
    "Young": 3
}

gender_map = {
    "Female": 0,
    "Male": 1,
    "Other": 2
}

family_map = {
    "No": 0,
    "Yes": 1
}

work_map = {
    "Don't know": 0,
    "Never": 1,
    "Often": 2,
    "Rarely": 3,
    "Sometimes": 4
}

benefits_map = {
    "Don't know": 0,
    "No": 1,
    "Yes": 2
}

seek_map = {
    "Don't know": 0,
    "No": 1,
    "Yes": 2
}

# -----------------------------
# Prediction
# -----------------------------

if st.button("Predict"):

    features = np.array([[
        age_map[age],
        gender_map[gender],
        family_map[family_history],
        work_map[work_interfere],
        benefits_map[benefits],
        seek_map[seek_help]
    ]])

    prediction = model.predict(features)

    st.markdown("---")

    if prediction[0] == 1:
        st.error("⚠️ Prediction: Mental Health Treatment Recommended")
    else:
        st.success("✅ Prediction: Mental Health Treatment Not Required")

    st.info("Model Accuracy: 80.95%")