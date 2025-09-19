
import streamlit as st
import numpy as np
import pickle

# Load the scaler and model
with open("diabetes_model.pkl", "rb") as f:
    scaler, classifier = pickle.load(f)

# Prediction function
def diabetes_prediction(input_data):
    # Convert input data to numpy
    input_data_as_numpy_array = np.asarray(input_data, dtype=float)
    input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)

    # Standardize input
    std_data = scaler.transform(input_data_reshaped)

    # Predict
    prediction = classifier.predict(std_data)

    if prediction[0] == 0:
        return "The person is NOT diabetic"
    else:
        return "The person IS diabetic"

# Main app
def main():
    st.title("🩺 Diabetes Prediction Web App")

    # User inputs
    Pregnancies = st.number_input("Pregnancies", min_value=0, step=1)
    Glucose = st.number_input("Glucose Level", min_value=0.0)
    BloodPressure = st.number_input("Blood Pressure", min_value=0.0)
    SkinThickness = st.number_input("Skin Thickness", min_value=0.0)
    Insulin = st.number_input("Insulin Level", min_value=0.0)
    BMI = st.number_input("BMI", min_value=0.0, format="%.1f")
    DiabetesPedigreeFunction = st.number_input("Diabetes Pedigree Function", min_value=0.0, format="%.3f")
    Age = st.number_input("Age", min_value=0, step=1)

    # Prediction
    if st.button("Diabetes Test Result"):
        diagnosis = diabetes_prediction(
            [Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age]
        )
        st.success(diagnosis)

if __name__ == "__main__":
    main()




