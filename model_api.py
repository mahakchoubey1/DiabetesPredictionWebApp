from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import json
import numpy as np

app=FastAPI()
class model_input(BaseModel):

    Glucose :int
    BloodPressure:int
    Insulin:int
    BMI:float
    DiabetesPedigreeFunction:float
    Age:int




#loading saved model


# Load both scaler and model
scaler, diabetes_model = pickle.load(open("diabetes_model.pkl", "rb"))

print(type(diabetes_model))


@app.post('/diabetes_prediction')

def diabetes_pred(input_parameters:model_input):
    input_data=input_parameters.json()
    input_dictionary = json.loads(input_data)

    Glucose = input_dictionary['Glucose']
    BloodPressure=input_dictionary['BloodPressure']
    Insulin=input_dictionary['Insulin']
    BMI=input_dictionary['BMI']
    DiabetesPedigreeFunction= input_dictionary['DiabetesPedigreeFunction']
    Age= input_dictionary['Age']


    #passing value to the model for prediction

    '''input_list = [Glucose,BloodPressure,Insulin,BMI,DiabetesPedigreeFunction,Age]

    prediction = diabetes_model.predict([input_list])'''#   ([input_list])alternate of reshape(1,-1)

    # Prepare input
    input_list = [Glucose, BloodPressure, Insulin, BMI, DiabetesPedigreeFunction, Age]
    input_array = np.array(input_list).reshape(1, -1)

    # Scale before prediction
    input_scaled = scaler.transform(input_array)
    prediction = diabetes_model.predict(input_scaled)
    # 0 = not diabeteic
    # 1 = diaeteic
    if prediction[0] == 0:
        return "The person is **not diabetic**"
    else:
        return "The person **is diabetic**"




