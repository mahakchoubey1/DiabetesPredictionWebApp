
#!pip install pydantic requests pypi-json uvicorn pyngrok nest-asyncio

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import json
import requests
import uvicorn
import nest_asyncio
from pyngrok import ngrok # to create prxoxy urls

!ngrok authtoken 343In03ZnfEmOG7cfLMdzNzCV19_3JRuNxNBMmTdppmjm94xW

app=FastAPI()

origins = ['*']
# this is important when integrating with ui reactjs or any other
#CROSS ORIGIN REWSOURCE SHARING
#allow all the domains to accesss our model
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class model_input(BaseModel):

    Glucose :int
    BloodPressure:int
    Insulin:int
    BMI:float
    DiabetesPedigreeFunction:float
    Age:int

#loading saved model


# Load both scaler and model
scaler, diabetes_model = pickle.load(open("/content/drive/MyDrive/DiabetesPredictionsystem/diabetes_model.pkl", "rb"))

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

#ngrok
nest_asyncio.apply()
ngrok_tunnel= ngrok.connect(8000)
print("public URL",ngrok_tunnel.public_url)
uvicorn.run(app,host="0.0.0.0",port=8000)

