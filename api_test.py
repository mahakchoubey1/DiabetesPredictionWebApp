

# 0 = not diabeteic
# 1 = diaeteic

import json
import requests

url = 'http://127.0.0.1:8000/diabetes_prediction'
f

input_data_for_model = {
    'Glucose': 116,
    'BloodPressure': 74,
    'Insulin':0,
    'BMI': 25.6,
    'DiabetesPedigreeFunction': 0.201,
    'Age': 30
}

response = requests.post(url, json=input_data_for_model)
print(response.json())
