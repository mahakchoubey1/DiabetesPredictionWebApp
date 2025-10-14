from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import numpy as np
from pyngrok import ngrok

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Input schema
class model_input(BaseModel):
    Glucose: int
    BloodPressure: int
    Insulin: int
    BMI: float
    DiabetesPedigreeFunction: float
    Age: int


# Load model + scaler
scaler, diabetes_model = pickle.load(open("diabetes_model.pkl", "rb"))


@app.post("/diabetes_prediction")
def diabetes_pred(input_parameters: model_input):
    input_list = [
        input_parameters.Glucose,
        input_parameters.BloodPressure,
        input_parameters.Insulin,
        input_parameters.BMI,
        input_parameters.DiabetesPedigreeFunction,
        input_parameters.Age
    ]
    input_array = np.array(input_list).reshape(1, -1)
    input_scaled = scaler.transform(input_array)
    prediction = diabetes_model.predict(input_scaled)

    return {"prediction": "not diabetic" if prediction[0] == 0 else "diabetic"}
from pyngrok import ngrok
import uvicorn

# Start ngrok tunnel
ngrok.set_auth_token("YOUR_NGROK_AUTH_TOKEN")  # Replace with your token
public_url = ngrok.connect(8000)
print("ngrok tunnel URL:", public_url)

# Start uvicorn server
uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
