
from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import pandas as pd

# Create FastAPI application
app = FastAPI(
    title="Student Performance Prediction API",
    description="Predict student final scores using Machine Learning",
    version="1.0.0"
)

# Load trained ML model
model = joblib.load("models/student_model.pkl")


# Input data validation
class StudentData(BaseModel):
    study_hours: float = Field(ge=0)
    attendance: float = Field(ge=0, le=100)
    previous_score: float = Field(ge=0, le=100)
    sleep_hours: float = Field(ge=0)
    assignments_completed: int = Field(ge=0)


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Student Performance Prediction API is running",
        "status": "success"
    }


# Prediction endpoint
@app.post("/predict")
def predict(data: StudentData):

    input_data = pd.DataFrame([{
        "study_hours": data.study_hours,
        "attendance": data.attendance,
        "previous_score": data.previous_score,
        "sleep_hours": data.sleep_hours,
        "assignments_completed": data.assignments_completed
    }])

    prediction = model.predict(input_data)[0]

    return {
        "predicted_final_score": round(float(prediction), 2),
        "status": "success"
    }
