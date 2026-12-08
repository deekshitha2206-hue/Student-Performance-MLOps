# Student Performance Prediction – End-to-End MLOps

## Project Overview
This project predicts students' final scores using Machine Learning based on study hours, attendance, previous scores, sleep hours, and completed assignments.

The project demonstrates an end-to-end MLOps workflow using MLflow, FastAPI, and Python.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- MLflow
- FastAPI
- Uvicorn
- Joblib
- Git and GitHub

## Project Structure
```text
Student-Performance-MLOps/
├── data/
│   └── student_data.csv
├── models/
│   └── student_model.pkl
├── src/
│   └── train.py
├── app.py
├── .gitignore
└── README.md
```

## Model Training
- Algorithm: Linear Regression
- Dataset: Student Performance Dataset
- Model evaluation:
  - MAE: 0.7968
  - MSE: 0.7878
  - R2 Score: 0.9876

MLflow is used to track experiments, parameters, and evaluation metrics.

## Run the Project

### 1. Install dependencies
```bash
pip install pandas numpy scikit-learn mlflow fastapi uvicorn joblib
```

### 2. Train the model
```bash
python src/train.py
```

### 3. Start the API
```bash
python -m uvicorn app:app --reload
```

### 4. Open Swagger UI
Visit: http://127.0.0.1:8000/docs

## API Endpoint

**POST /predict**

Example request:
```json
{
  "study_hours": 5,
  "attendance": 80,
  "previous_score": 60,
  "sleep_hours": 8,
  "assignments_completed": 7
}
```

Example response:
```json
{
  "predicted_final_score": 65.88,
  "status": "success"
}
```

## Author
Student Performance Prediction – AI Engineer Workshop Week 8 Project
