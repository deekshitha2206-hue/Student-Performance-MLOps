# Student Performance Prediction – End-to-End MLOps

## Project Overview

This project predicts students' final scores using Machine Learning based on study hours, attendance, previous scores, sleep hours, and completed assignments.

The project demonstrates an end-to-end MLOps workflow using Python, MLflow, FastAPI, and Docker.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- MLflow
- FastAPI
- Uvicorn
- Joblib
- Pytest
- Docker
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
├── tests/
│   └── test_app.py
├── app.py
├── Dockerfile
├── requirements.txt
├── .gitignore
└── README.md
```

## Model Training

- Algorithm: Linear Regression
- Dataset: Student Performance Dataset
- Model Evaluation:
  - MAE: 0.7968
  - MSE: 0.7878
  - R2 Score: 0.9876

MLflow is used to track experiments, parameters, and evaluation metrics.

## Run the Project Locally

### 1. Install dependencies

```bash
pip install -r requirements.txt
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

http://127.0.0.1:8000/docs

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

## Docker Deployment

### Build Docker Image

```bash
docker build -t student-performance-api .
```

### Run Docker Container

```bash
docker run -d --name student-performance-container -p 8000:8000 student-performance-api
```

### Verify Container

```bash
docker ps
```

API: http://localhost:8000/

Swagger UI: http://localhost:8000/docs

## Run Unit Tests

```bash
python -m pytest tests/test_app.py -v
```

## Author

Developed as an end-to-end Machine Learning and MLOps portfolio project.