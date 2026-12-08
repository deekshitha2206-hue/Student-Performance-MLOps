from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "success"


def test_predict():
    response = client.post(
        "/predict",
        json={
            "study_hours": 5,
            "attendance": 80,
            "previous_score": 60,
            "sleep_hours": 8,
            "assignments_completed": 7
        }
    )

    assert response.status_code == 200
    assert response.json()["status"] == "success"
    assert "predicted_final_score" in response.json()


def test_invalid_attendance():
    response = client.post(
        "/predict",
        json={
            "study_hours": 5,
            "attendance": 120,
            "previous_score": 60,
            "sleep_hours": 8,
            "assignments_completed": 7
        }
    )

    assert response.status_code == 422