from fastapi.testclient import TestClient
from main import app 

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_positive():
    response = client.post("/predict", json={"text": "Все гуд"})
    assert response.status_code == 200
    data = response.json()
    assert data["sentiment"] == "Позитив"
    assert 0 <= data["confidence"] <= 1


def test_predict_empty_error():
    response = client.post("/predict", json={"text": ""})
    assert response.status_code == 400
