from unittest.mock import patch
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_get_devices():
    """Проверка получения списка из 3 устройств."""
    response = client.get("/devices")
    assert response.status_code == 200
    devices = response.json()
    assert isinstance(devices, list)
    assert len(devices) == 3

    for dev in devices:
        assert {"mac", "zone", "data"}.issubset(dev.keys())
        assert dev["data"]["device_int"] in (0, 1, 2)


def test_predict_normal():
    """Проверка штатного состояния (без пожара)."""
    payload = {
        "device_int": 1,
        "temp": 22.0,
        "humidity": 55.0,
        "co": 0.0040,
        "lpg": 0.0060,
        "smoke": 0.0150,
        "light": 1,
        "motion": 0,
        "hour": 14,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert data["fire_detected"] is False
    assert data["alert_level"] == "NORMAL"
    assert data["location"] == "Зона 1"
    assert 0.0 <= data["fire_probability"] < 0.5


def test_predict_fire():
    """Проверка срабатывания тревоги при критических показаниях."""
    payload = {
        "device_int": 0,
        "temp": 45.0,
        "humidity": 20.0,
        "co": 0.0500,
        "lpg": 0.0600,
        "smoke": 0.1500,
        "light": 1,
        "motion": 1,
        "hour": 15,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert data["fire_detected"] is True
    assert data["alert_level"] in ("FIRE_WARNING", "CRITICAL_FIRE")
    assert data["location"] == "Зона 0"
    assert 0.5 <= data["fire_probability"] <= 1.0


def test_predict_unknown_device():
    """Проверка обработки несуществующего ID устройства (должен падать с ValueError или 400/500)."""
    payload = {
        "device_int": 99,
        "temp": 22.0,
        "humidity": 55.0,
        "co": 0.0040,
        "lpg": 0.0060,
        "smoke": 0.0150,
        "light": 1,
        "motion": 0,
        "hour": 14,
    }
    try:
        response = client.post("/predict", json=payload)
        assert response.status_code >= 400
    except ValueError as e:
        assert "Неизвестный ID устройства" in str(e)


def test_predict_validation_error():
    """Проверка валидации Pydantic при передаче некорректных данных."""
    response = client.post("/predict", json={"device_int": 0, "temp": "invalid"})
    assert response.status_code == 422
