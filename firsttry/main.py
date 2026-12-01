from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from inference import FirePredictor

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = FirePredictor("./fire_detection_model")

class SensorData(BaseModel):
    device_int: int
    temp: float
    humidity: float
    co: float
    lpg: float
    smoke: float
    light: int
    motion: int
    hour: int

@app.get("/devices")
async def get_devices():
    return [
        {
            "mac": "00:0f:00:70:91:0a",
            "zone": "Зона 0 (Серверная)",
            "data": {"device_int": 0, "temp": 29.8, "humidity": 44.0, "co": 0.0135, "lpg": 0.0155, "smoke": 0.0430, "light": 1, "motion": 0, "hour": 15}
        },
        {
            "mac": "1c:bf:ce:15:ec:4d",
            "zone": "Зона 1 (Склад)",
            "data": {"device_int": 1, "temp": 25.5, "humidity": 58.0, "co": 0.0044, "lpg": 0.0066, "smoke": 0.0175, "light": 0, "motion": 0, "hour": 15}
        },
        {
            "mac": "b8:27:eb:bf:9d:51",
            "zone": "Зона 2 (Цех №2)",
            "data": {"device_int": 2, "temp": 22.3, "humidity": 51.0, "co": 0.0054, "lpg": 0.0081, "smoke": 0.0219, "light": 1, "motion": 1, "hour": 15}
        },
    ]

@app.post("/predict")
async def predict(data: SensorData):
    return predictor.predict(data.model_dump())
