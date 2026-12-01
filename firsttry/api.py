from contextlib import contextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from inference import IoTMotionPredictor

predictor: IoTMotionPredictor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    predictor = IoTMotionPredictor("./my_iot_model")
    yield


app = FastAPI(lifespan=lifespan)