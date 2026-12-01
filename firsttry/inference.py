import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from data import row_to_text

ZONE_NAMES = {
    0: "Зона 0",
    1: "Зона 1",
    2: "Зона 2",
}


class FirePredictor:
    def __init__(self, model_dir: str = "./fire_detection_model"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, sensor_data: dict) -> dict:
        dev_id = sensor_data["device_int"]
        if dev_id not in ZONE_NAMES:
            raise ValueError(f"Неизвестный ID устройства: {dev_id}. Допустимы: 0, 1, 2.")

        text = row_to_text(sensor_data)
        inputs = self.tokenizer(
            text, return_tensors="pt", padding="max_length", truncation=True, max_length=64
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().tolist()

        fire_prob = float(probs[1])
        fire_detected = fire_prob >= 0.5

        if fire_prob >= 0.8:
            alert_level = "CRITICAL_FIRE"
        elif fire_prob >= 0.5:
            alert_level = "FIRE_WARNING"
        else:
            alert_level = "NORMAL"

        return {
            "fire_detected": fire_detected,
            "fire_probability": round(fire_prob, 4),
            "alert_level": alert_level,
            "location": ZONE_NAMES[dev_id],
        }


if __name__ == "__main__":
    predictor = FirePredictor("./fire_detection_model")

    # Проверяем показания со всех 3 зон
    readings = [
        {"device_int": 0, "temp": 29.8, "humidity": 44.0, "co": 0.0135, "lpg": 0.0155, "smoke": 0.0430, "light": 1, "motion": 0, "hour": 15},
        {"device_int": 1, "temp": 25.5, "humidity": 58.0, "co": 0.0044, "lpg": 0.0066, "smoke": 0.0175, "light": 0, "motion": 0, "hour": 15},
        {"device_int": 2, "temp": 22.3, "humidity": 51.0, "co": 0.0054, "lpg": 0.0081, "smoke": 0.0219, "light": 1, "motion": 1, "hour": 15},
    ]

    for row in readings:
        res = predictor.predict(row)
        print(f"{res['location']}: пожар={res['fire_detected']} | вероятность={res['fire_probability']} | статус={res['alert_level']}")
