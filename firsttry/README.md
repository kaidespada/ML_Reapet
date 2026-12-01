# IoT Fire Detection System (ML + FastAPI + Web Dashboard)

## Структура проекта (`firsttry/`)
* `data.py` - очистка данных телеметрии (`iot_telemetry_data.csv`), генерация признаков и разметка таргета.
* `model.py` - дообучение предобученной модели `google/bert_uncased_L-2_H-128_A-2` через Hugging Face `Trainer`.
* `inference.py` - класс `FirePredictor` для загрузки весов и инференса.
* `main.py` - REST API на FastAPI (`GET /devices`, `POST /predict`) с поддержкой CORS.
* `test_main.py` - модульные тесты API на `pytest`.
* `site/` - веб-интерфейс (`index.html`, `styles.css`, `script.js`) для мониторинга 3 устройств по MAC-адресу.

## Как запустить

1. **Установить зависимости:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Запустить API-сервер:**
   ```bash
   uvicorn main:app --reload
   ```
   Документация Swagger будет доступна по адресу: `http://127.0.0`

3. **Открыть веб-интерфейс:**
   Запустить `site/index.html` через Live Server в VS Code (или открыть файл в браузере).
