const API_URL = "http://127.0.0.1:8000";

document.addEventListener("DOMContentLoaded", async () => {
    const grid = document.getElementById("devices-grid");

    try {
        const response = await fetch(`${API_URL}/devices`);
        const devices = await response.json();

        devices.forEach((device) => {
            const card = document.createElement("div");
            card.className = "device-card";

            card.innerHTML = `
                <h3>${device.zone}</h3>
                <div class="mac-badge">MAC: ${device.mac}</div>
                <div class="device-details">
                    <p>Температура: <span>${device.data.temp} °C</span></p>
                    <p>Влажность: <span>${device.data.humidity} %</span></p>
                    <p>CO: <span>${device.data.co}</span></p>
                    <p>LPG: <span>${device.data.lpg}</span></p>
                    <p>Дым: <span>${device.data.smoke}</span></p>
                    <p>Свет / Движение: <span>${device.data.light} / ${device.data.motion}</span></p>
                    <p>Час: <span>${device.data.hour}:00</span></p>
                    <div class="status-box" id="status-${device.data.device_int}">
                        Анализ модели...
                    </div>
                </div>
            `;

            card.addEventListener("click", async () => {
                const isOpening = !card.classList.contains("active");
                document.querySelectorAll(".device-card").forEach(c => c.classList.remove("active"));

                if (isOpening) {
                    card.classList.add("active");
                    await checkFireRisk(device);
                }
            });

            grid.appendChild(card);
        });
    } catch (error) {
        grid.innerHTML = `<p style="color: #ff5252;">Ошибка подключения к API (${API_URL}). Убедитесь, что сервер FastAPI запущен.</p>`;
        console.error(error);
    }
});

async function checkFireRisk(device) {
    const statusBox = document.getElementById(`status-${device.data.device_int}`);
    statusBox.className = "status-box";
    statusBox.textContent = "Запрос к нейросети...";

    try {
        const response = await fetch(`${API_URL}/predict`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(device.data)
        });

        const result = await response.json();
        const probPercent = (result.fire_probability * 100).toFixed(1);

        if (result.fire_detected) {
            statusBox.className = "status-box status-warning";
            statusBox.innerHTML = `
                <strong>!WARNING (${result.alert_level})</strong>
                Возможен пожар на устройстве <b>${device.mac}</b>!<br>
                Вероятность: ${probPercent}% (Темп: ${device.data.temp}°C, Дым: ${device.data.smoke})
            `;
        } else {
            statusBox.className = "status-box status-ok";
            statusBox.innerHTML = `
                <strong>OK — Показатели в норме</strong><br>
                Риск возгорания: ${probPercent}%
            `;
        }
    } catch (error) {
        statusBox.className = "status-box status-warning";
        statusBox.textContent = "Ошибка при вызове /predict";
        console.error(error);
    }
}
