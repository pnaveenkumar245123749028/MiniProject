import json
import time
import threading
from collections import deque
import numpy as np
from sklearn.ensemble import IsolationForest
import paho.mqtt.client as mqtt
from flask import Flask, render_template, jsonify
from flask_socketio import SocketIO

MQTT_BROKER = "192.168.0.111"
MQTT_PORT = 1883
MQTT_TOPIC = "iot/telemetry"
MIN_TRAIN_SAMPLES = 10
ALERT_THRESHOLD = 0.4
BLOCK_THRESHOLD = 0.7

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

REGISTERED_DEVICES = {
    "ESP32_DEV_001": {"status": "active", "last_seen": None, "message_count": 0}
}
DEVICE_HISTORY = {"ESP32_DEV_001": deque(maxlen=20)}
AI_MODELS = {}
all_events = []

def get_ai_model(device_id):
    if device_id not in AI_MODELS:
        AI_MODELS[device_id] = IsolationForest(
            n_estimators=100, contamination=0.1, random_state=42
        )
    return AI_MODELS[device_id]

def on_connect(client, userdata, flags, reason_code, properties):
    print(f"[DASHBOARD] Connected to broker: {reason_code}")
    client.subscribe(MQTT_TOPIC)

def on_message(client, userdata, msg):
    try:
        data = json.loads(msg.payload.decode())
        device_id = data.get("device_id") or data.get("deviceId", "UNKNOWN")
        temp = data.get("temperature") or data.get("temp")
        hum = data.get("humidity") or data.get("hum")
        trust = data.get("trust", "UNKNOWN")

        if temp is None or not isinstance(temp, (int, float)):
            return

        if device_id not in REGISTERED_DEVICES:
            event = {
                "device_id": device_id, "temp": temp, "hum": hum,
                "trust": "UNKNOWN", "score": 0.0, "action": "BLOCKED",
                "time": time.strftime("%H:%M:%S"), "sample_count": 0
            }
            all_events.insert(0, event)
            socketio.emit("new_event", event)
            socketio.emit("security_alert", {
                "msg": f"Unknown device blocked: {device_id}", "level": "block"
            })
            return

        DEVICE_HISTORY[device_id].append({"temperature": temp, "humidity": hum})
        REGISTERED_DEVICES[device_id]["last_seen"] = time.strftime("%H:%M:%S")
        REGISTERED_DEVICES[device_id]["message_count"] += 1

        history = DEVICE_HISTORY[device_id]

        if len(history) >= MIN_TRAIN_SAMPLES:
            temperatures = np.array(
                [h["temperature"] for h in history]
            ).reshape(-1, 1)
            model = get_ai_model(device_id)
            model.fit(temperatures)
            score = float(-model.score_samples([[temp]])[0])
        else:
            score = 0.0

        if len(history) < MIN_TRAIN_SAMPLES:
            action = "MONITOR"
        elif score >= BLOCK_THRESHOLD:
            action = "BLOCK"
        elif score >= ALERT_THRESHOLD:
            action = "ALERT"
        else:
            action = "ALLOW"

        event = {
            "device_id": device_id,
            "temp": round(temp, 2),
            "hum": round(hum, 2) if hum else None,
            "trust": trust,
            "score": round(score, 4),
            "action": action,
            "time": time.strftime("%H:%M:%S"),
            "sample_count": len(history)
        }
        all_events.insert(0, event)
        if len(all_events) > 100:
            all_events.pop()

        socketio.emit("new_event", event)
        socketio.emit("device_update", {
            "device_id": device_id,
            "last_seen": REGISTERED_DEVICES[device_id]["last_seen"],
            "message_count": REGISTERED_DEVICES[device_id]["message_count"],
            "temp": event["temp"],
            "hum": event["hum"],
            "trust": trust,
            "score": event["score"],
            "action": action
        })

        if action in ("ALERT", "BLOCK"):
            socketio.emit("security_alert", {
                "msg": f"{action}: {device_id} — Temp {temp}°C, Score {score:.3f}",
                "level": action.lower()
            })

        print(f"[MQTT] {device_id} | Temp={temp} | Trust={trust} | Score={score:.3f} | Action={action}")

    except Exception as e:
        print(f"[ERROR] {e}")

@app.route("/")
def index():
    return render_template("dashboard.html")

@app.route("/api/events")
def get_events():
    return jsonify(all_events[:50])

def start_mqtt():
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(MQTT_BROKER, MQTT_PORT, 60)
    client.loop_forever()

if __name__ == "__main__":
    mqtt_thread = threading.Thread(target=start_mqtt, daemon=True)
    mqtt_thread.start()
    print("[DASHBOARD] Open your browser and go to: http://localhost:5000")
    socketio.run(app, host="0.0.0.0", port=5000, debug=False, allow_unsafe_werkzeug=True)
