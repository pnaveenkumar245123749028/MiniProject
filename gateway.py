import json
import time
import paho.mqtt.client as mqtt
from collections import deque
import numpy as np
from sklearn.ensemble import IsolationForest

# ---------------- CONFIG ----------------
MQTT_BROKER = "192.168.0.111"   # ✅ YOUR SAME BROKER (DO NOT CHANGE)
MQTT_PORT = 1883
MQTT_TOPIC = "iot/telemetry"

DEVICE_ID = "ESP32_DEV_001"
COMMAND_TOPIC = f"iot/commands/{DEVICE_ID}"

MODE = "MONITORING"

ALERT_THRESHOLD = 0.4
BLOCK_THRESHOLD = 0.7
MIN_TRAIN_SAMPLES = 10

# ---------------- DEVICE REGISTRY ----------------
REGISTERED_DEVICES = {
    "ESP32_DEV_001": {
        "status": "active",
        "last_seen": None,
        "message_count": 0
    }
}

# ---------------- STORAGE ----------------
DEVICE_HISTORY = {
    "ESP32_DEV_001": deque(maxlen=20)
}

# ---------------- AI MODELS ----------------
AI_MODELS = {}

# ---------------- MQTT ----------------
def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        print("[GATEWAY] Connected successfully")
        client.subscribe(MQTT_TOPIC)
        print("[GATEWAY] Subscribed to:", MQTT_TOPIC)
    else:
        print(f"[GATEWAY] Connection failed: {reason_code}")

# ---------------- AI MODEL ----------------
def get_ai_model(device_id):
    if device_id not in AI_MODELS:
        AI_MODELS[device_id] = IsolationForest(
            n_estimators=100,
            contamination=0.1,
            random_state=42
        )
    return AI_MODELS[device_id]

# ---------------- MAIN LOGIC ----------------
def on_message(client, userdata, msg):
    try:
        raw_payload = msg.payload.decode()
        print("[DEBUG RAW DATA]", raw_payload)

        data = json.loads(raw_payload)

        # -------- FLEXIBLE PARSING --------
        device_id = (
            data.get("device_id") or
            data.get("deviceId") or
            data.get("deviceLabel")
        )

        # 🔥 FIX: DEVICE MAPPING (no logic change)
        if device_id == "esp32":
            device_id = "ESP32_DEV_001"

        temp = (
            data.get("temperature") or
            data.get("temp") or
            data.get("tempC")
        )

        hum = (
            data.get("humidity") or
            data.get("hum")
        )

        trust = data.get("trust") or "UNKNOWN"

        ts = (
            data.get("timestamp") or
            data.get("ts_ms") or
            int(time.time() * 1000)
        )

        # -------- VALIDATION --------
        if device_id is None or temp is None:
            print("[ERROR] Missing required fields")
            return

        if not isinstance(temp, (int, float)):
            print("[ERROR] Invalid temperature value")
            return

        # -------- ZERO TRUST CHECK --------
        if device_id not in REGISTERED_DEVICES:
            print(f"[SECURITY] Unknown device blocked: {device_id}")
            return

        # -------- STORE DATA --------
        DEVICE_HISTORY[device_id].append({
            "temperature": temp,
            "humidity": hum,
            "trust": trust,
            "timestamp": ts
        })

        history = DEVICE_HISTORY[device_id]

        print(f"[STORAGE] Device={device_id} StoredSamples={len(history)}")

        # -------- ML TRAINING --------
        if len(history) >= MIN_TRAIN_SAMPLES:
            temperatures = np.array(
                [h["temperature"] for h in history if h["temperature"] is not None]
            ).reshape(-1, 1)

            if len(temperatures) < MIN_TRAIN_SAMPLES:
                score = 0.0
            else:
                model = get_ai_model(device_id)
                model.fit(temperatures)
                score = -model.score_samples([[temp]])[0]
        else:
            score = 0.0

        # -------- DEVICE TRACKING --------
        REGISTERED_DEVICES[device_id]["last_seen"] = time.time()
        REGISTERED_DEVICES[device_id]["message_count"] += 1

        # -------- DECISION ENGINE --------
        if len(history) < MIN_TRAIN_SAMPLES:
            action = "MONITOR"
        else:
            if score >= BLOCK_THRESHOLD:
                action = "BLOCK"
            elif score >= ALERT_THRESHOLD:
                action = "ALERT"
            else:
                action = "ALLOW"

        print(
            f"[AI] Device={device_id} Temp={temp} Trust={trust} "
            f"AnomalyScore={score:.3f} Action={action}"
        )

        # -------- MODE CONTROL --------
        if MODE == "ENFORCEMENT" and action != "MONITOR":
            client.publish(COMMAND_TOPIC, action)
            print(f"[ENFORCEMENT] Sent → {action}")
        else:
            print(f"[MONITORING] Action={action} (not enforced)")

    except Exception as e:
        print("[ERROR] Failed to process message:", e)

# ---------------- MAIN ----------------
def main():
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

    client.on_connect = on_connect
    client.on_message = on_message

    print(f"[GATEWAY] Starting in {MODE} mode...")

    client.connect(MQTT_BROKER, MQTT_PORT, 60)

    # 🔥 FIX: Continuous listening
    client.loop_start()

    while True:
        time.sleep(1)

if __name__ == "__main__":
    main()