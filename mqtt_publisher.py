"""
mqtt_publisher.py — IoT / Dataset MQTT Telemetry Publisher
Publishes motor sensor readings (single row or continuous stream) to the MQTT telemetry topic.
"""

import argparse
import os
import sys
import time
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from mqtt_config import MQTT_BROKER, MQTT_PORT, TOPIC_TELEMETRY, create_mqtt_client

FEATURE_COLS = ["voltage", "current_r", "current_y", "current_b", "rpm", "power_input", "power_factor"]


def main():
    parser = argparse.ArgumentParser(description="Publish motor sensor telemetry to MQTT")
    parser.add_argument("file", nargs="?", default="dataset/online_induction_motor_dataset.csv", help="CSV dataset path")
    parser.add_argument("--row", type=int, default=0, help="Starting row index")
    parser.add_argument("--stream", action="store_true", help="Stream rows continuously via MQTT")
    parser.add_argument("--interval", type=float, default=2.0, help="Seconds between streamed MQTT messages")
    args = parser.parse_args()

    fpath = args.file if os.path.exists(args.file) else os.path.join(BASE_DIR, args.file)
    if not os.path.exists(fpath):
        raise FileNotFoundError(f"Dataset not found: {args.file}")

    df = pd.read_csv(fpath)
    client = create_mqtt_client("sensor_pub")
    client.connect(MQTT_BROKER, MQTT_PORT, keepalive=30)
    client.loop_start()

    indices = range(args.row, len(df)) if args.stream else [min(args.row, len(df) - 1)]
    try:
        for idx in indices:
            row = df.iloc[idx]
            payload = {col: float(row[col]) for col in FEATURE_COLS if col in row}
            payload["timestamp"] = time.time()
            payload["source"] = f"mqtt_sensor:{os.path.basename(fpath)}#row_{idx}"
            info = client.publish(TOPIC_TELEMETRY, pd.Series(payload).to_json(), qos=1, retain=True)
            info.wait_for_publish(timeout=3.0)
            print(f"[MQTT] Published row #{idx} -> {TOPIC_TELEMETRY} | V={payload.get('voltage')}V, Ir={payload.get('current_r')}A")
            if args.stream:
                time.sleep(args.interval)
    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()
