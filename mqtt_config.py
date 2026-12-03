"""
mqtt_config.py — Shared MQTT Broker Configuration, Topics & Client Helpers
Connects Sensors/Terminal, FastAPI Backend, Developer Dashboard, and Mobile User UI over MQTT.
"""

import json
import os
import threading
import time
import uuid
import paho.mqtt.client as mqtt

# Broker & Topic Configuration (override via environment variables if using a local Mosquitto broker)
MQTT_BROKER = os.environ.get("MQTT_BROKER", "broker.hivemq.com")
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
MQTT_WS_URL = os.environ.get("MQTT_WS_URL", "wss://broker.hivemq.com:8884/mqtt")

TOPIC_BASE = os.environ.get("MQTT_TOPIC_BASE", "motor_fault_detection/sushmita_patil")
TOPIC_TELEMETRY = f"{TOPIC_BASE}/telemetry"
TOPIC_PREDICTION = f"{TOPIC_BASE}/prediction"
TOPIC_ALERTS = f"{TOPIC_BASE}/alerts"


def create_mqtt_client(client_id_prefix: str = "motor_client") -> mqtt.Client:
    """Create a paho-mqtt client compatible with both paho-mqtt 1.x and 2.x."""
    cid = f"{client_id_prefix}_{uuid.uuid4().hex[:8]}"
    if hasattr(mqtt, "CallbackAPIVersion"):
        return mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=cid)
    return mqtt.Client(client_id=cid)


def publish_mqtt(topic: str, payload: dict, retain: bool = True, qos: int = 1, timeout: float = 3.0) -> bool:
    """One-shot MQTT JSON publish with bounded wait; returns True on success."""
    return publish_mqtt_batch([(topic, payload)], retain=retain, qos=qos, timeout=timeout)


def publish_mqtt_batch(messages: list[tuple[str, dict]], retain: bool = True, qos: int = 1, timeout: float = 3.0) -> bool:
    """Publish multiple (topic, payload) JSON messages over a single MQTT connection."""
    client = None
    try:
        client = create_mqtt_client("pub")
        client.connect(MQTT_BROKER, MQTT_PORT, keepalive=15)
        client.loop_start()
        infos = [client.publish(t, json.dumps(p), qos=qos, retain=retain) for t, p in messages]
        for info in infos:
            info.wait_for_publish(timeout=timeout)
        return all(info.is_published() for info in infos)
    except Exception:
        return False
    finally:
        if client is not None:
            try:
                client.loop_stop()
                client.disconnect()
            except Exception:
                pass


class PersistentMQTTBridge:
    """Background MQTT subscriber + publisher that maintains an active connection and latest state."""

    def __init__(self, client_id_prefix: str, topics: list[str], on_payload=None):
        self.topics = topics
        self.on_payload = on_payload
        self.connected = False
        self.latest_by_topic: dict[str, dict] = {}
        self._lock = threading.Lock()
        self.client = create_mqtt_client(client_id_prefix)
        self.client.reconnect_delay_set(min_delay=1, max_delay=10)

        def _on_connect(client, userdata, flags, reason_code, properties=None):
            rc_val = getattr(reason_code, "value", reason_code)
            self.connected = (rc_val == 0 or reason_code == 0)
            if self.connected:
                for t in self.topics:
                    client.subscribe(t, qos=1)

        def _on_disconnect(client, userdata, disconnect_flags=None, reason_code=None, properties=None):
            self.connected = False

        def _on_message(client, userdata, msg):
            try:
                data = json.loads(msg.payload.decode("utf-8"))
                with self._lock:
                    self.latest_by_topic[msg.topic] = data
                if self.on_payload is not None:
                    self.on_payload(msg.topic, data)
            except Exception:
                pass

        self.client.on_connect = _on_connect
        self.client.on_disconnect = _on_disconnect
        self.client.on_message = _on_message

    def start(self) -> None:
        try:
            self.client.connect_async(MQTT_BROKER, MQTT_PORT, keepalive=30)
            self.client.loop_start()
        except Exception:
            pass

    def get_latest(self, topic: str) -> dict | None:
        with self._lock:
            val = self.latest_by_topic.get(topic)
            return dict(val) if val else None

    def publish(self, topic: str, payload: dict, retain: bool = True, qos: int = 1) -> bool:
        try:
            if not self.connected:
                return publish_mqtt(topic, payload, retain=retain, qos=qos)
            info = self.client.publish(topic, json.dumps(payload), qos=qos, retain=retain)
            return info.rc == mqtt.MQTT_ERR_SUCCESS
        except Exception:
            return False
