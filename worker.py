"""MQTT workers acknowledge batches only after processing them."""
import json
import os
import socket
import sys
import threading
import time
import uuid

import paho.mqtt.client as mqtt

name = sys.argv[1]
boot_id = uuid.uuid4().hex
time.sleep(1)
client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"worker-{name}")


def connected(client, userdata, flags, reason, properties):
    if reason == 0:
        client.subscribe(f"ie/jobs/{name}", qos=1)


def received(client, userdata, message):
    job = json.loads(message.payload)
    if job["type"] == "crash":
        os._exit(23)
    # CPU work competes with the worker's own container quota.
    until = time.thread_time() + (0.002 + 0.001 * len(job["routine"]) + job["extra_cpu_seconds"])
    while time.thread_time() < until:
        pass
    client.publish("ie/acks", json.dumps({"id": job["id"], "worker": name, "readings": job["readings"]}), qos=1)


def announce():
    while True:
        if client.is_connected():
            client.publish(f"ie/heartbeat/{name}", boot_id)
        time.sleep(0.1)


def disable_nagle(client, userdata, sock):
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


client.on_socket_open = disable_nagle
client.on_connect = connected
client.on_message = received
client.connect("mqtt")
threading.Thread(target=announce, daemon=True).start()
client.loop_forever()
