"""Readiness probe. Sends a blank frame to the local service and verifies no prediction."""

import argparse

import cv2
import httpx
import numpy as np
from websockets.sync.client import connect


def verify(port):
    root = f"127.0.0.1:{port}"
    with httpx.Client(base_url="http://" + root, timeout=20) as client:
        assert "DarijaSign" in client.get("/").raise_for_status().text
        health = client.get("/api/health").raise_for_status().json()
        assert health["status"] == "ok"
        active = health["live"]["recognition"]
        jpeg = cv2.imencode(".jpg", np.zeros((48, 48, 3), np.uint8))[1].tobytes()
        result = client.post("/api/recognize", files={"file": ("blank.jpg", jpeg)})
        assert result.raise_for_status().json()["status"] in (
            {"no_sign", "need_frames"} if active else {"untrained"}
        )
    with connect("ws://" + root + "/ws/live", open_timeout=10) as socket:
        import json

        socket.send(jpeg)
        assert json.loads(socket.recv(timeout=10))["status"] == (
            "capturing" if active else "untrained"
        )
    print("OK · React, FastAPI, JPEG, WebSocket", health["live"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=3000)
    verify(parser.parse_args().port)
