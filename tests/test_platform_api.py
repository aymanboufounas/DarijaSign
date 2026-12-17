import base64
import json

import cv2
import httpx
import numpy as np
import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from ai.recognition.inference import decision
from backend import app, collection, jobs, speech


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(
        app, "engine", sa.create_engine("sqlite:///" + str(tmp_path / "test.db"))
    )
    monkeypatch.setattr(app, "RAW", tmp_path)
    monkeypatch.setattr(collection, "RAW", tmp_path)
    monkeypatch.setattr(app, "MANIFESTS", tmp_path / "manifests")
    monkeypatch.setattr(jobs, "MANIFESTS", tmp_path / "manifests")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    speech.speak.cache_clear()
    with TestClient(app.app) as client:
        yield client
    speech.speak.cache_clear()


def test_rejection():
    labels = [{"sign_id": "a"}, {"sign_id": "no_sign"}]
    assert decision([0.72, 0.28], labels)["status"] == "unknown"
    assert decision([0.01, 0.99], labels)["status"] == "unknown"
    assert decision([0.91, 0.09], labels)["sign_id"] == "a"


def test_stream(client):
    jpg = cv2.imencode(".jpg", np.zeros((72, 96, 3), np.uint8))[1].tobytes()
    assert (
        client.post("/api/recognize", files={"file": ("invalid.jpg", b"x")}).status_code
        == 422
    )
    assert (
        client.post("/api/recognize", files={"file": ("test.jpg", jpg)}).json()[
            "status"
        ]
        == "untrained"
    )
    with client.websocket_connect("/ws/live?overlay=true") as ws:
        ws.send_bytes(jpg)
        frame = ws.receive_json()
        assert (
            frame["status"] == "untrained"
            and frame["points"] == []
            and frame["latency_ms"] >= 0
        )
    assert client.get("/api/datasets").json()["samples"] == []


def test_consent_duplicate_annotation_and_withdrawal(client, synthetic_dataset):
    _, raw = synthetic_dataset
    clip = (raw / "fixture-0-0.avi").read_bytes()
    sample = {"signer": "participant-1", "sign_id": "shape", "gloss": "fixture"}

    def send():
        return client.post(
            "/api/samples",
            data={"annotation": json.dumps(sample)},
            files={"file": ("f.avi", clip)},
        )

    assert send().status_code == 422
    assert not (collection.RAW / "studio").exists()
    sample["consent"] = True
    assert send().status_code == 200
    assert send().status_code == 409
    (row,) = client.get("/api/datasets").json()["samples"]
    assert not row["reviewed"] and not row["rights_confirmed"]
    url = "/api/samples/" + str(row["id"])
    assert client.get(url).content == clip
    assert client.put(url, json=dict(sample, french="test")).status_code == 200
    assert client.get("/api/datasets").json()["samples"][0]["french"] == "test"
    assert client.delete(url).status_code == 204 and client.get(url).status_code == 404
    assert not list((collection.RAW / "studio").iterdir())


def test_history_and_no_voice(client):
    payload = {"language": "french", "text": "exemple"}
    assert client.post("/api/speech", json=payload).status_code == 503
    assert client.post("/api/history", json=payload).status_code == 200
    (item,) = client.get("/api/history").json()
    assert item["content"] == payload["text"]
    assert client.delete("/api/history/" + str(item["id"])).status_code == 204
    assert client.get("/api/history").json() == []
    assert (
        client.post(
            "/api/history", json=payload, headers={"Origin": "https://example.com"}
        ).status_code
        == 403
    )


def test_voice_protocol(client, monkeypatch):
    calls = []

    def post(self, url, json, headers):
        assert url == speech.ENDPOINT
        assert json["generationConfig"]["responseModalities"] == ["AUDIO"]
        calls.append(url)
        request = httpx.Request("POST", url)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "25"}, request=request)
        data = {
            "mimeType": "audio/L16;codec=pcm;rate=24000",
            "data": base64.b64encode(bytes(160)).decode(),
        }
        return httpx.Response(
            200,
            request=request,
            json={"candidates": [{"content": {"parts": [{"inlineData": data}]}}]},
        )

    monkeypatch.setattr(httpx.Client, "post", post)
    monkeypatch.setenv("GEMINI_API_KEY", "test-only")
    with pytest.raises(speech.HTTPException) as exc:
        speech.speak("test", "french", "Kore")
    assert exc.value.status_code == 429
    for _ in range(2):
        assert speech.speak("test", "french", "Kore").startswith(b"RIFF")
    assert len(calls) == 2


def test_local_gpu_required(client, monkeypatch):
    monkeypatch.setattr(jobs, "inventory", list)
    jobs.MANIFESTS.mkdir()
    (jobs.MANIFESTS / "demo.csv").write_text("split")
    res = client.post(
        "/api/jobs", json={"kind": "lstm", "run": "one", "dataset": "demo"}
    )
    assert res.status_code == 409 and client.get("/api/jobs").json() == []


def test_wsl_partial_telemetry(monkeypatch):
    from ai.training import device

    monkeypatch.setattr(
        device.subprocess,
        "check_output",
        lambda *a, **k: "NVIDIA GeForce RTX 4060 Laptop GPU, 128, 8192, [N/A]\n",
    )
    (gpu,) = device.inventory()
    assert gpu["used"] == 128 and gpu["utilization"] is None
