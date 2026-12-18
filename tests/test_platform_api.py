import json

import cv2
import httpx
import numpy as np
import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from ai.recognition import inference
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
    monkeypatch.setattr(inference, "RUNS", tmp_path / "models")
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.delenv("ELEVENLABS_VOICE_ID", raising=False)
    speech.clear_cache()
    with TestClient(app.app) as client:
        yield client
    speech.clear_cache()


def test_live_only_api(tmp_path, monkeypatch):
    monkeypatch.setattr(inference, "RUNS", tmp_path)
    with TestClient(app.live_app) as client:
        state = client.get("/api/health").json()
        assert state["live"]["languages"] == [] and "gpu" not in state
        for url in [
            "/api/datasets",
            "/api/samples",
            "/api/jobs",
            "/api/history",
            "/docs",
        ]:
            assert client.get(url).status_code == 404
        body = {"text": "exemple", "language": "french"}
        assert (
            client.post(
                "/api/speech", json=body, headers={"Origin": "https://example.org"}
            ).status_code
            == 403
        )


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


def test_karsl_scope_is_visible(monkeypatch):
    monkeypatch.setattr(app, "defaults", lambda: {"visual": "demo", "version": "v1"})
    monkeypatch.setattr(app, "models", lambda: [{"run": "demo", "dataset_sources": ["KArSL-502-Arabic-not-Moroccan"]}])
    with TestClient(app.live_app) as client:
        scope = client.get("/api/health").json()["live"]["recognition_scope"]
    assert "non marocaine" in scope


def test_live_chain_selects_models_and_passes_arabic(monkeypatch):
    """Exercise the transport and model wiring with in-memory test doubles only."""
    active = {"visual": "vision_fixture", "french": "text_fixture", "version": "test"}
    monkeypatch.setattr(app, "defaults", lambda: active)
    classes = [
        {"sign_id": "x", "arabic_label": "مثال", "gloss": "fixture"},
        {"sign_id": "unknown"},
    ]

    def classifier(inputs, training):
        assert inputs["rgb"].shape == (1, 16, 96, 96, 3) and not training

        class Output:
            def numpy(self):
                return np.array([[0.91, 0.09]])

        return Output()

    def load(run):
        if run == active["visual"]:
            return {"kind": "cnn_lstm", "classes": classes}, classifier
        assert run == active["french"]
        return {"kind": "french"}, "decoder"

    def translate(model, source, target, text):
        assert (model, source, target, text) == (
            "decoder",
            "text_fixture",
            "french",
            "مثال",
        )
        return "fixture-output"

    monkeypatch.setattr(inference, "load", load)
    monkeypatch.setattr(inference, "tokenizers", lambda run, lang: (run, lang))
    monkeypatch.setattr(inference, "translate", translate)
    monkeypatch.setattr(inference, "detect", lambda frame: np.ones((87, 4)))
    jpg = cv2.imencode(".jpg", np.zeros((72, 96, 3), np.uint8))[1].tobytes()
    with TestClient(app.live_app) as c:
        assert c.get("/api/health").json()["live"]["languages"] == ["french"]
        with c.websocket_connect("/ws/live?language=french") as ws:
            for i in range(16):
                ws.send_bytes(jpg)
                response = ws.receive_json()
                if i < 15:
                    assert response["status"] == "capturing"
            assert response["translation"] == "fixture-output"
            assert response["translator"] == active["french"]
            monkeypatch.setattr(inference, "detect", lambda frame: np.zeros((87, 4)))
            for _ in range(16):
                ws.send_bytes(jpg)
                response = ws.receive_json()
            assert response["status"] == "no_sign" and "translation" not in response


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

    def request(req):
        assert (
            str(req.url)
            == speech.ENDPOINT + "/custom_voice?output_format=mp3_44100_128"
        )
        assert req.headers["xi-api-key"] == "test-only"
        assert json.loads(req.content) == {
            "text": "test",
            "language_code": "fr",
            "model_id": "eleven_flash_v2_5",
        }
        calls.append(req.url)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "25"})
        return httpx.Response(
            200, headers={"Content-Type": "audio/mpeg"}, content=b"ID3fixture"
        )

    factory = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kw: factory(transport=httpx.MockTransport(request), **kw),
    )
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-only")
    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "custom_voice")
    status = client.get("/api/health")
    assert status.json()["speech"] and status.json()["voices"][0] == "Ma voix"
    assert "test-only" not in status.text
    payload = {"text": "test", "language": "french", "voice": "Ma voix"}
    error = client.post("/api/speech", json=payload)
    assert error.status_code == 429 and error.headers["Retry-After"] == "25"
    for _ in range(2):
        response = client.post("/api/speech", json=payload)
        assert (
            response.content == b"ID3fixture"
            and response.headers["content-type"] == "audio/mpeg"
        )
    assert len(calls) == 2
    assert (
        client.post("/api/speech", json=dict(payload, voice="other")).status_code == 422
    )
    monkeypatch.delenv("ELEVENLABS_API_KEY")
    assert client.post("/api/speech", json=payload).status_code == 503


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
