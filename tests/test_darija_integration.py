import numpy as np

from ai.computer_vision.landmarks import DIM, N
from ai.nlp.darija import service
from ai.recognition import inference, networks


def test_gloss_fallback_is_explicit_and_cannot_translate_sentences(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "MODELS", tmp_path)
    for english, expected in service.DEMO_GLOSSES.items():
        result = service.translate_english(english.upper())
        assert result["arab"] == expected
        assert result["engine"] == "gloss_dictionary"
    assert service.translate_english("How are you?")["status"] == "untrained"
    assert service.translate_english("hello", allow_demo=False)["status"] == "untrained"
    assert service.translate_english("سلام")["status"] == "not_english"


def test_trained_model_takes_priority_and_bad_model_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "MODELS", tmp_path)
    run = tmp_path / "trained"
    run.mkdir()
    for name in ("complete.json", "model.keras", "spm.model"):
        (run / name).write_text("fake")
    monkeypatch.setattr(service, "_predict", lambda key, text: "مرحبا")
    result = service.translate_english("hello")
    assert result["arab"] == "مرحبا" and result["engine"] == "keras_transformer"
    monkeypatch.setattr(service, "_predict", lambda key, text: "")
    assert service.translate_english("hello")["engine"] == "gloss_dictionary"
    assert service.translate_english("something else")["status"] == "unavailable"


def test_recognized_asl_is_translated_but_unknown_is_not(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "MODELS", tmp_path)
    meta = {"kind": "asl_landmarks", "source_language": "english", "classes": [
        {"sign_id": "asl_hello", "gloss": "hello"}, {"sign_id": "asl_no", "gloss": "no"}]}
    class Output:
        def numpy(self): return np.array([[0.95, 0.05]])
    class Classifier:
        def __call__(self, inputs, training=False): return Output()
    points = np.zeros((networks.STEPS, DIM), np.float32)
    points[:, 3 * N + 33] = 1
    monkeypatch.setattr(inference, "load", lambda run: (meta, Classifier()))
    monkeypatch.setattr(inference, "encode", lambda items, kind: {"points": points})
    items = [(0, np.zeros((4, 4, 3))), (1, np.zeros((4, 4, 3)))]
    result = inference.recognize(items, "run", "darija")
    assert (result["gloss"], result["translation"], result["translation_engine"]) == ("hello", "سلام", "gloss_dictionary")
    meta["confidence_threshold"] = 0.99
    assert inference.recognize(items, "run", "darija")["status"] == "unknown"
    assert "translation" not in inference.recognize(items, "run", "darija")


def test_live_api_exposes_demo_and_keeps_english_source(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from backend import app

    monkeypatch.setattr(service, "MODELS", tmp_path)
    monkeypatch.setattr(app, "defaults", lambda: {"visual": "v", "version": "v1"})
    monkeypatch.setattr(app, "models", lambda: [{"run": "v", "source_language": "english"}])
    with TestClient(app.live_app) as client:
        health = client.get("/api/health").json()["live"]
        assert health["languages"] == ["english", "darija"]
        assert health["darija_engine"] == "gloss_dictionary"
        assert client.post("/api/translate-english", json={"text": "hello"}).json()["arab"] == "سلام"
        assert client.post("/api/translate-english", json={"text": ""}).status_code == 422
