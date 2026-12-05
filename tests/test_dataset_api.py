from io import BytesIO

import cv2
import numpy as np
import pandas as pd

from app import create_app
from scripts.prepare_dataset import prepare


def test_prepare_detects_bad_rows_and_preserves_signer_split(synthetic_dataset, tmp_path):
    annotations, raw = synthetic_dataset
    rows = pd.read_csv(annotations, keep_default_na=False)
    corrupt = raw / "bad.avi"
    corrupt.write_bytes(b"not video")
    bad_rows = [rows.iloc[0].to_dict(),
                rows.iloc[0].to_dict() | {"video_path": corrupt.name},
                rows.iloc[0].to_dict() | {"gloss": ""},
                rows.iloc[1].to_dict() | {"video_path": "../escape.mp4"}]
    pd.concat([rows, pd.DataFrame(bad_rows)]).to_csv(annotations, index=False)
    target = tmp_path / "manifest.csv"
    table = prepare(annotations, raw, target, 2, 5, 42)
    assert len(table) == len(rows)
    assert set(table.split) == {"train", "val", "test"}
    assert table.groupby("signer_id").split.nunique().max() == 1
    assert table.sha256.is_unique
    issues = (tmp_path / "manifest_issues.csv").read_text()
    assert "duplicate" in issues and "missing_label_or_source" in issues and "bad.avi" in issues


def test_api_preprocess_predict_history_and_consent(synthetic_dataset, tmp_path):
    annotations, root = synthetic_dataset
    output = tmp_path / "manifest.csv"
    prepare(annotations, root, output, 2, 5, 42)
    client = create_app(dict(TESTING=True, RAW_ROOT=root, MANIFEST=output,
                             MODEL_ROOT=tmp_path / "models", METRIC_ROOT=tmp_path / "metrics")).test_client()
    for page in ["/", "/live", "/lab", "/dataset", "/evaluation"]:
        assert client.get(page).status_code == 200
    assert client.get("/api/health").json["model_status"] == "untrained"
    assert client.get("/api/models").json == {"models": [], "active": None}
    assert len(client.get("/api/classes").json["classes"]) == 2
    assert client.get("/api/metrics").json == {"metrics": []}
    dataset = client.get("/api/dataset").json
    assert dataset["videos"] == 14 and dataset["signers"] == 7
    stream = client.get("/api/dataset/" + dataset["samples"][0]["video_id"], headers={"Range": "bytes=0-31"})
    assert stream.status_code == 206 and len(stream.data) == 32
    stream.close()
    preview = client.get("/api/dataset/" + dataset["samples"][0]["video_id"] + "/preview", buffered=False)
    assert preview.status_code == 200 and b"Content-Type: image/jpeg" in next(iter(preview.response))
    preview.close()
    frame = np.zeros((72, 96, 3), dtype=np.uint8)
    cv2.circle(frame, (40, 40), 15, (255, 255, 255), -1)
    _, image = cv2.imencode(".jpg", frame)
    data = lambda: {"frame": (BytesIO(image.tobytes()), "test.jpg")}
    lab = client.post("/api/preprocess", data=data() | {"segmentation": "simple"})
    assert lab.status_code == 200 and len(lab.json["views"]["histogram"]) == 256
    assert client.post("/api/preprocess", data=data() | {"kernel": "4"}).status_code == 400
    assert client.post("/api/predict", data={"action": "manual"}).json["phase"] == "RECORDING"
    assert "frame" in client.post("/api/predict", data=data()).json
    assert client.post("/api/predict", data={"action": "finish"}).json["prediction"]["status"] == "insufficient_frames"
    video = (root / "fixture-0-0.avi").read_bytes()
    upload = lambda: {"video": (BytesIO(video), "fixture.avi")}
    assert client.post("/api/predict-video", data=upload()).json["status"] == "untrained"
    continual = client.post("/api/predict-video", data=upload() | {"mode": "continuous"})
    assert continual.json["sequence"] == []
    assert client.get("/api/history").json == client.delete("/api/history").json == {"history": []}
    assert client.post("/api/record-sample", data=upload()).status_code == 400
    response = client.post("/api/record-sample", data=upload() | {"sign_id": "pattern-0", "gloss": "Fixture", "consent": "true"})
    assert response.status_code == 201
    assert (root / response.json["video_path"]).read_bytes() == video
    assert client.post("/api/preprocess", data=data(), headers={"Origin": "https://example.com"}).status_code == 403
    assert client.post("/api/predict-video", data={"video": (BytesIO(b"invalid"), "fixture.avi")}).status_code == 422
