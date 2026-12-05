import cv2
import numpy as np

from models.inference import Phase, Recognizer, result
from settings import load_config
from vision.acquisition import clip, resample
from vision.features import FEATURE_DIM, Vision, edges, encode_clip
from vision.histograms import histogram, stretch
from vision.segmentation import region_grow


def test_video_and_features(synthetic_dataset):
    _, root = synthetic_dataset
    config = load_config()
    items = clip(root / "fixture-0-0.avi", 112, 5)
    ticks = [t for t, _ in items]
    assert ticks == sorted(set(ticks))
    assert ticks[0] == 0 and ticks[-1] > .8
    result = encode_clip(items, config, "motion_gru")
    assert result.shape == (32, FEATURE_DIM)
    assert np.isfinite(result).all()
    assert result[:, -1].max() > 0
    assert encode_clip(items, config, "cnn_bilstm").shape == (32, 112, 112, 3)
    assert encode_clip(items, config, "svm").shape == (FEATURE_DIM * 4,)
    assert resample(items, 32)[-1][0] == items[-1][0]


def test_classical_laboratory():
    frame = np.zeros((64, 80, 3), np.uint8)
    cv2.circle(frame, (25, 25), 9, (120, 165, 205), -1)
    cv2.rectangle(frame, (50, 19), (61, 35), (120, 165, 205), -1)
    for method in ["otsu", "simple", "region", "hsv", "contour"]:
        result = Vision(load_config() | {"segmentation": method}).frame(frame, 0.0)
        assert result["mask"].shape == (64, 80)
        if method in {"otsu", "simple", "hsv"}:
            assert len(result["regions"]) == 2
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    assert histogram(gray).sum() == gray.size
    assert stretch(gray).max() == 255
    assert region_grow(gray, (25, 25))[25, 25] == 255
    for method in ["canny", "sobel", "laplacian"]:
        assert np.count_nonzero(edges(gray, method)) > 0


class Stub:
    def predict(self, items, *, smooth):
        return result("recognized", items[0][0], items[-1][0], "fixture", .99,
                      sign_id="test-pattern", gloss="Test only")


def test_state_machine_static_motion_and_suppression():
    config = load_config() | {"cooldown": .5}
    detector = Recognizer(config, Stub())
    frame = np.zeros((64, 64, 3), np.uint8)
    absent = {"activity": 0.0, "regions": []}
    present = {"activity": 0.0, "regions": [object()]}
    moving = {"activity": .2, "regions": [object()]}
    assert detector.frame(frame, 0, absent)[1] is None
    assert detector.phase is Phase.IDLE
    detector.frame(frame, .1, present)
    assert detector.phase is Phase.DETECTING
    detector.frame(frame, .2, present)
    detector.frame(frame, .3, present)
    assert detector.phase is Phase.RECORDING
    assert detector.frame(frame, 1.3, present)[1]["gesture_type"] == "static"
    for stamp in [1.4, 1.5, 1.6]:
        detector.frame(frame, stamp, present)
    assert detector.frame(frame, 2.6, present)[1]["status"] == "suppressed"
    detector.frame(frame, 2.7, absent)
    detector.frame(frame, 3.4, absent)
    for stamp in [3.5, 3.6, 3.7]:
        detector.frame(frame, stamp, moving)
    assert detector.frame(frame, 4.3, absent)[1]["gesture_type"] == "dynamic"
    assert len(detector.history) == 2
    detector.start_manual()
    assert detector.finish()["status"] == "insufficient_frames"
