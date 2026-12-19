import json

import numpy as np
import pandas as pd
import pytest

from ai.computer_vision.landmarks import DIM, N
from ai.recognition import inference, networks
from ai.training import asl_landmarks, device
from scripts import asl_demo
from scripts.prepare_dataset import digest


def test_fitted_keras_model_matches_classifier_and_survives_save(tmp_path):
    import keras

    rng = np.random.default_rng(7)
    x = np.zeros((15, networks.STEPS, DIM), dtype=np.float32)
    y = np.tile(np.arange(3), 5)
    for i, label in enumerate(y):
        x[i, :, :3] = np.eye(3)[label] + rng.normal(0, 0.02, (networks.STEPS, 3))
    previous = keras.mixed_precision.global_policy()
    try:
        keras.mixed_precision.set_global_policy('mixed_float16')
        model, calibration = asl_landmarks.fit(x[:12], y[:12], x[12:], y[12:], 3)
        before = model({'points': x[12:]}, training=False).numpy()
        file = tmp_path / 'landmarks.keras'
        model.save(file)
        loaded = keras.models.load_model(file, compile=False)
        after = loaded({'points': x[12:]}, training=False).numpy()
        assert np.allclose(before, after, atol=1e-6)
        assert calibration['samples'] == 3 and np.isfinite(after).all()
    finally:
        keras.mixed_precision.set_global_policy(previous)


def test_regularization_is_chosen_from_training_signers_only():
    rng = np.random.default_rng(8)
    x = np.zeros((36, networks.STEPS, DIM), dtype=np.float32)
    y = np.tile(np.arange(3), 12)
    groups = np.repeat(np.arange(12), 3)
    for i, label in enumerate(y):
        x[i, :, :3] = np.eye(3)[label] + rng.normal(0, 0.04, (networks.STEPS, 3))
    model, calibration = asl_landmarks.fit(
        x[:27], y[:27], x[27:], y[27:], 3, train_groups=groups[:27]
    )
    assert calibration['regularization_c'] in (0.01, 0.1, 1.0)
    assert 0 <= calibration['train_group_cv_accuracy'] <= 1
    assert model.output_shape[-1] == 3


def test_temporal_pooling_export_matches_numpy(tmp_path):
    import keras

    rng = np.random.default_rng(13)
    x = rng.normal(size=(2, networks.STEPS, DIM)).astype('float32')
    weights = rng.normal(scale=0.02, size=(4 * DIM, 3)).astype('float32')
    bias = rng.normal(scale=0.02, size=3).astype('float32')
    model = networks.landmark_linear(3, bins=4)
    model.get_layer('classification').set_weights([weights, bias])
    result = model({'points': x}, training=False).numpy()
    pooled = x.reshape(2, 4, 4, DIM).mean(axis=2).reshape(2, -1)
    logits = pooled @ weights + bias
    expected = np.exp(logits - logits.max(axis=1, keepdims=True))
    expected /= expected.sum(axis=1, keepdims=True)
    assert np.allclose(result, expected, atol=1e-5)
    path = tmp_path / 'pooled.keras'
    model.save(path)
    loaded = keras.models.load_model(path, compile=False)
    assert np.allclose(loaded({'points': x}, training=False).numpy(), expected, atol=1e-5)


def test_landmark_model_rejects_absent_hands(monkeypatch):
    meta = {'kind': 'asl_landmarks', 'source_language': 'english', 'classes': [
        {'sign_id': 'asl_hello', 'gloss': 'hello'}, {'sign_id': 'asl_no', 'gloss': 'no'}]}
    class Output:
        def numpy(self): return np.array([[0.95, 0.05]])
    class Classifier:
        def __call__(self, inputs, training=False): return Output()
    points = np.zeros((networks.STEPS, DIM), np.float32)
    points[:, 0] = 1  # Pose present; neither hand is visible.
    monkeypatch.setattr(inference, 'load', lambda run: (meta, Classifier()))
    monkeypatch.setattr(inference, 'encode', lambda items, kind: {'points': points})
    items = [(0, np.zeros((4, 4, 3))), (1, np.zeros((4, 4, 3)))]
    assert inference.recognize(items, 'run', 'english')['status'] == 'no_sign'
    points[:, 3 * N + 33] = 1
    assert inference.recognize(items, 'run', 'english')['translation'] == 'hello'


@pytest.mark.parametrize('strong', [True, False])
def test_training_uses_no_test_clips_and_keeps_existing_model(tmp_path, monkeypatch, strong):
    manifests = tmp_path / 'manifests'; manifests.mkdir()
    runs = tmp_path / 'runs'; runs.mkdir()
    old = runs / 'previous'; old.mkdir(); (old / 'recognition.keras').write_bytes(b'old')
    rows = []
    for split in ('train', 'val', 'test'):
        for index, sign in enumerate(('a', 'b')):
            rows.append(dict(video_path=f'{split}-{sign}.mp4', sign_id=sign, gloss=sign,
                             arabic_label='', darija_label='', signer_id=split,
                             dataset_source=asl_demo.SOURCE, split=split,
                             sha256=f'{split}-{index}'))
    pd.DataFrame(rows).to_csv(manifests / (asl_demo.NAME + '.csv'), index=False)
    monkeypatch.setattr(asl_demo, 'MANIFESTS', manifests)
    monkeypatch.setattr(asl_demo, 'RUNS', runs)
    monkeypatch.setattr(asl_demo, 'RAW', tmp_path)
    checked, decoded = [], []
    monkeypatch.setattr(asl_demo, 'verify_sources', lambda table, raw: checked.extend(table['split']))
    monkeypatch.setattr(asl_demo, 'video_path', lambda path, root: path)
    monkeypatch.setattr(asl_demo, 'clip', lambda path, size, seconds: decoded.append(path) or [(0, 0), (1, 0)])
    points = np.zeros((networks.STEPS, DIM), np.float32); points[:, 3 * N + 33] = 1
    monkeypatch.setattr(networks, 'encode', lambda items, kind: {'points': points})
    monkeypatch.setattr(device, 'configure', lambda: None)
    class Model:
        def save(self, path): path.write_bytes(b'new model')
    calibration = {'threshold': 0.8, 'calibrated': False, 'accepted': 5,
                   'precision': 0.8, 'top1_accuracy': 0.75 if strong else 0.3}
    monkeypatch.setattr(asl_landmarks, 'fit', lambda *args, **kwargs: (Model(), calibration))
    if strong:
        asl_demo.train_landmarks()
        complete = next(runs.glob('hand2ear_landmarks_*/complete.json'))
        meta = json.loads(complete.read_text(encoding='utf8'))
        assert meta['kind'] == 'asl_landmarks'
        assert meta['checksum'] == digest(complete.parent / meta['file'])
        count = len(decoded)
        asl_demo.train_landmarks()
        assert len(decoded) == count
    else:
        with pytest.raises(ValueError, match='too weak'):
            asl_demo.train_landmarks()
        count = len(decoded)
        with pytest.raises(ValueError, match='too weak'):
            asl_demo.train_landmarks()
        assert len(decoded) == count
        assert not list(runs.glob('hand2ear_landmarks_*'))
    assert set(checked) == {'train', 'val'} and all('test' not in p for p in decoded)
    assert (old / 'recognition.keras').read_bytes() == b'old'
