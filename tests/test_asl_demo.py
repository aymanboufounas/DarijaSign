import io
import sys
import zipfile

import cv2
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ai.recognition import inference
from backend import app
from scripts import asl_demo
from remotezip import RemoteIOError


def fake_archive(path, signs=None):
    signs = asl_demo.SIGNS if signs is None else signs
    with zipfile.ZipFile(path, 'w') as archive:
        for split, signers in [('train', range(8)), ('val', range(8, 10)), ('test', range(10, 12))]:
            rows = []
            for sign in signs:
                for person in signers:
                    name = f'{person}-{sign}.mp4'
                    archive.writestr('ASL_Citizen/videos/' + name, name.encode())
                    rows.append({'Participant ID': f'p{person}', 'Video file': name, 'Gloss': sign})
            csv = pd.DataFrame(rows).to_csv(index=False)
            archive.writestr(f'ASL_Citizen/splits/{split}.csv', csv)


def test_import_preserves_participant_splits_and_existing_files(tmp_path, monkeypatch):
    archive = tmp_path / 'fixture.zip'
    fake_archive(archive)
    raw = tmp_path / 'raw'
    raw.mkdir()
    output = tmp_path / 'manifests'
    monkeypatch.setattr(asl_demo, 'probe', lambda path: (1.0, 30.0))
    opener = lambda *args, **kwargs: zipfile.ZipFile(archive)
    path = asl_demo.prepare(raw, output, opener)
    table = pd.read_csv(path, keep_default_na=False)
    assert len(table) == 12 * len(asl_demo.SIGNS)
    assert table.groupby('signer_id').split.nunique().max() == 1
    assert set(table.gloss) == set(asl_demo.SIGNS.values())
    assert table.dataset_source.eq('ASL-Citizen').all()
    assert table.arabic_label.eq('').all()
    assert asl_demo.prepare(raw, output, opener).read_bytes() == path.read_bytes()
    first = raw / table.iloc[0].video_path
    first.write_bytes(b'modified')
    with pytest.raises(ValueError, match='differs'):
        asl_demo.prepare(raw, output, opener)
    assert first.read_bytes() == b'modified'


def test_import_skips_unavailable_extra_signs(tmp_path, monkeypatch):
    archive = tmp_path / 'fixture.zip'
    selected = {**asl_demo.CORE_SIGNS, 'PLEASE': 'please'}
    fake_archive(archive, selected)
    monkeypatch.setattr(asl_demo, 'probe', lambda path: (1.0, 30.0))
    table = pd.read_csv(asl_demo.prepare(tmp_path / 'raw', tmp_path / 'manifests',
                                        lambda *a, **k: zipfile.ZipFile(archive)))
    assert set(table.gloss) == set(selected.values())


def test_import_retries_transient_remote_failure(tmp_path, monkeypatch):
    archive = tmp_path / 'fixture.zip'
    fake_archive(archive)
    monkeypatch.setattr(asl_demo, 'probe', lambda path: (1.0, 30.0))
    original = asl_demo.acquire_clip
    calls, delays = [], []

    def flaky(*args):
        calls.append(args[1])
        if len(calls) <= 2:
            raise RemoteIOError('temporary DNS failure')
        return original(*args)

    monkeypatch.setattr(asl_demo, 'acquire_clip', flaky)
    monkeypatch.setattr(asl_demo.time, 'sleep', delays.append)
    asl_demo.prepare(tmp_path / 'raw', tmp_path / 'manifests',
                     lambda *a, **k: zipfile.ZipFile(archive))
    assert calls[:3] == [calls[0]] * 3
    assert delays == [2, 4]


def test_import_skips_extra_sign_with_unreadable_videos(tmp_path, monkeypatch):
    archive = tmp_path / 'fixture.zip'
    fake_archive(archive)
    monkeypatch.setattr(asl_demo, 'probe', lambda path: (
        (22.0 if path.name in {f'{person}-PLEASE.mp4' for person in range(4)} else 1.0), 30.0))
    table = pd.read_csv(asl_demo.prepare(tmp_path / 'raw', tmp_path / 'manifests',
                                        lambda *a, **k: zipfile.ZipFile(archive)))
    assert 'please' not in set(table.gloss)
    assert 'water' in set(table.gloss)


def test_download_requires_explicit_research_license(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['asl_demo', 'prepare'])
    monkeypatch.setattr(asl_demo, 'prepare', lambda: pytest.fail('License check bypassed'))
    with pytest.raises(SystemExit) as exc:
        asl_demo.main()
    assert exc.value.code == 1


def test_invalid_duration_is_skipped_without_losing_split_integrity(tmp_path, monkeypatch):
    archive = tmp_path / 'fixture.zip'
    fake_archive(archive)
    raw = tmp_path / 'raw'
    raw.mkdir()
    monkeypatch.setattr(asl_demo, 'probe', lambda path: (22.0 if path.name == '7-HELLO.mp4' else 1.0, 30.0))
    path = asl_demo.prepare(raw, tmp_path / 'manifests', lambda *a, **k: zipfile.ZipFile(archive))
    data = pd.read_csv(path, keep_default_na=False)
    assert len(data) == 12 * len(asl_demo.SIGNS) - 1
    assert '7-HELLO.mp4' not in set(data.video_path.str.rsplit('/', n=1).str[-1])
    assert data.groupby('signer_id').split.nunique().max() == 1


def test_english_recognition_does_not_use_arabic_translator(monkeypatch):
    class Output:
        def numpy(self):
            return np.array([[0.95, 0.05]])
    class Classifier:
        def __call__(self, inputs, training=False):
            return Output()
    meta = {'kind': 'cnn_lstm_transfer', 'source_language': 'english', 'classes': [
        {'sign_id': 'asl_hello', 'gloss': 'hello'}, {'sign_id': 'asl_no', 'gloss': 'no'}]}
    monkeypatch.setattr(inference, 'load', lambda run: (meta, Classifier()))
    monkeypatch.setattr(inference, 'detect', lambda frame: np.ones((87, 4)))
    monkeypatch.setattr(inference, 'encode', lambda items, kind: {'rgb': np.zeros((1,), np.float32)})
    monkeypatch.setattr(inference, 'text_to_text', lambda *args: pytest.fail('Arabic translator used'))
    items = [(0, np.zeros((4, 4, 3))), (1, np.zeros((4, 4, 3)))]
    english = inference.recognize(items, 'run', 'english')
    assert english['translation'] == 'hello' and english['translation_status'] == 'ok'
    other = inference.recognize(items, 'run', 'darija')
    assert other['translation'] == 'سلام' and other['translation_engine'] == 'gloss_dictionary'


def test_health_exposes_english_without_a_translation_model(monkeypatch):
    monkeypatch.setattr(app, 'defaults', lambda: {'visual': 'asl', 'version': 'v1'})
    monkeypatch.setattr(app, 'models', lambda: [{'run': 'asl', 'source_language': 'english',
                                                'dataset_sources': ['ASL-Citizen'],
                                                'classes': [{'sign_id': 'asl_hello'}, {'sign_id': 'asl_no'}]}])
    live = app.live_health()['live']
    assert live['languages'] == ['english', 'darija']
    assert '2 isolated signs' in live['recognition_scope']


def test_english_camera_waits_for_a_longer_sign_window(monkeypatch):
    monkeypatch.setattr(app, 'defaults', lambda: {'visual': 'asl', 'version': 'v1'})
    monkeypatch.setattr(app, 'models', lambda: [{'run': 'asl', 'source_language': 'english'}])
    def recognize(items, run, language, translator):
        assert len(items) == 32 and run == 'asl' and language == 'english'
        return {'status': 'recognized', 'gloss': 'hello', 'translation': 'hello'}
    monkeypatch.setattr(app, 'recognize', recognize)
    jpg = cv2.imencode('.jpg', np.zeros((72, 96, 3), np.uint8))[1].tobytes()
    with TestClient(app.live_app) as client:
        with client.websocket_connect('/ws/live?language=english') as socket:
            for index in range(32):
                socket.send_bytes(jpg)
                result = socket.receive_json()
                if index < 31:
                    assert result['status'] == 'capturing'
            assert result['translation'] == 'hello'


def test_sample_displays_windows_host_path(tmp_path, monkeypatch, capsys):
    archive = tmp_path / 'fixture.zip'
    fake_archive(archive)
    raw = tmp_path / 'raw'
    raw.mkdir()
    monkeypatch.setattr(asl_demo, 'probe', lambda path: (1.0, 30.0))
    output = tmp_path / 'manifests'
    asl_demo.prepare(raw, output, lambda *a, **k: zipfile.ZipFile(archive))
    monkeypatch.setattr(asl_demo, 'MANIFESTS', output)
    monkeypatch.setenv('HAND2EAR_HOST_ROOT', r'C:\Users\ayman\DarijaSign-')
    capsys.readouterr()
    asl_demo.sample()
    text = capsys.readouterr().out
    assert 'Expected English word:' in text
    assert text.count('Expected English word:') == len(asl_demo.SIGNS)
    assert all(f'Expected English word: {sign}' in text for sign in asl_demo.SIGNS.values())
    assert r'C:\Users\ayman\DarijaSign-\data\raw\asl-citizen\clips' in text


def test_diagnostic_uses_only_validation_and_reports_rejections(tmp_path, monkeypatch, capsys):
    from scripts.prepare_dataset import digest
    from ai.recognition import inference, networks

    path = tmp_path / 'demo.csv'
    path.write_text('manifest', encoding='utf8')
    rows = pd.DataFrame([
        {'split': 'train', 'video_path': 'training', 'sign_id': 'a'},
        {'split': 'val', 'video_path': 'validation-a', 'sign_id': 'a'},
        {'split': 'val', 'video_path': 'validation-b', 'sign_id': 'b'},
        {'split': 'test', 'video_path': 'held-out', 'sign_id': 'a'},
    ])
    info = {'run': 'demo', 'kind': 'cnn_lstm_transfer', 'source_language': 'english',
            'dataset': 'demo', 'sha256': digest(path), 'dataset_sources': ['ASL-Citizen'],
            'classes': [{'sign_id': 'a', 'gloss': 'hello'}, {'sign_id': 'b', 'gloss': 'no'}],
            'confidence_threshold': 0.8, 'validation_calibration': {'calibrated': False}}
    class Output:
        def numpy(self):
            return np.array([[0.6, 0.4]])
    class Model:
        def __call__(self, inputs, training=False):
            return Output()
    seen = []
    monkeypatch.setattr(asl_demo, 'MANIFESTS', tmp_path)
    monkeypatch.setattr(asl_demo, 'manifest', lambda _: rows)
    monkeypatch.setattr(asl_demo, 'verify_sources', lambda table, raw: seen.extend(table.video_path))
    monkeypatch.setattr(asl_demo, 'video_path', lambda name, raw: name)
    monkeypatch.setattr(asl_demo, 'clip', lambda name, size, length: [(0, name), (1, name)])
    monkeypatch.setattr(networks, 'encode', lambda items, kind: {'rgb': np.array([1.0])})
    monkeypatch.setattr(inference, 'models', lambda: [info])
    monkeypatch.setattr(inference, 'load', lambda run: (info, Model()))
    monkeypatch.setattr(inference, 'recognize', lambda items, *args, **kwargs:
                        {'status': 'no_sign' if items[0][1] == 'validation-b' else 'unknown'})
    asl_demo.diagnose()
    output = capsys.readouterr().out
    assert seen == ['validation-a', 'validation-b']
    assert '1/2 (50.0%)' in output and "'no_sign': 1" in output and "'unknown': 1" in output
    assert 'Expected no -> hello 1' in output
