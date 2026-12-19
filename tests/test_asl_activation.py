import json

from ai.recognition import inference
from ai.recognition.calibration import ready_for_live


def asl(run, accuracy, accepted, precision):
    return {
        'run': run, 'kind': 'cnn_lstm_transfer', 'source_language': 'english',
        'dataset_sources': ['ASL-Citizen'],
        'classes': [{'sign_id': 'asl_hello', 'gloss': 'hello'},
                    {'sign_id': 'asl_no', 'gloss': 'no'}],
        'validation_calibration': {
            'top1_accuracy': accuracy, 'accepted': accepted, 'precision': precision,
        },
    }


def test_weak_asl_model_is_not_selected_for_live(monkeypatch):
    weak = asl('new_weak', 3 / 63, 0, None)
    older = asl('older_usable', 0.7, 10, 0.8)
    monkeypatch.setattr(inference, 'models', lambda: [weak, older])
    monkeypatch.setattr(inference, '_revision', lambda meta: (meta['run'],))
    loaded = []

    def load(run, revision):
        loaded.append(run)
        return next(item for item in (weak, older) if item['run'] == run), object()

    monkeypatch.setattr(inference, '_load', load)
    assert inference.defaults()['visual'] == 'older_usable'
    assert loaded == ['older_usable']


def test_asl_activation_requires_usable_validation():
    assert not ready_for_live(asl('weak', 3 / 63, 0, None))
    assert not ready_for_live(asl('low_precision', 0.6, 10, 0.6))
    assert not ready_for_live(asl('few_accepted', 0.6, 4, 0.9))
    assert ready_for_live(asl('good', 0.7, 10, 0.8))


def test_poor_heldout_report_prevents_live_selection(tmp_path, monkeypatch):
    newer = asl('newer', 0.7, 14, 0.71)
    older = asl('older', 0.7, 10, 0.8)
    report = tmp_path / 'newer'
    report.mkdir()
    (report / 'metrics.json').write_text(json.dumps({
        'run': 'newer', 'kind': 'cnn_lstm_transfer', 'samples': 207,
        'accuracy': 36 / 207,
    }))
    monkeypatch.setattr(inference, 'RUNS', tmp_path)
    monkeypatch.setattr(inference, 'models', lambda: [newer, older])
    monkeypatch.setattr(inference, '_revision', lambda meta: (meta['run'],))
    monkeypatch.setattr(inference, '_load', lambda run, revision: (
        next(item for item in (newer, older) if item['run'] == run), object()))
    assert inference.defaults()['visual'] == 'older'


def test_expanded_asl_model_waits_for_heldout_evaluation(tmp_path, monkeypatch):
    expanded = asl('expanded', 0.7, 14, 0.8)
    expanded['classes'] *= 6
    monkeypatch.setattr(inference, 'RUNS', tmp_path)
    assert not inference._heldout_usable(expanded)


def test_evaluated_low_accuracy_model_is_default_fallback(tmp_path, monkeypatch):
    evaluated = asl('measured', 0.56, 38, 0.71)
    evaluated['classes'] *= 9
    folder = tmp_path / 'measured'
    folder.mkdir()
    (folder / 'metrics.json').write_text(json.dumps({
        'run': 'measured', 'kind': 'cnn_lstm_transfer', 'samples': 207,
        'accuracy': 84 / 207,
    }))
    monkeypatch.setattr(inference, 'RUNS', tmp_path)
    monkeypatch.setattr(inference, 'models', lambda: [evaluated])
    monkeypatch.setattr(inference, 'load', lambda run: (evaluated, object()))
    monkeypatch.setattr(inference, '_revision', lambda info: (info['run'],))
    assert inference.experimental_asl_model() == {
        'run': 'measured', 'accuracy': 84 / 207, 'signs': 18,
    }
    assert not inference._heldout_usable(evaluated)
    assert inference.defaults()['visual'] == 'measured'
