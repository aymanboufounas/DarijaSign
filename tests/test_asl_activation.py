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
