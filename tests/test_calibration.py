import numpy as np
import pytest

from ai.recognition.calibration import validation_threshold


def test_calibration_uses_validation_precision_and_abstains():
    scores = np.array([[0.9, 0.1]] * 18 + [[0.7, 0.3]] * 2 + [[0.6, 0.4]] * 5)
    labels = np.array([0] * 20 + [1] * 5)
    result = validation_threshold(scores, labels, min_precision=0.9, min_accepted=20)
    assert result["calibrated"] and result["threshold"] == 0.7
    assert result["accepted"] == 20 and result["precision"] == 1.0
    assert result["samples"] == 25


def test_smaller_validation_set_can_reject_low_confidence_errors():
    scores = [[0.9, 0.1]] * 10 + [[0.6, 0.4]] * 10
    labels = [0] * 10 + [1] * 10
    result = validation_threshold(scores, labels, min_precision=0.7, min_accepted=10)
    assert result['calibrated']
    assert result['threshold'] == 0.9
    assert result['accepted'] == 10
    assert result['precision'] == 1.0
    assert result['samples'] == 20


def test_calibration_falls_back_when_validation_is_too_small_or_inaccurate():
    result = validation_threshold([[0.6, 0.4]] * 3, [0, 0, 1])
    assert result["threshold"] == 0.8 and not result["calibrated"]
    with pytest.raises(ValueError, match="Scores"):
        validation_threshold([[float("nan"), 0.1]], [0])
