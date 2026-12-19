"""Choose an abstention threshold using validation data, never the test set."""

import numpy as np


def ready_for_live(info):
    """Require validation evidence before automatically serving an ASL model."""
    if info.get("source_language") != "english" or "ASL-Citizen" not in info.get("dataset_sources", []):
        return True
    calibration = info.get("validation_calibration") or {}
    try:
        accuracy = float(calibration["top1_accuracy"])
        accepted = int(calibration["accepted"])
        precision = float(calibration["precision"])
    except (KeyError, TypeError, ValueError):
        return False
    return (np.isfinite(accuracy) and np.isfinite(precision)
            and accuracy >= 0.5 and accepted >= 5 and precision >= 0.7)


def validation_threshold(scores, labels, min_precision=0.9, min_accepted=20, floor=0.3):
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if (scores.ndim != 2 or len(scores) != len(labels) or not len(labels)
            or not np.isfinite(scores).all() or (labels < 0).any()
            or (labels >= scores.shape[1]).any()):
        raise ValueError("Scores de validation invalides")
    confidence = scores.max(axis=1)
    correct = scores.argmax(axis=1) == labels
    chosen = None
    for threshold in sorted({float(floor), *(float(x) for x in confidence if x >= floor)}):
        accepted = confidence >= threshold
        if accepted.sum() >= min_accepted and correct[accepted].mean() >= min_precision:
            chosen = threshold
            break
    threshold = 0.8 if chosen is None else chosen
    accepted = confidence >= threshold
    return {
        "threshold": threshold,
        "calibrated": chosen is not None,
        "accepted": int(accepted.sum()),
        "samples": len(labels),
        "precision": float(correct[accepted].mean()) if accepted.any() else None,
        "top1_accuracy": float(correct.mean()),
    }
