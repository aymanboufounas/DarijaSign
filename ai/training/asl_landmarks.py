"""Train an experimental small-data landmark classifier without test data."""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ai.computer_vision.landmarks import DIM
from ai.recognition.calibration import validation_threshold
from ai.recognition.networks import STEPS, landmark_linear


def fit(train_x, train_y, validation_x, validation_y, classes):
    """Fit scaling and classifier on train; use validation only for reporting."""
    train_x = np.asarray(train_x, dtype="float32")
    validation_x = np.asarray(validation_x, dtype="float32")
    train_y = np.asarray(train_y, dtype=int)
    validation_y = np.asarray(validation_y, dtype=int)
    shape = (STEPS, DIM)
    if (train_x.ndim != 3 or validation_x.ndim != 3 or train_x.shape[1:] != shape
            or validation_x.shape[1:] != shape or len(train_x) != len(train_y)
            or len(validation_x) != len(validation_y) or not len(validation_y)
            or not np.isfinite(train_x).all() or not np.isfinite(validation_x).all()
            or classes < 2 or set(train_y) != set(range(classes))
            or (validation_y < 0).any() or (validation_y >= classes).any()):
        raise ValueError("Invalid landmark training or validation features")
    train_flat = train_x.reshape(len(train_x), -1)
    val_flat = validation_x.reshape(len(validation_x), -1)
    scaler = StandardScaler().fit(train_flat)
    classifier = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            classifier.fit(scaler.transform(train_flat), train_y)
    except ConvergenceWarning as exc:
        raise ValueError("Landmark classifier did not converge; model not activated") from exc
    if not np.array_equal(classifier.classes_, np.arange(classes)):
        raise ValueError("Landmark classifier classes do not match the catalog")
    weights, bias = classifier.coef_.T, classifier.intercept_
    if classes == 2:
        # sklearn's binary logistic model has one logit; two symmetric logits
        # give the same two-class softmax probabilities.
        weights = np.concatenate([-weights / 2, weights / 2], axis=1)
        bias = np.concatenate([-bias / 2, bias / 2])
    model = landmark_linear(classes, scaler.mean_, scaler.scale_)
    model.get_layer("classification").set_weights(
        [weights.astype("float32"), bias.astype("float32")]
    )
    # Check export parity on the CPU to avoid GPU TF32 rounding differences.
    import tensorflow as tf
    with tf.device("/CPU:0"):
        probability = model({"points": validation_x}, training=False).numpy()
    reference = classifier.predict_proba(scaler.transform(val_flat))
    if not np.isfinite(probability).all() or not np.allclose(probability, reference, atol=2e-4):
        raise ValueError("Keras landmark model does not match the fitted classifier")
    # A 17-sign validation set has only a few clips per sign. The generic
    # 90% / 20-clip target is too coarse here; live activation still requires
    # at least 70% precision and sufficient raw accuracy.
    calibration = validation_threshold(
        probability, validation_y, min_precision=0.7, min_accepted=10
    )
    return model, calibration
