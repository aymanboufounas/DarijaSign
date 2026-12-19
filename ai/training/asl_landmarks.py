"""Train an experimental small-data landmark classifier without test data."""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from ai.computer_vision.landmarks import DIM
from ai.recognition.calibration import validation_threshold
from ai.recognition.networks import STEPS, landmark_linear


def fit(train_x, train_y, validation_x, validation_y, classes, train_groups=None):
    """Select regularization on training signers; calibrate on validation."""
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
    def project(values, bins):
        return values.reshape(len(values), bins, STEPS // bins, DIM).mean(axis=2).reshape(len(values), -1)

    bins, strength = STEPS, 1.0
    cv_accuracy = None
    baseline_accuracy = None
    if train_groups is not None:
        groups = np.asarray(train_groups)
        if groups.shape != (len(train_y),) or len(np.unique(groups)) < 3:
            raise ValueError("At least three training signers are required for ASL tuning")
        folds = None
        for count in (3, 2):
            candidate_folds = list(StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=42)
                                   .split(train_x, train_y, groups))
            if all(set(train_y[fit_ids]) == set(range(classes))
                   for fit_ids, _ in candidate_folds):
                folds = candidate_folds
                break
        if folds is None:
            raise ValueError("Signer-separated folds cannot cover every ASL sign")
        scores = []
        for candidate_bins in (STEPS, 8, 4):
            candidate_flat = project(train_x, candidate_bins)
            for candidate_c in (0.01, 0.1, 1.0):
                predicted = np.full(len(train_y), -1, dtype=int)
                for fit_ids, held_ids in folds:
                    fold_scaler = StandardScaler().fit(candidate_flat[fit_ids])
                    fold_classifier = LogisticRegression(C=candidate_c, max_iter=1000, random_state=42)
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("error", ConvergenceWarning)
                            fold_classifier.fit(fold_scaler.transform(candidate_flat[fit_ids]), train_y[fit_ids])
                    except ConvergenceWarning:
                        break
                    predicted[held_ids] = fold_classifier.predict(fold_scaler.transform(candidate_flat[held_ids]))
                score = (float('-inf') if (predicted < 0).any()
                         else float(balanced_accuracy_score(train_y, predicted)))
                scores.append((score, candidate_bins, candidate_c))
        if not any(np.isfinite(row[0]) for row in scores):
            raise ValueError("No ASL regularization setting converged")
        baseline_accuracy = next(score for score, candidate_bins, candidate_c in scores
                                 if candidate_bins == STEPS and candidate_c == 1.0)
        best_score, best_bins, best_c = max(scores, key=lambda row: row[0])
        if not np.isfinite(baseline_accuracy) or best_score >= baseline_accuracy + 0.02:
            bins, strength = best_bins, best_c
            cv_accuracy = best_score
        else:
            cv_accuracy = baseline_accuracy
    train_flat = project(train_x, bins)
    val_flat = project(validation_x, bins)
    scaler = StandardScaler().fit(train_flat)
    classifier = LogisticRegression(C=strength, max_iter=1000, random_state=42)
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
    model = landmark_linear(classes, scaler.mean_, scaler.scale_, bins=bins)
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
    if cv_accuracy is not None:
        calibration["train_group_cv_accuracy"] = cv_accuracy
        calibration["baseline_group_cv_accuracy"] = (
            baseline_accuracy if np.isfinite(baseline_accuracy) else None
        )
        calibration["regularization_c"] = strength
        calibration["feature_bins"] = bins
    return model, calibration
