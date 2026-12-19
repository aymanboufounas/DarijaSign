from pathlib import Path

import cv2
import numpy as np

from ai.computer_vision.landmarks import DIM, detect, features
from vision.acquisition import compact, resample

VISUAL = ("cnn", "lstm", "bilstm", "cnn_lstm", "cnn_lstm_transfer", "hybrid", "asl_landmarks")
STEPS, SIZE = 16, 96


def encode(items, kind):
    if len(items) == 1 and kind != "cnn":
        raise ValueError("Ce modèle temporel exige une vidéo")
    frames = [items[len(items) // 2]] if kind == "cnn" else resample(items, STEPS)
    inputs = {}
    if kind in ("cnn", "cnn_lstm", "cnn_lstm_transfer", "hybrid"):
        rgb = np.stack(
            [cv2.cvtColor(compact(f, SIZE), cv2.COLOR_BGR2RGB) for _, f in frames]
        )
        inputs["rgb"] = (rgb[0] if kind == "cnn" else rgb).astype("float32") / 255
    if kind in ("lstm", "bilstm", "hybrid", "asl_landmarks"):
        inputs["points"] = features(
            np.stack([detect(f) for _, f in frames]), np.array([t for t, _ in frames])
        )
    return inputs


def landmark_linear(classes, mean=None, scale=None, bins=STEPS):
    """A small, explicitly float32 Keras classifier over normalized landmarks."""
    from keras import Model
    from keras import layers as L

    if bins not in (4, 8, STEPS):
        raise ValueError("Invalid landmark time resolution")
    size = bins * DIM
    mean = np.zeros(size, dtype="float32") if mean is None else np.asarray(mean, dtype="float32")
    scale = np.ones(size, dtype="float32") if scale is None else np.asarray(scale, dtype="float32")
    if (mean.shape != (size,) or scale.shape != (size,)
            or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError("Paramètres de normalisation invalides")
    points = L.Input((STEPS, DIM), name="points", dtype="float32")
    temporal = (points if bins == STEPS else
                L.AveragePooling1D(pool_size=STEPS // bins, strides=STEPS // bins,
                                   dtype="float32")(points))
    flat = L.Flatten(dtype="float32")(temporal)
    normalized = L.Normalization(axis=-1, mean=mean, variance=scale ** 2, dtype="float32")(flat)
    output = L.Dense(classes, activation="softmax", name="classification", dtype="float32")(normalized)
    return Model({"points": points}, output, name="asl_landmarks")


def network(kind, classes, backbone_weights=None):
    from keras import Model, Sequential
    from keras import layers as L

    if kind not in VISUAL or classes < 2:
        raise ValueError("Architecture ou classes invalides")
    if kind == "asl_landmarks":
        return landmark_linear(classes)
    inputs, streams = {}, []
    if kind in ("cnn", "cnn_lstm", "cnn_lstm_transfer", "hybrid"):
        shape = (SIZE, SIZE, 3)
        inputs["rgb"] = L.Input(shape if kind == "cnn" else (STEPS, *shape), name="rgb")
        if kind == "cnn_lstm_transfer":
            from keras.applications import MobileNetV2

            if not backbone_weights or not Path(backbone_weights).is_file():
                raise ValueError("Poids MobileNetV2 locaux requis pour le modèle transfer")
            backbone = MobileNetV2(
                input_shape=shape,
                include_top=False,
                pooling="avg",
                weights=str(backbone_weights),
            )
            backbone.trainable = False
            # encode() returns RGB in [0, 1]; MobileNetV2 expects [-1, 1].
            cnn = Sequential([L.Input(shape), L.Rescaling(2.0, offset=-1.0), backbone])
        else:
            cnn = Sequential(
                [
                    L.Input(shape),
                    *[
                        layer
                        for channels in (24, 48, 96)
                        for layer in (
                            L.Conv2D(channels, 3, padding="same", use_bias=False),
                            L.BatchNormalization(),
                            L.Activation("relu"),
                            L.MaxPool2D(),
                        )
                    ],
                    L.GlobalAveragePooling2D(),
                ]
            )
        streams.append(
            cnn(inputs["rgb"])
            if kind == "cnn"
            else L.TimeDistributed(cnn)(inputs["rgb"])
        )
    if kind in ("lstm", "bilstm", "hybrid"):
        inputs["points"] = L.Input((STEPS, DIM), name="points")
        streams.append(L.Dense(96, activation="relu")(inputs["points"]))
    x = streams[0] if len(streams) == 1 else L.Concatenate()(streams)
    if kind != "cnn":
        unit = L.LSTM(96)
        x = L.Bidirectional(unit)(x) if kind in ("bilstm", "hybrid") else unit(x)
    out = L.Dense(classes, activation="softmax", dtype="float32")(L.Dropout(0.35)(x))
    return Model(inputs, out, name=kind)
