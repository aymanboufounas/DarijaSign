import cv2
import numpy as np

from ai.computer_vision.landmarks import DIM, detect, features
from vision.acquisition import compact, resample

VISUAL = ("cnn", "lstm", "bilstm", "cnn_lstm", "hybrid")
STEPS, SIZE = 16, 96


def encode(items, kind):
    if len(items) == 1 and kind != "cnn":
        raise ValueError("Ce modèle temporel exige une vidéo")
    frames = [items[len(items) // 2]] if kind == "cnn" else resample(items, STEPS)
    inputs = {}
    if kind in ("cnn", "cnn_lstm", "hybrid"):
        rgb = np.stack(
            [cv2.cvtColor(compact(f, SIZE), cv2.COLOR_BGR2RGB) for _, f in frames]
        )
        inputs["rgb"] = (rgb[0] if kind == "cnn" else rgb).astype("float32") / 255
    if kind in ("lstm", "bilstm", "hybrid"):
        inputs["points"] = features(
            np.stack([detect(f) for _, f in frames]), np.array([t for t, _ in frames])
        )
    return inputs


def network(kind, classes):
    from keras import Model, Sequential
    from keras import layers as L

    if kind not in VISUAL or classes < 2:
        raise ValueError("Architecture ou classes invalides")
    inputs, streams = {}, []
    if kind in ("cnn", "cnn_lstm", "hybrid"):
        shape = (SIZE, SIZE, 3)
        inputs["rgb"] = L.Input(shape if kind == "cnn" else (STEPS, *shape), name="rgb")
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
