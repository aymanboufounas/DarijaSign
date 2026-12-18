import numpy as np
import pandas as pd
import pytest

from ai.computer_vision.landmarks import DIM, N, features
from ai.preprocessing.corpus import build
from ai.recognition.networks import SIZE, STEPS, VISUAL, network
from ai.segmentation.regions import split_merge


def test_reviewed_and_grouped(synthetic_dataset, tmp_path):
    f, raw = synthetic_dataset
    with pytest.raises(ValueError):
        build(f, "test", raw=raw, output=tmp_path)
    pd.read_csv(f).assign(reviewed=True, rights_confirmed=True).to_csv(f, index=False)
    rows = build(f, "test", raw=raw, output=tmp_path)
    assert rows.groupby("signer_id").split.nunique().max() == 1
    assert len(pd.read_parquet(tmp_path / "test.parquet")) == 14


def test_occlusion_and_speed():
    points = np.zeros((3, N, 4), np.float32)
    points[:, 11:13, 3] = 1
    points[:, 12, 0] = 1
    points[[0, 2], 33, 3] = 1
    points[2, 33, 0] = 1
    out = features(points, np.array([0, 0.1, 0.2]))
    assert out.shape == (3, DIM) and np.isfinite(out).all()
    assert out[1, 33 * 3] == 0 and out[1, 3 * N + 33] == 0
    assert out[1, 7 * N + 33] == pytest.approx(5)
    assert not features(np.zeros_like(points), np.arange(3)).any()


@pytest.mark.parametrize("offset", [0, 40])
def test_light(offset):
    image = np.full((64, 64), offset, np.uint8)
    image[:, 32:] += 150
    assert np.array_equal(split_merge(image) > 0, image > 100)


@pytest.mark.parametrize("kind", [kind for kind in VISUAL if kind != "cnn_lstm_transfer"])
def test_visual_shapes(kind):
    model = network(kind, 3)
    data = {
        "points": np.ones((1, STEPS, DIM), np.float32),
        "rgb": np.ones((1, STEPS, SIZE, SIZE, 3), np.float32),
    }
    if kind == "cnn":
        data["rgb"] = data["rgb"][:, 0]
    result = model({i.name: data[i.name] for i in model.inputs}, training=False).numpy()
    assert result.shape == (1, 3) and np.isclose(result.sum(), 1)


def test_transfer_backbone_weights_and_roundtrip(tmp_path):
    import keras

    backbone = keras.applications.MobileNetV2(
        input_shape=(SIZE, SIZE, 3), include_top=False, pooling="avg", weights=None
    )
    weights = tmp_path / "fixture.weights.h5"
    backbone.save_weights(weights)
    with pytest.raises(ValueError, match="Poids MobileNetV2"):
        network("cnn_lstm_transfer", 3)
    model = network("cnn_lstm_transfer", 3, weights)
    frame_model = next(layer.layer for layer in model.layers if isinstance(layer, keras.layers.TimeDistributed))
    loaded_backbone = frame_model.layers[-1]
    assert not loaded_backbone.trainable
    assert np.array_equal(backbone.weights[0].numpy(), loaded_backbone.weights[0].numpy())
    inputs = {"rgb": np.zeros((1, STEPS, SIZE, SIZE, 3), np.float32)}
    before = model(inputs, training=False).numpy()
    model.save(tmp_path / "transfer.keras")
    restored = keras.models.load_model(tmp_path / "transfer.keras", compile=False)
    after = restored(inputs, training=False).numpy()
    assert before.shape == (1, 3) and np.allclose(before, after, atol=1e-5)


@pytest.mark.parametrize("kind", ["unet", "deeplabv3plus"])
def test_mask_dimensions(kind):
    from ai.segmentation.semantic import build

    model = build(kind, 64)
    assert model.output_shape == (None, 64, 64, 1)
