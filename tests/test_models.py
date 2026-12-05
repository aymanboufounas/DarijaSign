import pytest

from models.inference import Registry
from models.training import manifest, train, verify_sources
from scripts.prepare_dataset import prepare
from settings import load_config
from vision.acquisition import clip


def test_classical_model_artifact_labeling_and_rejection(synthetic_dataset, tmp_path):
    annotations, raw = synthetic_dataset
    output, models = tmp_path / "signs.csv", tmp_path / "models"
    prepare(annotations, raw, output, 2, 5, 42)
    table = manifest(output)
    config = load_config() | {"sequence_length": 8, "image_size": 48}
    train(table, raw, models, "fixture", "svm", config)
    test_path = raw / table.loc[table.split.eq("test"), "video_path"].iloc[0]
    items = clip(test_path, config["image_size"], 5)
    registry = Registry(models, config | {"confidence_threshold": 0})
    accepted = registry.predict(items, smooth=True)
    assert accepted["status"] == "recognized"
    assert accepted["sign_id"] in set(table.sign_id)
    assert accepted["model_version"] == "fixture"
    assert accepted["start_timestamp"] < accepted["end_timestamp"]
    assert len(accepted["top_predictions"]) == 2
    rejected = Registry(models, config | {"confidence_threshold": 1}).predict(items)
    assert rejected["status"] == "unknown"
    assert rejected["sign_id"] is None and len(rejected["top_predictions"]) == 2
    test_path.write_bytes(b"changed content")
    with pytest.raises(ValueError, match="modifiée"):
        verify_sources(table, raw)
