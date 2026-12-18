import json

import pandas as pd
import py7zr
import pytest

from scripts import karsl_demo, pipeline, pretrained
from scripts.prepare_dataset import digest


def test_acquire_local_archives_without_overwriting(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    root = raw / "karsl-demo"
    downloads = root / "downloads"
    downloads.mkdir(parents=True)
    labels = downloads / "KARSL-502_Labels.xlsx"
    pd.DataFrame({
        "SignID": list(range(171, 176)),
        "Sign-Arabic": ["يبني", "يكسر", "يمشي", "يحب", "يكره"],
        "Sign-English": ["build", "break", "walk", "love", "hate"],
    }).to_excel(labels, index=False)
    monkeypatch.setattr(karsl_demo, "LABELS", ("labels", digest(labels)))
    archives = {}
    for signer in ("01", "02", "03"):
        archive = downloads / f"{signer}-0171-0190.7z"
        with py7zr.SevenZipFile(archive, "w") as z:
            for sign in karsl_demo.CLASSES:
                for index in range(5):
                    z.writestr(f"fixture-{signer}-{sign}-{index}", f"{sign}/{index}.mp4")
        archives[signer] = (signer, digest(archive))
    monkeypatch.setattr(karsl_demo, "ARCHIVES", archives)
    monkeypatch.setattr(karsl_demo, "download", lambda *a, **k: pytest.fail("Unexpected network"))
    output = karsl_demo.acquire(root, raw)
    frame = pd.read_csv(output, keep_default_na=False)
    assert len(frame) == 75
    assert frame.signer_id.nunique() == 3 and frame.sign_id.nunique() == 5
    assert frame.dataset_source.eq(karsl_demo.SOURCE).all()
    assert "reviewed" not in frame and "rights_confirmed" not in frame
    assert all((raw / name).is_file() for name in frame.video_path)
    before = output.read_bytes()
    assert karsl_demo.acquire(root, raw).read_bytes() == before
    output.write_text("changed", encoding="utf8")
    with pytest.raises(ValueError, match="existante modifiée"):
        karsl_demo.acquire(root, raw)
    assert output.read_text(encoding="utf8") == "changed"


def test_karsl_pipeline_isolated_from_existing_msl(tmp_path, synthetic_dataset, monkeypatch):
    annotation, raw = synthetic_dataset
    (raw / "live-sources").mkdir()
    (raw / "karsl-demo").mkdir()
    frame = pd.read_csv(annotation, keep_default_na=False)
    frame["arabic_label"] = frame.sign_id.map({"pattern-0": "مثال", "pattern-1": "تجربة"})
    frame["dataset_source"] = karsl_demo.SOURCE
    frame.to_csv(raw / "karsl-demo" / "annotations.csv", index=False)
    old = raw / "live-sources" / "annotations.csv"
    old.write_text("existing Moroccan corpus", encoding="utf8")
    aligned = pd.DataFrame({
        "arabic": ["أنا", "هو", "هي"], "darija": ["أنا", "هو", "هي"],
        "french": ["je", "il", "elle"], "english": ["I", "he", "she"],
        "source": ["fixture"] * 3,
    })
    aligned.to_csv(raw / "live-sources" / "aligned.csv", index=False)
    monkeypatch.setattr(karsl_demo, "acquire", lambda folder, root: folder / "annotations.csv")
    pipeline.prepare_sources(raw, dataset_source="karsl")
    assert old.read_text(encoding="utf8") == "existing Moroccan corpus"
    assert pipeline.prepare_marker(raw, "karsl").is_file()
    with pytest.raises(ValueError, match="reviewed"):
        pipeline.manifests(raw, tmp_path / "manifests", False, dataset_source="karsl")
    names = pipeline.manifests(raw, tmp_path / "manifests", True, dataset_source="karsl")
    result = pd.read_csv(tmp_path / "manifests" / f"{names[0]}.csv")
    assert result.groupby("signer_id").split.nunique().max() == 1
    assert set(result.split) == {"train", "val", "test"}


def test_pretrained_download_and_checksum(tmp_path, monkeypatch):
    path = tmp_path / "weights.h5"
    sample = b"fixture weights"
    import hashlib
    monkeypatch.setattr(pretrained, "SHA256", hashlib.sha256(sample).hexdigest())
    calls = []
    def download(url, target, checksum):
        calls.append(url)
        target.write_bytes(sample)
    monkeypatch.setattr(pretrained, "download", download)
    pretrained.acquire(path)
    pretrained.acquire(path)
    assert len(calls) == 1
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Empreinte"):
        pretrained.acquire(path)


def test_transfer_training_dispatch_and_local_weight_path(tmp_path, monkeypatch):
    output = tmp_path / "manifests"
    output.mkdir()
    for name in ("visual", "parallel"):
        (output / (name + ".csv")).write_text(name, encoding="utf8")
    weights = tmp_path / "weights.h5"
    monkeypatch.setattr(pipeline, "verify_backbone", lambda path: "a" * 64)
    calls = []
    monkeypatch.setattr(pipeline.subprocess, "run", lambda args, check: calls.append(args))
    pipeline.train("visual", "parallel", output=output, runs=tmp_path / "runs",
                   visual_kind="cnn_lstm_transfer", backbone_weights=str(weights))
    assert [call[6] for call in calls] == ["cnn_lstm_transfer", "darija", "french", "english"]
    assert calls[0][-2:] == ["--backbone-weights", str(weights)]
    assert calls[0][4].endswith("_aaaaaaaa")


def test_trainer_checks_transfer_weights_before_gpu(tmp_path, monkeypatch):
    from ai.training import run

    (tmp_path / "visual.csv").write_text("dummy", encoding="utf8")
    monkeypatch.setattr(run, "MANIFESTS", tmp_path)
    def reject(path):
        assert path == tmp_path / "weights.h5"
        raise ValueError("weight check reached")
    monkeypatch.setattr(run, "verify_backbone", reject)
    with pytest.raises(ValueError, match="weight check reached"):
        run.train("experiment", "visual", "cnn_lstm_transfer", backbone_weights=str(tmp_path / "weights.h5"))


def test_evaluation_selects_latest_completed_karsl(monkeypatch, capsys):
    from scripts import evaluate_karsl

    monkeypatch.setattr(evaluate_karsl, "models", lambda: [
        {"run": "other", "kind": "cnn_lstm", "dataset_sources": []},
        {"run": "karsl", "kind": "cnn_lstm_transfer", "dataset_sources": [karsl_demo.SOURCE]},
    ])
    monkeypatch.setattr(evaluate_karsl, "evaluate", lambda run: {
        "samples": 10, "accuracy": 0.5, "signers": 1, "matrix": [[5, 2], [0, 0]],
    } if run == "karsl" else pytest.fail("Wrong model"))
    evaluate_karsl.main()
    assert "50.0%" in capsys.readouterr().out
