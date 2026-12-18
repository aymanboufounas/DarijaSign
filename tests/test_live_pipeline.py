"""Small offline fixtures test ingestion and orchestration without training models."""

import io
import json
from zipfile import ZipFile

import pandas as pd
import pytest

from ai.recognition import inference
from scripts import live_sources, pipeline


def test_full_acquisition_and_reuse(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    root = raw / "live-sources"
    revision = "a" * 40
    metadata = {
        "sha": revision,
        "siblings": [{"rfilename": "data/parallel.csv"}],
        "license": "fixture",
    }
    calls = []

    def download(url, path, sha):
        calls.append(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        if "mendeley.com" in url:
            inner = io.BytesIO()
            with ZipFile(inner, "w") as chunk:
                chunk.writestr("sample.mp4", b"fixture")
            with ZipFile(path, "w") as archive:
                archive.writestr("clips.zip", inner.getvalue())
                archive.writestr(
                    "labels.csv", "file,signer,ar,en\nsample.mp4,01,مثال,example\n"
                )
        else:
            assert revision in url
            path.write_text(
                "msa,darija_ar,fr,en\nمثال,متال,exemple,example\n", encoding="utf8"
            )

    monkeypatch.setattr(live_sources, "source_info", lambda key: metadata)
    monkeypatch.setattr(live_sources, "download", download)
    pipeline.prepare_sources(raw)
    pipeline.prepare_sources(raw)
    assert len(calls) == 2
    row = pipeline.read(root / "annotations.csv").iloc[0]
    assert row.signer_id == "01" and (raw / row.video_path).is_file()
    assert pipeline.read(root / "aligned.csv").iloc[0].english == "example"


def test_local_mosl_after_forbidden_preserves_doda(tmp_path, monkeypatch):
    root = tmp_path / "live-sources"
    root.mkdir()
    saved = b"already downloaded DODa\n"
    (root / "aligned.csv").write_bytes(saved)

    def forbidden(key):
        from urllib.error import HTTPError

        raise HTTPError("https://data.mendeley.com", 403, "Forbidden", {}, None)

    monkeypatch.setattr(live_sources, "source_info", forbidden)
    with pytest.raises(ValueError, match="mosl-v1.zip"):
        live_sources.acquire(root)
    with ZipFile(root / "mosl-v1.zip", "w") as archive:
        archive.writestr("sample.mp4", b"fixture")
        archive.writestr(
            "labels.csv", "file,signer,ar,en\nsample.mp4,01,مثال,example\n"
        )
    live_sources.acquire(root)
    assert (root / "aligned.csv").read_bytes() == saved
    assert len(pipeline.read(root / "annotations.csv")) == 1
    info = json.loads((root / (live_sources.MOSL + ".metadata.json")).read_text())
    assert info["license_review_required"] and info["sha256"]
    with pytest.raises(ValueError, match="reviewed"):
        pipeline.manifests(tmp_path, tmp_path / "manifests", False)


def test_extract_and_match(tmp_path):
    archive = tmp_path / "source.zip"
    folder = tmp_path / "review"
    with ZipFile(archive, "w") as z:
        z.writestr("folder/test.avi", b"fixture")
        z.writestr(
            "signs.csv",
            "Video Name,Signer ID,Arabic,English\ntest.avi,S1,مثال,example\n",
        )
        z.writestr("ignore.exe", b"unused")
    live_sources.unpack(archive, folder)
    assert not (folder / "ignore.exe").exists()
    rows = live_sources.signs(folder, raw=tmp_path)
    assert rows.video_path.tolist() == ["review/folder/test.avi"]
    assert rows.signer_id.tolist() == ["S1"]
    assert "reviewed" not in rows and "rights_confirmed" not in rows
    (folder / "test.avi").write_bytes(b"duplicate name")
    with pytest.raises(ValueError, match="ambiguë"):
        live_sources.signs(folder, raw=tmp_path)


def test_msl_metadata_layout(tmp_path):
    folder = tmp_path / live_sources.MSL
    video = folder / "videos" / "sign one.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"fixture")
    table = folder / "metadata.csv"
    table.write_text(
        "video_name;sign_label;sign_label_en;signer_id;file_path\n"
        "sign one;مرحبا;hello;signer_1;/content/drive/sign one.mp4\n",
        encoding="utf8",
    )
    rows = live_sources.signs(folder, raw=tmp_path)
    assert rows.video_path.tolist() == ["85hhbtykrp-v1/videos/sign one.mp4"]
    assert rows.arabic_label.tolist() == ["مرحبا"]
    assert rows.darija_label.tolist() == ["مرحبا"]


def test_archive_path(tmp_path):
    archive = tmp_path / "source.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("../escape.avi", b"fixture")
    with pytest.raises(ValueError, match="archive"):
        live_sources.unpack(archive, tmp_path / "out")
    assert not (tmp_path / "escape.avi").exists()


def test_doda_metadata(tmp_path):
    table = tmp_path / "aligned.csv"
    table.write_text(
        "MSA,Darija_ar,FR,ENG,generation_mode\nمثال,متال,exemple,example,human\n"
        "مثال,متال,exemple,example,exploratory\n",
        encoding="utf8",
    )
    result = live_sources.sentences([table])
    assert result.darija.tolist() == ["متال"] and "reviewed" not in result
    table.write_text(
        "darija,arabic_darija,FR,ENG\nمتال,متال,exemple,example\n", encoding="utf8"
    )
    with pytest.raises(ValueError, match="DODa"):
        live_sources.sentences([table])


def test_review_and_train_plan(tmp_path, synthetic_dataset, monkeypatch):
    annotation, raw = synthetic_dataset
    output = tmp_path / "manifests"
    staged = raw / "live-sources"
    staged.mkdir()
    data = pd.read_csv(annotation, keep_default_na=False)
    data["arabic_label"] = data.sign_id.map({"pattern-0": "دائرة", "pattern-1": "مربع"})
    data.to_csv(staged / "annotations.csv", index=False)
    sentences = pd.DataFrame(
        {
            "arabic": ["أنا", "هو", "هي"],
            "darija": ["أنا", "هو", "هي"],
            "french": ["je", "il", "elle"],
            "english": ["I", "he", "she"],
            "source": "synthetic-test",
        }
    )
    aligned = staged / "aligned.csv"
    sentences.to_csv(aligned, index=False)
    with pytest.raises(ValueError, match="reviewed"):
        pipeline.manifests(raw, output, False)
    names = pipeline.manifests(raw, output, True)
    assert names == pipeline.manifests(raw, output, True)
    visual = pd.read_csv(output / (names[0] + ".csv"))
    assert visual.groupby("signer_id").split.nunique().max() == 1
    assert set(visual.split) == {"train", "val", "test"}
    calls = []
    monkeypatch.setattr(
        pipeline.subprocess, "run", lambda args, check: calls.append(args)
    )
    pipeline.train(*names, output=output, runs=tmp_path / "runs")
    assert [args[6] for args in calls] == ["cnn_lstm", "darija", "french", "english"]
    assert all(args[3] == "ai.training.run" for args in calls)
    assert "reviewed" not in pd.read_csv(aligned)
    sentences.assign(rights_confirmed=False).to_csv(aligned, index=False)
    with pytest.raises(ValueError, match="rights_confirmed"):
        pipeline.manifests(raw, output, True)
    aligned.rename(raw / "aligned.csv")
    (staged / "annotations.csv").rename(raw / "annotations.csv")
    with pytest.raises(ValueError, match="reviewed"):
        pipeline.manifests(raw, output, True)


def test_auto_selection_and_missing_tokenizer(tmp_path, monkeypatch):
    monkeypatch.setattr(inference, "RUNS", tmp_path)
    assert set(inference.defaults()) == {"version"}
    for run, kind in [("first", "cnn_lstm"), ("bad", "cnn"), ("lang", "darija")]:
        folder = tmp_path / run
        folder.mkdir()
        info = {
            "run": run,
            "kind": kind,
            "file": "missing.keras",
            "classes": [{"arabic_label": "مثال"}],
        }
        (folder / "complete.json").write_text(json.dumps(info))
        (folder / info["file"]).touch()

    def mock_load(run, revision):
        if run == "bad":
            raise ValueError("checksum")
        return inference._metadata(run), None

    monkeypatch.setattr(inference, "_load", mock_load)
    state = inference.defaults()
    assert state["visual"] == "first" and "darija" not in state
    for name in ["arabic", "darija"]:
        (tmp_path / "lang" / (name + ".model")).touch()
    updated = inference.defaults()
    assert updated["darija"] == "lang" and updated["version"] != state["version"]
    (tmp_path / "lang" / "darija.model").unlink()
    assert inference.defaults() == state
