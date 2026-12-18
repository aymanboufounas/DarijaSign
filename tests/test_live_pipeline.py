"""Small offline fixtures test ingestion and orchestration without training models."""

import io
import json
from zipfile import ZipFile

import numpy as np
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
    monkeypatch.setattr(pipeline, "manifests", lambda *args, **kwargs: [])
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
    assert rows.darija_label.tolist() == [""]


def test_msl_exported_metadata_and_local_archive(tmp_path, monkeypatch):
    root = tmp_path / "raw" / "live-sources"
    root.mkdir(parents=True)
    aligned = b"previously downloaded DODa\n"
    (root / "aligned.csv").write_bytes(aligned)
    archive = root / "MSL-DataSet.zip"
    with ZipFile(archive, "w") as z:
        z.writestr(
            "MSL-DataSet/metadata.csv",
            "\ufeffvideo_ID,video_path,annotation_path,keypoint_path,text\n"
            "v1,MSL-DataSet\\videos\\v1.mp4,MSL-DataSet\\annotations\\v1.txt,MSL-DataSet\\keypoints\\v1.npy,رضيع\n"
            "v10,MSL-DataSet\\videos\\v10.mp4,MSL-DataSet\\annotations\\v10.txt,MSL-DataSet\\keypoints\\v10.npy,بقرة\n"
            "v11,MSL-DataSet\\videos\\v11.mp4,MSL-DataSet\\annotations\\v11.txt,MSL-DataSet\\keypoints\\v11.npy,بقرة\n",
        )
        points = io.BytesIO()
        np.save(points, np.ones((2, 75, 3), dtype=np.float32))
        for video in ("v1", "v10", "v11"):
            z.writestr(f"MSL-DataSet/videos/{video}.mp4", video.encode())
            z.writestr(f"MSL-DataSet/keypoints/{video}.npy", points.getvalue())

    def unexpected(*args, **kwargs):
        pytest.fail("Local MSL and cached DODa must not trigger network requests")

    monkeypatch.setattr(live_sources, "source_info", unexpected)
    monkeypatch.setattr(live_sources, "download", unexpected)
    live_sources.acquire(root)
    rows = pipeline.read(root / "annotations.csv")
    assert rows.arabic_label.tolist() == ["رضيع", "بقرة", "بقرة"]
    assert rows.sign_id.tolist() == rows.gloss.tolist() == rows.arabic_label.tolist()
    assert rows.signer_id.eq("").all() and rows.darija_label.eq("").all()
    assert rows.dataset_source.eq(live_sources.MSL).all()
    assert all((root.parent / name).is_file() for name in rows.video_path)
    assert "reviewed" not in rows and "rights_confirmed" not in rows
    info = json.loads((root / (live_sources.MSL + ".metadata.json")).read_text())
    assert info["sha256"] == live_sources.digest(archive)
    assert info["license_review_required"]
    before = (root / "annotations.csv").read_bytes()
    live_sources.acquire(root)
    assert (root / "annotations.csv").read_bytes() == before
    assert (root / "aligned.csv").read_bytes() == aligned


@pytest.mark.parametrize("text", ["", "baby"])
def test_msl_missing_arabic_label(tmp_path, text):
    folder = tmp_path / live_sources.MSL
    folder.mkdir()
    (folder / "v1.mp4").write_bytes(b"fixture")
    (folder / "metadata.csv").write_text(
        f"video_ID,video_path,annotation_path,keypoint_path,text\nv1,v1.mp4,v1.txt,v1.npy,{text}\n"
    )
    with pytest.raises(ValueError, match="annotations incomplètes"):
        live_sources.signs(folder, raw=tmp_path)


@pytest.mark.parametrize("ratios", [(0.7, 0.15, 0.15), (0.5, 0.25, 0.25)])
def test_unknown_signers_use_video_partitions(synthetic_dataset, tmp_path, ratios):
    from ai.preprocessing.corpus import build
    from models.training import manifest, split_protocol

    source, raw = synthetic_dataset
    rows = pipeline.read(source)
    rows["signer_id"] = ""
    rows["reviewed"] = rows["rights_confirmed"] = "true"
    rows.to_csv(source, index=False)
    output = tmp_path / "manifests"
    built = build(source, "unknown", raw=raw, output=output, ratios=ratios)
    assert len(built) == 14 and built.signer_id.eq("").all()
    assert split_protocol(manifest(output / "unknown.csv")) == "video_stratified"
    assert set(built.split) == {"train", "val", "test"}
    assert built.groupby("split").sign_id.nunique().eq(2).all()
    assert built.sha256.nunique() == len(built)
    issues = pipeline.read(output / "unknown_issues.csv")
    assert "no_signer_metadata_evaluation_not_signer_independent" in set(issues.issue)
    rows.loc[0, "signer_id"] = "documented-person"
    rows.to_csv(source, index=False)
    with pytest.raises(ValueError, match="partiellement"):
        build(source, "partial", raw=raw, output=output)


def test_unknown_signers_accept_three_examples_per_class(synthetic_dataset, tmp_path):
    from ai.preprocessing.corpus import build

    source, raw = synthetic_dataset
    rows = pipeline.read(source).groupby("sign_id", group_keys=False).head(3).copy()
    rows["signer_id"] = ""
    rows["reviewed"] = rows["rights_confirmed"] = "true"
    rows.to_csv(source, index=False)

    built = build(source, "three", raw=raw, output=tmp_path)
    assert len(built) == 6
    assert built.groupby(["sign_id", "split"]).size().eq(1).all()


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
