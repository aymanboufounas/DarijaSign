"""Personal camera clips must never enter the official evaluation splits."""

import pandas as pd
import pytest

from scripts import asl_personal
from scripts.prepare_dataset import digest


def test_personal_manifest_keeps_official_evaluation_partitions(tmp_path, monkeypatch):
    raw, output = tmp_path / "raw", tmp_path / "manifests"
    output.mkdir()
    base = []
    for split in ("train", "val", "test"):
        for sign_id in ("asl_hello", "asl_no"):
            path = raw / "asl-citizen" / "clips" / f"{split}_{sign_id}.mp4"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"{split}_{sign_id}".encode())
            base.append(dict(video_path=path.relative_to(raw).as_posix(), sign_id=sign_id,
                             gloss=sign_id.removeprefix("asl_"), arabic_label="", darija_label="",
                             signer_id=split, dataset_source=asl_personal.SOURCE,
                             split=split, sha256=digest(path), duration="2", fps="15"))
    pd.DataFrame(base).to_csv(output / (asl_personal.NAME + ".csv"), index=False)
    for sign_id in ("asl_hello", "asl_no"):
        folder = raw / "asl-citizen" / "personal" / sign_id
        folder.mkdir(parents=True)
        for index in range(3):
            (folder / f"{index}.webm").write_bytes(f"{sign_id}_{index}".encode())
    monkeypatch.setattr(asl_personal, "probe", lambda path: (3.5, 15))

    path = asl_personal.prepare(raw, output)
    result = pd.read_csv(path, dtype=str, keep_default_na=False)
    original = pd.read_csv(output / (asl_personal.NAME + ".csv"), dtype=str, keep_default_na=False)
    assert result[result.split == "val"].reset_index(drop=True).equals(
        original[original.split == "val"].reset_index(drop=True))
    assert result[result.split == "test"].reset_index(drop=True).equals(
        original[original.split == "test"].reset_index(drop=True))
    assert result[result.dataset_source == asl_personal.PERSONAL_SOURCE].split.eq("train").all()


def test_personal_manifest_requires_multiple_examples_per_sign(tmp_path, monkeypatch):
    raw, output = tmp_path / "raw", tmp_path / "manifests"
    output.mkdir()
    base = []
    for split in ("train", "val", "test"):
        for sign_id in ("asl_hello", "asl_no"):
            base.append(dict(video_path=f"{split}_{sign_id}.mp4", sign_id=sign_id,
                             gloss=sign_id.removeprefix("asl_"), arabic_label="", darija_label="",
                             signer_id=split, dataset_source=asl_personal.SOURCE,
                             split=split, sha256=f"{split}_{sign_id}"))
    pd.DataFrame(base).to_csv(output / (asl_personal.NAME + ".csv"), index=False)
    folder = raw / "asl-citizen" / "personal" / "asl_hello"
    folder.mkdir(parents=True)
    (folder / "only.webm").write_bytes(b"clip")
    monkeypatch.setattr(asl_personal, "probe", lambda path: (3.5, 15))
    with pytest.raises(ValueError, match="at least 3 clips"):
        asl_personal.prepare(raw, output)
