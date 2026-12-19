"""Build a reproducible ASL manifest with locally recorded training clips."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from ai.preprocessing.corpus import MANIFESTS, RAW
from models.training import manifest
from scripts.asl_demo import NAME, SOURCE
from scripts.prepare_dataset import digest
from vision.acquisition import probe

PERSONAL_NAME = "asl_citizen_everyday_personal_v1"
PERSONAL_SOURCE = "local-camera"


def prepare(raw=RAW, output=MANIFESTS):
    base_path = output / (NAME + ".csv")
    if not base_path.is_file():
        raise ValueError("Run pipeline.cmd prepare-asl --accept-research-license first")
    base = manifest(base_path)
    if not base.dataset_source.eq(SOURCE).all():
        raise ValueError("Unexpected ASL source manifest")
    labels = {row.sign_id: row.gloss for row in base.itertuples(index=False)}
    root = raw / "asl-citizen" / "personal"
    rows = []
    for sign_id, gloss in sorted(labels.items()):
        folder = root / sign_id
        if not folder.is_dir():
            continue
        clips = sorted(path for path in folder.iterdir() if path.suffix.lower() in (".webm", ".mp4"))
        if clips and len(clips) < 3:
            raise ValueError(f"Record at least 3 clips for {gloss}; found {len(clips)}")
        for path in clips:
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Invalid personal clip: {path}")
            duration, fps = probe(path)
            if not 1 <= duration <= 8 or not 5 <= fps <= 90:
                raise ValueError(f"Invalid personal clip duration or frame rate: {path}")
            rows.append(dict(video_path=path.resolve().relative_to(raw.resolve()).as_posix(),
                             sign_id=sign_id, gloss=gloss, arabic_label="", darija_label="",
                             signer_id="local_camera", dataset_source=PERSONAL_SOURCE,
                             split="train", sha256=digest(path), duration=duration, fps=fps))
    if len(rows) < 5:
        raise ValueError("Record at least 5 labeled webcam clips before personal training")
    if "local_camera" in set(base.signer_id):
        raise ValueError("The local signer ID conflicts with ASL Citizen")
    combined = pd.concat([base, pd.DataFrame(rows, columns=base.columns)], ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / (PERSONAL_NAME + ".csv")
    with NamedTemporaryFile(dir=output, suffix=".csv", delete=False) as temporary:
        candidate = Path(temporary.name)
    try:
        combined.to_csv(candidate, index=False)
        validated = manifest(candidate)
        for split in ("val", "test"):
            before = base[base.split == split].reset_index(drop=True)
            after = validated[validated.split == split].reset_index(drop=True)
            if not before.equals(after):
                raise ValueError(f"Personal manifest changed the {split} partition")
        candidate.replace(destination)
    finally:
        candidate.unlink(missing_ok=True)
    print(f"Personal clips: {len(rows)} across {len(set(row['sign_id'] for row in rows))} signs", flush=True)
    print("Official validation and test partitions preserved.", flush=True)
    return destination
