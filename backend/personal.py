"""Private, local camera examples for the ASL training pipeline."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import HTTPException, UploadFile

from ai.preprocessing.corpus import MANIFESTS, RAW
from models.training import label_catalog, manifest
from vision.acquisition import VideoError, probe

DATASET = "asl_citizen_everyday_v1"
MAX_BYTES = 12 * 1024 * 1024
MAX_PER_SIGN = 60


def _catalog():
    path = MANIFESTS / (DATASET + ".csv")
    if not path.is_file():
        return []
    return label_catalog(manifest(path))


def _folder(sign_id):
    return RAW / "asl-citizen" / "personal" / sign_id


def listing():
    return {"signs": [
        {"sign_id": row["sign_id"], "gloss": row["gloss"],
         "count": len(list(_folder(row["sign_id"]).glob("*.webm")))
         + len(list(_folder(row["sign_id"]).glob("*.mp4")))}
        for row in _catalog()
    ]}


def save(sign_id: str, file: UploadFile):
    if sign_id not in {row["sign_id"] for row in _catalog()}:
        raise ValueError("Choose a sign from the prepared ASL dataset")
    media_type = (file.content_type or "").split(";", 1)[0].lower()
    if media_type not in ("video/webm", "video/mp4"):
        raise ValueError("Record a WebM or MP4 video")
    data = file.file.read(MAX_BYTES + 1)
    if not data or len(data) > MAX_BYTES:
        raise HTTPException(413, "Video must be smaller than 12 MB")
    folder = _folder(sign_id)
    folder.mkdir(parents=True, exist_ok=True)
    suffix = ".webm" if media_type == "video/webm" else ".mp4"
    checksum = hashlib.sha256(data).hexdigest()
    target = folder / (checksum + suffix)
    if target.is_file():
        return {"saved": False, "count": listing_count(folder)}
    if listing_count(folder) >= MAX_PER_SIGN:
        raise ValueError("Recording limit reached for this sign")
    candidate = None
    try:
        with NamedTemporaryFile(dir=folder, suffix=suffix, delete=False) as temporary:
            candidate = Path(temporary.name)
            temporary.write(data)
        duration, fps = probe(candidate)
        if not 1.0 <= duration <= 8.0 or not 5 <= fps <= 90:
            raise ValueError("Record one sign for 1 to 8 seconds")
        candidate.replace(target)
    except VideoError as exc:
        raise ValueError("Video cannot be decoded; try another recording") from exc
    finally:
        if candidate is not None:
            candidate.unlink(missing_ok=True)
    return {"saved": True, "count": listing_count(folder)}


def listing_count(folder):
    return sum(1 for path in folder.iterdir() if path.suffix in (".webm", ".mp4"))
