import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal
from uuid import uuid4

import sqlalchemy as sa
from fastapi import HTTPException
from pydantic import BaseModel, Field

from ai.preprocessing.corpus import RAW
from backend import db
from scripts.prepare_dataset import digest
from vision.acquisition import VIDEO_EXTENSIONS, clip


class Annotation(BaseModel):
    sign_id: str = Field(pattern=r"^[\w-]{1,60}$")
    gloss: str = Field(min_length=1, max_length=300)
    arabic: str = Field(default="", max_length=500)
    darija: str = Field(default="", max_length=500)
    french: str = Field(default="", max_length=500)
    english: str = Field(default="", max_length=500)
    kind: Literal["isolated", "continuous"] = "isolated"
    reviewed: bool = False


class Sample(Annotation):
    signer: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,50}$")
    hand: Literal["left", "right", "unknown"] = "unknown"
    lighting: str = Field(default="", max_length=100)
    background: str = Field(default="", max_length=100)
    expression: str = Field(default="", max_length=100)
    consent: Literal[True]


def identity(c, table, field, value, **kwargs):
    existing = (
        c.execute(sa.select(table).where(table.c[field] == value)).mappings().first()
    )
    if existing:
        if any(existing[k] != v for k, v in kwargs.items()):
            raise HTTPException(409, "Code déjà associé à une autre définition")
        return existing["id"]
    return c.execute(
        table.insert().values(**{field: value}, **kwargs)
    ).inserted_primary_key[0]


def annotation(c, info):
    if not info.gloss.strip():
        raise ValueError("Glose requise")
    return {
        "label_id": identity(
            c, db.labels, "code", info.sign_id, gloss=info.gloss.strip()
        ),
        "translations": info.model_dump(
            include={"arabic", "darija", "french", "english"}
        ),
        "kind": info.kind,
        "reviewed": info.reviewed,
    }


def store(engine, info, upload):
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in VIDEO_EXTENSIONS:
        raise ValueError("Format vidéo non pris en charge")
    folder = RAW / "studio"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (uuid4().hex + suffix)
    with NamedTemporaryFile(dir=folder, suffix=suffix) as tmp:
        tmp.write(upload.file.read(64 * 1024 * 1024 + 1))
        if tmp.tell() > 64 * 1024 * 1024:
            raise HTTPException(413, "64 Mio maximum")
        tmp.flush()
        if len(clip(Path(tmp.name), 96, 12)) < 2:
            raise ValueError("Clip insuffisant")
        checksum = digest(Path(tmp.name))
        try:
            with engine.begin() as c:
                signer = identity(c, db.signers, "alias", info.signer)
                dataset = identity(
                    c, db.datasets, "name", "studio", source="local", license="consent"
                )
                sample = c.execute(
                    db.samples.insert().values(
                        dataset_id=dataset,
                        signer_id=signer,
                        path=str(path.relative_to(RAW)),
                        sha256=checksum,
                        consent=True,
                        conditions=info.model_dump(
                            include={"hand", "lighting", "background", "expression"}
                        ),
                    )
                )
                c.execute(
                    db.annotations.insert().values(
                        sample_id=sample.inserted_primary_key[0], **annotation(c, info)
                    )
                )
                os.link(tmp.name, path)
        except Exception:
            path.unlink(missing_ok=True)
            raise
    return {"sha256": checksum}


def records(c):
    q = (
        sa.select(
            db.samples.c.id,
            db.samples.c.path,
            db.signers.c.alias,
            db.samples.c.conditions,
            db.labels.c.code,
            db.labels.c.gloss,
            db.annotations.c.translations,
            db.annotations.c.kind,
            db.annotations.c.reviewed,
        )
        .select_from(db.samples.join(db.signers).join(db.annotations).join(db.labels))
        .order_by(db.samples.c.id.desc())
    )
    return [
        dict(
            id=r.id,
            video_path=r.path,
            sign_id=r.code,
            signer_id=r.alias,
            gloss=r.gloss,
            dataset_source="studio",
            arabic_label=r.translations["arabic"],
            darija_label=r.translations["darija"],
            kind=r.kind,
            reviewed=r.reviewed,
            rights_confirmed=False,
            **r.conditions,
            **r.translations,
        )
        for r in c.execute(q)
    ]
