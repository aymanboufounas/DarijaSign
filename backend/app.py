"""Local, private, single-process workstation. No automatic collection."""

import hashlib
import json
import re
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Literal
from urllib.parse import urlparse

import cv2
import numpy as np
import sqlalchemy as sa
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from ai.computer_vision.landmarks import detect
from ai.nlp.darija import service as darija_service
from ai.nlp.translation import LANGUAGES
from ai.preprocessing.corpus import MANIFESTS, RAW, build, read
from ai.preprocessing.parallel import prepare_text
from ai.recognition.inference import defaults, experimental_asl_model, models, recognize, text_to_text
from ai.training.device import inventory
from ai.training.run import KINDS, NAME, ROOT, RUNS
from backend import collection, db, jobs, personal, speech
from vision.acquisition import VIDEO_EXTENSIONS, clip, compact

engine = db.connect()

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


@asynccontextmanager
async def lifespan(app):
    db.metadata.create_all(engine)
    with engine.begin() as c:
        c.execute(
            db.jobs.update()
            .where(db.jobs.c.status == "running")
            .values(status="interrupted")
        )
    yield
    for run in list(jobs.active):
        jobs.cancel(run)
    engine.dispose()


app = FastAPI(title="DarijaSign AI", lifespan=lifespan)
# Keep the live server independent of the research database and collection APIs.
live_app = FastAPI(
    title="DarijaSign AI", docs_url=None, redoc_url=None, openapi_url=None
)


def trusted(request):
    origin = request.headers.get("origin")
    return not origin or urlparse(origin).netloc == request.headers.get("host")


@app.middleware("http")
@live_app.middleware("http")
async def private(request, call_next):
    if request.method != "GET" and not trusted(request):
        return Response(status_code=403)
    if int(request.headers.get("content-length", "0")) > 65 * 1024 * 1024:
        return Response(status_code=413)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.exception_handler(ValueError)
@live_app.exception_handler(ValueError)
def invalid(request, exc):
    return JSONResponse({"detail": str(exc)[:300]}, 422)


@app.exception_handler(sa.exc.IntegrityError)
def conflict(request, exc):
    return JSONResponse({"detail": "Fichier ou identifiant déjà présent"}, 409)


@app.get("/api/health")
def health():
    with engine.connect() as c:
        c.execute(sa.text("SELECT 1"))
    return {**live_health(), "models": models(), "gpu": inventory(), "kinds": KINDS}


@live_app.get("/api/health")
def live_health():
    active = defaults()
    scope = None
    source_language = None
    if active.get("visual"):
        info = next((item for item in models() if item["run"] == active["visual"]), {})
        source_language = info.get("source_language", "arabic")
        if "KArSL-502-Arabic-not-Moroccan" in info.get("dataset_sources", []):
            scope = "Démo KArSL : langue des signes arabe, non marocaine."
        elif source_language == "english":
            count = len(info.get("classes", []))
            scope = f"Experimental ASL demo: {count} isolated signs. Predictions can be wrong."
            calibration = info.get("validation_calibration", {})
            if calibration and not calibration.get("calibrated", False):
                scope += " Model scores are not calibrated."
    darija_revision = darija_service.revision()
    languages = (["english", "darija"] if source_language == "english" else
                 [lang for lang in LANGUAGES if lang in active and "visual" in active])
    version = hashlib.sha256(repr((active["version"], darija_revision)).encode()).hexdigest()[:16]
    return {
        "status": "ok",
        "live": {
            "version": version,
            "recognition": "visual" in active,
            "recognition_scope": scope,
            "source_language": source_language,
            "languages": languages,
            "darija_engine": "keras_transformer" if darija_revision else "gloss_dictionary",
            "experimental_asl": experimental_asl_model(),
        },
        "speech": speech.configured(),
        "voices": list(speech.voices()),
    }


@live_app.get("/api/examples")
def examples():
    return personal.listing()


@live_app.post("/api/examples")
def save_example(sign_id: str = Form(...), file: UploadFile = File(...)):
    return personal.save(sign_id, file)


class Text(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    language: Literal["darija", "french", "english"]
    voice: str | None = Field(default=None, max_length=50)
    translator: str | None = None


class EnglishText(BaseModel):
    text: str = Field(min_length=1, max_length=500)


@app.post("/api/translate-english")
@live_app.post("/api/translate-english")
def translate_english(body: EnglishText):
    return darija_service.translate_english(body.text)


@app.post("/api/translate")
@live_app.post("/api/translate")
def translate(body: Text):
    return text_to_text(body.text, body.language, body.translator)


@app.post("/api/speech")
@live_app.post("/api/speech")
def audio(body: Text):
    return Response(
        speech.speak(body.text, body.language, body.voice), media_type="audio/mpeg"
    )


def image(data):
    import io

    if len(data) > 4_000_000:
        raise ValueError("Image trop grande")
    try:
        with Image.open(io.BytesIO(data)) as im:
            if (
                im.format not in {"JPEG", "PNG", "WEBP"}
                or im.width * im.height > 8_000_000
            ):
                raise ValueError("Format ou dimensions non pris en charge")
            return compact(
                cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR), 256
            )
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Image illisible") from exc


@app.post("/api/recognize")
@live_app.post("/api/recognize")
def upload(
    file: UploadFile,
    language: str = Form("darija"),
    run: str = Form(""),
    translator: str = Form(""),
):
    start = perf_counter()
    if language not in LANGUAGES:
        raise HTTPException(422, "Langue inconnue")
    active = defaults()
    run = run or active.get("visual")
    translator = translator or active.get(language)
    suffix = Path(file.filename or "").suffix.lower()
    if suffix in VIDEO_EXTENSIONS:
        with NamedTemporaryFile(suffix=suffix) as f:
            f.write(file.file.read(64 * 1024 * 1024 + 1))
            if f.tell() > 64 * 1024 * 1024:
                raise HTTPException(413, "Vidéo trop grande")
            f.flush()
            frames = clip(Path(f.name), 256, 12)
    else:
        frames = [(0, image(file.file.read(4_000_001)))]
    return dict(
        recognize(frames, run, language, translator),
        latency_ms=round(1000 * (perf_counter() - start)),
    )


@app.websocket("/ws/live")
@live_app.websocket("/ws/live")
async def live(
    ws: WebSocket,
    language: str = "darija",
    run: str = "",
    translator: str = "",
    overlay: bool = False,
):
    if not trusted(ws) or language not in LANGUAGES:
        return await ws.close(code=1008)
    await ws.accept()
    active = await run_in_threadpool(defaults)
    run = run or active.get("visual")
    translator = translator or active.get(language)
    info = next((item for item in models() if item["run"] == run), {})
    english_source = info.get("source_language") == "english"
    minimum, maximum, stride = (32, 48, 8) if english_source else (16, 24, 4)
    frames = deque(maxlen=maximum)
    try:
        while True:
            data = await ws.receive_bytes()
            now = perf_counter()
            frame = await run_in_threadpool(image, data)
            frames.append((now, frame))
            result = {"status": "capturing" if run else "untrained"}
            if (
                run
                and len(frames) >= minimum
                and (len(frames) == minimum or len(frames) % stride == 0)
            ):
                result = await run_in_threadpool(
                    recognize, list(frames), run, language, translator
                )
                if result["status"] == "recognized":
                    frames.clear()
                elif len(frames) == frames.maxlen:
                    for _ in range(stride):
                        frames.popleft()
            if overlay:
                points = await run_in_threadpool(detect, frame)
                visible = points[:, 3] > 0
                result["points"] = points[visible, :2].tolist()
                lines = []
                for offset in (33, 54):
                    for start, end in HAND_CONNECTIONS:
                        a, b = offset + start, offset + end
                        if visible[a] and visible[b]:
                            lines.append([points[a, :2].tolist(), points[b, :2].tolist()])
                result["lines"] = lines
            await ws.send_json(
                dict(result, latency_ms=round(1000 * (perf_counter() - now)))
            )
    except WebSocketDisconnect:
        pass
    except (ValueError, KeyError):
        await ws.close(code=1003)


@app.get("/api/history")
def history():
    with engine.connect() as c:
        return [
            dict(r)
            for r in c.execute(
                sa.select(db.history).order_by(db.history.c.id.desc())
            ).mappings()
        ]


@app.post("/api/history")
def remember(body: Text):
    with engine.begin() as c:
        c.execute(
            db.history.insert().values(
                language=body.language,
                content=body.text,
                voice=body.voice or next(iter(speech.voices())),
            )
        )
    return {"saved": True}


@app.delete("/api/history/{item}")
def forget(item: int):
    with engine.begin() as c:
        c.execute(db.history.delete().where(db.history.c.id == item))
    speech.clear_cache()
    return Response(status_code=204)


@app.get("/api/datasets")
def datasets():
    sets = []
    for p in sorted(MANIFESTS.glob("*.csv")):
        if p.stem.endswith("_issues") or not re.fullmatch(NAME, p.stem):
            continue
        rows = read(p)
        if "split" in rows:
            sets.append(
                {
                    "name": p.stem,
                    "category": "visual" if "sign_id" in rows else "text",
                    "rows": len(rows),
                    "splits": rows.split.value_counts().to_dict(),
                    "classes": rows.sign_id.value_counts().to_dict()
                    if "sign_id" in rows
                    else {},
                }
            )
    with engine.connect() as c:
        return {"sets": sets, "samples": collection.records(c)}


@app.post("/api/datasets")
def ingest(file: UploadFile, name: str = Form(...), category: str = Form("visual")):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".csv", ".parquet", ".json"):
        raise ValueError("Format invalide")
    if not re.fullmatch(NAME, name) or (MANIFESTS / (name + ".csv")).exists():
        raise HTTPException(409, "Nom invalide ou déjà utilisé")
    with NamedTemporaryFile(suffix=suffix) as f:
        f.write(file.file.read())
        f.flush()
        if category == "text":
            rows = prepare_text(Path(f.name), name)
        else:
            rows = build(Path(f.name), name)
    return {"count": len(rows)}


@app.post("/api/samples")
def collect(file: UploadFile, annotation: str = Form(...)):
    return collection.store(
        engine, collection.Sample.model_validate_json(annotation), file
    )


@app.get("/api/samples/{item}")
def preview(item: int):
    with engine.connect() as c:
        path = c.scalar(sa.select(db.samples.c.path).filter_by(id=item))
    if not path:
        raise HTTPException(404)
    return FileResponse(RAW / path)


@app.put("/api/samples/{item}")
def update(item: int, body: collection.Annotation):
    with engine.begin() as c:
        if not c.execute(
            db.annotations.update()
            .where(db.annotations.c.sample_id == item)
            .values(**collection.annotation(c, body))
        ).rowcount:
            raise HTTPException(404)
    return {"updated": True}


@app.delete("/api/samples/{item}")
def remove(item: int):
    with engine.begin() as c:
        sample = c.execute(sa.select(db.samples).filter_by(id=item)).first()
        if not sample:
            raise HTTPException(404)
        c.execute(db.annotations.delete().where(db.annotations.c.sample_id == item))
        c.execute(db.samples.delete().where(db.samples.c.id == item))
        if not c.scalar(
            sa.select(db.samples.c.id).filter_by(signer_id=sample.signer_id)
        ):
            c.execute(db.signers.delete().where(db.signers.c.id == sample.signer_id))
        (RAW / sample.path).unlink(missing_ok=True)
    return Response(status_code=204)


@app.get("/api/jobs")
def list_jobs():
    with engine.connect() as c:
        return jobs.listing(c)


@app.post("/api/jobs")
def train(body: jobs.Job):
    return jobs.launch(engine, body)


@app.delete("/api/jobs/{run}")
def stop(run: str):
    return jobs.cancel(run)


@app.get("/api/models/{run}")
def download(run: str):
    import io
    import zipfile

    for m in models():
        if run == m["run"]:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, mode="w") as z:
                for p in (RUNS / run).iterdir():
                    if p.name in {"complete.json", m["file"]} or p.suffix == ".model":
                        z.write(p, p.name)
            return Response(
                buf.getvalue(),
                media_type="application/zip",
                headers={"Content-Disposition": f'attachment; filename="{run}.zip"'},
            )
    raise HTTPException(404)


@app.get("/api/metrics")
def metrics():
    return [json.loads(p.read_text()) for p in RUNS.glob("*/metrics.json")]


dist = ROOT / "frontend/dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="studio")
    live_app.mount("/", StaticFiles(directory=dist, html=True), name="live")
