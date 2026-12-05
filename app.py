import csv
from collections import OrderedDict
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from threading import RLock
from time import monotonic, sleep, time
from uuid import uuid4

import cv2
from flask import Flask, Response, abort, jsonify, render_template, request, send_from_directory, session
import numpy as np
import pandas as pd
from werkzeug.exceptions import HTTPException

from models.inference import Recognizer, Registry, result
from settings import ROOT, load_config
from vision.acquisition import VIDEO_EXTENSIONS, VideoError, clip, compact, frames, probe
from vision.features import Vision
from vision.preprocessing import transform
from vision.visualization import jpg, overlay, views


OPTIONS = {
    "segmentation": {"simple", "otsu", "hsv", "region", "contour"},
    "filter": {"none", "gaussian", "mean", "median", "stretch", "equalize"},
    "morphology": {"none", "erosion", "dilation", "opening", "closing"},
    "edges": {"canny", "sobel", "laplacian"},
    "interpolation": {"nearest", "bilinear"},
}
PAGES = {"": "dashboard", "live": "live", "lab": "lab", "dataset": "dataset", "evaluation": "evaluation"}


class Client:
    def __init__(self, config, registry):
        self.lock = RLock()
        self.recognizer = Recognizer(config, registry)
        self.lab = None
        self.lab_options = None
        self.seen = monotonic()
        self.origin = self.seen
        self.last = None
        self.fps = 0.0


def create_app(overrides=None):
    app = Flask(__name__)
    config = load_config()
    app.config.update(SECRET_KEY=os.environ.get("DARIJASIGN_SECRET") or secrets.token_hex(32),
                      MAX_CONTENT_LENGTH=config["upload_mb"] * 1024**2,
                      MAX_FORM_MEMORY_SIZE=128 * 1024, MAX_FORM_PARTS=24,
                      RAW_ROOT=ROOT / "data/raw", MANIFEST=ROOT / "data/manifests/signs.csv",
                      MODEL_ROOT=ROOT / "artifacts/models", METRIC_ROOT=ROOT / "artifacts/metrics",
                      SESSION_COOKIE_SAMESITE="Strict")
    if overrides:
        app.config.update(overrides)
    cv2.setNumThreads(2)
    registry = Registry(Path(app.config["MODEL_ROOT"]), config)
    clients, lock, recording_lock = OrderedDict(), RLock(), RLock()

    def client():
        token = session.setdefault("client", uuid4().hex)
        now = monotonic()
        with lock:
            while clients and (len(clients) >= 48 and token not in clients or
                               now - next(iter(clients.values())).seen > 900):
                clients.popitem(last=False)
            if token not in clients:
                clients[token] = Client(config, registry)
            value = clients[token]
            value.seen = now
            clients.move_to_end(token)
            return value

    def table():
        path = Path(app.config["MANIFEST"])
        return pd.read_csv(path, keep_default_na=False, dtype={"sign_id": str, "signer_id": str, "video_id": str}) if path.is_file() else pd.DataFrame()

    def classes():
        selected = registry.available()
        if selected:
            return selected[0]["classes"]
        from scripts.prepare_dataset import LABELS

        data = table()
        return data[LABELS].replace("", None).groupby("sign_id", as_index=False).first().fillna("").to_dict("records") if len(data) else []

    def metrics():
        found = []
        for model in registry.available():
            path = Path(app.config["METRIC_ROOT"]) / model["version"] / "metrics.json"
            if path.is_file():
                value = json.loads(path.read_text(encoding="utf-8"))
                if not value.get("smoke") and value.get("version") == model["version"]:
                    found.append(value)
        return found

    @app.before_request
    def same_origin():
        if request.method in {"POST", "DELETE"}:
            if request.headers.get("Sec-Fetch-Site") == "cross-site":
                abort(403, "Requête intersite refusée.")
            origin = request.headers.get("Origin")
            if origin and origin.removesuffix("/") != request.host_url.removesuffix("/"):
                abort(403, "Origine du navigateur non autorisée.")

    @app.errorhandler(HTTPException)
    def http_error(error):
        if request.path.startswith("/api/"):
            return jsonify(error=error.description, code=error.code), error.code
        return error

    @app.errorhandler(VideoError)
    @app.errorhandler(ValueError)
    def invalid(error):
        return jsonify(error=str(error), code=422), 422

    @app.get("/")
    @app.get("/<page>")
    def site(page=""):
        if page not in PAGES:
            abort(404)
        return render_template("index.html", page=PAGES[page], config=config)

    @app.get("/api/health")
    def health():
        return jsonify(status="ok", model_status="ready" if registry.available() else "untrained")

    @app.get("/api/models")
    def models():
        available = registry.available()
        return jsonify(active=available[0]["version"] if available else None,
                       models=[{key: item[key] for key in ("kind", "version", "validation")} for item in available])

    @app.get("/api/classes")
    def class_api():
        return jsonify(classes=classes())

    @app.get("/api/metrics")
    def metric_api():
        return jsonify(metrics=metrics())

    @app.get("/api/metrics/<version>/<name>")
    def chart(version, name):
        if name not in {"curves.png", "confusion.png", "classification.csv", "robustness.csv", "metrics.csv"}:
            abort(404)
        if not any(entry["version"] == version for entry in metrics()):
            abort(404)
        return send_from_directory(Path(app.config["METRIC_ROOT"]) / version, name)

    @app.get("/api/dataset")
    def dataset():
        data = table()
        if data.empty:
            return jsonify(videos=0, signers=0, counts={}, samples=[])
        return jsonify(videos=len(data), signers=data.loc[data.signer_id.ne(""), "signer_id"].nunique(),
                       counts=data.sign_id.value_counts().to_dict(),
                       samples=data[["video_id", "sign_id", "gloss", "duration", "split"]].head(200).to_dict("records"))

    def indexed_video(video_id):
        data = table()
        if data.empty:
            abort(404)
        match = data.loc[data.video_id.eq(video_id), "video_path"]
        if match.empty:
            abort(404)
        root = Path(app.config["RAW_ROOT"]).resolve()
        target = (root / match.iloc[0]).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            abort(404)
        return root, target

    @app.get("/api/dataset/<video_id>")
    def dataset_video(video_id):
        root, target = indexed_video(video_id)
        return send_from_directory(root, target.relative_to(root), conditional=True)

    @app.get("/api/dataset/<video_id>/preview")
    def dataset_preview(video_id):
        _, target = indexed_video(video_id)

        def multipart():
            origin = monotonic()
            previous = -1.0
            try:
                for stamp, image in frames(target):
                    if stamp > config["max_video_seconds"]:
                        break
                    if stamp - previous < .10:
                        continue
                    previous = stamp
                    sleep(max(0, stamp - (monotonic() - origin)))
                    ok, encoded = cv2.imencode(".jpg", compact(image, 480))
                    if ok:
                        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + encoded.tobytes() + b"\r\n"
            except VideoError:
                app.logger.info("Impossible de lire l’aperçu vidéo %s", video_id)

        return Response(multipart(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @contextmanager
    def video_upload():
        upload = request.files.get("video")
        suffix = Path(upload.filename or "").suffix.lower() if upload is not None else ""
        if upload is None or suffix not in VIDEO_EXTENSIONS:
            abort(400, "Chargez un fichier MP4, AVI, MOV ou WebM.")
        with TemporaryDirectory(prefix="darijasign-") as folder:
            path = Path(folder) / ("video" + suffix)
            upload.save(path)
            yield path

    def image_upload():
        upload = request.files.get("frame")
        if upload is None:
            abort(400, "Le champ frame est requis.")
        data = upload.read(1_000_001)
        if not data or len(data) > 1_000_000:
            abort(413, "Image limitée à 1 Mo.")
        if not data.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")):
            abort(415, "JPEG ou PNG requis.")
        from io import BytesIO
        from PIL import Image, UnidentifiedImageError

        try:
            with Image.open(BytesIO(data)) as header:
                if header.width * header.height > 4_000_000:
                    abort(413, "Image limitée à quatre mégapixels.")
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        except (OSError, Image.DecompressionBombError, UnidentifiedImageError):
            image = None
        if image is None:
            raise VideoError("Image illisible.")
        h, w = image.shape[:2]
        if max(h, w) > 480:
            scale = 480 / max(h, w)
            image = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                               interpolation=cv2.INTER_AREA)
        return image

    @app.post("/api/preprocess")
    def preprocess():
        options = {key: request.form.get(key, config.get(key, "bilinear")) for key in OPTIONS}
        if any(value not in OPTIONS[key] for key, value in options.items()):
            abort(400, "Option de vision inconnue.")
        options.update(kernel=int(request.form.get("kernel", config["kernel"])),
                       threshold=int(request.form.get("threshold", config["threshold"])))
        if options["kernel"] not in range(1, 32, 2) or not 0 <= options["threshold"] <= 255:
            abort(400, "Noyau impair de 1 à 31 et seuil de 0 à 255 requis.")
        angle = float(request.form.get("angle", 0))
        dx, dy = (float(request.form.get(axis, 0)) for axis in ("dx", "dy"))
        if not (-45 <= angle <= 45 and -100 <= dx <= 100 and -100 <= dy <= 100):
            abort(400, "Rotation limitée à ±45° et translation à ±100 pixels.")
        options.update(angle=angle, dx=dx, dy=dy)
        stamp = float(request.form.get("timestamp", monotonic()))
        if not math.isfinite(stamp) or stamp < 0:
            abort(400, "Horodatage vidéo invalide.")
        action = request.form.get("action")
        value = client()
        with value.lock:
            if action == "reset":
                value.lab = None
                return jsonify(status="ok")
            original = image_upload()
            image = transform(original, angle, dx, dy, method=options["interpolation"]) if angle or dx or dy else original
            if value.lab is None or value.lab_options != options or (
                    value.lab.previous is not None and value.lab.previous.shape != image.shape[:2]) or (
                    value.lab.timestamp is not None and stamp < value.lab.timestamp):
                value.lab = Vision(config | options)
                value.lab_options = options
            processed = value.lab.frame(image, stamp)
            regions = [{key: region[key] for key in ("area", "perimeter", "box", "center", "aspect", "angle")}
                       | {"hu": region["hu"].tolist(),
                          "convexity_defects": len(region["defects"]) if region["defects"] is not None else 0}
                       for region in processed["regions"]]
            return jsonify(views=views(image, processed, options["edges"], original=original), regions=regions,
                           motion=processed["activity"], features=processed["vector"].tolist())

    @app.post("/api/predict")
    def predict():
        value = client()
        with value.lock:
            action = request.form.get("action", "frame")
            recognizer = value.recognizer
            if action in {"reset", "auto", "manual", "finish"}:
                if action == "reset":
                    history = recognizer.history
                    value.recognizer = Recognizer(config, registry)
                    value.recognizer.history = history
                    value.last, value.fps = None, 0
                elif action == "auto":
                    recognizer.reset()
                    recognizer.mode = "auto"
                elif action == "manual":
                    recognizer.start_manual()
                else:
                    return jsonify(phase="RESULT", prediction=recognizer.finish())
                return jsonify(phase=value.recognizer.phase, mode=value.recognizer.mode)
            if action != "frame":
                abort(400, "Action inconnue.")
            frame = image_upload()
            stamp = monotonic() - value.origin
            if value.last is not None and stamp > value.last:
                rate = 1 / (stamp - value.last)
                value.fps = rate if not value.fps else .8 * value.fps + .2 * rate
            if recognizer.vision.previous is not None and recognizer.vision.previous.shape != frame.shape[:2]:
                recognizer.vision = Vision(config)
                recognizer.reset()
            value.last = stamp
            visual, prediction = recognizer.frame(frame, stamp)
            return jsonify(phase=recognizer.phase, fps=round(value.fps, 1),
                           frame=jpg(overlay(frame, visual, flow=request.form.get("flow", "1") == "1")),
                           prediction=prediction, motion=visual["activity"])

    @app.post("/api/predict-video")
    def predict_video():
        with video_upload() as path:
            items = clip(path, config["image_size"], config["max_video_seconds"])
        mode = request.form.get("mode", "isolated")
        if mode == "isolated":
            prediction = registry.predict(items, smooth=True)
            sequence = [prediction] if prediction["status"] == "recognized" else []
        elif mode == "continuous":
            if registry.available():
                recognizer = Recognizer(config, registry)
                for stamp, frame in items:
                    recognizer.frame(frame, stamp)
                if recognizer.phase == "RECORDING":
                    recognizer.finish()
                sequence = list(recognizer.history)
                prediction = result("recognized_sequence" if sequence else "no_sign")
            else:
                sequence, prediction = [], result("untrained")
        else:
            abort(400, "Mode vidéo inconnu.")
        if sequence:
            value = client()
            with value.lock:
                value.recognizer.history.extend(item | {"source": "video"} for item in sequence)
        return jsonify(prediction | {"sequence": sequence})

    @app.route("/api/history", methods=["GET", "DELETE"])
    def history():
        value = client()
        with value.lock:
            if request.method == "DELETE":
                value.recognizer.history.clear()
            return jsonify(history=list(value.recognizer.history))

    @app.post("/api/record-sample")
    def record_sample():
        if request.form.get("consent") != "true":
            abort(400, "Consentement explicite requis.")
        names = {key: request.form.get(key, "").strip() for key in
                 ("sign_id", "gloss", "arabic_label", "darija_label", "signer_id", "condition")}
        if not names["sign_id"] or not names["gloss"] or any(len(value) > 120 for value in names.values()):
            abort(400, "Code du signe et glose requis. Champs limités à 120 caractères.")
        with video_upload() as path:
            last = clip(path, config["image_size"], config["max_video_seconds"])
            if len(last) < 2:
                raise VideoError("Vidéo trop courte.")
            duration, fps = probe(path)
            bucket = Path(app.config["RAW_ROOT"]) / "recordings"
            sample_id = uuid4().hex
            target = bucket / (sample_id + path.suffix)
            import shutil

            with recording_lock:
                bucket.mkdir(parents=True, exist_ok=True)
                metadata = names | {"video_path": f"recordings/{target.name}",
                                    "dataset_source": "consented_local"}
                annotation = bucket / "annotations.csv"
                try:
                    with target.open("xb") as output, path.open("rb") as source:
                        shutil.copyfileobj(source, output)
                    with annotation.open("a", encoding="utf-8", newline="") as file:
                        writer = csv.DictWriter(file, fieldnames=list(metadata))
                        if file.tell() == 0:
                            writer.writeheader()
                        writer.writerow(metadata)
                except OSError:
                    target.unlink(missing_ok=True)
                    raise
        return jsonify(video_id=sample_id, duration=duration, fps=fps,
                       recorded_at=time(), **metadata), 201

    return app


app = create_app()
