import json
import subprocess
import sys
import threading
from typing import Literal

import sqlalchemy as sa
from fastapi import HTTPException
from pydantic import BaseModel, Field

from ai.training.device import inventory
from ai.training.run import KINDS, MANIFESTS, NAME, ROOT, RUNS
from backend import db

lock = threading.Lock()
active = {}


class Job(BaseModel):
    run: str = Field(pattern="^" + NAME + "$")
    dataset: str = Field(pattern="^" + NAME + "$")
    kind: str
    batch: int = Field(default=4, ge=1, le=32)
    epochs: int = Field(default=30, ge=1, le=250)
    rate: float = Field(default=0.001, gt=0, le=0.1)
    optimizer: Literal["adam", "adamw"] = "adam"
    encoder: Literal["uni", "bi"] = "bi"


def status(engine, run, state):
    with engine.begin() as c:
        c.execute(db.jobs.update().where(db.jobs.c.run == run).values(status=state))


def watch(engine, run, process):
    code = process.wait()
    with lock:
        state = "completed" if code == 0 else "cancelled" if code < 0 else "failed"
        active.pop(run, None)
        status(engine, run, state)


def launch(engine, job):
    if job.kind not in KINDS or not (MANIFESTS / (job.dataset + ".csv")).is_file():
        raise HTTPException(422, "Modèle ou jeu invalide")
    if not any("RTX 4060" in gpu["name"] for gpu in inventory()):
        raise HTTPException(409, "RTX 4060 locale requise")
    args = [
        sys.executable,
        "-m",
        "ai.training.run",
        job.run,
        job.dataset,
        job.kind,
        "--batch",
        str(job.batch),
        "--rate",
        str(job.rate),
        "--epochs",
        str(job.epochs),
        "--optimizer",
        job.optimizer,
        "--encoder",
        job.encoder,
    ]
    folder = RUNS / job.run
    with lock:
        if active or (folder / "complete.json").exists():
            raise HTTPException(409, "GPU occupé ou nom déjà utilisé")
        with engine.begin() as c:
            item = c.execute(sa.select(db.jobs).filter_by(run=job.run)).first()
            if item:
                if item.config != job.model_dump():
                    raise HTTPException(409, "La reprise exige les mêmes paramètres")
                c.execute(
                    db.jobs.update()
                    .where(db.jobs.c.run == job.run)
                    .values(status="running")
                )
            else:
                c.execute(
                    db.jobs.insert().values(
                        run=job.run, config=job.model_dump(), status="running"
                    )
                )
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "training.log").open("ab") as log:
            process = subprocess.Popen(
                args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
            )
        active[job.run] = process
        threading.Thread(
            target=watch, args=(engine, job.run, process), daemon=True
        ).start()
    return {"run": job.run}


def cancel(run):
    with lock:
        if run not in active:
            raise HTTPException(404, "Tâche inactive")
        active[run].terminate()
    return {"run": run}


def listing(c):
    results = []
    for row in c.execute(sa.select(db.jobs).order_by(db.jobs.c.id.desc())):
        path = RUNS / row.run / "progress.json"
        results.append(
            dict(
                row._mapping,
                progress=json.loads(path.read_text()) if path.exists() else [],
                resumable=(RUNS / row.run / "backup/latest.weights.h5").is_file(),
            )
        )
    return results
