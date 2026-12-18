"""Acquire the published MoSL and DODa sources for offline review on the laptop."""

import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

import pandas as pd
import numpy as np

from ai.preprocessing.corpus import RAW, read
from scripts.audit_sources import SOURCES
from scripts.download_data import download
from scripts.prepare_dataset import digest
from vision.acquisition import VIDEO_EXTENSIONS

MOSL = "23phgyt3mt-v1"
MSL = "85hhbtykrp-v1"
DODA = "DODa-10K"
TABLES = {".csv", ".json", ".jsonl", ".parquet", ".xlsx"}
DATA_FILES = TABLES | VIDEO_EXTENSIONS | {".zip", ".npy", ".npz"}


def source_info(key):
    req = Request(SOURCES[key], headers={"Accept": "application/json"})
    with urlopen(req, timeout=40) as response:
        info = json.load(response)
    license_info = (
        info.get("license")
        or info.get("licence")
        or (info.get("cardData") or {}).get("license")
    )
    if not license_info:
        raise ValueError(f"{key} · licence introuvable dans les métadonnées")
    print(key, "· licence", license_info, flush=True)
    return info


def retrieve(url, file, checksum=None):
    if not file.exists():
        print("Téléchargement de", file.name, flush=True)
        download(url, file, checksum)
    if checksum and digest(file) != checksum:
        raise ValueError(f"Empreinte incorrecte pour {file.name}")
    return file


def unpack(archive, folder):
    if folder.is_dir():
        return
    with TemporaryDirectory(dir=folder.parent) as temp:
        root = Path(temp)
        remaining = min(shutil.disk_usage(root).free // 2, 40 * 1024**3)

        def extract(file, destination, depth=0):
            nonlocal remaining
            with ZipFile(file) as source:
                for entry in source.infolist():
                    path = Path(entry.filename.replace("\\", "/"))
                    ext = path.suffix.lower()
                    if entry.is_dir() or ext not in DATA_FILES:
                        continue
                    if path.is_absolute() or ".." in path.parts or ":" in str(path):
                        raise ValueError("Chemin d’archive invalide")
                    remaining -= entry.file_size
                    if remaining < 0:
                        raise ValueError("Volume décompressé trop important")
                    target = destination / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with source.open(entry) as data:
                        if ext == ".zip":
                            if depth >= 2:
                                raise ValueError("Trop d’archives imbriquées")
                            # Mendeley can wrap each author's ZIP in a dataset ZIP.
                            with TemporaryFile(dir=temp) as inner:
                                shutil.copyfileobj(data, inner)
                                extract(inner, target.with_suffix(""), depth + 1)
                        else:
                            with target.open("xb") as dest:
                                shutil.copyfileobj(data, dest)

        extract(archive, root)
        root.rename(folder)


def _column(name):
    return re.sub(r"[\W_]+", "", str(name).casefold())


def _table(path):
    if path.suffix.lower() == ".xlsx":
        df = pd.read_excel(path, dtype=str, keep_default_na=False)
    elif path.suffix.lower() == ".jsonl":
        df = pd.read_json(path, lines=True, dtype=False)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(
            path, sep=None, engine="python", dtype=str, keep_default_na=False
        )
    elif path.suffix.lower() == ".json":
        with path.open(encoding="utf-8-sig") as f:
            doc = json.load(f)
        if isinstance(doc, dict):
            doc = doc.get("data", doc.get("records", doc))
            if isinstance(doc, dict) and not all(
                isinstance(x, list) for x in doc.values()
            ):
                return pd.DataFrame()
        df = pd.DataFrame(doc)
    else:
        df = read(path)
    return df.fillna("").astype(str).rename(columns=_column)


def _select(df, fields, optional=()):
    columns = {}
    for name, aliases in fields.items():
        key = next((_column(alias) for alias in aliases if _column(alias) in df), None)
        if key is None:
            if name in optional:
                columns[name] = pd.Series("", index=df.index, dtype=str)
                continue
            return None
        columns[name] = df[key].str.strip()
    return pd.DataFrame(columns)


def _resolve_media(folder, table, value, index):
    name = str(value).replace("\\", "/")
    parts = Path(name).parts
    if not name or ".." in parts:
        raise ValueError("invalid or missing path")
    matches = index.get(Path(name).name, [])
    if Path(name).parent == Path(".") and len(matches) != 1:
        raise ValueError("missing or ambiguous media: " + name)
    for base in (table.parent, folder):
        candidate = (base / name).resolve()
        if candidate.is_relative_to(folder.resolve()) and candidate.is_file():
            return candidate
    if len(matches) != 1:
        raise ValueError("missing or ambiguous media: " + name)
    return matches[0]


def _load_signs(folder, raw, msl):
    index = {}
    for path in folder.rglob("*"):
        if path.is_file() and path.resolve().is_relative_to(folder.resolve()):
            for key in {path.name, path.stem}:
                index.setdefault(key, []).append(path.resolve())
    rows, issues = [], []
    for table in sorted(folder.rglob("*.csv")):
        if msl and table.name.lower() != "metadata.csv":
            continue
        frame = _table(table)
        official_msl = msl and {
            "videoid", "videopath", "keypointpath", "text"
        }.issubset(frame.columns)
        if official_msl:
            selected = pd.DataFrame(
                {
                    "video_path": frame.videopath,
                    "arabic_label": frame.text,
                    "gloss": frame.text,
                    "signer_id": "",
                    "keypoint_path": frame.keypointpath,
                }
            )
        else:
            selected = _select(
                frame,
                {
                    "video_path": (
                        "video_path", "video_filename", "filename", "video_name",
                        "video", "file", "video_id", "file_path",
                    ),
                    "signer_id": (
                        "signer_id", "signer", "signer_no", "signer_code",
                        "person_id", "participant_id", "participant", "subject_id",
                        "signer_number",
                    ),
                    "arabic_label": (
                        "arabic_label", "label_ar", "label_arabic", "arabic_text",
                        "arabic_word", "word_arabic", "arabic", "sign_arabic",
                        "ar", "sign_label",
                    ),
                    "gloss": (
                        "gloss", "english_label", "label_en", "label_english",
                        "english_text", "english_word", "word_english", "english",
                        "sign_english", "en", "sign_label_en",
                    ),
                },
                optional=("signer_id", "gloss") if msl else ("gloss",),
            )
        if selected is None:
            continue
        for row_index, record in selected.iterrows():
            name = record.video_path
            label = record.arabic_label.strip()
            try:
                if not label or (official_msl and not re.search("[ء-ي]", label)):
                    raise ValueError("annotations incomplètes")
                video = _resolve_media(folder, table, name, index)
                if video.suffix.lower() not in VIDEO_EXTENSIONS:
                    raise ValueError("invalid video extension")
            except ValueError as exc:
                issues.append({"item": name, "issue": str(exc)})
                continue
            landmark = ""
            if official_msl:
                try:
                    sidecar = _resolve_media(folder, table, record.keypoint_path, index)
                    if sidecar.suffix.lower() != ".npy":
                        raise ValueError("expected NPY")
                    points = np.load(sidecar, allow_pickle=False, mmap_mode="r")
                    if points.ndim != 3 or points.shape[0] < 2 or points.shape[1:] != (75, 3) or not np.issubdtype(points.dtype, np.number) or not np.isrealobj(points) or not np.isfinite(points).all():
                        raise ValueError("expected finite T x 75 x 3 keypoints")
                    landmark = sidecar.relative_to(raw.resolve()).as_posix()
                    issues.append({"item": name, "issue": "NPY shape valid; landmark order/visibility not verified; RGB training only"})
                except (ValueError, OSError, EOFError, TypeError) as exc:
                    issues.append({"item": name, "issue": "invalid keypoints: " + str(exc)})
                    continue
            rows.append(dict(video_path=video.relative_to(raw.resolve()).as_posix(),
                sign_id=frame.signid.iloc[row_index].strip() if "signid" in frame else label,
                gloss=record.gloss.strip() or label,
                arabic_label=label, darija_label="", signer_id=record.signer_id.strip(),
                dataset_source=MSL if msl else MOSL, kind="isolated", landmark_path=landmark))
    data = pd.DataFrame(rows).drop_duplicates()
    report = {"source": MSL if msl else MOSL, "valid_rows": len(data),
              "class_distribution": data.sign_id.value_counts().to_dict() if len(data) else {},
              "issues": issues}
    (folder.parent / ((MSL if msl else MOSL) + "-report.json")).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    if data.empty:
        if any("ambiguous media" in issue["issue"] for issue in issues):
            raise ValueError("MoSL · vidéo absente ou ambiguë")
        raise ValueError("annotations incomplètes ou vidéos absentes; voir le rapport JSON")
    return data


def load_msl(folder, raw=RAW):
    return _load_signs(folder, raw, True)


def load_mosl(folder, raw=RAW):
    return _load_signs(folder, raw, False)


def signs(folder, raw=RAW):
    return load_msl(folder, raw) if folder.name == MSL else load_mosl(folder, raw)


def sentences(paths):
    tables = []
    for path in paths:
        frame = _table(path)
        rows = _select(
            frame,
            {
                "arabic": (
                    "msa",
                    "modern_standard_arabic",
                    "standard_arabic",
                    "arabic_msa",
                    "msa_arabic",
                    "arabic",
                    "ar",
                ),
                "darija": (
                    "darija_ar",
                    "darija_arabic",
                    "darija_arabic_script",
                    "darija_arabic_letters",
                    "ary_arab",
                    "arabic_darija",
                    "darija",
                    "ary",
                ),
                "french": ("french", "fr", "fra"),
                "english": ("english", "en", "eng"),
            },
        )
        if rows is None:
            continue
        if "generationmode" in frame:
            rows = rows[frame.generationmode.isin(["human", "doda_human"])].copy()
        if "groupid" in frame:
            rows["group_id"] = frame.loc[rows.index, "groupid"]
        if "split" in frame:
            rows["split"] = frame.loc[rows.index, "split"].replace(
                {"validation": "val", "dev": "val"}
            )
        tables.append(rows)
    if not tables:
        raise ValueError(
            "DODa · colonnes arabe standard, darija, français et anglais requises"
        )
    data = pd.concat(tables, ignore_index=True).drop_duplicates()
    data = data[
        data[["arabic", "darija", "french", "english"]].ne("").all(axis=1)
        & data.arabic.str.contains("[ء-ي]")
        & data.darija.str.contains("[ء-ي]")
    ]
    if data.empty:
        raise ValueError("DODa · aucune phrase alignée")
    return data.assign(source=DODA)


def fetch_signs(root, info):
    archive_path = root / "MSL-DataSet.zip"
    if archive_path.is_file() or (root / MSL).is_dir():
        folder = root / MSL
        if not folder.is_dir():
            print("MSL · extraction de MSL-DataSet.zip", flush=True)
            unpack(archive_path, folder)
        return signs(folder, root.parent)

    folder = root / MOSL
    if folder.is_dir():
        return signs(folder, root.parent)
    try:
        archive = retrieve(
            "https://data.mendeley.com/public-api/zip/23phgyt3mt/download/1",
            root / "mosl-v1.zip",
        )
        unpack(archive, folder)
    except HTTPError as exc:
        # Some snapshots only expose individual downloads.
        if exc.code not in (404, 405) or not info.get("files"):
            raise
        folder = root / "mosl-files"
        for entry in info["files"]:
            name = entry["filename"]
            path = Path(name)
            if (
                path.name != name
                or path.suffix.lower() not in TABLES | VIDEO_EXTENSIONS | {".zip"}
            ):
                continue
            details = entry["content_details"]
            local = retrieve(
                details["download_url"], folder / name, details.get("sha256_hash")
            )
            if path.suffix.lower() == ".zip":
                unpack(local, folder / path.stem)
    return signs(folder, root.parent)


def fetch_sentences(root, info):
    revision = info.get("sha", "")
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("DODa · version inconnue")
    files = []
    for entry in info["siblings"]:
        name = entry["rfilename"]
        path = Path(name)
        if (
            path.is_absolute()
            or ".." in path.parts
            or path.suffix.lower() not in TABLES
            or path.name in {"dataset_infos.json", "dataset_info.json", "state.json"}
        ):
            continue
        url = (
            "https://huggingface.co/datasets/MBZUAI-Paris/DODa-10K/resolve/"
            + revision
            + "/"
            + quote(name)
        )
        sha = (entry.get("lfs") or {}).get("sha256")
        files.append(retrieve(url, root / revision / name, sha))
    return sentences(files)


def acquire(root):
    root.mkdir(parents=True, exist_ok=True)
    errors = []
    sign_key = MSL if (root / "MSL-DataSet.zip").is_file() or (root / MSL).is_dir() else MOSL
    for key, fetch, name in [
        (sign_key, fetch_signs, "annotations"),
        (DODA, fetch_sentences, "aligned"),
    ]:
        try:
            if (root / (name + ".csv")).exists() and (key == DODA or not ((root / MSL).is_dir() or (root / "MSL-DataSet.zip").is_file())):
                continue
            local_mosl = key in {MOSL, MSL} and (
                (root / "mosl-v1.zip").is_file() or (root / "MSL-DataSet.zip").is_file() or (root / key).is_dir()
            )
            if local_mosl:
                # The operator still reviews the published licence and annotations
                # before training. Do not claim an online licence audit succeeded.
                info = {
                    "source": (
                        "https://data.mendeley.com/datasets/85hhbtykrp/1"
                        if key == MSL
                        else "https://data.mendeley.com/datasets/23phgyt3mt/1"
                    ),
                    "acquisition": "local archive supplied by operator",
                    "sha256": digest(root / ("MSL-DataSet.zip" if key == MSL else "mosl-v1.zip")) if (root / ("MSL-DataSet.zip" if key == MSL else "mosl-v1.zip")).is_file() else None,
                    "license_review_required": True,
                }
                print(key, "· source locale détectée, licence à vérifier", flush=True)
            else:
                info = source_info(key)
            (root / (key + ".metadata.json")).write_text(
                json.dumps(info, ensure_ascii=False), encoding="utf8"
            )
            if key == MSL:
                (root / (name + ".csv")).unlink(missing_ok=True)
            rows = fetch(root, info)
            output = root / (name + ".csv")
            temp = output.with_suffix(".tmp")
            rows.to_csv(temp, index=False)
            temp.replace(output)
            print(key, len(rows), "lignes à vérifier dans", output, flush=True)
        except (
            OSError,
            ValueError,
            KeyError,
            RuntimeError,
            TypeError,
            BadZipFile,
        ) as exc:
            message = f"{key} · {exc}"
            if key == MOSL and isinstance(exc, HTTPError) and exc.code == 403:
                message += (
                    "\nMendeley refuse le téléchargement automatique. Ouvrez "
                    "https://data.mendeley.com/datasets/23phgyt3mt/1 dans votre navigateur. "
                    "Téléchargez l’archive complète et placez-la dans "
                    "data/raw/live-sources/mosl-v1.zip, puis relancez pipeline.cmd. "
                    "Le téléchargement DODa déjà terminé sera conservé."
                )
            errors.append(message)
    if errors:
        raise ValueError("\n".join(errors))
