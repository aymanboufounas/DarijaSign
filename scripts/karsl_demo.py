"""Prepare a five-class KArSL experiment from the authors' public archives.

This is an Arabic-sign-language demonstration, not Moroccan Sign Language.
Downloaded videos remain on the operator's machine and require rights review.
"""

import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import pandas as pd
import py7zr

from scripts.download_data import download
from scripts.prepare_dataset import digest

SOURCE = "KArSL-502-Arabic-not-Moroccan"
LABELS = ("1pyJcn9GlSifEFsHDDag5990ZSwpXXlVJ", "c13717c549b8cb8cfa465237a3f7dfed73f84149ca5c448b2b253fd96321b14e")
ARCHIVES = {
    "01": ("1FYpsfI-e7HxE6jxvbW2cGxRZcJFx_fwn", "9dfbc740e923c36e3843c2e65d92bc23a71e69cfffc278c30f04bce01ebad81f"),
    "02": ("1wTNKddwFA31Ynclz6aX8AuL0dTuB8lVZ", "77d57f0ba94cce8fea0ee4895b484ba2bc18b19b82eedf52554225320c172a04"),
    "03": ("15BZaqArZndlgMs9LWb8J4KSpUTP0tLxQ", "7e2eb6efebbe33d08716de85961f4c019dbdd1347268d6285d7c370304506e34"),
}
CLASSES = tuple(f"{n:04}" for n in range(171, 176))
MAX_EXTRACTED_BYTES = 4 * 1024**3


def fetch(file_id, checksum, path):
    if not path.exists():
        url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
        print("Téléchargement KArSL :", path.name, flush=True)
        download(url, path, checksum, progress=True)
    if digest(path) != checksum:
        raise ValueError(f"Empreinte incorrecte : {path}")
    return path


def extract(archive, destination, checksum):
    marker = destination / ".complete.json"
    if destination.exists():
        if not marker.is_file() or json.loads(marker.read_text(encoding="utf8")) != {"sha256": checksum}:
            raise ValueError(f"Extraction existante non vérifiée : {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with py7zr.SevenZipFile(archive, mode="r") as source:
        targets, total = [], 0
        for item in source.list():
            name = item.filename.replace("\\", "/")
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or ":" in name or item.is_symlink:
                raise ValueError("Chemin ou lien invalide dans l'archive KArSL")
            if item.is_file and len(path.parts) == 2 and path.parts[0] in CLASSES and path.suffix.lower() == ".mp4":
                targets.append(item.filename)
                total += item.uncompressed or 0
        if not targets or total > MAX_EXTRACTED_BYTES:
            raise ValueError("Vidéos KArSL absentes ou extraction trop volumineuse")
        found = {PurePosixPath(name).parts[0] for name in targets}
        if found != set(CLASSES):
            raise ValueError("Classes KArSL attendues absentes de l'archive")
        with TemporaryDirectory(dir=destination.parent) as tmp:
            stage = Path(tmp) / "clips"
            stage.mkdir()
            source.extract(path=stage, targets=targets)
            for target in targets:
                path = stage.joinpath(*PurePosixPath(target.replace("\\", "/")).parts)
                if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(stage.resolve()):
                    raise ValueError("Extraction KArSL incomplète ou invalide")
            (stage / ".complete.json").write_text(json.dumps({"sha256": checksum}), encoding="utf8")
            stage.rename(destination)


def annotations(root, raw, labels_path):
    table = pd.read_excel(labels_path, dtype=str, keep_default_na=False)
    if not {"SignID", "Sign-Arabic", "Sign-English"}.issubset(table):
        raise ValueError("Colonnes KArSL absentes du tableau de labels")
    labels = {}
    for row in table.to_dict("records"):
        value = str(row["SignID"]).strip()
        if not value.isdigit():
            continue
        label = value.zfill(4)
        if label in CLASSES:
            if label in labels or not str(row["Sign-Arabic"]).strip():
                raise ValueError("Labels KArSL absents ou dupliqués")
            labels[label] = str(row["Sign-Arabic"]).strip()
    if set(labels) != set(CLASSES):
        raise ValueError("Labels manquants pour les cinq classes KArSL")
    rows = []
    for signer in ARCHIVES:
        for sign in CLASSES:
            paths = sorted((root / "clips" / signer / sign).glob("*.mp4"))
            if len(paths) < 5:
                raise ValueError(f"Vidéos insuffisantes : signataire {signer}, signe {sign}")
            for video in paths:
                if video.is_symlink() or not video.resolve().is_relative_to(raw.resolve()):
                    raise ValueError("Chemin vidéo KArSL invalide")
                rows.append(dict(
                    video_path=video.resolve().relative_to(raw.resolve()).as_posix(),
                    sign_id="karsl_" + sign,
                    gloss=labels[sign], arabic_label=labels[sign], darija_label="",
                    signer_id="karsl_" + signer, dataset_source=SOURCE,
                    kind="isolated", landmark_path="",
                ))
    return pd.DataFrame(rows)


def acquire(root, raw):
    root.mkdir(parents=True, exist_ok=True)
    downloads = root / "downloads"
    downloads.mkdir(exist_ok=True)
    print("KArSL : démo en langue des signes arabe, pas marocaine. Téléchargement : ~3,1 Go.", flush=True)
    label_file = fetch(*LABELS, downloads / "KARSL-502_Labels.xlsx")
    for signer, (file_id, checksum) in ARCHIVES.items():
        file = fetch(file_id, checksum, downloads / f"{signer}-0171-0190.7z")
        print("KArSL : extraction du signataire", signer, flush=True)
        extract(file, root / "clips" / signer, checksum)
    result = annotations(root, raw, label_file)
    output = root / "annotations.csv"
    with TemporaryDirectory(dir=root) as tmp:
        candidate = Path(tmp) / output.name
        result.to_csv(candidate, index=False)
        if output.exists():
            if output.read_bytes() != candidate.read_bytes():
                raise ValueError(f"Table KArSL existante modifiée : {output}")
        else:
            candidate.replace(output)
    print("KArSL :", len(result), "vidéos,", len(CLASSES), "signes, 3 signataires ; droits à vérifier.", flush=True)
    return output
