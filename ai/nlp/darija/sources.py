"""Download the English–Darija corpora, pinned to an exact version.

Every file is written under ``data/raw/darija/<source>/<revision>/`` together with a
``source.json`` record (URL, licence, revision, SHA-256, download date). A file that
is already present with the recorded SHA-256 is never downloaded again.

Sources
-------
doda        Darija Open Dataset, GitHub, commit pinned below. CC BY-NC 4.0.
            sentences/sentences.csv (darija in Latin script, English, darija in
            Arabic script) and the vocabulary files used as a word-level lexicon.
doda10k     MBZUAI-Paris/DODa-10K on Hugging Face. CC BY-NC 4.0. 10,000 rows with
            Darija_arabic, Darija_latin, English, French and MSA, augmented with
            GPT-4 then reviewed by native speakers according to its card.
flores      openlanguagedata/flores_plus, optional external test set (eng_Latn and
            ary_Arab, devtest). CC BY-SA 4.0, gated: needs HF_TOKEN after accepting
            the conditions on the dataset page.
"""

import datetime as dt
import hashlib
import json
import os
import shutil
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "darija"

DODA_REPO = "darija-open-dataset/dataset"
DODA_COMMIT = "feb88ff23153283c47d83dd677b432fe0cbac15a"  # 16 September 2026
DODA_SENTENCES = "sentences/sentences.csv"
DODA_LEXICON = [
    "syntactic categories/verbs.csv",
    "syntactic categories/nouns.csv",
    "syntactic categories/adjectives.csv",
    "syntactic categories/adverbs.csv",
    "syntactic categories/prepositions.csv",
    "syntactic categories/pronouns.csv",
    "semantic categories/animals.csv",
    "semantic categories/art.csv",
    "semantic categories/clothes.csv",
    "semantic categories/colors.csv",
    "semantic categories/economy.csv",
    "semantic categories/education.csv",
    "semantic categories/emotions.csv",
    "semantic categories/environment.csv",
    "semantic categories/family.csv",
    "semantic categories/food.csv",
    "semantic categories/health.csv",
    "semantic categories/humanbody.csv",
    "semantic categories/numbers.csv",
    "semantic categories/places.csv",
    "semantic categories/plants.csv",
    "semantic categories/professions.csv",
    "semantic categories/religion.csv",
    "semantic categories/sport.csv",
    "semantic categories/time.csv",
    "x-tra/idioms.csv",
    "x-tra/proverbs.csv",
    "x-tra/shorts.csv",
    "x-tra/utils.csv",
]
DODA10K = "MBZUAI-Paris/DODa-10K"
FLORES = "openlanguagedata/flores_plus"
LICENCES = {
    "doda": "CC BY-NC 4.0 (LICENSE file of the repository, 2024)",
    "doda10k": "CC BY-NC 4.0 (dataset card)",
    "flores": "CC BY-SA 4.0 (dataset card, gated)",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _get(url, token=None, timeout=60):
    headers = {"User-Agent": "DarijaSign-AI"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return urlopen(Request(url, headers=headers), timeout=timeout)


def fetch(url, target, expected=None, token=None):
    """Download once into target; verify SHA-256 when one is expected."""
    target = Path(target)
    if target.is_file() and (expected is None or sha256(target) == expected):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".part")
    print("Téléchargement", url, flush=True)
    with _get(url, token) as response, open(temp, "wb") as out:
        shutil.copyfileobj(response, out)
    if expected and sha256(temp) != expected:
        temp.unlink()
        raise ValueError(f"Empreinte SHA-256 incorrecte pour {target.name}")
    temp.replace(target)
    return target


def _record(folder, info):
    info = dict(info, downloaded=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    (folder / "source.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8")


def fetch_doda(raw=RAW, commit=DODA_COMMIT, lexicon=True):
    folder = raw / "doda" / commit
    files = [DODA_SENTENCES] + (DODA_LEXICON if lexicon else [])
    record = folder / "source.json"
    known = json.loads(record.read_text(encoding="utf8"))["files"] if record.is_file() else {}
    hashes = {}
    for name in files:
        url = f"https://raw.githubusercontent.com/{DODA_REPO}/{commit}/{quote(name)}"
        path = fetch(url, folder / name, known.get(name))
        hashes[name] = sha256(path)
    _record(folder, {
        "source": "doda", "url": f"https://github.com/{DODA_REPO}", "revision": commit,
        "licence": LICENCES["doda"], "files": hashes,
    })
    return folder


def _hf_info(repo, token=None):
    with _get(f"https://huggingface.co/api/datasets/{repo}", token) as r:
        return json.load(r)


def fetch_doda10k(raw=RAW, token=None):
    token = token or os.environ.get("HF_TOKEN")
    info = _hf_info(DODA10K, token)
    revision = info["sha"]
    folder = raw / "doda10k" / revision
    hashes = {}
    for entry in info.get("siblings", []):
        name = entry["rfilename"]
        if not name.endswith((".parquet", ".csv", ".jsonl")) or ".." in name:
            continue
        url = f"https://huggingface.co/datasets/{DODA10K}/resolve/{revision}/{quote(name)}"
        lfs = (entry.get("lfs") or {}).get("sha256")
        path = fetch(url, folder / name, lfs, token)
        hashes[name] = sha256(path)
    if not hashes:
        raise ValueError("DODa-10K : aucun fichier de données trouvé dans la fiche Hugging Face")
    _record(folder, {
        "source": "doda10k", "url": f"https://huggingface.co/datasets/{DODA10K}", "revision": revision,
        "licence": LICENCES["doda10k"], "files": hashes,
    })
    return folder


def fetch_flores(raw=RAW, token=None):
    """Optional out-of-domain test set. Returns None without a Hugging Face token."""
    token = token or os.environ.get("HF_TOKEN")
    if not token:
        print("FLORES+ ignoré : définissez HF_TOKEN après avoir accepté les conditions du jeu.", flush=True)
        return None
    info = _hf_info(FLORES, token)
    revision = info["sha"]
    folder = raw / "flores" / revision
    hashes = {}
    wanted = {"eng_Latn", "ary_Arab"}
    for entry in info.get("siblings", []):
        name = entry["rfilename"]
        if "devtest" not in name or not any(code in name for code in wanted) or ".." in name:
            continue
        url = f"https://huggingface.co/datasets/{FLORES}/resolve/{revision}/{quote(name)}"
        path = fetch(url, folder / name, (entry.get("lfs") or {}).get("sha256"), token)
        hashes[name] = sha256(path)
    if len(hashes) < 2:
        print("FLORES+ : fichiers eng_Latn / ary_Arab introuvables, jeu ignoré.", flush=True)
        return None
    _record(folder, {
        "source": "flores", "url": f"https://huggingface.co/datasets/{FLORES}", "revision": revision,
        "licence": LICENCES["flores"], "files": hashes,
    })
    return folder


def latest(raw, source):
    """The most recently recorded download of a source, or None."""
    folders = sorted((raw / source).glob("*/source.json"), key=lambda p: p.stat().st_mtime)
    return folders[-1].parent if folders else None
