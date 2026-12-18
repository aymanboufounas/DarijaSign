"""Import reviewed sign annotations. All paths are relative to the raw data root."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from models.training import manifest, split_protocol, video_path
from scripts.prepare_dataset import REQUIRED, prepare
from settings import ROOT

RAW = ROOT / "data/raw"
MANIFESTS = ROOT / "data/manifests"


def read(path):
    if path.suffix == ".parquet":
        return pd.read_parquet(path).fillna("").astype(str)
    if path.suffix == ".json":
        return (
            pd.read_json(path, dtype=False, convert_dates=False).fillna("").astype(str)
        )
    return pd.read_csv(path, keep_default_na=False, dtype=str)


def build(path, name, limit=100, ratios=(0.7, 0.15, 0.15), raw=RAW, output=MANIFESTS):
    import re

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) or not 2 <= limit <= 100:
        raise ValueError("Nom ou limite invalide")
    data = read(path)
    if not set(REQUIRED).issubset(data):
        raise ValueError("Colonnes requises : " + ", ".join(REQUIRED))
    for field in ("reviewed", "rights_confirmed"):
        if field not in data or not data[field].str.lower().eq("true").all():
            raise ValueError("Vérification requise pour " + field)
    if "kind" in data:
        data = data[data.kind == "isolated"].copy()
    data = data.apply(lambda col: col.str.strip())
    protocol = split_protocol(data)
    if protocol == "video_stratified":
        print(
            "Identités absentes · partition stratifiée par vidéo. "
            "L’évaluation peut partager les mêmes personnes entre partitions.",
            flush=True,
        )
    minimum_examples = 3 if protocol == "video_stratified" else 5
    data["sign_id"] = data.sign_id.str.normalize("NFKC")
    for sidecar in data.get("landmark_path", []):
        if sidecar.endswith(".npy"):
            points = np.load(
                video_path(sidecar, raw), allow_pickle=False, mmap_mode="r"
            )
            if (
                points.ndim != 3
                or points.shape[-1] != 3
                or not np.isfinite(points).all()
            ):
                raise ValueError(
                    "NPY attendu sous forme T × points × 3, valeurs finies"
                )
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{name}.csv"
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory() as stage:
        csv = Path(stage) / "input.csv"
        data.to_csv(csv, index=False)
        try:
            indexed = prepare(
                csv, raw, Path(stage) / target.name, limit, minimum_examples, 42
            )
        except ValueError:
            issues = Path(stage) / f"{name}_issues.csv"
            if issues.exists():
                (output / issues.name).write_bytes(issues.read_bytes())
            raise
        if tuple(ratios) != (0.7, 0.15, 0.15):
            indexed = split_groups(indexed, ratios)
        indexed.to_csv(csv, index=False)
        manifest(csv)
        indexed.to_parquet(target.with_suffix(".parquet"), index=False)
        indexed.to_json(
            target.with_suffix(".json"), orient="records", force_ascii=False
        )
        issues = Path(stage) / f"{name}_issues.csv"
        (output / issues.name).write_bytes(issues.read_bytes())
        indexed.to_csv(target, index=False, mode="x")
    return indexed


def split_groups(df, ratios):
    if len(ratios) != 3 or not np.isclose(sum(ratios), 1) or min(ratios) <= 0:
        raise ValueError("Trois fractions positives de somme 1 requises")
    rng = np.random.default_rng(42)
    if split_protocol(df) == "video_stratified":
        split = pd.Series("", index=df.index)
        for _, rows in df.groupby("sign_id"):
            if len(rows) < 3:
                raise ValueError("Trois vidéos par classe requises pour les partitions")
            desired = len(rows) * np.asarray(ratios)
            sizes = np.maximum(1, np.floor(desired).astype(int))
            while sizes.sum() > len(rows):
                eligible = np.where(sizes > 1, sizes - desired, -np.inf)
                sizes[eligible.argmax()] -= 1
            while sizes.sum() < len(rows):
                sizes[(desired - sizes).argmax()] += 1
            parts = np.split(rng.permutation(rows.index), np.cumsum(sizes)[:2])
            for name, indices in zip(("train", "val", "test"), parts):
                split.loc[indices] = name
        return df.assign(split=split)
    groups = df.signer_id.unique()
    best = None
    for _ in range(1500):
        parts = rng.choice(["train", "val", "test"], len(groups), p=ratios)
        split = df.signer_id.map(dict(zip(groups, parts)))
        counts = df.groupby(split).sign_id.nunique()
        if len(counts) != 3 or counts.min() < df.sign_id.nunique():
            continue
        err = abs(
            split.value_counts(normalize=True)[["train", "val", "test"]].values - ratios
        ).sum()
        if best is None or err < best[0]:
            best = err, split
    if best is None:
        raise ValueError("Aucune partition valide trouvée")
    return df.assign(split=best[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("name")
    p.add_argument("--ratios", nargs=3, type=float, default=[0.70, 0.15, 0.15])
    p.add_argument("--limit", type=int, default=100)
    a = p.parse_args()
    print(build(a.file, a.name, a.limit, a.ratios).groupby("split").size())
