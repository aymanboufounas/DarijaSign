"""Prepare independently reviewed parallel text. Never infer MSA from a Darija column."""

import argparse
import re
from pathlib import Path

import numpy as np

from ai.nlp.translation import LANGUAGES, aligned, normalize
from ai.preprocessing.corpus import MANIFESTS, read


def prepare_text(source, name, targets=LANGUAGES, output=MANIFESTS):
    if not re.fullmatch("[A-Za-z0-9_-]{1,64}", name):
        raise ValueError("Identifiant invalide")
    df = read(source)
    required = {"arabic", "reviewed", "rights_confirmed", "source", *targets}
    if not required.issubset(df.columns):
        raise ValueError(
            "Colonnes manquantes : " + ", ".join(sorted(required - set(df.columns)))
        )
    if "generation_mode" in df:
        df = df[df.generation_mode.isin(["human", "doda_human"])].copy()
    if df.empty:
        raise ValueError("Aucune ligne humaine disponible")
    for field in ["arabic", *targets]:
        df[field] = df[field].map(normalize)
    if "split" not in df:
        # Group near-duplicate families when supplied. Refuse overlaps across groups.
        groups = df.get("group_id", df.arabic)
        keys = np.random.default_rng(42).permutation(sorted(set(groups)))
        if len(keys) < 3 or groups.str.strip().eq("").any():
            raise ValueError("Trois groupes documentés minimum")
        n = max(1, round(0.15 * len(keys)))
        df["split"] = groups.map(
            dict(
                zip(keys, ["val"] * n + ["test"] * n + ["train"] * (len(keys) - 2 * n))
            )
        )
    output.mkdir(parents=True, exist_ok=True)
    path = output / (name + ".csv")
    with path.open("x", encoding="utf8", newline="") as out:
        df.to_csv(out, index=False)
    try:
        for target in targets:
            aligned(path, target)
    except Exception:
        path.unlink()
        raise
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("name")
    p.add_argument("--targets", nargs="+", choices=LANGUAGES, default=LANGUAGES)
    a = p.parse_args()
    print(prepare_text(a.source, a.name, a.targets).groupby("split").size())
