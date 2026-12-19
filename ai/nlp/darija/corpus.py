"""Build the English → Darija corpus: load, clean, filter, deduplicate, split, report.

Output (``data/processed/darija/``):
    corpus.csv        one row per pair kept: id, source, kind, en, arab, latn, split
    rejected.csv      every row removed, with the rule that removed it
    report.json       counts per step, lengths, vocabulary, splits
    report.md         the same report, readable

Splits are leak-free: two rows that share an English sentence, an Arabic-script
Darija sentence or a Latin-script Darija sentence (compared by their keys) belong
to the same connected component, and a whole component goes to one split. The
split of a component depends only on a hash of its smallest key, so adding data
does not move existing sentences between splits. Word-level lexicon entries are
used for training only.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ai.nlp.darija import normalize as nz
from ai.nlp.darija.sources import RAW, latest

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "processed" / "darija"
COLUMNS = ["id", "source", "kind", "en", "arab", "latn", "split"]
MAX_WORDS = 40
MAX_RATIO = 3.5
RATIO_FROM = 8  # Darija glues words together: only long, very unbalanced pairs are misaligned
SPLITS = (("train", 80), ("val", 10), ("test", 10))


# ---------------------------------------------------------------- loading


def _read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def load_doda_sentences(folder):
    data = _read(folder / "sentences" / "sentences.csv")
    return pd.DataFrame({
        "id": "doda-" + data.index.astype(str),
        "source": "doda",
        "kind": "sentence",
        "en": data["eng"],
        "arab": data["darija_ar"],
        "latn": data["darija"],
    })


def load_doda_lexicon(folder, shorts_limit=20000, seed=42):
    """Word-level pairs. The first Latin spelling (n1) is the canonical one."""
    frames = []
    for path in sorted(folder.rglob("*.csv")):
        rel = path.relative_to(folder).as_posix()
        if rel.startswith(("sentences/", "ongoing/")):
            continue
        data = _read(path).rename(columns={"english": "eng"})
        if {"eng", "darija_ar"} - set(data.columns):
            continue
        latin = data["darija"] if "darija" in data else data.get("n1", pd.Series("", index=data.index))
        frame = pd.DataFrame({
            "id": "lex-" + path.stem + "-" + data.index.astype(str),
            "source": "doda-lexicon",
            "kind": "word" if path.name == "shorts.csv" or "darija" not in data else "phrase",
            "en": data["eng"], "arab": data["darija_ar"], "latn": latin,
        })
        if path.name == "shorts.csv" and len(frame) > shorts_limit:
            frame = frame.sample(shorts_limit, random_state=seed)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS[:-1])


def load_doda10k(folder):
    frames = []
    for path in sorted(folder.rglob("*")):
        if path.suffix == ".parquet":
            frames.append(pd.read_parquet(path))
        elif path.suffix == ".csv":
            frames.append(_read(path))
        elif path.suffix == ".jsonl":
            frames.append(pd.read_json(path, lines=True))
    data = pd.concat(frames, ignore_index=True).astype(str)
    cols = {c.lower(): c for c in data.columns}
    need = ["english", "darija_arabic", "darija_latin"]
    if any(c not in cols for c in need):
        raise ValueError(f"DODa-10K : colonnes attendues {need}, trouvées {list(data.columns)}")
    return pd.DataFrame({
        "id": "doda10k-" + data.index.astype(str),
        "source": "doda10k",
        "kind": "sentence",
        "en": data[cols["english"]], "arab": data[cols["darija_arabic"]], "latn": data[cols["darija_latin"]],
    })


def load_flores(folder):
    """FLORES+ devtest eng_Latn / ary_Arab, aligned by row order and id."""
    def read(code):
        paths = [p for p in folder.rglob("*") if code in p.name and p.suffix in (".parquet", ".jsonl")]
        frames = [pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_json(p, lines=True) for p in paths]
        return pd.concat(frames, ignore_index=True)

    en, ary = read("eng_Latn"), read("ary_Arab")
    key = "id" if "id" in en and "id" in ary else None
    if key:
        merged = en.merge(ary, on=key, suffixes=("_en", "_ary"))
        en_text, ary_text = merged["text_en"], merged["text_ary"]
    else:
        en_text, ary_text = en["text"], ary["text"]
    return pd.DataFrame({
        "id": "flores-" + pd.Series(range(len(en_text))).astype(str),
        "source": "flores", "kind": "sentence",
        "en": en_text.values, "arab": ary_text.values, "latn": "",
    })


# ---------------------------------------------------------------- cleaning


def clean(frame):
    """Normalise every column, then apply the filters in order. Returns (kept, rejected)."""
    data = frame.copy()
    for col, fn in (("en", nz.clean_english), ("arab", nz.clean_arabic), ("latn", nz.clean_latin)):
        data[col] = data[col].fillna("").map(fn)
    sentence = data.kind.eq("sentence")
    rules = [
        ("english_empty", data.en.eq("")),
        ("darija_empty", data.arab.eq("") & data.latn.eq("")),
        ("english_not_latin", ~data.en.map(nz.is_latin_script)),
        ("arabic_column_not_arabic", data.arab.ne("") & ~data.arab.map(nz.is_arabic_script)),
        ("latin_column_not_latin", data.latn.ne("") & ~data.latn.map(nz.is_latin_script)),
        ("too_long", (data.en.map(nz.words) > MAX_WORDS) | (data.arab.map(nz.words) > MAX_WORDS) | (data.latn.map(nz.words) > MAX_WORDS)),
    ]
    en_w = data.en.map(nz.words)
    dar_w = np.maximum(data.arab.map(nz.words), data.latn.map(nz.words))
    big = np.maximum(en_w, dar_w) >= RATIO_FROM
    rules.append(("length_ratio", sentence & big & ((en_w / dar_w.clip(lower=1) > MAX_RATIO) | (dar_w / en_w.clip(lower=1) > MAX_RATIO))))
    ar_w, la_w = data.arab.map(nz.words), data.latn.map(nz.words)
    both = data.arab.ne("") & data.latn.ne("") & ((ar_w >= 3) | (la_w >= 3))
    rules.append(("scripts_misaligned", sentence & both & ((ar_w / la_w.clip(lower=1) > 2) | (la_w / ar_w.clip(lower=1) > 2))))
    reason = pd.Series("", index=data.index)
    for name, mask in rules:
        reason = reason.mask(reason.eq("") & mask, name)
    keys = data.assign(k_en=data.en.map(nz.key_english), k_ar=data.arab.map(nz.key_arabic), k_la=data.latn.map(nz.key_latin))
    dup = keys.duplicated(["k_en", "k_ar", "k_la"]) & reason.eq("")
    reason = reason.mask(dup, "duplicate")
    rejected = data[reason.ne("")].assign(reason=reason[reason.ne("")])
    return data[reason.eq("")].reset_index(drop=True), rejected.reset_index(drop=True)


# ---------------------------------------------------------------- leak-free splits


class _Union:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _bucket(text):
    return int(hashlib.sha1(text.encode("utf8")).hexdigest(), 16) % 100


def assign_splits(data):
    """Connected components over the three keys; one split per component."""
    uf = _Union()
    keys = []
    for row in data.itertuples(index=False):
        k = ["en:" + nz.key_english(row.en)]
        if row.arab:
            k.append("ar:" + nz.key_arabic(row.arab))
        if row.latn:
            k.append("la:" + nz.key_latin(row.latn))
        for other in k[1:]:
            uf.union(k[0], other)
        keys.append(k[0])
    roots = [uf.find(k) for k in keys]
    split = []
    for root, kind in zip(roots, data.kind):
        if kind != "sentence":
            split.append("train")
            continue
        b = _bucket(root)
        split.append("train" if b < SPLITS[0][1] else "val" if b < SPLITS[0][1] + SPLITS[1][1] else "test")
    out = data.assign(split=split, component=roots)
    # A word-level entry whose component holds an evaluation sentence would leak it.
    held = set(out.loc[out.split.ne("train"), "component"])
    leak = out.kind.ne("sentence") & out.component.isin(held)
    return out[~leak].drop(columns="component").reset_index(drop=True), int(leak.sum()), Counter(roots)


def check_no_leak(data):
    for col, key in (("en", nz.key_english), ("arab", nz.key_arabic), ("latn", nz.key_latin)):
        k = data[col].map(key)
        spread = data[k.ne("")].assign(k=k).groupby("k").split.nunique()
        if (spread > 1).any():
            raise ValueError(f"Fuite : {int((spread > 1).sum())} valeurs de {col} dans plusieurs partitions")


# ---------------------------------------------------------------- report


def _lengths(series):
    w = series[series.ne("")].map(nz.words)
    return {"median": float(w.median()), "p95": float(w.quantile(0.95)), "max": int(w.max())} if len(w) else {}


def report(raw_counts, kept, rejected, lexicon_leaks, components, flores_rows):
    sentences = kept[kept.kind.eq("sentence")]
    vocab = {c: len(Counter(" ".join(kept.loc[kept.split.eq("train"), c]).split())) for c in ("en", "arab", "latn")}
    sizes = Counter(components.values())
    test = kept[kept.split.eq("test")]
    multi = test.groupby(test.en.map(nz.key_english)).size()
    return {
        "loaded": raw_counts,
        "rejected": {k: int(v) for k, v in rejected.reason.value_counts().items()},
        "lexicon_removed_for_leakage": lexicon_leaks,
        "kept": {
            "total": int(len(kept)),
            "by_source": {k: int(v) for k, v in kept.source.value_counts().items()},
            "by_kind": {k: int(v) for k, v in kept.kind.value_counts().items()},
            "with_arabic_script": int(kept.arab.ne("").sum()),
            "with_latin_script": int(kept.latn.ne("").sum()),
        },
        "splits": {s: {k: int(v) for k, v in kept[kept.split.eq(s)].kind.value_counts().items()} for s in ("train", "val", "test")},
        "test_references_per_english": {"mean": float(multi.mean()) if len(multi) else 0.0, "max": int(multi.max()) if len(multi) else 0},
        "components": {"count": len(components), "largest": max(components.values()) if components else 0,
                       "of_size_1": int(sizes.get(1, 0))},
        "lengths_words_sentences": {c: _lengths(sentences[c]) for c in ("en", "arab", "latn")},
        "train_vocabulary_words": vocab,
        "flores_test_rows": flores_rows,
    }


def markdown(rep):
    lines = ["# Rapport du corpus anglais → darija", "", "## Lignes chargées", ""]
    lines += [f"- {k} : {v}" for k, v in rep["loaded"].items()]
    lines += ["", "## Lignes écartées", ""] + [f"- {k} : {v}" for k, v in rep["rejected"].items()]
    lines += [f"- entrées du lexique retirées (fuite vers l’évaluation) : {rep['lexicon_removed_for_leakage']}"]
    lines += ["", "## Corpus final", "", f"- total : {rep['kept']['total']}"]
    lines += [f"- {k} : {v}" for k, v in rep["kept"]["by_source"].items()]
    lines += ["", "| Partition | Phrases | Expressions | Mots |", "| --- | --- | --- | --- |"]
    for s, d in rep["splits"].items():
        lines.append(f"| {s} | {d.get('sentence', 0)} | {d.get('phrase', 0)} | {d.get('word', 0)} |")
    lines += ["", "## Longueurs (mots, phrases)", "", "| Colonne | Médiane | 95e centile | Max |", "| --- | --- | --- | --- |"]
    for c, d in rep["lengths_words_sentences"].items():
        if d:
            lines.append(f"| {c} | {d['median']:.0f} | {d['p95']:.0f} | {d['max']} |")
    lines += ["", f"Vocabulaire d’entraînement (mots distincts) : {rep['train_vocabulary_words']}",
              f"Composantes connexes : {rep['components']}",
              f"Références par phrase anglaise de test : {rep['test_references_per_english']}",
              f"Lignes FLORES+ (test externe) : {rep['flores_test_rows']}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- build


def build(raw=RAW, out=OUT, lexicon=True, doda10k=True, shorts_limit=20000):
    frames, counts = [], {}
    doda = latest(raw, "doda")
    if doda is None:
        raise ValueError("DODa absent : lancez d’abord la commande prepare (téléchargement).")
    sentences = load_doda_sentences(doda)
    frames.append(sentences)
    counts["doda_sentences"] = len(sentences)
    if lexicon:
        lex = load_doda_lexicon(doda, shorts_limit)
        frames.append(lex)
        counts["doda_lexicon"] = len(lex)
    if doda10k:
        folder = latest(raw, "doda10k")
        if folder is None:
            print("DODa-10K absent : corpus construit sans lui.", flush=True)
        else:
            d10 = load_doda10k(folder)
            frames.append(d10)
            counts["doda10k"] = len(d10)
    data = pd.concat(frames, ignore_index=True)
    kept, rejected = clean(data)
    kept, leaks, components = assign_splits(kept)
    check_no_leak(kept)
    flores_rows = 0
    folder = latest(raw, "flores")
    out.mkdir(parents=True, exist_ok=True)
    if folder is not None:
        flores = load_flores(folder)
        flores, _ = clean(flores)
        # Never evaluate on a sentence seen in training.
        seen = set(kept.en.map(nz.key_english))
        flores = flores[~flores.en.map(nz.key_english).isin(seen)].assign(split="external")
        flores[COLUMNS].to_csv(out / "flores.csv", index=False)
        flores_rows = len(flores)
    kept[COLUMNS].to_csv(out / "corpus.csv", index=False)
    rejected.to_csv(out / "rejected.csv", index=False)
    rep = report(counts, kept, rejected, leaks, components, flores_rows)
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf8")
    (out / "report.md").write_text(markdown(rep), encoding="utf8")
    return kept, rep


def load(out=OUT, split=None, kind=None):
    data = pd.read_csv(out / "corpus.csv", dtype=str, keep_default_na=False)
    if split:
        data = data[data.split.eq(split)]
    if kind:
        data = data[data.kind.eq(kind)]
    return data.reset_index(drop=True)
