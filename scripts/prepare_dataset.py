import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from settings import ROOT, load_config
from vision.acquisition import VIDEO_EXTENSIONS, probe

REQUIRED = ["video_path", "sign_id", "gloss", "arabic_label", "darija_label", "signer_id", "dataset_source"]
LABELS = ["sign_id", "gloss", "arabic_label", "darija_label"]
COLUMNS = ["video_id", *REQUIRED[:-1], "duration", "fps", "dataset_source", "split",
           "sha256", "landmark_path", "condition"]


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def assign_splits(table, seed):
    y = table.sign_id
    groups = table.signer_id
    target = (.70, .15, .15)
    if groups.eq("").all():
        rng = np.random.default_rng(seed)
        train, val, test = [], [], []
        for indices in table.groupby("sign_id").indices.values():
            shuffled = rng.permutation(indices)
            held = max(2, round(len(shuffled) * .30))
            boundary = len(shuffled) - held
            train.extend(shuffled[:boundary])
            val.extend(shuffled[boundary:boundary + held // 2])
            test.extend(shuffled[boundary + held // 2:])
    else:
        if groups.eq("").any():
            raise ValueError("Le protocole par signataire exige des identifiants complets.")
        labels = set(y)
        best = None
        count = groups.nunique()
        ideal = .30 * count
        holdouts = sorted({max(2, min(count - 1, int(size))) for size in (np.floor(ideal), np.ceil(ideal))})
        for holdout in holdouts:
            outer = GroupShuffleSplit(n_splits=100, test_size=holdout, random_state=seed)
            for tr, rest in outer.split(table, y, groups):
                if set(y.iloc[tr]) != labels:
                    continue
                inner = GroupShuffleSplit(n_splits=12, test_size=holdout // 2, random_state=seed)
                for a, b in inner.split(rest, y.iloc[rest], groups.iloc[rest]):
                    parts = tr, rest[a], rest[b]
                    if any(set(y.iloc[part]) != labels for part in parts):
                        continue
                    score = sum(abs(len(part) / len(table) - fraction) for part, fraction in zip(parts, target))
                    if best is None or score < best[0]:
                        best = score, parts
        if best is None:
            raise ValueError("Aucun partage par signataire avec toutes les classes. Réduisez les classes ou ajoutez des signataires.")
        train, val, test = best[1]
    for name, indices in zip(("train", "val", "test"), (train, val, test)):
        table.loc[table.index[indices], "split"] = name
    return table


def prepare(csv_path, root, output, max_classes, min_samples, seed):
    root, output = Path(root).resolve(), Path(output)
    source = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    if not set(REQUIRED).issubset(source.columns):
        raise ValueError("Colonnes requises : " + ", ".join(REQUIRED))
    issues = []
    buckets = defaultdict(list)
    for index, row in enumerate(source.to_dict("records"), start=2):
        row = {key: value.strip() for key, value in row.items()}
        if not all(row[key] for key in ["video_path", "sign_id", "gloss", "dataset_source"]):
            issues.append((index, row["video_path"], "missing_label_or_source"))
            continue
        for key in ["arabic_label", "darija_label"]:
            if not row[key]:
                issues.append((index, row["video_path"], f"missing_{key}"))
        path = (root / row["video_path"]).resolve()
        try:
            if not path.is_relative_to(root) or path.suffix.lower() not in VIDEO_EXTENSIONS:
                raise ValueError("Chemin ou format vidéo invalide.")
            key = digest(path)
            row["video_path"] = path.relative_to(root).as_posix()
            landmarks = row.get("landmark_path", "")
            if landmarks:
                sidecar = (root / landmarks).resolve()
                if (not sidecar.is_relative_to(root) or not sidecar.is_file()
                        or sidecar.suffix.lower() not in {".csv", ".json", ".npy", ".npz"}):
                    issues.append((index, row["video_path"], "invalid_landmark_file"))
                    landmarks = ""
                else:
                    landmarks = sidecar.relative_to(root).as_posix()
            buckets[key].append((index, row | {"landmark_path": landmarks, "condition": row.get("condition", "")}))
        except (OSError, ValueError) as error:
            issues.append((index, row["video_path"], str(error)))
    rows = []
    for key, matches in buckets.items():
        index, row = matches[0]
        if any(any(entry[field] != row[field] for field in [*LABELS, "signer_id"]) for _, entry in matches):
            issues.extend((i, entry["video_path"], "duplicate_conflicting_labels_or_signer") for i, entry in matches)
            continue
        issues.extend((i, entry["video_path"], "duplicate") for i, entry in matches[1:])
        try:
            duration, fps = probe(root / row["video_path"])
        except (OSError, ValueError) as error:
            issues.append((index, row["video_path"], str(error)))
            continue
        rows.append(row | {"video_id": key[:24], "sha256": key, "duration": duration, "fps": fps, "split": ""})
    output.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows, columns=COLUMNS)
    if table.signer_id.ne("").any():
        issues.extend(("", value, "unknown_signer_excluded") for value in table.loc[table.signer_id.eq(""), "video_path"])
        table = table[table.signer_id.ne("")].copy()
    else:
        issues.append(("", "", "no_signer_metadata_evaluation_not_signer_independent"))
    conflicts = {sign for sign, entries in table.groupby("sign_id")
                 if any(entries.loc[entries[field].ne(""), field].nunique() > 1 for field in LABELS[1:])}
    for sign in sorted(conflicts):
        issues.append(("", sign, "conflicting_class_translations"))
    table = table[~table.sign_id.isin(conflicts)].copy()
    counts = Counter(table.sign_id)
    signers_per_class = table.groupby("sign_id").signer_id.nunique().to_dict()
    grouped = table.signer_id.ne("").any()
    selected = [sign for sign, count in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
                if count >= min_samples and (not grouped or signers_per_class[sign] >= 3)][:max_classes]
    for sign, count in sorted(counts.items()):
        if sign not in selected:
            reason = ("insufficient_samples_or_signers" if count < min_samples
                      or (grouped and signers_per_class[sign] < 3) else "class_limit")
            issues.append(("", sign, reason))
    output_issues = output.with_name(output.stem + "_issues.csv")
    pd.DataFrame(issues, columns=["csv_line", "item", "issue"]).to_csv(output_issues, index=False)
    if len(selected) < 2:
        raise ValueError(f"Deux classes éligibles minimum. Voir {output_issues}.")
    table = assign_splits(table[table.sign_id.isin(selected)].reset_index(drop=True), seed)
    temporary = output.with_suffix(".tmp")
    table.to_csv(temporary, index=False)
    temporary.replace(output)
    return table


if __name__ == "__main__":
    config = load_config()
    parser = argparse.ArgumentParser(description="Préparer un manifeste à partir d’annotations vérifiées.")
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "data/manifests/signs.csv")
    parser.add_argument("--max-classes", type=int, default=config["max_classes"])
    parser.add_argument("--min-samples", type=int, default=config["min_samples"])
    args = parser.parse_args()
    if args.max_classes < 2 or args.min_samples < 3:
        parser.error("Choisissez au moins deux classes et trois vidéos par classe.")
    result = prepare(args.annotations, args.root, args.output, args.max_classes, args.min_samples, config["seed"])
    print(result.groupby("split").size().to_string())
