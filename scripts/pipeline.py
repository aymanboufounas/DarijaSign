"""Prepare local sources and train the four live models on the laptop."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from ai.nlp.translation import LANGUAGES
from ai.preprocessing.corpus import MANIFESTS, RAW, build, read
from ai.preprocessing.parallel import prepare_text
from ai.training.run import RUNS
from scripts.live_sources import acquire
from scripts.prepare_dataset import digest

FILES = ("annotations.csv", "aligned.csv")


def sources(raw, prepare=False):
    local = [raw / name for name in FILES]
    if any(p.is_file() for p in local):
        if not all(p.is_file() for p in local):
            raise ValueError(
                "Corpus local incomplet. Vérifiez annotations.csv et aligned.csv dans data/raw."
            )
        return local, False

    folder = raw / "live-sources"
    if prepare:
        acquire(folder)
    paths = [folder / name for name in FILES]
    if not all(p.is_file() for p in paths):
        raise ValueError("Exécutez d’abord pipeline.cmd prepare.")
    return paths, True


def prepare_sources(raw):
    (raw / "live-sources" / "prepare-complete.json").unlink(missing_ok=True)
    paths, downloaded = sources(raw, prepare=True)
    for path in paths:
        print(path, len(read(path)), "lignes · SHA-256", digest(path))
    # Validate actual manifests before recording successful preparation.
    # This is technical validation only; training still requires operator review.
    from tempfile import TemporaryDirectory
    report_dir = raw / "live-sources" / "validation"
    manifests(raw, report_dir, True, technical_only=True)
    marker = raw / "live-sources" / "prepare-complete.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({str(p.relative_to(raw)): digest(p) for p in paths}), encoding="utf8")
    if downloaded:
        print(
            "Vérifiez les licences, les correspondances vidéo et les traductions dans data/raw/live-sources."
        )
        print(
            "DODa est réservé aux usages non commerciaux. Après vérification, lancez pipeline.cmd train --reviewed"
        )
    else:
        print(
            "Sources locales détectées. Après vérification de chaque ligne, lancez pipeline.cmd train"
        )


def manifests(raw, output, reviewed, technical_only=False):
    paths, downloaded = sources(raw)
    if downloaded and not reviewed:
        raise ValueError(
            "Vérifiez les droits et les annotations avant de confirmer avec --reviewed."
        )
    output.mkdir(parents=True, exist_ok=True)
    names = []
    with TemporaryDirectory(dir=output) as work:
        stage = Path(work)
        for path, prefix, processor in zip(
            paths, ("mosl", "parallel"), (build, prepare_text)
        ):
            frame = read(path)
            for field in ("reviewed", "rights_confirmed"):
                # --reviewed attests to the downloaded sources only. Never override an explicit refusal.
                if field not in frame and downloaded and (reviewed or technical_only):
                    frame[field] = "true"
                if field not in frame or not frame[field].str.lower().eq("true").all():
                    raise ValueError(
                        f"{path.name} · vérification manquante pour {field}"
                    )
            if prefix == "mosl" and (
                "arabic_label" not in frame
                or not frame.arabic_label.str.strip().ne("").all()
            ):
                raise ValueError("Les signes à traduire exigent une référence arabe.")
            source = stage / path.name
            frame.to_csv(source, index=False)
            name = prefix + "_" + digest(source)[:16]
            names.append(name)
            if not technical_only and (output / (name + ".csv")).is_file():
                continue
            options = {"raw": raw, "limit": 50} if processor is build else {}
            try:
                result = processor(source, name, output=stage, **options)
            except ValueError:
                for issue in stage.glob("*_issues.csv"):
                    issue.replace(output / issue.name)
                raise
            print(name, result.groupby("split").size().to_dict(), flush=True)
            # Publish the CSV last so an interrupted preparation can be retried.
            for file in sorted(
                stage.glob(name + "*"), key=lambda p: p.name == name + ".csv"
            ):
                file.replace(output / file.name)
    return names


def training_plan(visual, parallel):
    return [("cnn_lstm", visual, 4)] + [
        (language, parallel, 32) for language in LANGUAGES
    ]


def train(visual, parallel, output=MANIFESTS, runs=RUNS):
    for kind, dataset, batch in training_plan(visual, parallel):
        checksum = digest(output / (dataset + ".csv"))
        run = f"live_{kind}_{checksum[:16]}"
        folder = runs / run
        complete = folder / "complete.json"
        if complete.is_file():
            info = json.loads(complete.read_text(encoding="utf8"))
            filename = (
                f"arabic_to_{kind}.keras" if kind in LANGUAGES else "recognition.keras"
            )
            if (
                info["run"] != run
                or info["sha256"] != checksum
                or info["kind"] != kind
                or info["file"] != filename
                or digest(folder / filename) != info["checksum"]
                or (
                    kind in LANGUAGES
                    and any(
                        digest(folder / (lang + ".model")) != info["vocabularies"][lang]
                        for lang in ("arabic", kind)
                    )
                )
            ):
                raise ValueError(
                    f"Artefact invalide dans {folder}. Vérifiez cette expérience."
                )
            print(run, "déjà terminé", flush=True)
            continue
        print("Entraînement", run, flush=True)
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "ai.training.run",
                run,
                dataset,
                kind,
                "--batch",
                str(batch),
            ],
            check=True,
        )
    print(
        "Entraînements terminés. La page charge automatiquement les modèles compatibles."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train"))
    parser.add_argument(
        "--reviewed",
        action="store_true",
        help="Confirmer les droits et les annotations des deux sources téléchargées.",
    )
    args = parser.parse_args()
    try:
        if args.stage == "prepare":
            prepare_sources(RAW)
        else:
            paths, _ = sources(RAW)
            marker = RAW / "live-sources" / "prepare-complete.json"
            if not marker.is_file() or json.loads(marker.read_text()) != {str(p.relative_to(RAW)): digest(p) for p in paths}:
                raise ValueError("Exécutez d’abord pipeline.cmd prepare (sources modifiées ou non validées).")
            subprocess.run([sys.executable, "-m", "ai.training.device"], check=True)
            train(*manifests(RAW, MANIFESTS, args.reviewed))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Pipeline interrompu · {exc}\n")


if __name__ == "__main__":
    main()
