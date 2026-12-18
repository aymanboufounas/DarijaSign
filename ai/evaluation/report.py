"""Evaluate a frozen run once on the held-out partition, without cloud dependencies."""

import argparse
import json
from time import perf_counter

import numpy as np
import sacrebleu
from sklearn.metrics import classification_report, confusion_matrix

from ai.nlp.translation import LANGUAGES, aligned, translate
from ai.recognition.inference import load, recognize, tokenizers
from ai.training.run import MANIFESTS, RAW, RUNS
from models.training import manifest, split_protocol, verify_sources, video_path
from scripts.prepare_dataset import digest
from vision.acquisition import clip


def evaluate(run):
    meta, model = load(run)
    kind = meta["kind"]
    path = MANIFESTS / (meta["dataset"] + ".csv")
    if digest(path) != meta["sha256"]:
        raise ValueError("Le manifeste a changé")
    times, expected, actual, errors = [], [], [], []
    if kind in LANGUAGES:
        table = aligned(path, kind)
        src, dst = tokenizers(run, kind)
        for row in table[table.split == "test"].to_dict("records"):
            start = perf_counter()
            result = translate(model, src, dst, row["arabic"]) or ""
            times.append((perf_counter() - start) * 1000)
            expected.append(row[kind])
            actual.append(result)
            if result != row[kind]:
                errors.append(
                    {
                        "source": row["arabic"],
                        "reference": row[kind],
                        "hypothesis": result,
                    }
                )
        metrics = {
            "bleu": sacrebleu.corpus_bleu(actual, [expected]).score,
            "chrf": sacrebleu.corpus_chrf(actual, [expected]).score,
            "abstentions": actual.count(""),
        }
        (RUNS / run / "errors.json").write_text(json.dumps(errors, ensure_ascii=False))
    else:
        table = manifest(path)
        test = table[table.split == "test"]
        verify_sources(test, RAW)
        labels = [x["sign_id"] for x in meta["classes"]]
        windows = []
        for row in test.itertuples():
            items = clip(video_path(row.video_path, RAW), 256, 12)
            start = perf_counter()
            result = recognize(items, run, "darija", translate_output=False)
            times.append((perf_counter() - start) * 1000)
            windows.append((items[-1][0] - items[0][0]) * 1000)
            expected.append(row.sign_id)
            actual.append(result.get("sign_id", "__rejected__"))
        report = classification_report(
            expected, actual, labels=labels, output_dict=True, zero_division=0
        )
        labels = labels + ["__rejected__"]
        metrics = {
            "accuracy": float(np.mean(np.equal(expected, actual))),
            "report": report,
            "f1_macro": report["macro avg"]["f1-score"],
            "f1_weighted": report["weighted avg"]["f1-score"],
            "precision": report["macro avg"]["precision"],
            "recall": report["macro avg"]["recall"],
            "matrix": confusion_matrix(expected, actual, labels=labels).tolist(),
            "labels": labels,
            "mean_window_ms": float(np.mean(windows)),
            "signers": test.loc[test.signer_id.ne(""), "signer_id"].nunique(),
            "split_protocol": split_protocol(table),
        }
    metrics.update(
        run=run,
        kind=kind,
        samples=len(actual),
        latency_ms=float(np.mean(times)),
        p95_ms=float(np.percentile(times, 95)),
    )
    (RUNS / run / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    print(evaluate(p.parse_args().run))
