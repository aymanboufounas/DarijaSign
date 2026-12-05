import json
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
                             classification_report, f1_score, precision_score, recall_score)

from models.training import dataset_fingerprint, example, load_artifact, scores, verify_sources


def summary(y, probabilities, labels):
    prediction = probabilities.argmax(1)
    ranking = np.argsort(-probabilities, axis=1, kind="stable")[:, :min(3, len(labels))]
    return {"accuracy": accuracy_score(y, prediction),
            "balanced_accuracy": balanced_accuracy_score(y, prediction),
            "precision_macro": precision_score(y, prediction, average="macro", zero_division=0),
            "recall_macro": recall_score(y, prediction, average="macro", zero_division=0),
            "f1_macro": f1_score(y, prediction, average="macro", zero_division=0),
            "top_3_accuracy": float((ranking == y[:, None]).any(1).mean()),
            "top_k": min(3, len(labels))}


def evaluate(table, root, directory, output):
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("dataset_fingerprint") != dataset_fingerprint(table):
        raise ValueError("Le manifeste diffère de celui utilisé pour l’entraînement.")
    model = load_artifact(directory, metadata)
    config, kind = metadata["config"], metadata["kind"]
    classes = [entry["sign_id"] for entry in metadata["classes"]]
    if set(classes) != set(table.sign_id):
        raise ValueError("Classes du modèle différentes de celles du manifeste.")
    test = table[table.split == "test"].reset_index(drop=True)
    verify_sources(test, root.resolve())
    output.mkdir(parents=True, exist_ok=True)
    result, latency, inference = [], [], []
    for path in test.video_path:
        start = perf_counter()
        value = example(path, root.resolve(), config, kind)
        prepared = perf_counter()
        result.append(scores(model, value[None], kind)[0])
        end = perf_counter()
        inference.append((end - prepared) * 1000)
        latency.append((end - start) * 1000)
    result = np.stack(result)
    y = test.sign_id.map({label: i for i, label in enumerate(classes)}).to_numpy()
    prediction = result.argmax(1)
    report = classification_report(y, prediction, labels=list(range(len(classes))), target_names=classes,
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(output / "classification.csv")
    details = test[["video_path", "signer_id", "sign_id"]].copy()
    details["prediction"] = [classes[i] for i in prediction]
    details["confidence"] = result.max(1)
    details["latency_ms"] = latency
    details["inference_ms"] = inference
    details.to_csv(output / "predictions.csv", index=False)
    metrics = summary(y, result, classes) | {
        "kind": kind, "version": metadata["version"], "validation": metadata["validation"],
        "smoke": metadata["smoke"], "samples": len(y), "latency_ms": float(np.mean(latency)),
        "inference_ms": float(np.mean(inference)),
        "sampled_frames_per_second": config["sequence_length"] * 1000 / np.mean(latency),
        "per_class_f1": {label: report[label]["f1-score"] for label in classes},
    }
    groups = []
    for field in ("signer_id", "condition"):
        if field not in test:
            continue
        for value, group in test.loc[test[field].ne("")].groupby(field):
            idx = group.index.to_numpy()
            group_prediction = result[idx].argmax(1)
            groups.append(dict(attribute=field, value=value, samples=len(idx),
                               accuracy=accuracy_score(y[idx], group_prediction),
                               f1_macro=f1_score(y[idx], group_prediction, average="macro", zero_division=0)))
    pd.DataFrame(groups, columns=["attribute", "value", "samples", "accuracy", "f1_macro"]).to_csv(
        output / "robustness.csv", index=False)
    metrics["robustness"] = groups
    (output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame([{key: value for key, value in metrics.items() if not isinstance(value, (dict, list))}]).to_csv(
        output / "metrics.csv", index=False)
    fig, ax = plt.subplots(figsize=(max(6, len(classes) * .40), max(5, len(classes) * .36)))
    matrix = ConfusionMatrixDisplay.from_predictions(y, prediction, labels=list(range(len(classes))),
                                                      display_labels=classes, ax=ax, xticks_rotation=45,
                                                      include_values=len(classes) <= 25, colorbar=False)
    pd.DataFrame(matrix.confusion_matrix, index=classes, columns=classes).to_csv(output / "confusion.csv")
    fig.tight_layout()
    fig.savefig(output / "confusion.png")
    plt.close(fig)
    if metadata["history"]:
        curves = pd.DataFrame(metadata["history"])
        curves.index += 1
        curves.to_csv(output / "curves.csv", index_label="epoch")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, columns in zip(axes, [("loss", "val_loss"), ("accuracy", "val_accuracy")]):
            curves[list(columns)].plot(ax=ax, xlabel="Époque")
        fig.tight_layout()
        fig.savefig(output / "curves.png")
        plt.close(fig)
    return metrics
