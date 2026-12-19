"""One local, recoverable training process per run. No network calls."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from sklearn.utils.class_weight import compute_class_weight

from ai.nlp.translation import LANGUAGES, aligned, pairs, seq2seq, vocabulary
from ai.preprocessing.corpus import MANIFESTS, RAW
from ai.recognition.networks import VISUAL, encode
from ai.training.device import configure
from models.training import label_catalog, manifest, split_protocol, verify_sources, video_path
from scripts.prepare_dataset import digest
from scripts.pretrained import WEIGHTS as TRANSFER_WEIGHTS, verify as verify_backbone
from settings import ROOT
from vision.acquisition import clip
from vision.preprocessing import augment

RUNS = ROOT / "artifacts/models/studio"
KINDS = (*VISUAL, *LANGUAGES)
NAME = r"[A-Za-z0-9_-]{1,64}"


def visual_data(rows, kind, labels, batch, training):
    import tensorflow as tf

    rows = list(rows.itertuples(index=False))
    rng = np.random.default_rng(42)

    def sample(row, randomize):
        items = clip(video_path(row.video_path, RAW), 256, 12)
        if randomize:
            items = augment(items, int(rng.integers(2**31)))
        return encode(items, kind), np.int32(labels[row.sign_id])

    def generate():
        for i in rng.permutation(len(rows)) if training else range(len(rows)):
            yield sample(rows[i], training)

    example, _ = sample(rows[0], False)
    signature = {k: tf.TensorSpec(v.shape, tf.float32) for k, v in example.items()}
    data = tf.data.Dataset.from_generator(
        generate, output_signature=(signature, tf.TensorSpec((), tf.int32))
    )
    return (
        data.apply(tf.data.experimental.assert_cardinality(len(rows)))
        .batch(batch)
        .prefetch(1)
    )


def train(
    run, dataset, kind, epochs=30, batch=4, rate=0.001, optimizer="adam", encoder="bi",
    backbone_weights=None,
):
    if not all(re.fullmatch(NAME, x) for x in (run, dataset)) or kind not in KINDS:
        raise ValueError("Paramètres invalides")
    path = MANIFESTS / (dataset + ".csv")
    if not path.is_file():
        raise ValueError("Manifeste absent")
    if kind == "cnn_lstm_transfer":
        backbone_weights = Path(backbone_weights or TRANSFER_WEIGHTS)
        backbone_checksum = verify_backbone(backbone_weights)
    elif backbone_weights:
        raise ValueError("Poids de backbone réservés à cnn_lstm_transfer")
    configure()
    import keras
    import tensorflow as tf

    from ai.recognition.networks import network

    folder = RUNS / run
    folder.mkdir(exist_ok=True, parents=True)
    filename = f"arabic_to_{kind}.keras" if kind in LANGUAGES else "recognition.keras"
    meta = {
        "run": run,
        "kind": kind,
        "dataset": dataset,
        "sha256": digest(path),
        "file": filename,
        "batch": batch,
        "rate": rate,
        "epochs": epochs,
        "optimizer": optimizer,
        "encoder": encoder,
    }
    if kind == "cnn_lstm_transfer":
        meta["backbone_sha256"] = backbone_checksum
    spec = folder / "spec.json"
    if (folder / "complete.json").exists() or (
        spec.exists() and json.loads(spec.read_text()) != meta
    ):
        raise ValueError("Ce nom est déjà utilisé pour une autre expérience")
    spec.write_text(json.dumps(meta))
    weights = None
    if kind in VISUAL:
        table = manifest(path)
        if table.dataset_source.str.contains("synthetic-test").any():
            raise ValueError("Données réelles requises")
        meta["dataset_sources"] = sorted(table.dataset_source.unique().tolist())
        if "ASL-Citizen" in meta["dataset_sources"]:
            if meta["dataset_sources"] != ["ASL-Citizen"]:
                raise ValueError("ASL Citizen ne peut pas être mélangé aux corpus arabes")
            meta["source_language"] = "english"
        meta["split_protocol"] = split_protocol(table)
        if meta["split_protocol"] == "video_stratified":
            print("Évaluation par vidéo · indépendance des signataires inconnue", flush=True)
        verify_sources(table, RAW)
        meta["classes"] = label_catalog(table)
        labels = {row["sign_id"]: i for i, row in enumerate(meta["classes"])}
        y = table[table.split == "train"].sign_id.map(labels).to_numpy()
        weights = dict(
            enumerate(
                compute_class_weight("balanced", classes=np.arange(len(labels)), y=y)
            )
        )
        model = network(kind, len(labels), backbone_weights=backbone_weights)
        training, validation = [
            visual_data(table[table.split == s], kind, labels, batch, s == "train")
            for s in ["train", "val"]
        ]
        loss = keras.losses.SparseCategoricalCrossentropy()
    else:
        table = aligned(path, kind)
        rows = table[table.split == "train"]
        src, dst = [
            vocabulary(rows[key], folder / (key + ".model")) for key in ("arabic", kind)
        ]
        model = seq2seq(len(src), len(dst), encoder == "bi")

        def dataset_for(rows, shuffle):
            ds = tf.data.Dataset.from_tensor_slices(pairs(rows, src, dst, kind))
            if shuffle:
                ds = ds.shuffle(min(4096, len(rows)), seed=42)
            return ds.batch(batch).prefetch(1)

        training = dataset_for(rows, True)
        validation = dataset_for(table[table.split == "val"], False)
        loss = keras.losses.SparseCategoricalCrossentropy(
            from_logits=True, ignore_class=0
        )
    optim = {"adam": keras.optimizers.Adam, "adamw": keras.optimizers.AdamW}[optimizer]
    model.compile(
        optimizer=optim(learning_rate=rate, clipnorm=1.0),
        loss=loss,
        metrics=["accuracy"] if kind in VISUAL else [],
    )
    cb = keras.callbacks
    progress = folder / "progress.json"
    previous = json.loads(progress.read_text()) if progress.exists() else []
    best = min((x["val_loss"] for x in previous), default=None)

    def update(epoch, logs):
        if not all(np.isfinite(v) for v in logs.values()):
            raise ValueError("Métrique non finie")
        previous[:] = [x for x in previous if x["epoch"] <= epoch]
        previous.append(dict(epoch=epoch + 1, **{k: float(v) for k, v in logs.items()}))
        temp = folder / "progress.tmp"
        temp.write_text(json.dumps(previous))
        temp.replace(progress)

    model.fit(
        training,
        validation_data=validation,
        epochs=epochs,
        class_weight=weights,
        callbacks=[
            cb.ModelCheckpoint(
                str(folder / filename),
                save_best_only=True,
                initial_value_threshold=best,
            ),
            cb.ReduceLROnPlateau(patience=3),
            cb.EarlyStopping(patience=7),
            cb.TensorBoard(log_dir=str(folder / "logs")),
            cb.LambdaCallback(on_epoch_end=update),
            cb.BackupAndRestore(str(folder / "backup"), double_checkpoint=True),
        ],
    )
    best_model = keras.models.load_model(folder / filename, compile=False)
    if kind == "cnn_lstm_transfer":
        from ai.recognition.calibration import validation_threshold

        validation_labels = table[table.split == "val"].sign_id.map(labels).to_numpy()
        probabilities = best_model.predict(validation, verbose=0)
        calibration = validation_threshold(probabilities, validation_labels)
        meta["confidence_threshold"] = calibration["threshold"]
        meta["validation_calibration"] = calibration
        print("Calibration sur validation uniquement :", calibration, flush=True)
    meta["checksum"] = digest(folder / filename)
    if kind in LANGUAGES:
        meta["vocabularies"] = {
            lang: digest(folder / (lang + ".model")) for lang in ("arabic", kind)
        }
    completed = folder / "complete.tmp"
    completed.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf8")
    completed.replace(folder / "complete.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("dataset")
    p.add_argument("kind", choices=KINDS)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--rate", type=float, default=0.001)
    p.add_argument("--optimizer", choices=["adam", "adamw"], default="adam")
    p.add_argument("--encoder", choices=["uni", "bi"], default="bi")
    p.add_argument("--backbone-weights", type=Path)
    train(**vars(p.parse_args()))
