import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight

from models import classical, cnn_bilstm, motion_gru
from scripts.prepare_dataset import LABELS, digest
from vision.acquisition import clip
from vision.features import encode_clip, FEATURE_DIM
from vision.preprocessing import augment

CLASSICAL = {"svm", "knn", "forest"}
KINDS = sorted(CLASSICAL | {"cnn_bilstm", "cnn", "motion_gru"})


def split_protocol(table):
    """Describe the available identity evidence without inventing signers."""
    if table.empty:
        raise ValueError("Corpus vidéo vide")
    unknown = table.signer_id.eq("")
    if unknown.all():
        return "video_stratified"
    if unknown.any():
        raise ValueError("Identifiants de signataires partiellement manquants")
    return "signer_independent"


def manifest(path):
    table = pd.read_csv(path, keep_default_na=False, dtype=str)
    required = {*LABELS, "video_path", "split", "signer_id", "sha256"}
    if not required.issubset(table):
        raise ValueError(f"Colonnes manquantes : {sorted(required - set(table))}")
    if table.sha256.eq("").any() or table.sha256.duplicated().any():
        raise ValueError("SHA-256 manquant ou vidéo dupliquée dans le manifeste.")
    signers = table.loc[table.signer_id.ne("")]
    if signers.groupby("signer_id").split.nunique().gt(1).any():
        raise ValueError("Un signataire figure dans plusieurs partitions.")
    if set(table.split) != {"train", "val", "test"}:
        raise ValueError("Partitions train, val et test requises.")
    for _, partition in table.groupby("split"):
        if set(partition.sign_id) != set(table.sign_id):
            raise ValueError("Chaque partition doit contenir toutes les classes.")
    return table


def dataset_fingerprint(table):
    fields = ["sha256", "sign_id", "split", "signer_id", "video_path"]
    canonical = table[fields].sort_values("sha256").to_json(orient="records", force_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def label_catalog(table):
    catalog = []
    for sign, rows in table.groupby("sign_id", sort=True):
        entry = {"sign_id": sign}
        for label in LABELS[1:]:
            values = rows[label].loc[rows[label].ne("")].unique()
            if len(values) > 1:
                raise ValueError(f"Traductions en conflit pour {sign}.")
            entry[label] = values[0] if len(values) else ""
        catalog.append(entry)
    if len(catalog) < 2:
        raise ValueError("Deux classes minimum.")
    return catalog


def video_path(path, root):
    path = (root / path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Vidéo hors de la racine du jeu de données.")
    return path


def verify_sources(table, root):
    for row in table.itertuples(index=False):
        if digest(video_path(row.video_path, root)) != row.sha256:
            raise ValueError(f"Vidéo modifiée depuis la préparation du manifeste : {row.video_path}")


def example(path, root, config, kind, seed=None):
    items = clip(video_path(path, root), config["image_size"], config["max_video_seconds"])
    if seed is not None:
        items = augment(items, seed)
    return encode_clip(items, config, kind)


def scores(model, batch, kind):
    if kind in CLASSICAL:
        return model.predict_proba(batch)
    return model(batch, training=False).numpy()


def train(table, root, output, version, kind, config, *, smoke=False):
    root, output = Path(root).resolve(), Path(output)
    destination = output / version
    if destination.exists():
        raise FileExistsError(destination)
    output.mkdir(parents=True, exist_ok=True)
    verify_sources(table[table.split != "test"], root)
    catalog = label_catalog(table)
    indices = {entry["sign_id"]: i for i, entry in enumerate(catalog)}
    train_rows = table[table.split == "train"]
    val_rows = table[table.split == "val"]
    train_y, val_y = [rows.sign_id.map(indices).to_numpy(dtype=np.int32) for rows in (train_rows, val_rows)]
    if kind in CLASSICAL and kind == "svm" and np.bincount(train_y).min() < 2:
        raise ValueError("Le SVM probabiliste exige au moins deux exemples d’entraînement par classe.")
    with TemporaryDirectory(dir=output) as staging:
        stage = Path(staging) / version
        stage.mkdir()
        history = {}
        if kind in CLASSICAL:
            x = np.stack([example(path, root, config, kind) for path in train_rows.video_path])
            augmented = np.stack([example(path, root, config, kind, config["seed"] + i)
                                  for i, path in enumerate(train_rows.video_path)])
            model = classical.build(kind, config["seed"], 2 * len(x))
            model.fit(np.concatenate([x, augmented]), np.tile(train_y, 2))
            model_file = "model.joblib"
            joblib.dump(model, stage / model_file)
        else:
            import tensorflow as tf
            from keras import callbacks, losses, optimizers, utils
            from keras.models import load_model

            utils.set_random_seed(config["seed"])
            tf.config.experimental.enable_op_determinism()
            gpus = tf.config.list_physical_devices("GPU")
            for gpu in gpus:
                try:
                    tf.config.experimental.set_memory_growth(gpu, True)
                except RuntimeError:
                    pass
            print("TensorFlow GPU:", gpus or "CPU")
            shape = ((config["sequence_length"], FEATURE_DIM) if kind == "motion_gru" else
                     (config["sequence_length"], config["image_size"], config["image_size"], 3))

            def dataset(rows, y, training):
                paths = rows.video_path.tolist()
                rng = np.random.default_rng(config["seed"])

                def generate():
                    order = rng.permutation(len(y)) if training else np.arange(len(y))
                    for i in order:
                        seed = int(rng.integers(0, 2**31)) if training else None
                        yield example(paths[i], root, config, kind, seed), y[i]

                ds = tf.data.Dataset.from_generator(generate, output_signature=(
                    tf.TensorSpec(shape, tf.float32), tf.TensorSpec((), tf.int32)))
                ds = ds.apply(tf.data.experimental.assert_cardinality(len(y)))
                options = tf.data.Options()
                options.threading.private_threadpool_size = 2
                return ds.with_options(options).batch(config["batch_size"]).prefetch(1)

            model = motion_gru.build(config, len(catalog)) if kind == "motion_gru" else cnn_bilstm.build(
                config, len(catalog), temporal=kind == "cnn_bilstm")
            model.compile(optimizer=optimizers.Adam(config["learning_rate"]),
                          loss=losses.SparseCategoricalCrossentropy(), metrics=["accuracy"])
            weights = compute_class_weight("balanced", classes=np.arange(len(catalog)), y=train_y)
            model_file = "model.keras"
            history = model.fit(dataset(train_rows, train_y, True), validation_data=dataset(val_rows, val_y, False),
                                epochs=config["max_epochs"], class_weight=dict(enumerate(weights)),
                                callbacks=[
                                    callbacks.EarlyStopping(patience=config["patience"], monitor="val_loss"),
                                    callbacks.ReduceLROnPlateau(patience=max(1, config["patience"] // 3)),
                                    callbacks.ModelCheckpoint(stage / model_file, save_best_only=True),
                                ]).history
            model = load_model(stage / model_file)
        validation = [scores(model, example(path, root, config, kind)[None], kind)[0]
                      for path in val_rows.video_path]
        metrics = {"macro_f1": f1_score(val_y, np.asarray(validation).argmax(1), average="macro", zero_division=0)}
        info = {"version": version, "kind": kind, "classes": catalog, "config": config,
                "file": model_file, "validation": metrics, "history": history, "smoke": smoke,
                "dataset_fingerprint": dataset_fingerprint(table),
                "dataset_sources": sorted(set(table.dataset_source)) if "dataset_source" in table else []}
        (stage / "metadata.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        stage.rename(destination)
    return info


def load_artifact(directory, metadata):
    path = directory / metadata["file"]
    if metadata["kind"] in CLASSICAL:
        return joblib.load(path)
    from keras.models import load_model

    return load_model(path, compile=False)
