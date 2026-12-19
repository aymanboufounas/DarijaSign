"""Train the from-scratch Transformer on the prepared corpus.

    python -m ai.nlp.darija.scratch --epochs 40

Each training pair gives two examples, one per target script:
    <2arab> english → darija in Arabic letters
    <2latn> english → darija in Latin letters

Batches group sentences of similar length (bucketing) to waste less padding.
On TensorFlow the run uses the RTX 4060 in mixed_float16 through
ai.training.device.configure(), which refuses to fall back to the CPU.

Output: artifacts/models/darija/scratch/<run>/
    model.keras, spm.model, config.json, history.csv, complete.json
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from ai.nlp.darija import corpus
from ai.nlp.darija import tokenizer as tok
from ai.nlp.darija.sources import ROOT

MODELS = ROOT / "artifacts" / "models" / "darija"
BUCKETS = (12, 16, 24, 32, 48, 64)


def examples(data, sp, max_len):
    src, tgt, dropped = [], [], 0
    for row in data.itertuples(index=False):
        for script in ("arab", "latn"):
            text = getattr(row, script)
            if not text:
                continue
            s = tok.encode_source(sp, row.en, script, max_len)
            t = tok.encode_target(sp, text, max_len)
            if s is None or t is None:
                dropped += 1
                continue
            src.append(s)
            tgt.append(t)
    return src, tgt, dropped


def _bucket(length):
    return next(b for b in BUCKETS if length <= b)


def make_dataset(src, tgt, batch, shuffle, seed=42):
    import keras

    class Buckets(keras.utils.PyDataset):
        """Batches of similar length, padded to a fixed bucket width."""

        def __init__(self):
            super().__init__()
            self.rng = np.random.default_rng(seed)
            groups = {}
            for i, (s, t) in enumerate(zip(src, tgt)):
                # Decoder input and output have one fewer token than the
                # BOS..EOS sequence; a 65-token target needs a 64-wide bucket.
                groups.setdefault((_bucket(len(s)), _bucket(len(t) - 1)), []).append(i)
            self.groups = groups
            self.on_epoch_end()

        def on_epoch_end(self):
            self.batches = []
            for key, idx in self.groups.items():
                idx = list(idx)
                if shuffle:
                    self.rng.shuffle(idx)
                self.batches += [(key, idx[i:i + batch]) for i in range(0, len(idx), batch)]
            if shuffle:
                self.rng.shuffle(self.batches)

        def __len__(self):
            return len(self.batches)

        def __getitem__(self, i):
            (ws, wt), idx = self.batches[i]
            s = np.zeros((len(idx), ws), "int32")
            t = np.zeros((len(idx), wt + 1), "int32")
            for j, k in enumerate(idx):
                s[j, : len(src[k])] = src[k]
                t[j, : len(tgt[k])] = tgt[k]
            return {"source": s, "target_in": t[:, :-1]}, t[:, 1:]

    buckets = Buckets()
    if keras.backend.backend() == "tensorflow":
        # Keras infers a fixed sequence width from the first PyDataset batches;
        # later buckets have different widths. Give TensorFlow an explicit
        # variable-width signature instead of silently pinning those lengths.
        import tensorflow as tf

        def generate():
            for i in range(len(buckets)):
                yield buckets[i]
            buckets.on_epoch_end()

        matrix = tf.TensorSpec(shape=(None, None), dtype=tf.int32)
        signature = ({"source": matrix, "target_in": matrix}, matrix)
        ds = tf.data.Dataset.from_generator(generate, output_signature=signature)
        ds = ds.apply(tf.data.experimental.assert_cardinality(len(buckets)))
        options = tf.data.Options()
        options.threading.private_threadpool_size = 1
        return ds.with_options(options)
    return buckets


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train(run=None, epochs=40, batch=64, vocab=8000, d_model=256, heads=4, layers=3, d_ff=1024,
          dropout=0.1, smoothing=0.1, warmup=4000, max_len=64, patience=6, allow_cpu=False,
          data_dir=corpus.OUT, out=MODELS / "scratch", limit=None):
    import keras

    if keras.backend.backend() == "tensorflow" and not allow_cpu:
        from ai.training.device import configure
        configure()  # RTX 4060 + mixed_float16, or stop
    keras.utils.set_random_seed(42)
    from ai.nlp.darija import transformer

    run = run or time.strftime("scratch_%Y%m%d_%H%M%S")
    folder = Path(out) / run
    folder.mkdir(parents=True, exist_ok=True)
    data = corpus.load(data_dir)
    train_rows = data[data.split.eq("train")]
    val_rows = data[data.split.eq("val")]
    if limit:
        train_rows, val_rows = train_rows.head(limit), val_rows.head(max(limit // 8, 8))
    texts = list(train_rows.en) + [t for t in train_rows.arab if t] + [t for t in train_rows.latn if t]
    sp = tok.train(texts, folder / "spm.model", vocab_size=vocab)
    tr_s, tr_t, tr_drop = examples(train_rows, sp, max_len)
    va_s, va_t, va_drop = examples(val_rows, sp, max_len)
    if not tr_s or not va_s:
        raise ValueError("Training and validation need usable examples; rerun darija.cmd prepare.")
    config = dict(run=run, vocab_size=sp.get_piece_size(), d_model=d_model, heads=heads, layers_count=layers,
                  d_ff=d_ff, dropout=dropout, max_len=max(128, max_len + 2), smoothing=smoothing, warmup=warmup,
                  batch=batch, epochs=epochs, train_examples=len(tr_s), val_examples=len(va_s),
                  dropped_too_long=tr_drop + va_drop, corpus_sha256=sha256(Path(data_dir) / "corpus.csv"),
                  backend=keras.backend.backend(), precision=str(keras.mixed_precision.global_policy().name))
    model = transformer.build(config["vocab_size"], d_model=d_model, heads=heads, layers_count=layers,
                              d_ff=d_ff, dropout=dropout, max_len=config["max_len"])
    transformer.compile_model(model, warmup=warmup, smoothing=smoothing)
    config["parameters"] = int(model.count_params())
    (folder / "config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    print(json.dumps(config, indent=2), flush=True)
    callbacks = [
        keras.callbacks.ModelCheckpoint(str(folder / "model.keras"), monitor="val_loss", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        keras.callbacks.CSVLogger(str(folder / "history.csv")),
        keras.callbacks.BackupAndRestore(str(folder / "backup")),
    ]
    if keras.backend.backend() == "tensorflow":
        callbacks.append(keras.callbacks.TensorBoard(str(folder / "logs")))
    model.fit(make_dataset(tr_s, tr_t, batch, True), validation_data=make_dataset(va_s, va_t, batch, False),
              epochs=epochs, callbacks=callbacks, verbose=2)
    if not (folder / "model.keras").is_file():
        model.save(folder / "model.keras")
    (folder / "complete.json").write_text(json.dumps({
        "run": run, "engine": "scratch",
        "model": sha256(folder / "model.keras"), "tokenizer": sha256(folder / "spm.model"),
    }, indent=2), encoding="utf8")
    return folder


def load(folder):
    import keras

    from ai.nlp.darija import transformer  # noqa: F401  (registers the custom objects)

    folder = Path(folder)
    done = json.loads((folder / "complete.json").read_text(encoding="utf8"))
    if sha256(folder / "model.keras") != done["model"] or sha256(folder / "spm.model") != done["tokenizer"]:
        raise ValueError(f"Fichiers modifiés depuis l’entraînement : {folder}")
    model = keras.saving.load_model(folder / "model.keras", compile=False)
    return model, tok.load(folder / "spm.model")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--vocab", type=int, default=8000)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--d-ff", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=4000)
    p.add_argument("--allow-cpu", action="store_true", help="tests only: skip the RTX 4060 check")
    a = p.parse_args()
    if a.allow_cpu and os.environ.get("DARIJA_ALLOW_CPU") != "1":
        p.error("--allow-cpu demande DARIJA_ALLOW_CPU=1 (réservé aux tests)")
    print(train(a.run, a.epochs, a.batch, a.vocab, a.d_model, a.heads, a.layers, a.d_ff, a.dropout,
                warmup=a.warmup, allow_cpu=a.allow_cpu))


if __name__ == "__main__":
    main()
