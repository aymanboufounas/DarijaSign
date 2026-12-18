"""Local Arabic to text translation. Gloss strings are never passed as Arabic."""

import io
import re
import unicodedata
from pathlib import Path

import numpy as np
import sentencepiece as sp

from ai.preprocessing.corpus import read

LANGUAGES = ("darija", "french", "english")
LENGTH = 48
PAD, UNKNOWN, START, END = range(4)


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub("[ـً-ٰٟ]", "", text).translate(str.maketrans("أإآٱ", "اااا"))
    return " ".join(text.split())


def aligned(path, target):
    if target not in LANGUAGES:
        raise ValueError("Langue inconnue")
    table = read(path)
    columns = {"arabic", target, "split", "source", "reviewed", "rights_confirmed"}
    if not columns.issubset(table):
        raise ValueError("Champs requis : " + ", ".join(sorted(columns)))
    for k in ("reviewed", "rights_confirmed"):
        if not table[k].str.lower().eq("true").all():
            raise ValueError("Vérification manquante")
    for name in ["arabic", target, "source"]:
        table[name] = table[name].map(normalize)
        if table[name].eq("").any():
            raise ValueError("Champ vide : " + name)
    if not table.arabic.str.contains("[ء-ي]").all():
        raise ValueError("Texte arabe requis")
    if set(table.split) != {"train", "val", "test"}:
        raise ValueError("Partitions train, val, test requises")
    for name in ["arabic", "group_id"]:
        if name in table and table.groupby(name).split.nunique().max() > 1:
            raise ValueError("Fuite entre partitions : " + name)
    return table.drop_duplicates(["arabic", target])


def vocabulary(texts, path):
    buf = io.BytesIO()
    sp.SentencePieceTrainer.train(
        sentence_iterator=iter(texts),
        model_writer=buf,
        model_type="bpe",
        vocab_size=4096,
        character_coverage=1.0,
        hard_vocab_limit=False,
        shuffle_input_sentence=False,
        num_threads=1,
        minloglevel=2,
        pad_id=PAD,
        unk_id=UNKNOWN,
        bos_id=START,
        eos_id=END,
    )
    Path(path).write_bytes(buf.getvalue())
    return sp.SentencePieceProcessor(model_proto=buf.getvalue())


def vector(tokens, length=LENGTH):
    if len(tokens) > length:
        raise ValueError("Séquence trop longue pour ce modèle")
    return np.pad(np.array(tokens, dtype="int32"), (0, length - len(tokens)))


def pairs(rows, src, dst, target):
    # Never truncate one side of a pair or let a long sentence abort a whole run.
    encoded = [
        (src.encode(x), dst.encode(y)) for x, y in zip(rows.arabic, rows[target])
    ]
    kept = [(x, y) for x, y in encoded if max(len(x), len(y)) < LENGTH]
    if not kept:
        raise ValueError("Aucune paire compatible avec la longueur du modèle")
    if len(kept) != len(encoded):
        print(
            target, len(encoded) - len(kept), "paires trop longues écartées", flush=True
        )
    source = np.stack([vector(x + [END]) for x, _ in kept])
    text = np.stack([vector([START] + y + [END], LENGTH + 1) for _, y in kept])
    return {"source": source, "decoder": text[:, :-1]}, text[:, 1:]


def seq2seq(n_source, n_target, bidirectional=True):
    from keras import Model, ops
    from keras import layers as L

    src = L.Input((None,), dtype="int32", name="source")
    dec = L.Input((None,), dtype="int32", name="decoder")
    x = L.Embedding(n_source, 128, mask_zero=True)(src)
    if bidirectional:
        memory, hf, cf, hb, cb = L.Bidirectional(
            L.LSTM(96, return_sequences=True, return_state=True)
        )(x)
        h, c = L.Concatenate()([hf, hb]), L.Concatenate()([cf, cb])
    else:
        memory, h, c = L.LSTM(192, return_sequences=True, return_state=True)(x)
    y = L.Embedding(n_target, 128, mask_zero=True)(dec)
    query = L.LSTM(192, return_sequences=True)(y, initial_state=[h, c])
    # Explicit key mask also works with unequal decoder and source lengths.
    mask = ops.expand_dims(ops.not_equal(src, PAD), axis=1)
    context = L.MultiHeadAttention(num_heads=2, key_dim=64)(
        query, memory, attention_mask=mask
    )
    output = L.Dropout(0.25)(L.Concatenate()([query, context]))
    logits = L.Dense(n_target, dtype="float32")(output)
    return Model({"source": src, "decoder": dec}, logits)


def translate(model, src, dst, text):
    ids = src.encode(normalize(text))
    if not ids or len(ids) >= LENGTH or UNKNOWN in ids:
        return None
    source = vector(ids + [END])[None, :]
    decoded = [START]
    for _ in range(LENGTH):
        result = model(
            {"source": source, "decoder": np.array([decoded], dtype="int32")},
            training=False,
        )
        token = int(np.argmax(result[0, -1]))
        if token == END:
            return dst.decode(decoded[1:]).strip() or None
        if token in (PAD, UNKNOWN, START):
            break
        decoded.append(token)
    return None
