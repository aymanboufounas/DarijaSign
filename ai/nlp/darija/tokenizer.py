"""Joint SentencePiece vocabulary for English and both Darija scripts.

One vocabulary is shared by the encoder and the decoder, so the embedding matrix
can be shared and tied to the output layer. Latin-script Darija (Arabizi) shares
many sub-words with English (``l``, ``ma``, ``bzzaf``), and the Arabic script gets its
own sub-words. Two user symbols tell the model which script to write:

    <2arab> how are you?   →   كيداير؟
    <2latn> how are you?   →   kidayr?

This is the "target language token" technique of multilingual neural translation
(Johnson et al., 2017): one model, two outputs.
"""

import io
from pathlib import Path

import sentencepiece as spm

PAD, UNK, BOS, EOS = 0, 1, 2, 3
TAGS = {"arab": "<2arab>", "latn": "<2latn>"}


def train(texts, path, vocab_size=8000, seed=42):
    """Train a unigram SentencePiece model on training texts only and save it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(texts),
        model_writer=model,
        model_type="unigram",
        vocab_size=vocab_size,
        character_coverage=1.0,
        pad_id=PAD, unk_id=UNK, bos_id=BOS, eos_id=EOS,
        user_defined_symbols=list(TAGS.values()),
        normalization_rule_name="identity",
        split_digits=False,
        hard_vocab_limit=False,
        num_threads=4,
        minloglevel=2,
    )
    path.write_bytes(model.getvalue())
    return load(path)


def load(path):
    return spm.SentencePieceProcessor(model_file=str(path))


def encode_source(sp, text, script, max_len):
    """``<2script>`` + English sub-words + end of sentence; None if too long."""
    ids = [sp.piece_to_id(TAGS[script])] + sp.encode(text) + [EOS]
    return ids if len(ids) <= max_len else None


def encode_target(sp, text, max_len):
    """Begin + Darija sub-words + end; None if too long."""
    ids = [BOS] + sp.encode(text) + [EOS]
    return ids if len(ids) <= max_len + 1 else None


def decode(sp, ids):
    ids = [int(i) for i in ids]
    if EOS in ids:
        ids = ids[: ids.index(EOS)]
    return sp.decode([i for i in ids if i not in (PAD, BOS)])
