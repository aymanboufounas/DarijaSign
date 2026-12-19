"""Greedy and beam-search decoding for the scratch Transformer.

The encoder runs once per sentence; the decoder is called once per generated
sub-word on the whole prefix (no key/value cache: sentences are short).

Beam search keeps the K best partial translations. Scores are length-normalised
with the GNMT penalty lp(Y) = ((5 + |Y|) / 6)^α so that short outputs are not
favoured unfairly.
"""

import numpy as np
from keras import ops

from ai.nlp.darija.tokenizer import BOS, EOS, PAD, decode, encode_source


def _batch(sp, texts, script, max_len):
    rows = []
    for t in texts:
        ids = encode_source(sp, t, script, 10 ** 6)
        # Too long for the model: keep the first sub-words and close the sentence.
        rows.append(ids if len(ids) <= max_len else ids[: max_len - 1] + [EOS])
    width = max(len(r) for r in rows)
    return np.array([r + [PAD] * (width - len(r)) for r in rows], dtype="int32")


def _log_softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def greedy(model, sp, texts, script, max_len=64):
    source = _batch(sp, texts, script, max_len)
    memory, mask = model.encode(source)
    out = np.full((len(texts), 1), BOS, dtype="int32")
    done = np.zeros(len(texts), bool)
    for _ in range(max_len):
        logits = ops.convert_to_numpy(model.decode(out, memory, mask))[:, -1]
        logits[:, PAD] = -np.inf
        nxt = logits.argmax(-1).astype("int32")
        nxt[done] = PAD
        out = np.concatenate([out, nxt[:, None]], axis=1)
        done |= nxt == EOS
        if done.all():
            break
    return [decode(sp, row[1:]) for row in out]


def beam(model, sp, texts, script, beam_size=4, alpha=0.6, max_len=64):
    """Batched beam search; returns the best translation of each text."""
    source = _batch(sp, texts, script, max_len)
    n, k = len(texts), beam_size
    memory, mask = model.encode(source)
    memory = ops.repeat(memory, k, axis=0)
    mask = ops.repeat(mask, k, axis=0)
    seqs = np.full((n * k, 1), BOS, dtype="int32")
    scores = np.tile(np.array([0.0] + [-np.inf] * (k - 1)), n)  # only the first beam is alive at start
    finished = [[] for _ in range(n)]
    alive = np.ones(n * k, bool)
    for step in range(1, max_len + 1):
        logp = _log_softmax(ops.convert_to_numpy(model.decode(seqs, memory, mask))[:, -1].astype("float64"))
        logp[:, PAD] = -np.inf
        logp[~alive] = -np.inf
        vocab = logp.shape[-1]
        total = (scores[:, None] + logp).reshape(n, k * vocab)
        best = np.argsort(-total, axis=1)[:, : 2 * k]
        new_seqs, new_scores = [], []
        for i in range(n):
            kept = 0
            for flat in best[i]:
                score = total[i, flat]
                if not np.isfinite(score):
                    break
                b, token = divmod(int(flat), vocab)
                seq = np.append(seqs[i * k + b], token)
                if token == EOS:
                    finished[i].append((score / (((5 + step) / 6) ** alpha), seq))
                    continue
                new_seqs.append(seq)
                new_scores.append(score)
                kept += 1
                if kept == k:
                    break
            while kept < k:  # pad dead beams
                new_seqs.append(np.append(seqs[i * k], PAD))
                new_scores.append(-np.inf)
                kept += 1
        seqs = np.stack(new_seqs).astype("int32")
        scores = np.array(new_scores)
        alive = np.isfinite(scores)
        # Stop when every sentence has k finished hypotheses better than any live one.
        if all(len(f) >= k for f in finished) or not alive.any():
            break
    results = []
    for i in range(n):
        pool = finished[i] or [(scores[i * k] / (((5 + max_len) / 6) ** alpha), seqs[i * k])]
        _, seq = max(pool, key=lambda x: x[0])
        results.append(decode(sp, seq[1:]))
    return results
