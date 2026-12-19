"""Evaluate the trained English → Darija Transformer on held-out sentences.

Only the held-out test split is scored; it does not choose the model.
"""

import json
import time
from pathlib import Path

import pandas as pd
import sacrebleu

from ai.nlp.darija import corpus
from ai.nlp.darija import normalize as nz
from ai.nlp.darija.sources import ROOT

METRICS = ROOT / "artifacts" / "metrics" / "darija"


def references(data, script):
    """English sentence → list of references in one script (multi-reference)."""
    data = data[data[script].ne("")]
    groups = data.groupby(data.en.map(nz.key_english), sort=True)
    sources = [g.en.iloc[0] for _, g in groups]
    refs = [list(dict.fromkeys(g[script])) for _, g in groups]
    return sources, refs


def score(hyps, refs, script):
    width = max(len(r) for r in refs)
    streams = [[r[i] if i < len(r) else r[0] for r in refs] for i in range(width)]
    fold = nz.FOLD[script]
    folded = [[fold(x) for x in s] for s in streams]
    hyp_f = [fold(h) for h in hyps]
    out = {}
    for name, h, s in (("raw", hyps, streams), ("folded", hyp_f, folded)):
        out[name] = {
            "bleu": round(sacrebleu.corpus_bleu(h, s).score, 2),
            "chrf": round(sacrebleu.corpus_chrf(h, s).score, 2),
            "chrf++": round(sacrebleu.corpus_chrf(h, s, word_order=2).score, 2),
        }
    out["sentences"] = len(hyps)
    out["empty_outputs"] = sum(not h.strip() for h in hyps)
    return out


def length_bins(sources, hyps, refs, script):
    rows = []
    fold = nz.FOLD[script]
    for lo, hi in ((1, 3), (4, 6), (7, 10), (11, 99)):
        idx = [i for i, s in enumerate(sources) if lo <= nz.words(s) <= hi]
        if idx:
            h = [fold(hyps[i]) for i in idx]
            r = [[fold(refs[i][0]) for i in idx]]
            rows.append({"english_words": f"{lo}-{hi if hi < 99 else '+'}", "sentences": len(idx),
                         "chrf_folded": round(sacrebleu.corpus_chrf(h, r).score, 2)})
    return rows


def run(limit=200):
    """Evaluate Arabic-script output without selecting a model on test results."""
    from ai.nlp.darija import decoding, service

    key = service.revision()
    if not key:
        raise ValueError("No trained model. Run darija.cmd train first.")
    model, sp = service._load_model(key)
    data = corpus.load(split="test", kind="sentence")
    sources, refs = references(data, "arab")
    if limit:
        sources, refs = sources[:limit], refs[:limit]
    if not sources:
        raise ValueError("No held-out Arabic examples; run darija.cmd prepare.")
    start = time.time()
    outputs = []
    for offset in range(0, len(sources), 32):
        outputs += decoding.greedy(model, sp, sources[offset:offset + 32], "arab", max_len=48)
    report = score(outputs, refs, "arab")
    report.update(run=Path(key[0][0]).parent.name, split="test", requested_limit=limit,
                  seconds=round(time.time() - start, 2),
                  warning="Automatic metrics do not replace human review of Darija.")
    folder = METRICS / time.strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    pd.DataFrame({"english": sources, "reference": [" | ".join(r) for r in refs],
                  "prediction": outputs}).to_csv(folder / "samples.csv", index=False, encoding="utf8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return folder
