import json
import re
from functools import lru_cache

import numpy as np
import sentencepiece as sp

from ai.nlp.translation import LANGUAGES, translate
from ai.recognition.networks import STEPS, VISUAL, encode
from ai.training.run import NAME, RUNS
from scripts.prepare_dataset import digest


def models():
    found = []
    for path in RUNS.glob("*/complete.json"):
        try:
            meta = json.loads(path.read_text())
            if (
                meta["run"] == path.parent.name
                and (path.parent / meta["file"]).is_file()
            ):
                found.append(meta)
        except (KeyError, ValueError, OSError):
            continue
    return found


@lru_cache(maxsize=3)
def load(run):
    if not re.fullmatch(NAME, run):
        raise ValueError("Identifiant invalide")
    path = RUNS / run
    if not (path / "complete.json").exists():
        raise ValueError("Entraînement incomplet")
    info = json.loads((path / "complete.json").read_text())
    file = path / info["file"]
    if (
        file.parent != path
        or file.suffix != ".keras"
        or digest(file) != info["checksum"]
    ):
        raise ValueError("Modèle invalide")
    import keras

    return info, keras.models.load_model(file, compile=False)


@lru_cache(maxsize=3)
def tokenizers(run, target):
    return [
        sp.SentencePieceProcessor(model_file=str(RUNS / run / (k + ".model")))
        for k in ("arabic", target)
    ]


def text_to_text(text, target, run=None):
    if target not in LANGUAGES:
        raise ValueError("Cible inconnue")
    choices = [
        m for m in models() if m["kind"] == target and (not run or m["run"] == run)
    ]
    if not choices:
        return {"translation": None, "translation_status": "untrained"}
    if len(choices) > 1:
        raise ValueError("Sélectionnez un modèle de traduction")
    run = choices[0]["run"]
    _, model = load(run)
    output = translate(model, *tokenizers(run, target), text)
    return {
        "translation": output,
        "translation_status": "ok" if output else "unsupported",
        "translator": run,
    }


def decision(scores, classes, threshold=0.8):
    idx = int(np.argmax(scores))
    score = float(scores[idx])
    if not np.isfinite(scores).all():
        raise ValueError("Scores non finis")
    label = classes[idx]
    if label["sign_id"] in ("no_sign", "unknown") or score < threshold:
        return {"status": "unknown", "confidence": score}
    return dict(status="recognized", confidence=score, **label)


def recognize(items, run, target, translator=None, translate_output=True):
    if not run:
        return {"status": "untrained"}
    meta, model = load(run)
    kind = meta["kind"]
    if kind not in VISUAL:
        raise ValueError("Modèle visuel requis")
    if len(items) < 2 and kind != "cnn":
        return {"status": "need_frames"}
    windows = [items]
    if len(items) >= 2 * STEPS:
        trim = len(items) // 10
        windows.extend([items[trim:], items[:-trim]])
    scores = []
    for window in windows:
        inputs = encode(window, kind)
        if "points" in inputs and not inputs["points"].any():
            return {"status": "no_sign"}
        scores.append(
            model({k: x[None] for k, x in inputs.items()}, training=False).numpy()[0]
        )
    result = decision(np.mean(scores, axis=0), meta["classes"])
    if translate_output and result.get("arabic_label"):
        result.update(text_to_text(result["arabic_label"], target, translator))
    return dict(result, window_ms=round(1000 * (items[-1][0] - items[0][0])), run=run)
