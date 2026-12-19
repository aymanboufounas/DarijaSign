"""English-to-Darija inference, plus a transparent isolated-gloss fallback."""
import logging
import threading
from functools import lru_cache
from pathlib import Path

from ai.nlp.darija import normalize as nz
from ai.nlp.darija.sources import ROOT

MODELS = ROOT / "artifacts" / "models" / "darija" / "scratch"
MAX_WORDS = 40
# These are isolated glosses, not a neural translation or full ASL sentences.
DEMO_GLOSSES = {
    "hello": "سلام",
    "thank you": "شكرا",
    "yes": "إيه",
    "no": "لا",
    "help": "مساعدة",
    "please": "عافاك",
    "sorry": "سمح ليا",
    "water": "الما",
    "food": "الماكلة",
    "eat": "كول",
    "drink": "شرب",
    "home": "الدار",
    "family": "العائلة",
    "friend": "صاحبي",
    "good": "مزيان",
    "bad": "خايب",
    "love": "الحب",
    "stop": "وقف",
    "go": "سير",
    "come": "آجي",
}
_lock = threading.RLock()


def candidates():
    paths = list(Path(MODELS).glob("*/complete.json"))
    return sorted(paths, key=lambda p: p.stat().st_mtime_ns, reverse=True)


def revision():
    """Small revision marker; model loading and checksums remain lazy."""
    for meta in candidates():
        try:
            folder = meta.parent
            files = (meta, folder / "model.keras", folder / "spm.model")
            return tuple((str(f), f.stat().st_mtime_ns, f.stat().st_size) for f in files)
        except OSError:
            continue
    return ()


@lru_cache(maxsize=2)
def _load_model(key):
    from ai.nlp.darija import scratch
    return scratch.load(Path(key[0][0]).parent)


@lru_cache(maxsize=512)
def _predict(key, text):
    from ai.nlp.darija import decoding
    # Keras model loading and inference are shared by HTTP and websocket workers.
    with _lock:
        model, tokenizer = _load_model(key)
        return nz.clean_arabic(decoding.greedy(model, tokenizer, [text], "arab", max_len=48)[0])


def translate_english(text, allow_demo=True):
    text = nz.clean_english(text)
    if not text or not nz.is_latin_script(text):
        return {"status": "not_english", "english": text}
    if nz.words(text) > MAX_WORDS or len(text) > 500:
        return {"status": "too_long", "english": text}
    key = revision()
    if key:
        try:
            output = _predict(key, text)
            if output and nz.is_arabic_script(output):
                return {"status": "ok", "english": text, "arab": output,
                        "engine": "keras_transformer", "run": Path(key[0][0]).parent.name}
        except Exception as exc:  # a bad translation model must not stop sign recognition
            logging.getLogger(__name__).warning("Darija model unavailable: %s", type(exc).__name__)
    demo = DEMO_GLOSSES.get(nz.key_english(text)) if allow_demo else None
    if demo:
        return {"status": "ok", "english": text, "arab": demo, "engine": "gloss_dictionary"}
    return {"status": "untrained" if not key else "unavailable", "english": text}
