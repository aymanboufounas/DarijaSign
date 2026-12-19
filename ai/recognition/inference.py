import hashlib
import json
import logging
import re
from functools import lru_cache

import numpy as np
import sentencepiece as sp

from ai.computer_vision.landmarks import detect
from ai.nlp.translation import LANGUAGES, translate
from ai.recognition.calibration import ready_for_live
from ai.recognition.networks import STEPS, VISUAL, encode
from ai.training.run import NAME, RUNS
from scripts.prepare_dataset import digest


def _metadata(run):
    if not isinstance(run, str) or not re.fullmatch(NAME, run):
        raise ValueError("Identifiant invalide")
    path = RUNS / run
    info = json.loads((path / "complete.json").read_text(encoding="utf8"))
    file = path / info["file"]
    if (
        info["run"] != run
        or info["kind"] not in (*VISUAL, *LANGUAGES)
        or file.parent != path
        or file.suffix != ".keras"
        or not file.is_file()
        or info.get("smoke")
        or "synthetic-test" in info.get("dataset_sources", [])
    ):
        raise ValueError("Modèle invalide")
    return info


def models():
    found = []
    for path in RUNS.glob("*/complete.json"):
        try:
            info = _metadata(path.parent.name)
            found.append((path.stat().st_mtime_ns, info["run"], info))
        except (KeyError, ValueError, OSError, TypeError):
            continue
    return [info for _, _, info in sorted(found, reverse=True)]


def _revision(info):
    folder = RUNS / info["run"]
    names = ["complete.json", info["file"]]
    if info["kind"] in LANGUAGES:
        names.extend(["arabic.model", info["kind"] + ".model"])
    return tuple(
        (str(p), p.stat().st_mtime_ns, p.stat().st_size)
        for p in (folder / n for n in names)
    )


@lru_cache(maxsize=6)
def _load(run, revision):
    info = _metadata(run)
    path = RUNS / run
    if digest(path / info["file"]) != info["checksum"]:
        raise ValueError("Empreinte du modèle invalide")
    import keras

    model = keras.models.load_model(path / info["file"], compile=False)
    if info["kind"] in VISUAL:
        labels = info["classes"]
        if (
            len(labels) < 2
            or len(labels) != model.output_shape[-1]
            or not all(item.get("sign_id") and item.get("gloss") for item in labels)
        ):
            raise ValueError("Classes incompatibles")
    else:
        _, target = tokenizers(run, info["kind"])
        if model.output_shape[-1] != len(target):
            raise ValueError("Vocabulaire incompatible")
    return info, model


def load(run):
    return _load(run, _revision(_metadata(run)))


@lru_cache(maxsize=6)
def _tokenizers(run, target, revision):
    info = _metadata(run)
    if info["kind"] != target:
        raise ValueError("Langue incompatible")
    result = []
    for name in ("arabic", target):
        path = RUNS / run / (name + ".model")
        if "vocabularies" in info and digest(path) != info["vocabularies"][name]:
            raise ValueError("Empreinte du vocabulaire invalide")
        result.append(sp.SentencePieceProcessor(model_file=str(path)))
    return result


def tokenizers(run, target):
    return _tokenizers(run, target, _revision(_metadata(run)))


def _heldout_usable(info):
    """A completed ASL evaluation can veto deployment of an unreliable run."""
    if info.get("source_language") != "english" or "ASL-Citizen" not in info.get("dataset_sources", []):
        return True
    report = RUNS / info["run"] / "metrics.json"
    if not report.exists():
        # Expanded vocabularies must be measured on held-out signers before
        # they are offered as live recognition models.
        return len(info.get("classes", [])) <= 5
    try:
        metrics = json.loads(report.read_text(encoding="utf8"))
        accuracy = float(metrics["accuracy"])
        return (metrics["run"] == info["run"] and metrics["kind"] == info["kind"]
                and int(metrics["samples"]) >= 20 and np.isfinite(accuracy)
                and accuracy >= 0.5)
    except (KeyError, ValueError, TypeError, OSError):
        return False


def experimental_asl_model():
    """Find an evaluated ASL fallback when no stronger visual model is available."""
    for info in models():
        if (info.get("kind") not in VISUAL or info.get("source_language") != "english"
                or "ASL-Citizen" not in info.get("dataset_sources", [])
                or not ready_for_live(info) or _heldout_usable(info)):
            continue
        report = RUNS / info["run"] / "metrics.json"
        try:
            metrics = json.loads(report.read_text(encoding="utf8"))
            accuracy = float(metrics["accuracy"])
            if (metrics["run"] != info["run"] or metrics["kind"] != info["kind"]
                    or int(metrics["samples"]) < 20 or not np.isfinite(accuracy)
                    or not 0 <= accuracy < 0.5):
                continue
            # A model may have been removed or changed since its evaluation.
            load(info["run"])
        except Exception as exc:  # noqa: BLE001 - a damaged model must not break health
            logging.getLogger(__name__).warning(
                "Experimental ASL model %s ignored (%s)", info["run"], type(exc).__name__
            )
            continue
        return {"run": info["run"], "accuracy": accuracy,
                "signs": len(info.get("classes", []))}
    return None


def defaults():
    """Prefer validated runs, then an evaluated ASL fallback for local use."""
    selected = {}
    revisions = []
    for meta in models():
        role = "visual" if meta["kind"] in VISUAL else meta["kind"]
        if role in selected:
            continue
        if role == "visual" and (not ready_for_live(meta) or not _heldout_usable(meta)):
            logging.getLogger(__name__).warning(
                "Modèle %s ignoré : résultats insuffisants pour le direct", meta["run"]
            )
            continue
        try:
            revision = _revision(meta)
            info, _ = _load(meta["run"], revision)
            label = "gloss" if info.get("source_language") == "english" else "arabic_label"
            if role == "visual" and not any(row.get(label) for row in info["classes"]):
                continue
        except Exception as exc:  # noqa: BLE001 - isolate deserialization failures per model
            # An incomplete export must not take down /health or hide older working runs.
            logging.getLogger(__name__).warning(
                "Modèle %s ignoré (%s)", meta["run"], type(exc).__name__
            )
            continue
        selected[role] = meta["run"]
        revisions.append(revision)
    if "visual" not in selected:
        candidate = experimental_asl_model()
        if candidate:
            info = next((item for item in models() if item["run"] == candidate["run"]), None)
            if info:
                try:
                    revisions.append(_revision(info))
                    selected["visual"] = candidate["run"]
                except OSError:
                    pass
    selected["version"] = hashlib.sha256(repr(revisions).encode()).hexdigest()[:16]
    return selected


def text_to_text(text, target, run=None):
    if target not in LANGUAGES:
        raise ValueError("Cible inconnue")
    run = run or defaults().get(target)
    if not run:
        return {"translation": None, "translation_status": "untrained"}
    info, model = load(run)
    if info["kind"] != target:
        raise ValueError("Langue incompatible")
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
    # RGB classifiers have no explicit background class in many sign datasets.
    # Reject a blank scene even if the classifier would give a high score.
    if kind in ("cnn", "cnn_lstm", "cnn_lstm_transfer"):
        indices = dict.fromkeys([len(items) // 2, len(items) - 1, 0])
        if not any(detect(items[i][1])[33:75, 3].any() for i in indices):
            return {"status": "no_sign"}
    windows = [items]
    # Transfer-model calibration uses the same complete clip as its prediction.
    if kind not in ("cnn_lstm_transfer", "asl_landmarks") and len(items) >= 2 * STEPS:
        trim = len(items) // 10
        windows.extend([items[trim:], items[:-trim]])
    scores = []
    for window in windows:
        inputs = encode(window, kind)
        if "points" in inputs and not inputs["points"].any():
            return {"status": "no_sign"}
        if kind == "asl_landmarks":
            from ai.computer_vision.landmarks import N

            # Observation flags come after the 3-D coordinates for all landmarks.
            if not inputs["points"][:, 3 * N + 33:3 * N + 75].any():
                return {"status": "no_sign"}
        scores.append(
            model({k: x[None] for k, x in inputs.items()}, training=False).numpy()[0]
        )
    threshold = meta.get("confidence_threshold", 0.8)
    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise ValueError("Seuil de confiance invalide")
    result = decision(np.mean(scores, axis=0), meta["classes"], threshold)
    if translate_output and result.get("status") == "recognized":
        if meta.get("source_language") == "english":
            if target == "english":
                result.update(translation=result["gloss"], translation_status="ok")
            elif target == "darija":
                from ai.nlp.darija.service import translate_english

                translated = translate_english(result["gloss"])
                result.update(
                    translation=translated.get("arab"),
                    translation_status=translated["status"],
                    translation_engine=translated.get("engine"),
                )
            else:
                result.update(translation=None, translation_status="untrained")
        elif result.get("arabic_label"):
            result.update(text_to_text(result["arabic_label"], target, translator))
    return dict(result, window_ms=round(1000 * (items[-1][0] - items[0][0])), run=run)
