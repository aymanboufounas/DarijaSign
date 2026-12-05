from collections import deque
from enum import StrEnum
import json
from threading import RLock
from time import perf_counter

import numpy as np

from models.training import load_artifact, scores
from vision.acquisition import compact
from vision.features import Vision, encode_clip


class Phase(StrEnum):
    IDLE = "IDLE"
    DETECTING = "DETECTING"
    RECORDING = "RECORDING"
    CLASSIFYING = "CLASSIFYING"
    RESULT = "RESULT"


def result(status, start=None, end=None, version=None, confidence=None, top=None, **details):
    return {"status": status, "sign_id": None, "gloss": None, "arabic_label": None, "darija_label": None,
            "confidence": confidence, "start_timestamp": start, "end_timestamp": end,
            "model_version": version, "top_predictions": top or [], **details}


class Registry:
    def __init__(self, directory, config):
        self.directory = directory
        self.config = config
        self.lock = RLock()
        self.cached = None

    def available(self):
        entries = []
        for path in sorted(self.directory.glob("*/metadata.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if (data["smoke"] or not (path.parent / data["file"]).is_file()
                        or data["version"] != path.parent.name):
                    continue
                entries.append(data)
            except (OSError, ValueError, KeyError):
                continue
        return sorted(entries, key=lambda entry: (-entry["validation"]["macro_f1"], entry["version"]))

    def predict(self, items, *, smooth=False):
        if len(items) < self.config["min_cue_frames"]:
            return result("insufficient_frames")
        with self.lock:
            versions = self.available()
            if not versions:
                return result("untrained", items[0][0], items[-1][0])
            info = versions[0]
            if self.cached is None or self.cached[0] != info["version"]:
                self.cached = info["version"], load_artifact(self.directory / info["version"], info)
            start = perf_counter()
            # A full-clip vote plus two overlapping subclip votes damp unstable scores.
            clips = [items]
            if smooth and len(items) >= 8:
                trim = max(1, len(items) // 10)
                clips.extend([items[:-trim], items[trim:]])
            config, kind = info["config"], info["kind"]
            batch = np.stack([encode_clip([(t, compact(frame, config["image_size"])) for t, frame in part],
                                         config, kind) for part in clips])
            weights = [.6, .2, .2] if len(clips) == 3 else [1]
            probabilities = np.average(scores(self.cached[1], batch, kind), axis=0, weights=weights)
            latency = (perf_counter() - start) * 1000
        order = np.argsort(-probabilities, kind="stable")[:3]
        top = [info["classes"][i] | {"confidence": float(probabilities[i])} for i in order]
        confidence = top[0]["confidence"]
        accepted = confidence >= self.config["confidence_threshold"]
        extra = info["classes"][order[0]] if accepted else {}
        return result("recognized" if accepted else "unknown", items[0][0], items[-1][0],
                      info["version"], confidence, top, inference_ms=latency, **extra)


class Recognizer:
    """An isolated gesture detector. Idle and uncertain periods produce no gloss."""
    def __init__(self, config, registry):
        self.config = config
        self.registry = registry
        self.vision = Vision(config)
        self.items = deque(maxlen=max(config["sequence_length"], 30 * config["max_gesture_seconds"] + 8))
        self.phase = Phase.IDLE
        self.mode = "auto"
        self.history = deque(maxlen=100)
        self.last_sign = None
        self.last_end = -float("inf")
        self.no_cue_since = None
        self.reset()

    def reset(self):
        self.items.clear()
        self.phase = Phase.IDLE
        self.cues = 0
        self.started = None
        self.last_motion = None
        self.dynamic = False

    def start_manual(self):
        self.reset()
        self.mode = "manual"
        self.phase = Phase.RECORDING

    def finish(self):
        if len(self.items) < self.config["min_cue_frames"]:
            self.reset()
            return result("insufficient_frames")
        self.phase = Phase.CLASSIFYING
        prediction = self.registry.predict(list(self.items), smooth=True)
        prediction["gesture_type"] = "dynamic" if self.dynamic else "static"
        if prediction["status"] == "recognized":
            sign = prediction["sign_id"]
            end = prediction["end_timestamp"]
            if sign == self.last_sign or end - self.last_end < self.config["cooldown"]:
                prediction = result("suppressed", prediction["start_timestamp"], end, prediction["model_version"])
            else:
                self.history.append(prediction)
                self.last_sign, self.last_end = sign, end
        self.reset()
        self.phase = Phase.RESULT
        return prediction

    def frame(self, frame, stamp, visual=None):
        if visual is None:
            visual = self.vision.frame(frame, stamp)
        moving = visual["activity"] >= self.config["motion_threshold"]
        cue = moving or bool(visual["regions"])
        self.no_cue_since = None if cue else (stamp if self.no_cue_since is None else self.no_cue_since)
        if self.no_cue_since is not None and stamp - self.no_cue_since >= self.config["quiet_seconds"]:
            self.last_sign = None
        if self.phase is Phase.RESULT:
            self.reset()
        if self.mode == "manual" and self.phase is Phase.IDLE:
            return visual, None
        if self.phase is Phase.IDLE and cue:
            self.phase, self.started = Phase.DETECTING, stamp
        if self.phase in {Phase.DETECTING, Phase.RECORDING}:
            if self.started is None:
                self.started = stamp
            if moving:
                self.dynamic, self.last_motion = True, stamp
            if not self.items or stamp - self.items[-1][0] >= 1 / 30 - .001:
                self.items.append((stamp, compact(frame, self.config["image_size"])))
            if self.phase is Phase.DETECTING:
                if not cue:
                    self.reset()
                else:
                    self.cues += 1
                    if self.cues >= self.config["min_cue_frames"]:
                        self.phase = Phase.RECORDING
            if self.phase is Phase.RECORDING:
                elapsed = stamp - self.started
                settled = self.dynamic and self.last_motion is not None and stamp - self.last_motion >= self.config["quiet_seconds"]
                stable = not self.dynamic and cue and elapsed >= self.config["static_seconds"]
                if elapsed >= self.config["max_gesture_seconds"] or (self.mode == "auto" and (settled or stable)):
                    if self.mode == "auto" and not self.dynamic and not cue:
                        self.reset()
                        return visual, result("no_sign")
                    return visual, self.finish()
                if self.mode == "auto" and not self.dynamic and not cue:
                    self.reset()
                    return visual, result("no_sign")
        return visual, None
