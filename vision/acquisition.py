from pathlib import Path
import math

import cv2
import numpy as np

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".webm"}


class VideoError(ValueError):
    pass


def frames(source, *, width=None, height=None, fps=None, max_seconds=None):
    """Yield monotonic timestamps in seconds and BGR frames."""
    live = isinstance(source, int)
    capture = cv2.VideoCapture(source if live else str(source))
    if not capture.isOpened():
        capture.release()
        raise VideoError("Impossible d’ouvrir la source vidéo.")
    try:
        from time import monotonic

        if live:
            for prop, value in ((cv2.CAP_PROP_FRAME_WIDTH, width),
                                (cv2.CAP_PROP_FRAME_HEIGHT, height), (cv2.CAP_PROP_FPS, fps)):
                if value:
                    capture.set(prop, value)
        rate = capture.get(cv2.CAP_PROP_FPS)
        if not live and (not math.isfinite(rate) or rate <= 0):
            raise VideoError("Fréquence vidéo absente ou invalide.")
        origin, previous, index = monotonic(), -1.0, 0
        while True:
            ok, frame = capture.read()
            if not ok:
                if not index:
                    raise VideoError("Aucune image vidéo décodable.")
                break
            stamp = monotonic() - origin if live else capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not live and (not math.isfinite(stamp) or stamp <= previous):
                stamp = max(index / rate, previous + 1 / rate)
            if max_seconds is not None and stamp > max_seconds:
                raise VideoError("Durée maximale dépassée.")
            yield stamp, frame
            previous, index = stamp, index + 1
    finally:
        capture.release()


def probe(path):
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        expected = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        capture.release()
    count = 0
    for stamp, _ in frames(path):
        count += 1
    if expected > 0 and count + max(1, expected * 0.02) < expected:
        raise VideoError("Vidéo tronquée.")
    return stamp + 1 / fps, fps


def resample(items, length):
    if len(items) < 2:
        raise VideoError("Au moins deux images sont nécessaires.")
    times = np.asarray([item[0] for item in items])
    targets = np.linspace(times[0], times[-1], length)
    right = np.clip(np.searchsorted(times, targets), 1, len(times) - 1)
    left = right - 1
    nearest = np.where(targets - times[left] <= times[right] - targets, left, right)
    return [items[i] for i in nearest]


def compact(frame, size):
    height, width = frame.shape[:2]
    scale = size / max(height, width)
    resized = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    y, x = (size - resized.shape[0]) // 2, (size - resized.shape[1]) // 2
    output = np.zeros((size, size, 3), dtype=np.uint8)
    output[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return output


def clip(path: Path, size, max_seconds):
    # Retain at most one compact frame per 1/24 s for long or high-FPS inputs.
    items = []
    last = None
    for stamp, frame in frames(path, max_seconds=max_seconds):
        if last is None or stamp - items[-1][0] >= 1 / 24 - 0.001:
            items.append((stamp, compact(frame, size)))
            last = items[-1]
        else:
            last = (stamp, compact(frame, size))
    if items and last[0] > items[-1][0]:
        items.append(last)
    return items
