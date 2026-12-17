"""Holistic feature extraction, shared between training and inference."""

import itertools
from functools import lru_cache
from threading import Lock

import cv2
import numpy as np

FACE = [10, 33, 61, 70, 133, 152, 159, 263, 291, 300, 362, 386]
N = 33 + 42 + len(FACE)
JOINTS = [(11, 13, 15), (12, 14, 16)] + [
    (base + k, base + k + 1, base + k + 2)
    for base in (33, 54)
    for k in (1, 5, 9, 13, 17)
]
DIM = N * 8 + len(JOINTS)
lock = Lock()


@lru_cache(maxsize=1)
def detector():
    import mediapipe as mp

    # No tracking state is shared between samples or callers.
    return mp.solutions.holistic.Holistic(static_image_mode=True, model_complexity=1)


def detect(bgr):
    with lock:
        result = detector().process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    points = np.zeros((N, 4), np.float32)
    for start, block, indices in [
        (0, result.pose_landmarks, range(33)),
        (33, result.left_hand_landmarks, range(21)),
        (54, result.right_hand_landmarks, range(21)),
        (75, result.face_landmarks, FACE),
    ]:
        if block:
            for i, j in enumerate(indices):
                p = block.landmark[j]
                if start or p.visibility >= 0.5:
                    points[start + i] = [p.x, p.y, p.z, 1]
    return points


def features(points, times):
    """Normalize XY to shoulders. Z is relative to each MediaPipe submodel's anchor."""
    xyz = points[:, :, :3].copy()
    valid = points[:, :, 3].astype(bool)
    for i, frame in enumerate(xyz):
        center = frame[[11, 12]].mean(0)
        size = np.linalg.norm(frame[11, :2] - frame[12, :2])
        if not valid[i, 11:13].all() or size < 1e-3:
            valid[i] = False
            continue
        for start, end in ((33, 54), (54, 75), (75, N)):
            frame[start:end, 2] -= frame[start, 2]
        frame[:33, 2] -= center[2]
        frame[:, :2] -= center[:2]
        frame /= size
    xyz[~valid] = 0
    observed = valid.copy()
    # Interpolate short gaps only, retaining a separate observation flag.
    for j in range(N):
        ids = np.flatnonzero(valid[:, j])
        for a, b in itertools.pairwise(ids):
            if 1 < b - a <= 3 and times[b] - times[a] < 0.6:
                xyz[a : b + 1, j] = np.linspace(xyz[a, j], xyz[b, j], b - a + 1)
                valid[a : b + 1, j] = True
    velocity = np.zeros_like(xyz)
    velocity[1:] = np.diff(xyz, axis=0) / np.maximum(
        np.diff(times)[:, None, None], 1e-3
    )
    velocity[1:][~(valid[1:] & valid[:-1])] = 0
    angles = []
    for a, b, c in JOINTS:
        u, v = xyz[:, a] - xyz[:, b], xyz[:, c] - xyz[:, b]
        scale = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
        angle = np.arccos(np.clip((u * v).sum(1) / np.maximum(scale, 1e-7), -1, 1))
        angles.append(np.where(valid[:, [a, b, c]].all(1), angle, 0))
    return np.column_stack(
        [
            xyz.reshape(len(xyz), -1),
            observed,
            velocity.reshape(len(xyz), -1),
            np.linalg.norm(velocity, axis=2),
            *angles,
        ]
    ).astype("float32")
