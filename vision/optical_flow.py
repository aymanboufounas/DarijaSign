import cv2
import numpy as np


def motion_mask(previous, gray, threshold=22):
    difference = cv2.absdiff(previous, gray)
    return cv2.morphologyEx((difference >= threshold).astype(np.uint8) * 255,
                            cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def sparse_flow(previous, gray):
    points = cv2.goodFeaturesToTrack(previous, maxCorners=70, qualityLevel=.02, minDistance=7)
    if points is None:
        return np.empty((0, 2)), np.empty((0, 2))
    moved, valid, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None)
    if moved is None:
        return np.empty((0, 2)), np.empty((0, 2))
    keep = valid.ravel() == 1
    return points[keep, 0], moved[keep, 0]


def dense_flow(previous, gray):
    return cv2.calcOpticalFlowFarneback(previous, gray, None, .5, 3, 15, 3, 5, 1.2, 0)


def camera_shift(before, after, mask):
    if len(before) < 8:
        return np.zeros(2, dtype=np.float32)
    h, w = mask.shape
    locations = np.clip(before.astype(int), (0, 0), (w - 1, h - 1))
    background = mask[locations[:, 1], locations[:, 0]] == 0
    if background.sum() < 8:
        return np.zeros(2, dtype=np.float32)
    return np.median(after[background] - before[background], axis=0)
