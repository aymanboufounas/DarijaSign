import cv2
import numpy as np


def histogram(gray):
    return np.bincount(gray.ravel(), minlength=256)


def stretch(gray):
    lo, hi = int(gray.min()), int(gray.max())
    return gray.copy() if hi == lo else np.rint((gray.astype(np.float32) - lo) * (255 / (hi - lo))).astype(np.uint8)


def equalize(gray):
    return cv2.equalizeHist(gray)
