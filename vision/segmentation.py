import cv2
import numpy as np


def region_grow(gray, seed=None, tolerance=18):
    x, y = seed if seed is not None else (gray.shape[1] // 2, gray.shape[0] // 2)
    mask = np.zeros((gray.shape[0] + 2, gray.shape[1] + 2), dtype=np.uint8)
    cv2.floodFill(gray.copy(), mask, (x, y), 0, tolerance, tolerance,
                  4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8))
    return mask[1:-1, 1:-1]


def segment(frame, gray, method="otsu", threshold=100, morphology="opening"):
    if method == "simple":
        _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    elif method == "otsu":
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    elif method == "hsv":
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.bitwise_or(cv2.inRange(hsv, (0, 40, 50), (25, 230, 255)),
                              cv2.inRange(hsv, (170, 40, 50), (179, 230, 255)))
    elif method == "region":
        mask = region_grow(gray, tolerance=max(1, threshold // 4))
    elif method == "contour":
        edges = cv2.Canny(gray, 50, 130)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask = np.zeros_like(gray)
        cv2.drawContours(mask, contours, -1, 255, cv2.FILLED)
    else:
        raise ValueError("Méthode de segmentation inconnue.")
    if morphology == "none":
        return mask
    operation = {"erosion": cv2.MORPH_ERODE, "dilation": cv2.MORPH_DILATE,
                 "opening": cv2.MORPH_OPEN, "closing": cv2.MORPH_CLOSE}[morphology]
    return cv2.morphologyEx(mask, operation, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
