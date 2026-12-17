"""Optional intensity-based split and merge for coursework experiments."""

import cv2
import numpy as np


def split_merge(gray, tolerance=12, minimum=8):
    if gray.ndim != 2 or minimum < 1 or tolerance < 0:
        raise ValueError("Image en niveaux de gris et paramètres positifs requis")
    labels = np.zeros(gray.shape, np.int32)
    regions = []

    def divide(x, y, w, h):
        patch = gray[y : y + h, x : x + w]
        if min(w, h) < 2 * minimum or patch.std() <= tolerance:
            labels[y : y + h, x : x + w] = len(regions)
            regions.append([float(patch.sum()), patch.size])
            return
        for left, width in [(x, w // 2), (x + w // 2, w - w // 2)]:
            for top, height in [(y, h // 2), (y + h // 2, h - h // 2)]:
                divide(left, top, width, height)

    divide(0, 0, *gray.shape[::-1])
    parent = list(range(len(regions)))

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for view in [labels, labels.T]:
        a, b = view[:-1], view[1:]
        edge = a != b
        for i, j in set(zip(a[edge], b[edge])):
            i, j = root(i), root(j)
            s, n = regions[i]
            t, m = regions[j]
            if i != j and abs(s / n - t / m) <= tolerance:
                regions[i] = [s + t, n + m]
                parent[j] = i
    averages = [regions[root(i)][0] / regions[root(i)][1] for i in range(len(parent))]
    return cv2.threshold(
        np.array(averages, dtype=np.uint8)[labels], 0, 255, cv2.THRESH_OTSU
    )[1]
