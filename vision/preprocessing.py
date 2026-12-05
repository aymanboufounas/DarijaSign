import cv2
import numpy as np
from sklearn.utils import check_random_state

from vision.histograms import equalize, stretch


def color(frame, space):
    return cv2.cvtColor(frame, {"rgb": cv2.COLOR_BGR2RGB, "bgr": cv2.COLOR_RGB2BGR,
                               "gray": cv2.COLOR_BGR2GRAY, "hsv": cv2.COLOR_BGR2HSV}[space])


def normalize(frame):
    return frame.astype(np.float32) / 255.0


def interpolate(method):
    return {"nearest": cv2.INTER_NEAREST, "bilinear": cv2.INTER_LINEAR}[method]


def resize(frame, width, height, method="bilinear"):
    return cv2.resize(frame, (width, height), interpolation=interpolate(method))


def affine(frame, matrix, method="bilinear"):
    h, w = frame.shape[:2]
    return cv2.warpAffine(frame, matrix, (w, h), flags=interpolate(method), borderMode=cv2.BORDER_REFLECT_101)


def transform(frame, angle=0, dx=0, dy=0, zoom=1, method="bilinear"):
    h, w = frame.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, zoom)
    matrix[:, 2] += (dx, dy)
    return affine(frame, matrix, method)


def filtered(image, method="gaussian", kernel=5):
    kernel = int(kernel)
    if kernel not in range(1, 32, 2):
        raise ValueError("Le noyau doit être impair, entre 1 et 31.")
    methods = {"none": lambda: image, "gaussian": lambda: cv2.GaussianBlur(image, (kernel, kernel), 0),
               "mean": lambda: cv2.blur(image, (kernel, kernel)), "median": lambda: cv2.medianBlur(image, kernel),
               "stretch": lambda: stretch(image), "equalize": lambda: equalize(image)}
    return methods[method]()


def augment(items, seed):
    random = check_random_state(seed)
    angle, zoom = random.uniform(-8, 8), random.uniform(.92, 1.08)
    dx, dy = random.uniform(-5, 5, size=2)
    brightness, contrast = random.uniform(-18, 18), random.uniform(.85, 1.15)
    speed = random.uniform(.8, 1.2)
    # A faster clip covers a wider original interval before uniform resampling.
    # A slower clip repeats boundary frames when the requested interval exceeds the clip.
    length = len(items)
    center = (length - 1) / 2
    indices = np.clip(np.rint(center + (np.arange(length) - center) * speed), 0, length - 1).astype(int)
    return [(items[i][0], np.clip((transform(items[j][1], angle, dx, dy, zoom).astype(np.float32) - 127.5)
             * contrast + 127.5 + brightness, 0, 255).astype(np.uint8)) for i, j in enumerate(indices)]
