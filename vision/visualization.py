import base64

import cv2
import numpy as np

from vision.features import edges
from vision.histograms import histogram


def overlay(frame, result, flow=True):
    canvas = frame.copy()
    for region in result["regions"]:
        x, y, w, h = region["box"]
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (58, 222, 178), 2)
        cv2.drawContours(canvas, [region["contour"]], -1, (58, 222, 178), 1)
    for path, tint in zip(result["paths"], [(240, 205, 74), (250, 91, 167)]):
        if len(path) > 1:
            cv2.polylines(canvas, [np.asarray(path, dtype=np.int32)], False, tint, 2)
    if flow:
        for start, end in zip(result["before"], result["after"]):
            if np.linalg.norm(end - start) > 1:
                cv2.arrowedLine(canvas, tuple(start.astype(int)), tuple(end.astype(int)), (250, 215, 114), 1)
    return canvas


def flow_colors(flow):
    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
    hsv = np.zeros((*angle.shape, 3), np.uint8)
    hsv[..., 0] = (angle / 2).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(magnitude * 27, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def jpg(image):
    _, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


def views(frame, result, method, *, original=None):
    return {key: jpg(image) for key, image in {
        "original": frame if original is None else original, "gray": result["gray"], "filtered": result["filtered"],
        "mask": result["mask"], "edges": edges(result["filtered"], method),
        "contours": overlay(frame, result, flow=False), "flow": flow_colors(result["flow"]),
        "motion": result["motion"],
    }.items()} | {"histogram": histogram(result["gray"]).tolist()}
