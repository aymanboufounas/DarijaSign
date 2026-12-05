import cv2
import numpy as np
from skimage.feature import hog

from vision.acquisition import resample
from vision.contours import candidates
from vision.optical_flow import camera_shift, dense_flow, motion_mask, sparse_flow
from vision.preprocessing import color, filtered, normalize
from vision.segmentation import segment
from vision.tracking import Centroids

# 36 HOG, 2 × 15 contour, 2 × 10 tracking, 1 inter-hand distance, 5 flow.
FEATURE_DIM = 92


def edges(gray, method):
    if method == "canny":
        return cv2.Canny(gray, 50, 140)
    if method == "sobel":
        gx, gy = [cv2.Sobel(gray, cv2.CV_32F, x, y) for x, y in [(1, 0), (0, 1)]]
        return cv2.convertScaleAbs(cv2.magnitude(gx, gy))
    if method == "laplacian":
        return cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_32F))
    raise ValueError("Détecteur de contours inconnu.")


def contour_features(regions, width, height):
    values = np.zeros((2, 15), dtype=np.float32)
    for i, region in enumerate(regions):
        hu = region["hu"]
        values[i] = [1, region["area"] / (width * height),
                     region["perimeter"] / max(width, height),
                     region["center"][0] / width, region["center"][1] / height,
                     region["aspect"], region["angle"],
                     len(region["defects"]) if region["defects"] is not None else 0,
                     *(-np.sign(hu) * np.log10(np.maximum(np.abs(hu), 1e-15)))]
    return values.ravel()


class Vision:
    def __init__(self, config):
        self.config = config
        self.previous = None
        self.timestamp = None
        self.track = Centroids()

    def frame(self, frame, stamp):
        config = self.config
        gray = color(frame, "gray")
        smooth = filtered(gray, config["filter"], config["kernel"])
        mask = segment(frame, smooth, config["segmentation"], config["threshold"], config["morphology"])
        regions = candidates(mask)
        h, w = gray.shape
        movement = np.zeros_like(gray)
        flow = np.zeros((*gray.shape, 2), dtype=np.float32)
        before = after = np.empty((0, 2))
        shift = np.zeros(2, dtype=np.float32)
        flow_features = np.zeros(5)
        if self.previous is not None and stamp > self.timestamp:
            movement = motion_mask(self.previous, smooth)
            if config.get("use_flow", True):
                before, after = sparse_flow(self.previous, smooth)
                shift = camera_shift(before, after, mask)
                transform = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
                aligned = cv2.warpAffine(self.previous, transform, (w, h), borderMode=cv2.BORDER_REPLICATE)
                movement = motion_mask(aligned, smooth)
                flow = dense_flow(self.previous, smooth) - shift
                vectors = flow[movement > 0] / (max(w, h) * (stamp - self.timestamp))
                if len(vectors):
                    magnitude = np.linalg.norm(vectors, axis=1)
                    orientation = np.arctan2(vectors[:, 1], vectors[:, 0])
                    flow_features[:4] = [magnitude.mean(), np.quantile(magnitude, .9),
                                         np.cos(orientation).mean(), np.sin(orientation).mean()]
        activity = np.count_nonzero(movement) / movement.size
        flow_features[-1] = activity
        position, distance = self.track.update([r["center"] for r in regions], stamp, max(w, h), shift)
        self.previous, self.timestamp = smooth, stamp
        descriptor = hog(cv2.resize(smooth, (32, 32)), orientations=9,
                         pixels_per_cell=(16, 16), cells_per_block=(1, 1))
        vector = np.concatenate([descriptor, contour_features(regions, w, h), position,
                                 [distance], flow_features]).astype(np.float32)
        return dict(gray=gray, filtered=smooth, mask=mask, regions=regions, motion=movement,
                    activity=activity, flow=flow, before=before, after=after, vector=vector,
                    paths=[[item[1] for item in path] for path in self.track.paths])


def encode_clip(items, config, kind):
    sequence = resample(items, config["sequence_length"])
    if kind in {"cnn_bilstm", "cnn"}:
        result = []
        for _, frame in sequence:
            rgb = color(frame, "rgb")
            variant = config.get("rgb_variant", "raw")
            if variant != "raw":
                gray = filtered(color(frame, "gray"), config["filter"], config["kernel"])
                if variant == "segmented":
                    mask = segment(frame, gray, config["segmentation"], config["threshold"], config["morphology"])
                    rgb = cv2.bitwise_and(rgb, rgb, mask=mask)
                else:
                    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
            result.append(normalize(rgb))
        return np.stack(result)
    # Extract motion on real chronological frames. Resampling features preserves true dt
    # and avoids derivatives across repeated frames in a short or low-FPS clip.
    pipeline = Vision(config)
    features = [(stamp, pipeline.frame(frame, stamp)["vector"]) for stamp, frame in items]
    vectors = np.stack([vector for _, vector in resample(features, config["sequence_length"])])
    if kind == "motion_gru":
        return vectors
    return np.concatenate([vectors.mean(0), vectors.std(0), vectors.min(0), vectors.max(0)])
