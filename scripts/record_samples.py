import argparse
from pathlib import Path

import cv2

from settings import load_config
from vision.acquisition import VideoError, frames


def record(camera, output, seconds, config):
    if output.exists():
        raise FileExistsError(output)
    if output.suffix.lower() != ".mp4" or not 0 < seconds <= 120:
        raise ValueError("Sortie .mp4 et durée de 0 à 120 secondes requises.")
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    source = frames(camera, width=config["camera_width"], height=config["camera_height"], fps=config["camera_fps"])
    try:
        for stamp, image in source:
            if stamp >= seconds:
                break
            if writer is None:
                h, w = image.shape[:2]
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), config["camera_fps"], (w, h))
                if not writer.isOpened():
                    raise VideoError("Impossible d’enregistrer en MP4.")
            writer.write(image)
    finally:
        source.close()
        if writer is not None:
            writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=4)
    parser.add_argument("--consent", action="store_true", required=True)
    args = parser.parse_args()
    record(args.camera, args.output, args.seconds, load_config())
