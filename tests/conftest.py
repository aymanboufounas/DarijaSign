from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest


def write_video(path: Path, signer=0, pattern=0):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (96, 72))
    assert writer.isOpened()
    try:
        for frame in range(12):
            image = np.zeros((72, 96, 3), dtype=np.uint8)
            image[:, :, :] = signer + 5
            if pattern == 0:
                cv2.circle(image, (20 + frame * 3, 26 + signer % 5), 9, (230, 230, 230), -1)
            else:
                cv2.rectangle(image, (55, 12 + frame * 2), (70, 24 + frame * 2), (230, 230, 230), -1)
            writer.write(image)
    finally:
        writer.release()


@pytest.fixture
def synthetic_dataset(tmp_path):
    root = tmp_path / "raw"
    root.mkdir()
    rows = []
    for signer in range(7):
        for pattern in range(2):
            name = f"fixture-{signer}-{pattern}.avi"
            write_video(root / name, signer, pattern)
            rows.append(dict(video_path=name, sign_id=f"pattern-{pattern}",
                             gloss=f"Synthetic geometric pattern {pattern}", arabic_label="", darija_label="",
                             signer_id=f"fixture-{signer}", dataset_source="synthetic-test"))
    annotations = tmp_path / "annotations.csv"
    pd.DataFrame(rows).to_csv(annotations, index=False)
    return annotations, root
