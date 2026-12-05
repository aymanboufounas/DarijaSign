import cv2
import numpy as np


def candidates(mask, limit=2):
    height, width = mask.shape
    total = height * width
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    results = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not .002 * total <= area <= .32 * total:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if y + h / 2 > .93 * height or w < 4 or h < 4:
            continue
        moments = cv2.moments(contour)
        center = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
        hull = cv2.convexHull(contour)
        indices = cv2.convexHull(contour, returnPoints=False)
        defects = None
        if len(contour) > 3 and len(indices) > 3:
            try:
                defects = cv2.convexityDefects(contour, indices)
            except cv2.error:
                pass
        angle = .5 * np.arctan2(2 * moments["mu11"], moments["mu20"] - moments["mu02"])
        hu = cv2.HuMoments(moments).ravel()
        solidity = area / max(1, cv2.contourArea(hull))
        # Reject giant background components and prefer compact central candidates.
        score = solidity - abs(x + w / 2 - width / 2) / width - abs(area / total - .045)
        results.append(dict(contour=contour, area=area, perimeter=cv2.arcLength(contour, True),
                            box=(x, y, w, h), center=center, hull=hull, defects=defects,
                            aspect=w / h, angle=angle, hu=hu, score=score))
    return sorted(sorted(results, key=lambda item: item["score"], reverse=True)[:limit],
                  key=lambda item: item["center"][0])
