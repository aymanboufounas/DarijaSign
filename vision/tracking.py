from collections import deque
from itertools import permutations

import numpy as np


class Centroids:
    def __init__(self, trail=24):
        self.paths = [deque(maxlen=trail), deque(maxlen=trail)]

    def update(self, points, stamp, scale, shift):
        for path in self.paths:
            if path and stamp - path[-1][0] > .5:
                path.clear()
        points = [np.asarray(point, dtype=np.float32) for point in points]
        assignments = ()
        if points:
            def cost(slots):
                return sum(np.linalg.norm(self.paths[i][-1][1] + shift - point)
                           if self.paths[i] else scale * .25 + abs(i - j) * .001
                           for j, (i, point) in enumerate(zip(slots, points)))

            assignments = min(permutations(range(2), len(points)), key=cost)
        results = np.zeros((2, 10), dtype=np.float32)
        for i, point in zip(assignments, points):
            path = self.paths[i]
            velocity = acceleration = displacement = np.zeros(2, dtype=np.float32)
            if path and stamp > path[-1][0]:
                previous, center, speed = path[-1]
                elapsed = stamp - previous
                displacement = (point - center - shift) / scale
                velocity = displacement / elapsed
                acceleration = (velocity - speed) / elapsed
            if not path or stamp > path[-1][0]:
                path.append((stamp, point, velocity))
            direction = np.arctan2(velocity[1], velocity[0])
            results[i] = [1, *(point / scale), *displacement, *velocity,
                          *acceleration, direction]
        distance = np.linalg.norm(points[0] - points[1]) / scale if len(points) == 2 else 0.0
        return results.ravel(), distance
