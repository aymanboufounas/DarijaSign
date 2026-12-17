"""Measure actual round-trip time without saving input photos or predictions."""

import argparse
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np


def benchmark(file, run="", repeats=10):
    data = file.read_bytes()
    times = []
    with httpx.Client(
        base_url="http://127.0.0.1:3000", trust_env=False, timeout=90
    ) as client:
        for i in range(repeats + 1):
            start = perf_counter()
            r = client.post(
                "/api/recognize", files={"file": (file.name, data)}, data={"run": run}
            )
            r.raise_for_status()
            if i:
                times.append(perf_counter() - start)
    print(
        {
            "status": r.json()["status"],
            "requests": len(times),
            "mean_ms": 1000 * np.mean(times),
            "p95_ms": 1000 * np.percentile(times, 95),
            "requests_per_second": 1 / np.mean(times),
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--run", default="")
    args = parser.parse_args()
    benchmark(args.file, args.run)
