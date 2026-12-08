"""Run manually with pytest -q -s test/open_image_models/detection/core/yolo_v9/benchmark_preprocess.py."""

from statistics import median
from time import perf_counter

import numpy as np

from open_image_models.detection.core.yolo_v9.preprocess import preprocess


def test_benchmark_preprocess() -> None:
    """Report preprocessing time for a fixed 1080p input and a 384px model."""
    image = np.random.default_rng(0).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
    image_size = (384, 384)
    iterations = 100

    for _ in range(20):
        preprocess(image, image_size)

    samples = []
    for _ in range(5):
        start = perf_counter()
        for _ in range(iterations):
            preprocess(image, image_size)
        samples.append((perf_counter() - start) * 1000 / iterations)

    print(f"YOLOv9 preprocess (1920x1080 -> 384x384): median {median(samples):.3f} ms/frame")
    print(f"Range: {min(samples):.3f}-{max(samples):.3f} ms/frame (5 runs of {iterations} frames)")
