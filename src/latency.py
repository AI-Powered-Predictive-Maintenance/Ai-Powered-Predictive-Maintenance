"""Small helper to time a prediction function."""
import time

import numpy as np


def measure_latency(fn, sample, repeats=50, warmup=5):
    """Time fn(sample) and return median / p95 wall-clock latency in milliseconds."""
    for _ in range(warmup):
        fn(sample)

    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(sample)
        timings.append((time.perf_counter() - start) * 1000.0)

    return {
        "latency_ms_median": round(float(np.median(timings)), 4),
        "latency_ms_p95": round(float(np.percentile(timings, 95)), 4),
        "repeats": int(repeats),
    }
