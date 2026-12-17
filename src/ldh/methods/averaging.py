"""Centered temporal averaging with reflection at the recording boundaries."""
import numpy as np


def averaged_frames(frames, window_size):
    if len(frames) < 2:
        raise ValueError("Temporal averaging requires at least two frames")
    radius = window_size // 2
    indices = np.pad(np.arange(len(frames)), (radius, radius), mode="reflect")
    total = frames[indices[:window_size]].sum(axis=0, dtype=np.float64)
    for frame in range(len(frames)):
        yield (total / window_size).astype(np.float32)
        if frame + 1 < len(frames):
            total += frames[indices[frame + window_size]]
            total -= frames[indices[frame]]
