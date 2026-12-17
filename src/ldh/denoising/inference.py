"""Restore normalized M0 recordings with trained and classical methods."""
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..methods.averaging import averaged_frames
from ..methods.registry import CLASSICAL, TEMPORAL, build_model


@torch.inference_mode()
def predictions(record, method, model, adapter, config, device):
    frames = record.frames
    roi = record.masks["roi"]
    margin = 2 if method in TEMPORAL else 0
    batch_size = 8 if adapter is None else 1
    for start in range(0, len(frames), batch_size):
        centers = np.arange(start, min(start+batch_size, len(frames)))
        indices = np.clip(centers[:, None] + np.arange(-margin, margin+1), 0, len(frames)-1)
        images = torch.from_numpy(frames[indices]).to(device)
        if adapter is None:
            restored = model(images)
        else:
            height, width = images.shape[-2:]
            padded = F.pad(images, (0, -width % 32, 0, -height % 32))
            restored = adapter.predict(model, padded, config)[..., :height, :width]
        for frame in restored[:, 0].cpu().numpy():
            yield np.where(roi, frame, 0)


def classical(record, method, window=11):
    frames, roi = record.frames, record.masks["roi"]
    if method == "temporal_average":
        if window < 1 or window % 2 == 0:
            raise ValueError("The centered temporal-average window must be a positive odd integer")
        for frame in averaged_frames(frames, window):
            yield frame * roi
    elif method == "bm3d":
        from ..methods.bm3d import frames as cuda_frames
        for frame in cuda_frames(frames):
            yield np.where(roi, frame, 0)
    else:
        raise ValueError(f"Unknown classical method {method}")


def denoise(record, method, destination, checkpoint=None, device="cpu", window=11):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    if method in CLASSICAL:
        frames = classical(record, method, window)
    else:
        if checkpoint is None:
            raise ValueError(f"{method} needs a trained checkpoint")
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if state["method"] != method:
            raise ValueError(f"Checkpoint method is {state['method']}, requested {method}")
        model, adapter = build_model(method, state["config"])
        model.to(device).eval()
        model.load_state_dict(state["weights"])
        frames = predictions(record, method, model, adapter, state["config"], device)
    destination.parent.mkdir(parents=True, exist_ok=True)
    scratch = destination.with_suffix(".partial.npy")
    try:
        write_frames(scratch, record, frames)
        scratch.replace(destination)
    finally:
        scratch.unlink(missing_ok=True)


def write_frames(path, record, frames):
    mapping = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=record.frames.shape)
    arrays = np.asarray(mapping)
    try:
        count = 0
        for count, frame in enumerate(frames, 1):
            if not np.isfinite(frame).all():
                raise ValueError(f"Inference returned non-finite pixels in frame {count-1}")
            arrays[count-1] = frame
        if count != len(arrays):
            raise ValueError("Inference returned a different frame count")
        mapping.flush()
    finally:
        del arrays, mapping
