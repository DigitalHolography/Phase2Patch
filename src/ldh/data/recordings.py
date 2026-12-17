"""Prepare spatial masks and cardiac timing on a common frame grid."""
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
from matplotlib.figure import Figure
from scipy.ndimage import binary_dilation, zoom

from .cardiac import detect_arterial_peaks
from .segments import segment_mask

VESSELS = ("artery", "vein")
FPS = 37000 / 256
M0_DATASETS = ("doppler_signal/M0_ff", "moment0ff")


def save_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_mapped_array(path):
    """Use a read-only ndarray view of the file mapping without copying the data."""
    # memmap subclass slicing calls may_share_memory in __array_finalize__.
    return np.asarray(np.load(path, mmap_mode="r", allow_pickle=False))


def trace(frames, mask):
    return np.array([frame[mask].mean(dtype=np.float64) for frame in frames])


@dataclass
class Record:
    path: Path

    def __post_init__(self):
        self.path = Path(self.path)
        self.frames = load_mapped_array(self.path / "frames.npy")
        self.meta = json.loads((self.path / "record.json").read_text(encoding="utf-8"))
        with np.load(self.path / "masks.npz") as bundle:
            self.masks = dict(bundle)
        self.valid = np.ones(len(self.frames), dtype=bool)
        self.valid[np.asarray(self.meta["invalid_frames"], dtype=int)] = False
        self.segment_coordinates = {
            vessel: {int(k): tuple(point) for k, point in positions.items()}
            for vessel, positions in self.meta.get("segment_coordinates", {}).items()
        }
        self.peaks = np.asarray(self.meta["peaks"])

    @property
    def fps(self):
        return self.meta["fps"]

    @property
    def cycles(self):
        peaks = self.peaks.tolist()
        return list(zip(peaks[:-1], peaks[1:]))

    def array(self, filename):
        path = self.path / filename
        return load_mapped_array(path) if path.is_file() else None


def records(path):
    path = Path(path)
    folders = [path] if (path / "frames.npy").is_file() else [
        p for p in sorted(path.iterdir()) if (p / "frames.npy").is_file()
    ]
    if not folders:
        raise ValueError(f"No prepared recordings in {path}")
    return [Record(folder) for folder in folders]


@lru_cache(maxsize=2)
def native_inverse(height, stored_height):
    """Invert the vertical cubic resize used by the article's square HDF5 exports."""
    forward = zoom(np.eye(height), (stored_height / height, 1), order=3)
    return np.linalg.pinv(forward)


def mask_file(folder, stem):
    png = folder / f"{stem}.png"
    return png if png.is_file() else folder / f"{stem}.npy"


def read_mask_values(path):
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    values = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    if values is None:
        raise ValueError(f"Could not decode mask {path}")
    return values


def read_mask(path, shape, stored_shape):
    values = read_mask_values(path)
    if path.suffix == ".png":
        if values.ndim == 3:
            foreground = values[..., :3].max(axis=-1) > 0
            values = foreground & (values[..., 3] != 0) if values.shape[-1] == 4 else foreground
        if values.shape not in (shape, stored_shape):
            values = cv2.resize((values > 0).astype(np.uint8), stored_shape[::-1],
                                interpolation=cv2.INTER_NEAREST)
    if values.shape != shape and values.shape == stored_shape:
        values = zoom((values > 0).astype(np.uint8),
                      (shape[0] / stored_shape[0], 1), order=0, prefilter=False)
    if values.shape != shape:
        raise ValueError(f"{path}: mask geometry {values.shape} differs from {shape}")
    return values > 0


def mask_paths(folder, region):
    mask_folder = folder / "masks"
    direct = [mask_file(mask_folder, region), mask_file(folder, region)]
    if region in VESSELS:
        direct.insert(0, mask_folder / f"retinal_{region}_manual.png")
        direct += [folder / "manual" / f"{prefix}_{region}_mask.png"
                   for prefix in ("retinal", "retina")]
    elif region == "choroid":
        direct.insert(0, mask_folder / "choroidal_vessels.png")
        direct += [folder / "pseudo" / name for name in (
            "choroidal_vessel_segmentation_vessel_mask_raw.png",
            "choroidal_vessel_segmentation_choroidal_vessel_mask.png")]
    return next((path for path in direct if path.is_file()), None)


def save_signals(destination, frames, masks, meta):
    signals = {name: trace(frames, mask) for name, mask in masks.items()
               if mask.dtype == bool and name not in ("roi",) and mask.any()}
    for vessel in VESSELS:
        labels = masks[f"{vessel}_segments"]
        for index in range(1, int(labels.max()) + 1):
            signals[f"{vessel}_{index}"] = trace(frames, labels == index)
    t = np.arange(len(frames)) / meta["fps"]
    np.savetxt(destination / "signals.csv", np.column_stack([t, *signals.values()]),
               delimiter=",", header="seconds," + ",".join(signals), comments="")
    fig = Figure(figsize=(10, 4), layout="constrained")
    ax = fig.subplots()
    for name in VESSELS:
        ax.plot(t, signals[name], label=name)
    for peak in meta["peaks"]:
        ax.axvline(t[peak], color="black", alpha=.35)
    if meta["artifacts"]:
        ax.scatter(t[meta["artifacts"]], signals["artery"][meta["artifacts"]],
                   s=9, color="red", label="Flagged frames")
    ax.set(xlabel="Time (s)", ylabel="Normalized intensity")
    ax.legend()
    fig.savefig(destination / "cycles.png", dpi=130)


def prepare_measure(folder, destination, fps, circle, native_height=None):
    paths = sorted(folder.glob("*.h5"))
    npy = folder / "m0.npy"
    if npy.is_file():
        frames = np.load(npy).astype(np.float32)
    else:
        if len(paths) != 1:
            raise ValueError(f"{folder}: use one HDF5 export or m0.npy")
        with h5py.File(paths[0]) as h5:
            key = next((k for k in M0_DATASETS if k in h5), None)
            if key is None:
                raise ValueError(f"{paths[0]}: missing flat-field M0")
            frames = np.asarray(h5[key], dtype=np.float32)
    if frames.ndim != 3 or not np.isfinite(frames).all():
        raise ValueError(f"{folder}: expected finite M0 frames in time, height, width order")
    stored_shape = frames.shape[1:]
    native_height = native_height or stored_shape[0]
    if not 0 < native_height <= stored_shape[0]:
        raise ValueError("Native height must be positive and no larger than stored height")
    shape = (native_height, stored_shape[1])
    path = mask_paths(folder, "roi")
    if path:
        stored_roi = read_mask(path, stored_shape, stored_shape)
    else:
        if circle is None:
            raise ValueError(f"{folder}: provide roi.png, roi.npy or --circle CX CY RADIUS")
        x, y, radius = circle
        if not np.isfinite(circle).all() or radius <= 0:
            raise ValueError("Circle coordinates must be finite and its radius positive")
        # OpenCV's rasterization matches the diaphragm used for the square exports.
        aperture = np.zeros(stored_shape, dtype=np.uint8)
        cv2.circle(aperture, (round(x), round(y)), round(radius), 1, thickness=-1)
        stored_roi = aperture.astype(bool)

    def native_mask(mask):
        if shape == stored_shape:
            return mask
        return zoom(mask.astype(np.uint8), (shape[0]/stored_shape[0], 1),
                    order=0, prefilter=False).astype(bool)

    roi = native_mask(stored_roi)
    masks = {"roi": roi}
    stored_masks = {}
    for name in ("artery", "vein", "choroid"):
        path = mask_paths(folder, name)
        if path is None:
            raise ValueError(f"{folder}: missing {name} annotation")
        stored_masks[name] = read_mask(path, stored_shape, stored_shape)
        manual = path.name == f"retinal_{name}_manual.png" or path.parent.name == "manual"
        if name in VESSELS and manual and shape == stored_shape:
            # Native manual annotations can extend beyond the imaging aperture.
            stored_masks[name] &= stored_roi
        masks[f"raw_{name}"] = native_mask(stored_masks[name]) & roi
    for name in ("artery", "vein", "aliased_artery"):
        path = folder / "masks" / f"choroidal_{name}_pseudo.png"
        if not path.is_file():
            path = folder / "pseudo" / f"choroidal_artery_vein_segmentation_choroidal_{name}_mask.png"
        if path.is_file():
            mask = read_mask(path, shape, stored_shape) & roi
            if mask.any():
                masks[f"raw_choroid_{name}"] = mask
    count = sum(masks[f"raw_{name}"].astype(int) for name in ("artery", "vein", "choroid"))
    for name in ("artery", "vein", "choroid"):
        masks[name] = masks[f"raw_{name}"] & (count == 1)
        if not masks[name].any():
            raise ValueError(f"{folder}: empty disjoint {name} mask")
    retinal = stored_masks["artery"] | stored_masks["vein"]
    yy, xx = np.ogrid[-2:3, -2:3]
    margin = binary_dilation(retinal, structure=(xx**2 + yy**2 <= 4))
    masks["background"] = native_mask(stored_roi & ~(margin | stored_masks["choroid"]))
    for name in VESSELS:
        bundles, _, _, _ = segment_mask(masks[name], (128,))
        masks[f"{name}_segments"] = bundles[128][0]
    if not stored_roi.any():
        raise ValueError(f"{folder}: empty imaging diaphragm")
    scale = max(float(frame[stored_roi].max()) for frame in frames)
    if scale <= 0:
        raise ValueError(f"{folder}: no positive intensity in the diaphragm")
    timing_mask = stored_masks["artery"] & stored_roi
    arterial = np.array([np.maximum(frame[timing_mask], 0).mean(dtype=np.float64)
                         for frame in frames]) / scale
    timing = detect_arterial_peaks(arterial, fps)
    if len(timing["peaks"]) < 3:
        raise ValueError(f"{folder}: fewer than two complete cardiac cycles")
    if shape != stored_shape:
        inverse = native_inverse(native_height, stored_shape[0])
        restored = np.empty((len(frames), *shape), dtype=np.float32)
        for start in range(0, len(frames), 16):
            restored[start:start+16] = np.clip((inverse[None] @ frames[start:start+16]) / scale, 0, 1)
        frames = restored
    else:
        np.maximum(frames, 0, out=frames)
        frames /= scale
    frames *= roi
    meta = dict(fps=fps, scale=scale, peaks=timing["peaks"].tolist(),
                upstrokes=timing["upstrokes"].tolist(),
                artifacts=np.flatnonzero(timing["artifact_mask"]).tolist())
    indices = np.arange(len(frames))
    inside_cycles = (indices >= timing["peaks"][0]) & (indices < timing["peaks"][-1])
    meta["invalid_frames"] = np.flatnonzero(~inside_cycles | timing["artifact_mask"]).tolist()
    destination.mkdir(parents=True, exist_ok=False)
    np.save(destination / "frames.npy", frames)
    np.savez_compressed(destination / "masks.npz", **masks)
    save_signals(destination, frames, masks, meta)
    save_json(destination / "record.json", meta)


def prepare(source, output, fps=FPS, circle=None, native_height=None):
    source = Path(source)

    def has_recording(path):
        return path.is_dir() and ((path / "m0.npy").is_file() or any(path.glob("*.h5")))

    folders = [source] if has_recording(source) else [p for p in sorted(source.iterdir()) if has_recording(p)]
    if not folders:
        raise ValueError(f"No measurement subfolders in {source}")
    for folder in folders:
        prepare_measure(folder, Path(output) / folder.name, fps, circle, native_height)
