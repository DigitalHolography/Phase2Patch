"""Generate the synthetic speckle cohort from prepared M0 recordings."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.signal import butter, detrend, sosfiltfilt

from .recordings import records, save_json, trace

LOOKS = 80
SIGMA = .65
SEED = 2026
PAIR_SEED = 12026
BLOCK = 16
PAIR_BLOCK = 8

def _spatial_speckle(shape, roi, looks, spatial_sigma, rng):
    """Unit-mean multi-look speckle with spatial but no temporal correlation."""
    speckle = np.zeros(shape, dtype=np.float32)
    roi = np.asarray(roi, dtype=bool)
    for _ in range(looks):
        real = rng.normal(0.0, 1.0, shape).astype(np.float32)
        imag = rng.normal(0.0, 1.0, shape).astype(np.float32)
        if spatial_sigma:
            sigma = (0.0, spatial_sigma, spatial_sigma)
            gaussian_filter(real, sigma=sigma, mode="wrap", output=real)
            gaussian_filter(imag, sigma=sigma, mode="wrap", output=imag)
        intensity = real * real + imag * imag
        frame_means = intensity[:, roi].mean(axis=1)
        if not np.all(np.isfinite(frame_means) & (frame_means > 0)):
            raise ValueError("Generated speckle field has invalid mean intensity")
        intensity /= frame_means[:, None, None]
        speckle += intensity
    speckle /= looks
    return speckle


def _lowpass_relative(trace, fps, cutoff_hz, order):
    """Return a zero-phase low-pass trace normalized to temporal mean one."""
    nyquist = .5 * float(fps)
    if not 0 < cutoff_hz < nyquist:
        raise ValueError(
            f"lowpass-cutoff-hz must lie between 0 and Nyquist ({nyquist:g} Hz)"
        )
    values = np.asarray(trace, dtype=np.float64)
    filtered = sosfiltfilt(
        butter(order, cutoff_hz, btype="lowpass", fs=fps, output="sos"), values,
    )
    mean = float(filtered.mean())
    if not np.isfinite(filtered).all() or mean <= 0:
        raise ValueError("Low-pass regional signal is non-finite or has nonpositive mean")
    return filtered


def _remove_linear_trend(values):
    """Remove the fitted linear component while preserving mean one."""
    values = np.asarray(values, dtype=np.float64)
    result = detrend(values, type="linear") + values.mean()
    return result / result.mean()


def _local_background_contrast(baseline, background_mask, roi, smoothing_sigma):
    """Inpaint vessels from the nearest prepared background, then derive contrast."""
    candidates = np.asarray(background_mask, bool) & np.asarray(roi, bool)
    if not candidates.any():
        raise ValueError("Prepared background mask is empty inside the ROI")
    _, indices = distance_transform_edt(~candidates, return_indices=True)
    local_background = np.asarray(baseline, dtype=np.float32)[tuple(indices)]
    if smoothing_sigma:
        local_background = gaussian_filter(
            local_background, sigma=smoothing_sigma, mode="nearest",
        )
    local_background = np.where(roi, local_background, 0).astype(np.float32)
    contrast = np.where(
        roi, np.maximum(np.asarray(baseline, dtype=np.float32) - local_background, 0), 0,
    ).astype(np.float32)
    # This floor is never brighter than the original mean image. Where the
    # estimated background exceeds the baseline, contrast is zero and the
    # baseline itself remains the floor.
    floor = (np.asarray(baseline, dtype=np.float32) - contrast).astype(np.float32)
    return local_background, contrast, floor




def synthesize_measure(record, destination, seed, pair_seed):
    rng = np.random.default_rng(seed)
    frames, masks = record.frames, record.masks
    roi = masks["roi"]
    baseline = frames.mean(axis=0, dtype=np.float64).astype(np.float32)
    _, contrast, floor = _local_background_contrast(baseline, masks["background"], roi, 1.)
    subtype_names = [f"raw_choroid_{name}" for name in ("artery", "vein", "aliased_artery")]
    choroid = subtype_names if all(name in masks for name in subtype_names) else ["raw_choroid"]
    regions = ["raw_artery", "raw_vein", *choroid]
    trend = int(rng.choice((-1, 1))) * .10 * np.linspace(-.5, .5, len(frames))
    components = []
    supports = []
    for name in regions:
        mask = masks[name]
        signal = _remove_linear_trend(_lowpass_relative(trace(frames, mask), record.fps, 10., 4))
        signal += trend
        softened = gaussian_filter(mask.astype(np.float32), 1., mode="constant") * roi
        supports.append(softened > 0)
        weighted = softened * contrast
        effective = weighted[mask].mean()
        if effective <= np.finfo(np.float32).eps or signal.min() <= 0:
            raise ValueError(f"{record.path.name}: invalid synthetic modulation for {name}")
        gain = float(baseline[mask].mean()) / float(effective)
        if signal.min() < 1.:
            gain = min(gain, 1. / (1. - signal.min()))
        factors = np.maximum(1. + gain * (signal - 1.), 0.).astype(np.float32)
        components.append((factors, softened))
    support = np.logical_or.reduce(supports)

    def clean_block(start, stop):
        values = np.broadcast_to(baseline, (stop - start, *baseline.shape)).copy()
        for factors, softened in components:
            values += (factors[start:stop, None, None] - 1.) * softened * contrast
        values[:, support] = np.maximum(values[:, support], floor[support])
        return np.where(roi, values, 0.)

    blocks = [(start, min(start + BLOCK, len(frames))) for start in range(0, len(frames), BLOCK)]
    scale = min(1., .9 / max(float(clean_block(start, stop).max()) for start, stop in blocks))
    destination.mkdir(parents=True)
    names = ("frames.npy", "clean.npy", "paired.npy")
    mappings = [np.lib.format.open_memmap(destination / name, mode="w+",
                                         dtype=np.float32, shape=frames.shape) for name in names]
    noisy, clean, paired = map(np.asarray, mappings)
    for start, stop in blocks:
        block = clean_block(start, stop) * scale
        clean[start:stop] = block
        multiplier = _spatial_speckle(block.shape, roi, LOOKS, SIGMA, rng)
        noisy[start:stop] = np.clip(block * multiplier, 0., 1.)
    pair_rng = np.random.default_rng(pair_seed)
    for start in range(0, len(frames), PAIR_BLOCK):
        stop = min(start + PAIR_BLOCK, len(frames))
        multiplier = _spatial_speckle(clean[start:stop].shape, roi, LOOKS, SIGMA, pair_rng)
        paired[start:stop] = np.clip(clean[start:stop] * multiplier, 0., 1.)
    for mapping in mappings:
        mapping.flush()
    del noisy, clean, paired, mapping, mappings
    np.savez_compressed(destination / "masks.npz", **masks)
    save_json(destination / "record.json", dict(record.meta, scale=1.,
              artifacts=np.flatnonzero(~record.valid).tolist(), segment_coordinates=record.segment_coordinates,
              synthetic=dict(looks=LOOKS, sigma=SIGMA, seed=int(seed), pair_seed=int(pair_seed), clean_scale=scale)))


def synthesize(source, destination):
    cohort = records(source)
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    seeds = np.random.SeedSequence(SEED).spawn(len(cohort))
    pair_seeds = np.random.SeedSequence(PAIR_SEED).spawn(len(cohort))
    with TemporaryDirectory(prefix=".synthesize-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "cohort"
        for record, seed, pair in zip(cohort, seeds, pair_seeds, strict=True):
            print(f"Synthesizing {record.path.name}", flush=True)
            synthesize_measure(record, staging / record.path.name,
                               seed.generate_state(1)[0], pair.generate_state(1)[0])
        save_json(staging / "manifest.json", dict(source=str(Path(source).resolve()),
                  recordings=[record.path.name for record in cohort], seed=SEED, pair_seed=PAIR_SEED))
        staging.rename(destination)
