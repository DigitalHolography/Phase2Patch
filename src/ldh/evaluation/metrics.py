"""The six article metrics, with fixed supports shared across methods."""
from statistics import mean

import numpy as np
from scipy.signal import butter, detrend, sosfiltfilt
from scipy.ndimage import binary_erosion, gaussian_filter

from ..data.recordings import VESSELS, trace
from .transition import find_periodic_derivative_extrema, fit_local_slopes, systolic_transition_errors


def db(ratio):
    return float(10 * np.log10(ratio)) if np.isfinite(ratio) and ratio > 0 else None


def phase_reference(record, mask=None):
    """Mean of the other phase-matched beats and the variance correction."""
    cycles = record.cycles
    if len(cycles) < 4:
        return None, None
    references, correction = [], 0.
    count = len(cycles) - 1
    for cycle in cycles:
        start, stop = cycle
        phase = np.arange(stop-start, dtype=np.float64) / (stop-start)
        for block in np.array_split(phase, 1 + len(phase)//16):
            donors = []
            for first, last in cycles:
                if (first, last) == cycle:
                    continue
                position = first + block * (last-first)
                lo = np.minimum(position.astype(int), last-1)
                hi = np.minimum(lo+1, last-1)
                weight = (position-lo)[:, None, None]
                donors.append(record.frames[lo]*(1-weight) + record.frames[hi]*weight)
            values = np.stack(donors)
            average = values.mean(axis=0)
            differences = values-average
            if mask is not None:
                differences = differences[:, :, mask]
            correction += np.square(differences).sum() / (count*(count-1))
            references.append(average.astype(np.float32))
    reference = np.concatenate(references)
    support_size = reference.size if mask is None else len(reference)*mask.sum()
    return reference, correction/support_size


def reference_psnr(output, start, stop, reference, correction, mask=None):
    if reference is None:
        return None
    squared = 0.
    count = 0
    for i in range(start, stop, 16):
        end = min(i+16, stop)
        residual = output[i:end]-reference[i-start:end-start]
        if mask is not None:
            residual = residual[:, mask]
        squared += np.square(residual).sum(dtype=np.float64)
        count += residual.size
    error = squared/count - correction
    return db(1/error) if error > 0 else None


def ssim(output, reference, indices, *, mask, gt=False):
    """Gaussian-window SSIM averaged over an explicitly supplied ROI."""
    support = np.asarray(mask, dtype=bool)
    if support.shape != output.shape[1:]:
        raise ValueError("SSIM ROI must match the frame geometry")
    if not support.any():
        raise ValueError("SSIM ROI is empty")
    eroded = binary_erosion(support, iterations=5)
    support = eroded if eroded.any() else support
    settings = dict(sigma=1.5, truncate=3.0 if gt else 4.0)
    values = []
    for i in indices:
        x = np.asarray(output[i], dtype=float)
        y = np.asarray(reference[i] if reference.ndim == 3 else reference, dtype=float)
        ux, uy = (gaussian_filter(image, **settings) for image in (x, y))
        vx = np.maximum(gaussian_filter(x*x, **settings)-ux*ux, 0)
        vy = np.maximum(gaussian_filter(y*y, **settings)-uy*uy, 0)
        cov = gaussian_filter(x*y, **settings)-ux*uy
        scores = ((2*ux*uy+.01**2)/(ux*ux+uy*uy+.01**2)
                  * (2*cov+.03**2)/(vx+vy+.03**2))
        values.append(float(scores[support].mean()))
    return mean(values) if values else None


def off_power(frames, fps, frequency, start, stop, clean=None):
    """Full-frame off-harmonic power over the first to last detected peak."""
    count = stop - start
    frequencies = np.fft.rfftfreq(count, 1./fps)
    resolution = fps/count
    keep = frequencies >= max(resolution, frequency/2)
    for harmonic in range(1, 11):
        if harmonic * frequency < fps/2:
            keep &= np.abs(frequencies - harmonic*frequency) > resolution
    window = np.hanning(count).astype(np.float32)
    coordinate = np.linspace(-1, 1, count).astype(np.float32)
    coordinate -= coordinate.mean()
    squared_coordinate = np.square(coordinate).sum()
    total = 0.
    for y in range(0, frames.shape[1], 16):
        values = np.ascontiguousarray(frames[start:stop, y:y+16].transpose(1, 2, 0))
        if clean is not None:
            values = values - clean[start:stop, y:y+16].transpose(1, 2, 0)
        slope = (values @ coordinate) / squared_coordinate
        spectrum = np.fft.rfft((values - values.mean(axis=-1, keepdims=True)
                                - slope[..., None]*coordinate)*window)
        total += np.square(np.abs(spectrum[..., keep])).sum(dtype=np.float64)
    return total


def harmonic_target(values, cycles):
    parts = []
    for start, stop in cycles:
        spectrum = np.fft.rfft(values[start:stop])
        spectrum[11:] = 0
        parts.append(np.fft.irfft(spectrum, n=stop-start))
    return np.concatenate(parts) if parts else np.array([])


def nrmse(output, target):
    if not len(target) or np.ptp(target) <= 1e-12:
        return None
    return float(np.sqrt(np.mean((output - target)**2)) / np.ptp(target))


def beat_error(output, reference, labels, cycles, centroids=None):
    ids = np.unique(labels[labels > 0])
    if len(ids) < 4 or len(cycles) < 2:
        return None
    coordinates = np.array([centroids[i] if centroids else np.argwhere(labels == i).mean(axis=0)[::-1]
                            for i in ids])
    centered = coordinates - coordinates.mean(axis=0)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    order = np.argsort(centered @ axes[0])
    grid = np.arange(128) / 128

    def residuals(movie, group):
        curves = np.array([trace(movie, labels == ids[index]) for index in group])
        scales = curves.mean(axis=1)
        eligible = np.abs(scales) > 1e-12
        if not eligible.any():
            return None
        curve = (curves[eligible] / scales[eligible, None]).mean(axis=0)
        beats = np.array([np.interp(grid, np.arange(b-a)/(b-a), curve[a:b])
                          for a, b in cycles])
        return beats - beats.mean(axis=0)

    ra, rb = [residuals(reference, group) for group in (order[::2], order[1::2])]
    da, db_ = [residuals(output, group) for group in (order[::2], order[1::2])]
    if any(item is None for item in (ra, rb, da, db_)):
        return None
    shared = np.mean(ra * rb)
    if shared <= 1e-12:
        return None
    gain = np.mean(da * rb + db_ * ra) / (2 * shared)
    return float(abs(gain - 1) / (abs(gain) + 1))


def slope_error(output, reference, noisy, record, vessel, retention=False, other_reference=None):
    polarity = 1 if vessel == "artery" else -1
    anchors = record.meta["upstrokes"]
    if len(anchors) < 2:
        return None
    valid = record.valid.copy()
    # Match the previous transition analysis: filter contiguous valid runs so
    # information is never carried across an artifact or recording boundary.
    locator = np.full(len(noisy), np.nan)
    indices = np.flatnonzero(valid)
    cutoff = min(20., .45 * record.fps)
    sos = butter(10, cutoff, fs=record.fps, output="sos")
    for run in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
        if len(run) > 33:
            locator[run] = sosfiltfilt(sos, noisy[run], padlen=33)
    landmarks = find_periodic_derivative_extrema(locator, anchors, valid, record.fps,
                                                 polarity=polarity)
    ratios, errors = systolic_transition_errors(fit_local_slopes(output, landmarks, record.fps),
                       fit_local_slopes(reference, landmarks, record.fps), polarity=polarity)
    values = ratios if retention else errors
    if other_reference is not None:
        slopes = fit_local_slopes(other_reference, landmarks, record.fps)
        values = values[np.isfinite(slopes) & (polarity * slopes > 0)]
    return float(np.nanmean(values)) if np.isfinite(values).any() else None


class RecordingScores:
    def __init__(self, record, selection_only=False):
        self.record = record
        self.clean = record.array("clean.npy")
        self.roi = np.asarray(record.masks["roi"], dtype=bool)
        self.valid = np.flatnonzero(record.valid)
        count = min(48, len(self.valid))
        self.indices = self.valid[np.linspace(0, len(self.valid)-1, count).round().astype(int)]
        self.reference_image = record.frames.mean(axis=0, dtype=np.float64)
        self.selection_only = selection_only
        if not selection_only:
            self.start, self.stop = int(record.peaks[0]), int(record.peaks[-1])
            self.frequency = record.fps / np.median(np.diff(record.peaks))
            self.phase_mean, self.phase_bias = phase_reference(record)
            self.initial_rf = self.power(record.frames)
            self.initial_gt = self.power(record.frames, self.clean) if self.clean is not None else None

    def power(self, frames, clean=None):
        return off_power(frames, self.record.fps, self.frequency, self.start, self.stop, clean)

    def score(self, output, selection_only=False):
        record = self.record
        if output.shape != record.frames.shape:
            raise ValueError("Denoised frames must match the noisy video")
        rf = {"ssim": ssim(output, self.reference_image, self.indices, mask=self.roi)}
        modes = {"rf": rf}
        if not selection_only:
            rf["psnr"] = reference_psnr(output, self.start, self.stop, self.phase_mean, self.phase_bias)
            rf["off_harmonic"] = db(self.initial_rf/max(self.power(output), 1e-12)) if self.initial_rf > 1e-12 else None
            if self.clean is not None:
                mse = mean(float(np.square(output[i]-self.clean[i]).mean(dtype=np.float64)) for i in self.valid)
                modes["gt"] = {"psnr": db(1/mse) if mse else None,
                               "ssim": ssim(output, self.clean, self.indices, mask=self.roi, gt=True),
                               "off_harmonic": db(self.initial_gt/max(self.power(output, self.clean), 1e-12))}
        cycle_indices = np.concatenate([np.arange(a, b) for a, b in record.cycles])
        valid_cycles = record.valid[cycle_indices]
        for vessel in VESSELS:
            mask = record.masks[vessel]
            y, restored = trace(record.frames, mask), trace(output, mask)
            x = trace(self.clean, mask) if self.clean is not None and not selection_only else None
            for mode, result in modes.items():
                reference = y if mode == "rf" else x
                target = harmonic_target(y, record.cycles)[valid_cycles] if mode == "rf" else x[self.valid]
                estimate = restored[cycle_indices][valid_cycles] if mode == "rf" else restored[self.valid]
                errors = {"nrmse": nrmse(estimate, target)}
                if not selection_only:
                    other = (x if mode == "rf" else y) if x is not None else None
                    errors["slope_error"] = slope_error(restored, reference, y, record, vessel,
                                                         other_reference=other)
                    errors["beat_error"] = beat_error(output, record.frames if mode == "rf" else self.clean,
                        record.masks[vessel+"_segments"], record.cycles, record.segment_coordinates.get(vessel))
                result[vessel] = errors
        for result in modes.values():
            result["signal_mean"] = {
                name: mean([result[v][name] for v in VESSELS])
                if all(result[v][name] is not None for v in VESSELS) else None
                for name in result["artery"]
            }
        return modes


def score(record, output, selection_only=False):
    return RecordingScores(record, selection_only).score(output, selection_only)

