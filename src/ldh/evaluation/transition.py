import numpy as np
from scipy.signal import find_peaks

def find_periodic_derivative_extrema(locator, anchors, valid, fps, *, polarity,
                                     search_fraction=0.10, fit_fraction=0.06):
    """Return (arterial anchor, vessel extremum, fit half-width) for each usable beat.

    The locator is the lightly filtered noisy trace for the vessel of interest.
    Select one local extremum of the requested sign near each arterial anchor.
    Search and fit widths are fractions of the local inter-anchor interval.
    """
    trace = np.asarray(locator, dtype=float)
    anchors = np.asarray(anchors)
    valid = np.asarray(valid, dtype=bool)
    if trace.ndim != 1 or valid.shape != trace.shape or len(trace) < 3:
        raise ValueError("Locator and validity mask must share a one-dimensional frame grid.")
    if (anchors.ndim != 1 or len(anchors) < 2 or anchors.dtype.kind not in "iu"
            or anchors[0] < 0 or anchors[-1] >= len(trace) or np.any(np.diff(anchors) <= 0)):
        raise ValueError("Provide at least two increasing integer anchor frames.")
    if polarity not in (-1, 1):
        raise ValueError("Polarity must be +1 for a rise or -1 for a fall.")
    if (not np.isfinite(fps) or fps <= 0
            or not 0 < search_fraction < 0.5 or not 0 < fit_fraction < 0.5):
        raise ValueError("Use a positive sampling rate and fractions between 0 and 0.5.")

    derivative = polarity * np.gradient(np.where(valid, trace, np.nan), 1 / fps)
    strength = np.where(np.isfinite(derivative), derivative, -np.inf)
    candidates, _ = find_peaks(strength, height=np.nextafter(0.0, 1.0))
    intervals = np.diff(anchors)
    periods = np.r_[intervals[0], (intervals[:-1] + intervals[1:]) / 2, intervals[-1]]
    landmarks = []
    for anchor, period in zip(anchors, periods, strict=True):
        if not valid[anchor]:
            continue
        radius = max(1, round(search_fraction * period))
        half = max(2, round(fit_fraction * period))
        nearby = candidates[np.abs(candidates - anchor) <= radius]
        if not nearby.size:
            continue
        center = max(nearby, key=lambda i: (strength[i], -abs(i - anchor)))
        # A weaker nearby extremum must not replace the systolic transition.
        if (center >= half and center + half < len(trace)
                and valid[center-half:center+half+1].all()
                and np.isfinite(trace[center-half:center+half+1]).all()):
            landmarks.append((int(anchor), int(center), half))
    return landmarks


def fit_local_slopes(trace, landmarks, fps):
    """Fit signed intensity slopes in the fixed windows, in intensity units per second."""
    trace = np.asarray(trace, dtype=float)
    if trace.ndim != 1 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Use a one-dimensional trace and a positive sampling rate.")
    slopes = np.full(len(landmarks), np.nan)
    for i, (_, center, half) in enumerate(landmarks):
        if half < 1 or center - half < 0 or center + half >= len(trace):
            raise ValueError("Slope window lies outside the trace or is too short.")
        values = trace[center-half:center+half+1]
        if np.isfinite(values).all():
            times = np.arange(-half, half + 1) / fps
            slopes[i] = (times @ values) / (times @ times)
    return slopes


def systolic_transition_errors(output_slopes, reference_slopes, *, polarity):
    """Return per-transition retention and absolute relative error."""
    output = np.asarray(output_slopes, dtype=float)
    reference = np.asarray(reference_slopes, dtype=float)
    if output.ndim != 1 or output.shape != reference.shape or polarity not in (-1, 1):
        raise ValueError("Use paired one-dimensional slopes and an explicit rise/fall polarity.")
    eligible = np.isfinite(output) & np.isfinite(reference) & (polarity * reference > 0)
    retention = np.full(reference.shape, np.nan)
    np.divide(output, reference, out=retention, where=eligible)
    return retention, np.abs(retention - 1)
