"""Render the two-row comparison used in the article."""
import json
from importlib.resources import files

import cv2
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import ConnectionPatch, Rectangle
from scipy.ndimage import label

from ..data.recordings import trace
from ..evaluation.metrics import db, harmonic_target, nrmse, phase_reference, reference_psnr, slope_error, ssim

PANELS = (
    ("noisy", "Noisy input", "#263746"), ("phase2patch", "Phase2Patch", "#009688"),
    ("temporal_average-11", "Temporal avg (11)", "#4c956c"),
    ("temporal_average-21", "Temporal avg (21)", "#3d7051"), ("bm3d", "BM3D", "#8f702e"),
    ("clean", "Ground truth", "#455a64"), ("udvd", "UDVD", "#7a4fa3"),
    ("stbn", "STBN", "#e5a000"), ("structn2v", "StructN2V", "#2f6fbd"),
    ("neighbor2neighbor", "Neighbor2Neighbor", "#c44e52"),
)
ABLATION_PANELS = (PANELS[0], PANELS[1],
                   ("full_frame", "Phase-matched\nfull frame", "#2878b5"),
                   ("random_patch", "Random-patch", "#a15cb0"),
                   ("average_patch", "Mean-patch", "#c47d24"))
LAYOUTS = json.loads(files(__package__).joinpath("article_layouts.json").read_text(encoding="utf-8"))
RED = "#e62b2b"
DPI = 220


def fixed_artery_segment(artery, box):
    """Use the same connected-component ranking as the source figure."""
    x0, y0, x1, y1 = box
    components, count = label(artery[y0:y1, x0:x1])
    best, best_rank = None, -1.
    for index in range(1, count + 1):
        component = components == index
        coordinates = np.argwhere(component)
        area = len(coordinates)
        if area < 8:
            continue
        eigenvalues = np.maximum(np.linalg.eigvalsh(np.cov(coordinates, rowvar=False)), 1e-6)
        elongation = np.sqrt(eigenvalues[-1] / eigenvalues[0])
        fill_penalty = 1. + 30. * max(area / component.size - .16, 0.)
        rank = area * min(elongation, 12.) / fill_penalty
        if rank > best_rank:
            best, best_rank = component, rank
    if best is None:
        raise ValueError("The article's artery box contains no connected segment")
    selected = np.zeros_like(artery)
    selected[y0:y1, x0:x1] = best
    return selected


def default_geometry(record, frame, crop, segment, ablation=False):
    noisy = record.frames
    artery = record.masks["artery"]
    height, width = artery.shape
    layout = LAYOUTS.get(record.path.name, {})
    if ablation:
        layout = layout.get("ablation", layout)
    if (height, width) != (320, 512) or layout.get("signal_frame_range", [0, 0])[1] > len(noisy):
        layout = {}
    frame = layout.get("frame_index", len(noisy)//2) if frame is None else frame
    labels = record.masks["artery_segments"]
    ids, areas = np.unique(labels[labels > 0], return_counts=True)
    if segment is not None and segment not in ids:
        raise ValueError(f"Unknown artery segment {segment}")
    if layout.get("segment_box") and segment is None and (crop is None or list(crop) == layout["crop"]):
        artery = fixed_artery_segment(artery, layout["segment_box"])
    elif ids.size:
        artery = labels == (segment if segment is not None else ids[np.argmax(areas)])
    y, x = np.argwhere(artery).mean(axis=0).astype(int)
    crop = crop or layout.get("crop", (max(0, x-48), max(0, y-48), min(width, x+48), min(height, y+48)))
    x0, y0, x1, y1 = crop
    if not 0 <= frame < len(noisy) or not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("Comparison frame or crop lies outside the recording")
    return frame, crop, artery, slice(*layout.get("signal_frame_range", (0, len(noisy))))


def panel_axes(figure, width, height, index):
    """Place panels on the original publication canvas, in reference pixels."""
    row, col = divmod(index, 5)
    x = (79, 795, 1511, 2227, 2943)[col]
    top = (9, 1001)[row]
    image_size = 704
    trace_height = 250

    def axis(y, h):
        return figure.add_axes([x / width, 1 - (y + h) / height, image_size / width, h / height])

    return axis(top, image_size), axis(top + image_size, trace_height)


def image_annotations(record, movies):
    """Use ROI SSIM for both figure annotations and article tables."""
    noisy, clean = record.frames, movies["clean"]
    roi = record.masks["roi"]
    if clean is None:
        spatial_reference = noisy.mean(axis=0, dtype=np.float64)
        valid = np.flatnonzero(record.valid)
        indices = valid[np.linspace(0, len(valid)-1, min(48, len(valid))).round().astype(int)]
        phase_mean, phase_bias = phase_reference(record, roi)
        for key, movie in movies.items():
            if movie is not None:
                yield key, (ssim(movie, spatial_reference, indices, mask=roi),
                            reference_psnr(movie, record.peaks[0], record.peaks[-1], phase_mean, phase_bias, roi))
    else:
        for key, movie in movies.items():
            if movie is None or key == "clean":
                continue
            squared = 0.
            for start in range(0, len(movie), 8):
                block = movie[start:start+8, roi].astype(np.float64)
                block -= clean[start:start+8, roi]
                squared += np.square(block).sum()
            yield key, (ssim(movie, clean, range(len(movie)), gt=True, mask=roi),
                        db(len(movie)*roi.sum()/squared) if squared else None)


def comparison_limits(record):
    """Use one display scale from the noisy time average inside the recording ROI."""
    low, high = np.percentile(record.frames.mean(axis=0)[record.masks["roi"]], [1., 99.5])
    return low, max(high, low + 1e-8)


def comparison_figure(record, outputs, destination, frame=None, crop=None, segment=None,
                      ablation=False):
    noisy, clean = record.frames, record.array("clean.npy")
    movies = dict(outputs, noisy=noisy, clean=clean)
    annotations = dict(image_annotations(record, movies))
    frame, crop, artery, window = default_geometry(record, frame, crop, segment, ablation)
    x0, y0, x1, y1 = crop
    reference = clean if clean is not None else noisy
    low, high = comparison_limits(record)
    noisy_trace = trace(noisy, artery)
    template = trace(reference, artery)
    time = (np.arange(len(noisy)) / record.fps)[window]
    curves = {key: trace(movie, artery) for key, movie in movies.items() if movie is not None}
    lower = min(curve[window].min() for curve in curves.values())
    upper = max(curve[window].max() for curve in curves.values())
    pad = max((upper - lower) * .08, 1e-5)
    cycles = record.cycles
    indices = np.concatenate([np.arange(a, b) for a, b in cycles])
    valid = record.valid[indices]
    rf_target = harmonic_target(noisy_trace, cycles)[valid]
    synthetic = clean is not None
    width, height = 3657, 1035 if ablation else 2027
    figure = Figure(figsize=(width / DPI, height / DPI), dpi=DPI, facecolor="white")

    for index, (key, title, color) in enumerate(ABLATION_PANELS if ablation else PANELS):
        image, signal = panel_axes(figure, width, height, index)
        movie = movies.get(key)
        if movie is None:
            image.axis("off")
            signal.axis("off")
            message = "Ground truth not available" if key == "clean" else f"{title} not available"
            image.text(.5, .33, message, ha="center", va="center", color="#555555", fontsize=16.2)
            continue

        frame_image = movie[frame]
        style = dict(cmap="gray", vmin=low, vmax=high, aspect="auto",
                     interpolation="nearest" if frame_image.shape[0] == frame_image.shape[1] else "bilinear")
        image.imshow(frame_image, **style)
        image.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, edgecolor=RED, linewidth=2.5))
        inset = image.inset_axes([0., 0., .47, .47])
        inset.imshow(frame_image[y0:y1, x0:x1], **style)
        local = artery[y0:y1, x0:x1]
        if local.any() and not local.all() and min(local.shape) > 1:
            inset.contour(local, levels=[.5], colors=["#d62728"], linewidths=1.15)
        inset.set(xticks=[], yticks=[])
        for spine in inset.spines.values():
            spine.set(color=RED, linewidth=2.5)
        image.add_artist(ConnectionPatch((x0, y1), (1, 1), image.transData, inset.transAxes,
                                         color=RED, linewidth=1., linestyle=(0, (3, 2)), zorder=5))
        image.text(.02, .98, title, transform=image.transAxes, va="top", fontsize=22, color="white",
                   bbox=dict(facecolor="black", alpha=.35, edgecolor="none", pad=1.2))
        image.set(xticks=[], yticks=[])
        for spine in image.spines.values():
            spine.set(color="#303030", linewidth=.6)

        curve = curves[key]
        if key not in ("noisy", "clean"):
            signal.plot(time, template[window], color="#9ca3aa", lw=1., alpha=.9)
        signal.plot(time, curve[window], color=color, lw=1.25)
        signal.set(xlim=(time[0], time[-1]), ylim=(lower-pad, upper+2.35*pad))
        signal.grid(axis="y", color="#e4e7e9", lw=.55)
        signal.spines[["top", "right"]].set_visible(False)
        signal.tick_params(labelsize=4.67, length=2, labelbottom=ablation or index >= 5, labelleft=index % 5 == 0)
        if index % 5 == 0:
            signal.set_ylabel("Artery", fontsize=5.2, color=color, labelpad=2)
        if ablation or index >= 5:
            signal.set_xlabel("Time (s)", fontsize=5.67)
        if key == "clean":
            continue

        spatial, restoration = annotations[key]
        spatial_text = "—" if spatial is None else f"{spatial:.3f}"
        restoration_text = "—" if restoration is None else f"{restoration:.1f} dB"
        image_label = f"SSIM{'ᴿᶠ' if not synthetic else ''} {spatial_text}\n{'PSNR' if synthetic else 'uPSNR'} {restoration_text}"
        image.text(.985, .02, image_label, transform=image.transAxes, ha="right", va="bottom",
                   fontsize=15.6, color="white", bbox=dict(facecolor="black", alpha=.62, edgecolor="none", boxstyle="round,pad=.22"))
        error = nrmse(curve[record.valid], template[record.valid]) if synthetic else nrmse(curve[indices][valid], rf_target)
        retention = slope_error(curve, template, noisy_trace, record, "artery",
                                other_reference=noisy_trace if synthetic else None)
        err_text = "—" if error is None else f"{error:.3f}"
        slope_text = "—" if retention is None else f"{retention:.3f}"
        suffix = "" if synthetic else "ᴿᶠ"
        signal.text(.98, .95, f"NRMSE{suffix} {err_text}  |  SSR err. {slope_text}",
                    transform=signal.transAxes, ha="right", va="top", fontsize=12.8, color=color,
                    bbox=dict(facecolor="white", alpha=.82, edgecolor="none", pad=1.))
    for path in (destination, destination.with_suffix(".pdf")):
        temporary = path.with_suffix(".tmp" + path.suffix)
        figure.savefig(temporary, dpi=DPI)
        temporary.replace(path)


def comparison_video(record, outputs, path):
    """Use article panel order with unscaled native-resolution video tiles."""
    movies = dict(outputs, noisy=record.frames, clean=record.array("clean.npy"))
    count, height, width = record.frames.shape
    low, high = comparison_limits(record)
    span = high - low
    staging = path.with_suffix(".tmp.avi")
    writer = cv2.VideoWriter(str(staging), cv2.VideoWriter_fourcc(*"MJPG"), record.fps,
                             (5*width, 2*height))
    try:
        if not writer.isOpened():
            raise RuntimeError(f"Cannot write {path}")
        for index in range(count):
            canvas = np.zeros((2*height, 5*width, 3), dtype=np.uint8)
            for slot, (key, title, _) in enumerate(PANELS):
                row, col = divmod(slot, 5)
                tile = canvas[row*height:(row+1)*height, col*width:(col+1)*width]
                movie = movies.get(key)
                if movie is not None:
                    tile[:] = np.rint(255*np.clip((movie[index]-low)/span, 0, 1)).astype(np.uint8)[..., None]
                elif key == "clean":
                    title = "Ground truth not available"
                cv2.putText(tile, title, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, .78, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(tile, title, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, .78, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(canvas)
    finally:
        writer.release()
    capture = cv2.VideoCapture(str(staging))
    try:
        ok, first = capture.read()
        if (not ok or first.shape[:2] != (2*height, 5*width)
                or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != count
                or abs(capture.get(cv2.CAP_PROP_FPS)-record.fps) > .05):
            raise RuntimeError(f"Comparison AVI verification failed for {path}")
    finally:
        capture.release()
    staging.replace(path)
