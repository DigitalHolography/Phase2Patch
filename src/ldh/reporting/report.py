"""Compact reports, comparison videos and article figures."""
import cv2
import numpy as np
from matplotlib.figure import Figure

from ..data.recordings import VESSELS, save_json, trace

IMAGE_METRICS = ("psnr", "ssim", "off_harmonic")
SIGNAL_METRICS = ("nrmse", "slope_error", "beat_error")
LABELS = dict(psnr="PSNR / uPSNR (dB)", ssim="ROI SSIM",
              off_harmonic="Off-harmonic reduction (dB)", nrmse="NRMSE",
              slope_error="Systolic slope retention error", beat_error="Coherent beat variation error")


def video_comparison(path, record, output):
    noisy = record.frames
    reference = record.array("clean.npy")
    movies = [noisy, output] + ([reference] if reference is not None else [])
    names = ("Noisy", "Denoised", "Reference")
    low, high = np.percentile(noisy.mean(axis=0)[record.masks["roi"]], [1, 99.5])
    width, height = noisy.shape[2] * len(movies), noisy.shape[1]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"),
                             record.fps, (width + width % 2, height + height % 2))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create {path}")
    try:
        for frames in zip(*movies, strict=True):
            panels = []
            for frame, label in zip(frames, names):
                normalized = (frame - low) / max(high-low, 1e-8)
                pixels = np.rint(255*np.clip(normalized, 0, 1)).astype(np.uint8)
                image = cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR)
                cv2.putText(image, label, (5, 19), cv2.FONT_HERSHEY_SIMPLEX,
                            .5, (255, 255, 255), 1, cv2.LINE_AA)
                panels.append(image)
            frame = np.concatenate(panels, axis=1)
            writer.write(cv2.copyMakeBorder(frame, 0, height % 2, 0, width % 2,
                                            cv2.BORDER_CONSTANT))
    finally:
        writer.release()


def denoising_report(folder, record, output, metrics, *, video=False):
    clean = record.array("clean.npy")
    fig = Figure(figsize=(9, 5), layout="constrained")
    axes = fig.subplots(2, 1, sharex=True)
    t = np.arange(len(output)) / record.fps
    for axis, vessel in zip(axes, VESSELS):
        mask = record.masks[vessel]
        axis.plot(t, trace(record.frames, mask), label="Noisy", alpha=.5)
        axis.plot(t, trace(output, mask), label="Denoised")
        if clean is not None:
            axis.plot(t, trace(clean, mask), label="Reference", alpha=.7)
        axis.set_ylabel(vessel.capitalize())
        axis.legend(loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    fig.savefig(folder / "denoising.png", dpi=130)
    if video:
        video_comparison(folder / "comparison.avi", record, output)
    save_json(folder / "metrics.json", metrics)


def tradeoffs(rows, destination):
    """One figure per metric pair, with panels for the available cohorts."""
    cohorts = list(dict.fromkeys((r["cohort"], r["mode"]) for r in rows))
    for image in IMAGE_METRICS:
        for signal in SIGNAL_METRICS:
            fig = Figure(figsize=(4.5 * len(cohorts), 4.5), layout="constrained")
            for ax, (cohort, mode) in zip(fig.subplots(1, len(cohorts), squeeze=False)[0], cohorts):
                groups = {}
                for row in rows:
                    if (row["cohort"], row["mode"]) != (cohort, mode):
                        continue
                    x, y = row[image], row[signal]
                    if None not in (x, y):
                        groups.setdefault(row["method"], []).append((x, y))
                trajectory = []
                for name, values in groups.items():
                    mean = np.mean(values, axis=0)
                    deviation = np.std(values, axis=0, ddof=1) if len(values) > 1 else (0., 0.)
                    temporal = name.startswith("temporal_average-")
                    ax.errorbar(*mean, xerr=deviation[0], yerr=deviation[1],
                                fmt="o", alpha=.8, color=".55" if temporal else None,
                                markersize=4, capsize=2)
                    label = name
                    if temporal:
                        window = int(name.rsplit("-", 1)[-1])
                        trajectory.append((window, *mean))
                        label = str(window)
                    ax.annotate(label, mean, xytext=(4, 4), textcoords="offset points", fontsize=7)
                if trajectory:
                    _, x, y = zip(*sorted(trajectory))
                    ax.plot(x, y, color=".6", linewidth=1, zorder=0)
                ax.grid(alpha=.2)
                ax.set(title=f"{cohort} ({mode.upper()})", xlabel=LABELS[image], ylabel=LABELS[signal])
            fig.savefig(destination / f"{image}-vs-{signal}.png", dpi=150)

