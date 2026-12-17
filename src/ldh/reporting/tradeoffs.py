"""Render grouped article trade-off plots from the saved coordinates."""

from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# This text-box gap matches the visible gap in the article reference at 250 dpi.
LEGEND_GAP_POINTS = 38.5
METHODS = {
    "phase2patch": ("Phase2Patch", "#009e73"),
    "udvd": ("UDVD", "#e69f00"),
    "neighbor2neighbor": ("Neighbor2Neighbor", "#7b4ab5"),
    "blind2unblind": ("Blind2Unblind", "#d95f5f"),
    "bm3d": ("BM3D", "#0072b2"),
    "structn2v": ("StructN2V", "#cc79a7"),
    "stbn": ("STBN", "#333333"),
    "noise2noise": ("Noise2Noise", "#8c6d31"),
}


def draw_panel(axis, rows, x_label, y_label, title):
    points = {row["method"]: tuple(float(row[key]) for key in ("x_mean", "y_mean", "x_sd", "y_sd"))
              for row in rows}
    windows = sorted((method for method in points if method.startswith("temporal_average-")),
                     key=lambda method: int(method.rsplit("-", 1)[1]))
    x, y, x_sd, y_sd = zip(*(points[method] for method in windows), strict=True) if windows else ([], [], [], [])
    axis.errorbar(x, y, xerr=x_sd, yerr=y_sd, fmt="none", ecolor="#7f7f7f",
                  elinewidth=.75, alpha=.27, zorder=1)
    axis.plot(x, y, color="#777777", linewidth=1.35, marker="o", markersize=5,
              markeredgecolor="white", markeredgewidth=.55, zorder=2,
              label="Temporal-averaging trajectory")

    for method, (label, color) in METHODS.items():
        if method in points:
            x, y, x_sd, y_sd = points[method]
            axis.errorbar(x, y, xerr=x_sd, yerr=y_sd, fmt="none", ecolor=color,
                          elinewidth=.85, alpha=.32, zorder=1)
            axis.errorbar(x, y, fmt="o", markersize=8.5, color=color, markeredgecolor="black",
                          markeredgewidth=.8, zorder=3, label=label)

    for means, errors, set_limits in ((0, 2, axis.set_xlim), (1, 3, axis.set_ylim)):
        low = min(value[means] - value[errors] for value in points.values())
        high = max(value[means] + value[errors] for value in points.values())
        margin = .045 * max(high - low, 1e-8)
        set_limits(low - margin, high + margin)
    axis.set_xlabel(x_label, fontsize=11)
    axis.set_ylabel(y_label, fontsize=11)
    axis.tick_params(labelsize=8.5)
    axis.grid(alpha=.25)
    axis.spines[["top", "right"]].set_visible(False)
    axis.text(.015, .015, "ideal direction ↘", transform=axis.transAxes, fontsize=9, color="#555555")
    return axis.set_title(title, loc="left", fontsize=12, fontweight="bold")


def render_group(panels, shape, reference_label, destination):
    dimensions = (16.2, 13.2) if shape == (3, 3) else (15.8, 5.4)
    figure, axes = plt.subplots(*shape, figsize=dimensions)
    if reference_label:
        figure.suptitle(reference_label, y=.995, fontsize=14)
    titles = []
    for letter, axis, panel in zip("abcdefghi"[:len(panels)], axes.flat, panels, strict=True):
        rows, x_label, y_label, title = panel
        titles.append(draw_panel(axis, rows, x_label, y_label, f"({letter}) {title}"))
    handles, labels = axes.flat[0].get_legend_handles_labels()
    legend = figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .969 if reference_label else 1.),
                           ncol=5, frameon=False, fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, .90 if shape == (3, 3) else .81), w_pad=1.8, h_pad=2.0)
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    legend_bottom = min(label.get_window_extent(renderer).y0 for label in legend.get_texts())
    plot_top = max(title.get_window_extent(renderer).y1 for title in titles)
    gap = renderer.points_to_pixels(LEGEND_GAP_POINTS)
    shift = (legend_bottom - plot_top - gap) / figure.bbox.height
    # Move the axes as a group so the panel dimensions and row spacing stay fixed.
    for axis in axes.flat:
        bounds = axis.get_position()
        axis.set_position([bounds.x0, bounds.y0 + shift, bounds.width, bounds.height])
    for suffix in (".png", ".pdf"):
        figure.savefig(destination.with_suffix(suffix), dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def article_tradeoffs(rows, output):
    """Render the article panel and the complete 3 × 3 grid for each reference."""
    for cohort, mode in sorted({(r["cohort"], r["mode"]) for r in rows}):
        matched = [r for r in rows if (r["cohort"], r["mode"]) == (cohort, mode)]
        datasets = {r["measure"] for r in matched}
        axes = (
            ("psnr", "uPSNR (dB)" if mode == "rf" else "PSNR (dB)", "Restoration"),
            ("ssim", f"{mode.upper()} ROI SSIM", "Structure"),
            ("off_harmonic", "Full-video off-harmonic reduction (dB)", "Suppression"),
        )
        signals = (
            ("nrmse", "Harmonic-target NRMSE" if mode == "rf" else "Waveform NRMSE", "waveform"),
            ("slope_error", "Systolic slope retention error", "systolic slope"),
            ("beat_error", "Bounded coherent beat-variation error", "beat variation"),
        )
        panels = []
        for x, x_label, x_title in axes:
            for y, y_label, y_title in signals:
                methods = {}
                for row in matched:
                    if row[x] is not None and row[y] is not None:
                        methods.setdefault(row["method"], []).append((row[x], row[y]))
                points = []
                for method, values in methods.items():
                    if len(values) != len(datasets):
                        continue
                    a, b = zip(*values)
                    points.append(dict(method=method, x_mean=mean(a), y_mean=mean(b),
                                       x_sd=stdev(a) if len(a)>1 else 0.,
                                       y_sd=stdev(b) if len(b)>1 else 0.))
                if not points:
                    break
                panels.append((points, x_label, y_label, f"{x_title}–{y_title} trade-off"))
        if len(panels) != 9:
            continue
        label = ("Real M0" if cohort == "real" else "Synthetic speckle") + f" ({mode.upper()})"
        render_group(panels, (3, 3), label, output / f"{cohort}_{mode}_all_pairs_3x3")
        # Figure 4 pairs PSNR/uPSNR with the three signal-preservation metrics.
        render_group([(values, x, y, y) for values, x, y, _ in panels[:3]],
                     (1, 3), None, output / f"{cohort}_{mode}_restoration_signal")
