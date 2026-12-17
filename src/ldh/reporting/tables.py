"""Export the article tables and collect the five publication figures."""
import csv
from pathlib import Path
import shutil

from ..benchmark.layout import CohortLayout
from .report import IMAGE_METRICS, SIGNAL_METRICS

COHORTS = (("synthetic", "gt"), ("synthetic", "rf"), ("real", "rf"))
METHODS = (
    ("noisy_input", "Noisy input"), ("temporal_average-11", "11-frame average"),
    ("bm3d", "BM3D"), ("noise2noise", "Noise2Noise"), ("neighbor2neighbor", "Neighbor2Neighbor"),
    ("blind2unblind", "Blind2Unblind"), ("structn2v", "StructN2V"),
    ("udvd", "UDVD"), ("stbn", "STBN"), ("phase2patch", "Phase2Patch"),
)
REPLACEMENTS = (
    ("full_frame", "Phase-matched full frame"), ("random_patch", "Random-frame patches"),
    ("average_patch", "Mean-filled patches"), ("zero_patch", "Zero-filled patches"), METHODS[-1],
)
SIZES = tuple(("phase2patch" if n == 16 else f"phase2patch-{n}",
               rf"\({n}\times{n}\)" + (" (chosen)" if n == 16 else ""))
              for n in (4, 8, 16, 32, 64))
COLUMNS = {
    "psnr": r"PSNR/uPSNR \(\uparrow\)", "ssim": r"ROI SSIM \(\uparrow\)",
    "off_harmonic": r"\(R_{\mathrm{off}}\uparrow\)", "nrmse": r"NRMSE \(\downarrow\)",
    "slope_error": r"\(E_{\mathrm{SSR}}\downarrow\)", "beat_error": r"\(E_{\mathrm{BTV}}\downarrow\)",
}


def cells(table, cohorts, metrics, methods, with_sd):
    results = {method: [] for method, _ in methods}
    for cohort, mode in cohorts:
        for metric in metrics:
            data = {method: table.get((cohort, mode, method), {}) for method, _ in methods}
            ranked = sorted(
                (method for method, value in data.items()
                 if method != "noisy_input" and int(value.get(f"{metric}_n", 0)) == 7),
                key=lambda method: float(data[method][f"{metric}_mean"]),
                reverse=metric in IMAGE_METRICS,
            )
            for method, value in data.items():
                count = int(value.get(f"{metric}_n", 0))
                if not count:
                    results[method].append("--")
                    continue
                places = 2 if metric in ("psnr", "off_harmonic") else 3
                formatted = f"{float(value[f'{metric}_mean']):.{places}f}"
                if with_sd and value[f"{metric}_sd"]:
                    formatted += rf" \(\pm\) {float(value[f'{metric}_sd']):.{places}f}"
                if ranked and method == ranked[0]:
                    formatted = rf"\textbf{{{formatted}}}"
                elif len(ranked) > 1 and method == ranked[1]:
                    formatted = rf"\underline{{{formatted}}}"
                if count < 7:
                    formatted += rf" \(n={count}\)"
                results[method].append(formatted)
    return [" & ".join([label, *results[method]]) + r" \\" for method, label in methods]


def write_tables(summary, destination):
    with summary.open(newline="", encoding="utf-8") as stream:
        table = {(row["cohort"], row["mode"], row["method"]): row for row in csv.DictReader(stream)}
    cohorts_header = (
        r" & \multicolumn{3}{c}{Synthetic speckle (GT)}"
        r" & \multicolumn{3}{c}{Synthetic speckle (RF)}"
        r" & \multicolumn{3}{c}{Real \(M_0\) (RF)} \\"
    )
    lines = []
    for caption, metrics in (("Spatiotemporal denoising quality", IMAGE_METRICS),
                             ("Cardiac-signal preservation", SIGNAL_METRICS)):
        headings = " & ".join(["Method", *([COLUMNS[key] for key in metrics] * 3)])
        lines += [r"\begin{table*}[t]", r"\centering",
                  rf"\caption{{{caption} (mean \(\pm\) sample standard deviation across seven recordings).}}",
                  r"\begin{tabular}{lrrrrrrrrr}", r"\hline", cohorts_header, headings + r" \\ \hline",
                  *cells(table, COHORTS, metrics, METHODS, with_sd=True),
                  r"\hline", r"\end{tabular}", r"\end{table*}", ""]
    metrics = IMAGE_METRICS + SIGNAL_METRICS
    lines += [r"\begin{table}[t]", r"\centering",
              r"\caption{Real \(M_0\) ablation. Values are reference-free means. "
              r"Patch-size variants each replace 32,768 pixels per frame.}",
              r"\begin{tabular}{lrrrrrr}", r"\hline",
              " & ".join(["Configuration", *(COLUMNS[key] for key in metrics)]) + r" \\ \hline"]
    for name, methods in (("Replacement strategy", REPLACEMENTS), ("Patch size", SIZES)):
        lines += [rf"\multicolumn{{7}}{{l}}{{{name}}} \\",
                  *cells(table, (("real", "rf"),), metrics, methods, with_sd=False)]
    lines += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    destination.write_text("\n".join(lines), encoding="utf-8")


def publication_outputs(output, method_figure, *, comparison_record, ablation_record):
    output = Path(output)
    write_tables(output / "tables.csv", output / "article_tables.tex")
    figures = output / "article_figures"
    figures.mkdir(exist_ok=True)
    if method_figure.is_file():
        (figures / "figure_1_phase2patch.pdf").write_bytes(method_figure.read_bytes())
    real = CohortLayout(output / "real")
    synthetic = CohortLayout(output / "synthetic")
    paths = (
        (synthetic.comparison_figure(comparison_record), "figure_2_synthetic"),
        (real.comparison_figure(comparison_record), "figure_3_real"),
        (real.tradeoffs / "real_rf_restoration_signal.pdf", "figure_4_tradeoffs"),
        (real.comparison_figure(ablation_record, ablation=True), "figure_5_ablation"),
    )
    for source, name in paths:
        for suffix in (".pdf", ".png"):
            shutil.copyfile(source.with_suffix(suffix), figures / (name + suffix))
