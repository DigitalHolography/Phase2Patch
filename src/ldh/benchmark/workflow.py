"""Coordinate fixed-budget training and compact benchmark outputs."""
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ..data.recordings import VESSELS, load_mapped_array, records, save_json
from .layout import CohortLayout
from ..evaluation.metrics import RecordingScores
from ..reporting.comparison import ABLATION_PANELS, PANELS, comparison_figure, comparison_video
from ..reporting.report import IMAGE_METRICS, SIGNAL_METRICS, denoising_report, tradeoffs
from ..denoising.inference import denoise, predictions, write_frames
from ..methods.registry import ABLATIONS, CLASSICAL, LEARNED
from ..denoising.train import train_fixed

WINDOWS = (7, 11, 19, 21, 35, 67)
PATCH_SIZES = (4, 8, 16, 32, 64)
SCORING_PROTOCOL = {"schema": "ldh.metrics.roi-ssim.v1",
                    "ssim_support": "roi_eroded_5_pixels",
                    "ssim_sample_frames": 48}


def flatten(cohort, measure, method, metrics):
    for mode, values in metrics.items():
        row = dict(cohort=cohort, measure=measure, method=method, mode=mode)
        row.update({key: values[key] for key in IMAGE_METRICS})
        for name in SIGNAL_METRICS:
            row[name] = values["signal_mean"][name]
            for vessel in VESSELS:
                row[f"{name}_{vessel}"] = values[vessel][name]
        yield row


def csv_rows(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summary(rows):
    by_vessel = [f"{metric}_{vessel}" for metric in SIGNAL_METRICS for vessel in VESSELS]
    columns = (*IMAGE_METRICS, *SIGNAL_METRICS, *by_vessel, "training_seconds", "denoising_seconds")
    groups = {}
    for row in rows:
        key = tuple(row[name] for name in ("cohort", "method", "mode"))
        groups.setdefault(key, []).append(row)
    result = []
    for (cohort, method, mode), group in groups.items():
        item = dict(cohort=cohort, method=method, mode=mode)
        for name in columns:
            values = [row[name] for row in group if row.get(name) is not None]
            item[name+"_n"] = len(values)
            item[name+"_mean"] = float(np.mean(values)) if values else None
            item[name+"_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        result.append(item)
    return result


def comparison(record, methods, destination, frame=None, crop=None, segment=None, *, video=None, ablation=False):
    outputs = {}
    for method, _, _ in ABLATION_PANELS if ablation else PANELS:
        path = methods / method / record.path.name / "denoised.npy"
        if path.is_file():
            outputs[method] = load_mapped_array(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    comparison_figure(record, outputs, destination, frame, crop, segment, ablation)
    if video is not None:
        video.parent.mkdir(parents=True, exist_ok=True)
        comparison_video(record, outputs, video)


def read_timing(folder):
    path = folder / "timing.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def current_metrics(folder):
    return ((folder / "metrics.json").is_file()
            and read_timing(folder).get("scoring_protocol") == SCORING_PROTOCOL)


def run_case(record, method, folder, scorer, *, window, size, updates, device, score_every,
             individual_videos):
    metrics_file = folder / "metrics.json"
    cached_timing = read_timing(folder)
    current_protocol = cached_timing.pop("scoring_protocol", None) == SCORING_PROTOCOL
    if current_protocol and metrics_file.is_file():
        return json.loads(metrics_file.read_text(encoding="utf-8")), cached_timing
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / "denoised.npy"
    points_path = folder / "progress.json"
    points = {}
    if current_protocol and points_path.is_file():
        points = {p[0]: p for p in json.loads(points_path.read_text(encoding="utf-8"))}

    def save_point(step, values):
        errors = [values[v]["nrmse"] for v in VESSELS]
        points[step] = [step, values["ssim"], max(errors) if None not in errors else None]
        save_json(points_path, [points[i] for i in sorted(points)])

    def evaluate_checkpoint(step, model, adapter, config):
        if step in points:
            return
        scratch = folder / "scoring.npy"
        write_frames(scratch, record, predictions(record, method, model, adapter, config, device))
        frames = load_mapped_array(scratch)
        try:
            save_point(step, scorer.score(frames, selection_only=True)["rf"])
        finally:
            del frames
            scratch.unlink()

    checkpoint = None
    training_seconds = 0.
    fixed_step = 0
    if method not in (*CLASSICAL, "noisy_input"):
        import torch
        checkpoint = train_fixed(record, method, folder, updates=updates, size=size, device=device,
                                 score_every=score_every, on_checkpoint=evaluate_checkpoint)
        training_seconds = torch.load(checkpoint, map_location="cpu", weights_only=True)["training_seconds"]
        fixed_step = updates
    if method == "noisy_input":
        frames, denoising_seconds = record.frames, 0.
    else:
        started = perf_counter()
        if not destination.is_file():
            denoise(record, method, destination, checkpoint, device, window)
        frames = load_mapped_array(destination)
        denoising_seconds = cached_timing.get("denoising_seconds", perf_counter() - started)
    timing = dict(updates=fixed_step, training_seconds=training_seconds, denoising_seconds=denoising_seconds)
    values = scorer.score(frames)
    save_point(fixed_step, values["rf"])
    denoising_report(folder, record, frames, values, video=individual_videos and method != "noisy_input")
    save_json(folder / "timing.json", {**timing, "scoring_protocol": SCORING_PROTOCOL})
    return values, timing


def benchmark(cohorts, output, *, updates=8000, methods=None, device="cuda", patch_sizes=PATCH_SIZES,
              score_every=2000, individual_videos=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    plan = {"cohorts": [[name, str(Path(path).resolve())] for name, path in cohorts],
            "updates": updates, "device": device, "score_every": score_every, "patch_sizes": list(patch_sizes),
            "methods": list(methods) if methods else None, "individual_videos": individual_videos}
    manifest = output / "protocol.json"
    if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")) != plan:
        raise ValueError(f"{output}: existing results use a different benchmark protocol; choose a fresh run directory")
    save_json(manifest, plan)
    if methods is None or "bm3d" in methods:
        from ..methods.bm3d import cuda_filter
        cuda_filter()
    rows = []
    for name, source in cohorts:
        synthetic = name == "synthetic"
        cohort = records(source)
        root = output / name
        layout = CohortLayout(root)
        learned = list(LEARNED) + ([] if synthetic else list(ABLATIONS))
        available = ["noisy_input", "temporal_average", "bm3d", *learned]
        selected = [m for m in available if (methods is None or m in methods) and (synthetic or m != "noise2noise")]
        registry = []
        for method in selected:
            if method == "temporal_average":
                registry.extend((f"{method}-{w}", method, w, 16) for w in WINDOWS)
            elif method == "phase2patch":
                registry.append((method, method, 11, 16))
                if not synthetic:
                    registry.extend((f"phase2patch-{s}", method, 11, s) for s in patch_sizes if s != 16)
            else:
                registry.append((method, method, 11, 16))
        if not registry:
            continue
        for record in cohort:
            if synthetic and record.array("clean.npy") is None:
                raise ValueError(f"{record.path}: missing clean synthetic target")
            scorer = None
            for label, method, window, size in registry:
                folder = layout.methods / label / record.path.name
                if scorer is None and not current_metrics(folder):
                    scorer = RecordingScores(record)
                values, timing = run_case(record, method, folder, scorer, window=window, size=size,
                                          updates=updates, device=device, score_every=score_every,
                                          individual_videos=individual_videos)
                rows.extend(dict(row, **timing) for row in flatten(name, record.path.name, label, values))
                csv_rows(output / "metrics.csv", rows)
                csv_rows(output / "tables.csv", summary(rows))
            figure = layout.comparison_figure(record.path.name)
            video = layout.comparison_video(record.path.name)
            if not (figure.is_file() and figure.with_suffix(".pdf").is_file() and video.is_file()):
                comparison(record, layout.methods, figure, video=video)
            if set(ABLATIONS[:3]) <= set(selected) and "phase2patch" in selected:
                figure = layout.comparison_figure(record.path.name, ablation=True)
                if not (figure.is_file() and figure.with_suffix(".pdf").is_file()):
                    comparison(record, layout.methods, figure, ablation=True)
    if not rows:
        raise ValueError("No benchmark method ran on the selected cohorts")
    plot_methods = {*LEARNED, "bm3d", "temporal_average-7", "temporal_average-11",
                    "temporal_average-19", "temporal_average-35", "temporal_average-67"}
    from ..reporting.tradeoffs import article_tradeoffs
    for name, _ in cohorts:
        group = [row for row in rows if row["cohort"] == name and row["method"] in plot_methods]
        if group:
            destination = CohortLayout(output / name).tradeoffs
            destination.mkdir(parents=True, exist_ok=True)
            tradeoffs(group, destination)
            article_tradeoffs(group, destination)
