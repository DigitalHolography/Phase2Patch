"""Train Phase2Patch or reproduce the LDH article benchmark."""

import argparse
from importlib.resources import files
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .data.recordings import FPS, Record, prepare, records, save_json
from .benchmark.layout import CohortLayout
from .methods.registry import ABLATIONS, LEARNED, METHODS


ZENODO_RETINAL_IDS = frozenset(("001_R", "002_L", "003_L", "004_R", "005_R", "006_R", "007_L"))
ZENODO_M0_FPS = 144.67578125
ARTICLE_COMPARISON_RECORD = "002_L"
ARTICLE_ABLATION_RECORD = "007_L"


def zenodo_retinal_source(path):
    """Find raw recordings in an extracted release or its retinal folder."""
    for source in (path, path / "retinal", path / "retina"):
        recordings = {item.parent.name for item in source.glob("*/m0.h5")}
        if recordings:
            if recordings != ZENODO_RETINAL_IDS:
                raise ValueError("article expects all seven Zenodo retinal recordings in the extracted dataset")
            return source.resolve()
    raise ValueError("--raw expects the extracted Zenodo dataset or its retinal recording directory")


def prepare_zenodo_article(source, destination):
    inputs = {}
    media = (path for path in source.rglob("*") if path.is_file()
             and path.suffix in {".h5", ".npy", ".png"} and path.name != "M0.png")
    for path in sorted(media):
        stat = path.stat()
        inputs[path.relative_to(source).as_posix()] = [stat.st_size, stat.st_mtime_ns]
    plan = {"source": str(source), "fps": ZENODO_M0_FPS, "inputs": inputs}
    manifest = destination / "manifest.json"
    if destination.exists():
        cached = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
        # A renamed dataset folder can reuse preparation when the input files match.
        if cached | {"source": str(source)} != plan:
            raise ValueError(f"{destination}: prepared data uses different inputs; choose a fresh article output")
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "retinal"
        prepare(source, staging, ZENODO_M0_FPS)
        save_json(staging / manifest.name, plan)
        staging.rename(destination)
    return destination


def input_output(command):
    command.add_argument("--input", type=Path, required=True, help="Source recording or cohort directory")
    command.add_argument("--output", type=Path, required=True, help="Destination directory")


def parser():
    root = argparse.ArgumentParser(prog="ldh_denoising", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    collection = commands.add_parser("collect", help="Collect flat-field M0 and masks from a list of .holo paths")
    collection.add_argument("--input", type=Path, required=True, help="UTF-8 text file with one .holo path per line")
    collection.add_argument("--output", type=Path, required=True, help="Output root for raw recording folders")
    collection.add_argument("--dry-run", action="store_true", help="Validate and list sources without writing files")
    preparation = commands.add_parser("prepare", help="Normalize M0 and prepare masks, segments and cycles")
    input_output(preparation)
    preparation.add_argument("--fps", type=float, default=FPS, help="Rendered M0 frame rate (default: 37000/256)")
    preparation.add_argument("--native-height", type=int, help="Recover native height from a square M0 export")
    preparation.add_argument("--circle", nargs=3, type=float, metavar=("CX", "CY", "RADIUS"),
                             help="Fallback circular ROI in stored-image pixels")
    synthesis = commands.add_parser("synthesize", help="Generate the synthetic speckle benchmark")
    input_output(synthesis)

    train = commands.add_parser("train", help="Train one recording to a fixed number of optimizer updates")
    train.add_argument("record", type=Path, help="One prepared recording folder")
    train.add_argument("output", type=Path, help="Directory for fixed.pt and interrupted-run state")
    train.add_argument("--method", choices=LEARNED + ABLATIONS, default="phase2patch")
    train.add_argument("--updates", type=int, default=8000, help="Optimizer update budget (default: 8000)")
    train.add_argument("--patch-size", type=int, default=16, help="Patch side in pixels (default: 16)")
    train.add_argument("--learning-rate", type=float, help="Override the method's learning rate")
    train.add_argument("--checkpoint", type=Path, help="Initialize from existing weights and start a fresh optimizer")
    train.add_argument("--device", default="auto", help="PyTorch device (default: auto)")

    inference = commands.add_parser("denoise", help="Restore a recording using a model or classical method")
    inference.add_argument("record", type=Path, help="One prepared recording folder")
    inference.add_argument("output", type=Path, help="New denoised .npy file")
    inference.add_argument("--method", choices=METHODS, default="phase2patch")
    inference.add_argument("--checkpoint", type=Path, help="Saved weights for a learned method")
    inference.add_argument("--window", type=int, default=11, help="Odd temporal-average window (default: 11)")
    inference.add_argument("--device", default="auto", help="PyTorch device (default: auto)")

    article = commands.add_parser("article", help="Run the article benchmarks on the Zenodo retinal cohort")
    evaluation = commands.add_parser("benchmark", help="Evaluate selected methods or a different cohort")
    article.add_argument("--raw", type=Path, required=True, help="Extracted Zenodo dataset or its retinal directory")
    evaluation.add_argument("--real", type=Path, help="Prepared real recording or cohort directory")
    for command in (article, evaluation):
        command.add_argument("output", type=Path, help="Run directory for metrics, figures and model outputs")
        command.add_argument("--synthetic", type=Path, help="Prepared synthetic recording or cohort directory")
        command.add_argument("--device", default="cuda", help="PyTorch device (default: cuda)")
        command.add_argument("--score-every", type=int, default=2000,
                             help="Updates between progress.json scores (default: 2000, 0 scores final only)")
        command.add_argument("--individual-videos", action="store_true", help="Also export per-method videos")
    evaluation.add_argument("--methods", choices=(*METHODS, "noisy_input"), nargs="+",
                            help="Methods to evaluate (default: all applicable methods)")
    evaluation.add_argument("--updates", type=int, default=8000, help="Optimizer update budget (default: 8000)")
    figure = commands.add_parser("figure", help="Render one recording from existing benchmark outputs")
    figure.add_argument("record", type=Path, help="One prepared recording folder")
    figure.add_argument("cohort_results", type=Path, help="Run's real or synthetic folder")
    figure.add_argument("output", type=Path, help="Comparison filename (.png or .pdf)")
    figure.add_argument("--frame", type=int, help="Zero-based frame index")
    figure.add_argument("--crop", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), help="Crop in native pixels with exclusive upper bounds")
    figure.add_argument("--segment", type=int, help="Arterial segment label")
    return root


def main(argv=None):
    root = parser()
    args = root.parse_args(argv)
    if args.command == "collect":
        from .data.collection import collect
        try:
            collect(args.input, args.output, dry_run=args.dry_run)
        except (OSError, ValueError) as error:
            root.error(str(error))
        return
    if args.command == "prepare":
        prepare(args.input, args.output, args.fps, args.circle, args.native_height)
        return
    if args.command == "synthesize":
        from .data.synthesis import synthesize
        synthesize(args.input, args.output)
        return

    from .benchmark import workflow
    if args.command == "figure":
        workflow.comparison(Record(args.record), CohortLayout(args.cohort_results).methods, args.output,
                            args.frame, args.crop, args.segment)
        return
    import torch
    from .denoising.train import train_fixed
    from .denoising.inference import denoise
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if args.command == "train":
        train_fixed(Record(args.record), args.method, args.output, updates=args.updates,
                    size=args.patch_size, device=device, learning_rate=args.learning_rate,
                    initialization=args.checkpoint)
    elif args.command == "denoise":
        denoise(Record(args.record), args.method, args.output, args.checkpoint, device, args.window)
    elif args.command == "article":
        from .methods.bm3d import cuda_filter
        from .data.synthesis import synthesize
        from .reporting.tables import publication_outputs

        try:
            raw = zenodo_retinal_source(args.raw)
        except ValueError as error:
            root.error(str(error))
        if not torch.cuda.is_available() or not device.startswith("cuda"):
            root.error("The full article benchmark requires CUDA")
        cuda_filter()
        try:
            real = prepare_zenodo_article(raw, args.output / "prepared_real")
        except ValueError as error:
            root.error(str(error))
        cohort = records(real)
        if ({r.path.name for r in cohort} != ZENODO_RETINAL_IDS
                or any(r.frames.shape[1:] != (320, 512) for r in cohort)):
            root.error("Zenodo preparation must produce the seven retinal recordings at 512 × 320")

        synthetic = args.synthetic
        if synthetic is None:
            synthetic = args.output / "prepared_synthetic"
            manifest = synthetic / "manifest.json"
            if not manifest.is_file():
                synthesize(real, synthetic)
            elif json.loads(manifest.read_text(encoding="utf-8")).get("source") != str(real.resolve()):
                root.error(f"{synthetic}: synthetic data uses a different real cohort; choose a fresh article output")
        synthetic_cohort = records(synthetic)
        if ({r.path.name for r in synthetic_cohort} != ZENODO_RETINAL_IDS
                or any(r.frames.shape[1:] != (320, 512) or r.array("clean.npy") is None
                       or r.array("paired.npy") is None for r in synthetic_cohort)):
            root.error("article expects the matching seven synthetic recordings and both synthetic targets")
        workflow.benchmark([("real", real), ("synthetic", synthetic)], args.output, device=device,
                           score_every=args.score_every, individual_videos=args.individual_videos)
        method_figure = files("ldh.reporting").joinpath("article_method.pdf")
        publication_outputs(args.output, method_figure, comparison_record=ARTICLE_COMPARISON_RECORD,
                            ablation_record=ARTICLE_ABLATION_RECORD)
    else:
        cohorts = [(name, source) for name, source in (("real", args.real), ("synthetic", args.synthetic))
                   if source is not None]
        if not cohorts:
            root.error("benchmark requires --real and/or --synthetic")
        methods = list(dict.fromkeys(args.methods)) if args.methods else None
        workflow.benchmark(cohorts, args.output, updates=args.updates, methods=methods, device=device,
                           score_every=args.score_every, individual_videos=args.individual_videos)
