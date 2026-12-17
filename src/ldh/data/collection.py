"""Collect rendered M0 frames and vascular masks for each listed acquisition."""

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import h5py
import numpy as np

from .recordings import M0_DATASETS, read_mask


MASKS = {
    "artery": (("segmentation/Retina/raw_artery_mask", "segmentation/Retina/artery_mask", "retinal_artery_mask"),
               ("retinal_artery_mask.png", "retinal_artery_mask_clean.png",
                "retinal_artery_vein_segmentation_retinal_artery_mask.png")),
    "vein": (("segmentation/Retina/raw_vein_mask", "segmentation/Retina/vein_mask", "retinal_vein_mask"),
             ("retinal_vein_mask.png", "retinal_vein_mask_clean.png",
              "retinal_artery_vein_segmentation_retinal_vein_mask.png")),
    "choroid": (("segmentation/Choroid/vessel_mask", "choroidal_vessel_mask"),
                ("choroidal_vessel_mask.png", "choroidal_vessels.png",
                 "choroidal_vessel_segmentation_vessel_mask_raw.png",
                 "choroidal_vessel_segmentation_choroidal_vessel_mask.png")),
    "roi": (("roi", "roi_mask", "diaphragm_mask"), ("roi.png", "diaphragm_mask.png")),
}
for _subtype in ("artery", "vein", "aliased_artery"):
    MASKS[f"choroidal_{_subtype}_pseudo"] = (
        (f"segmentation/Choroid/raw_{_subtype}_mask", f"segmentation/Choroid/{_subtype}_mask",
         f"choroidal_{_subtype}_mask"),
        (f"choroidal_{_subtype}_pseudo.png", f"choroidal_{_subtype}_mask.png",
         f"choroidal_artery_vein_segmentation_choroidal_{_subtype}_mask.png"),
    )


def acquisitions(path):
    paths = []
    names = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if len(line) > 1 and line[0] == line[-1] and line[0] in ('"', "'"):
            line = line[1:-1]
        source = (path.parent / Path(line).expanduser()).resolve()
        if source.suffix.lower() != ".holo" or not source.is_file():
            raise ValueError(f"Expected an existing .holo file: {source}")
        if source in paths:
            continue
        if source.stem.casefold() in names:
            raise ValueError(f"Two acquisitions would use the same output name: {source.stem}")
        paths.append(source)
        names.add(source.stem.casefold())
    if not paths:
        raise ValueError(f"{path}: no .holo files listed")
    return paths


def processed_folders(holo):
    name = holo.stem
    for parent in (holo.with_suffix(""), holo.parent):
        hd, dv = (parent / f"{name}_{suffix}" for suffix in ("HD", "DV"))
        if hd.is_dir() and dv.is_dir():
            return hd, dv
    raise ValueError(f"{holo}: expected corresponding {name}_HD and {name}_DV folders")


def export_path(folder, filename):
    return next((path for path in (folder / "h5" / filename, folder / filename) if path.is_file()), None)


def load_masks(hd, dv, shape, h5):
    roots = (hd.parent, dv, hd)
    exported = {}
    for path in sorted(dv.rglob("*.png")):
        exported.setdefault(path.name, []).append(path)
    masks = {}
    for region, (keys, filenames) in MASKS.items():
        if region in ("artery", "vein"):
            manual_names = (f"masks/retinal_{region}_manual.png", f"manual/retinal_{region}_mask.png",
                            f"manual/retina_{region}_mask.png")
            manual = next((root / name for root in roots for name in manual_names if (root / name).is_file()), None)
            if manual is not None:
                masks[f"retinal_{region}_manual"] = read_mask(manual, shape, shape)
                continue
        key = next((key for key in keys if key in h5), None)
        if key is not None:
            values = np.asarray(h5[key])
            if values.ndim != 2 or not values.size or not np.isfinite(values).all():
                raise ValueError(f"{dv}: expected a finite two-dimensional mask at {key}")
            mask = (values > 0).astype(np.uint8)
            masks[region] = cv2.resize(mask, shape[::-1], interpolation=cv2.INTER_NEAREST) if mask.shape != shape else mask
            continue
        path = next((root / "masks" / name for root in roots for name in filenames
                     if (root / "masks" / name).is_file()), None)
        if path is None and region == "roi":
            path = next((root / name for root in roots for name in ("roi.png", "roi.npy") if (root / name).is_file()), None)
        if path is None:
            candidates = next((exported[name] for name in filenames if name in exported), ())
            if len(candidates) > 1:
                raise ValueError(f"{dv}: multiple exported {region} masks named {candidates[0].name}")
            path = candidates[0] if candidates else None
        if path is not None:
            masks[region] = read_mask(path, shape, shape)
        elif region in ("artery", "vein", "choroid"):
            raise ValueError(f"{dv}: missing {region} mask in DopplerView outputs")
    for region in ("artery", "vein", "choroid", "roi"):
        mask = masks.get(f"retinal_{region}_manual", masks.get(region))
        if mask is not None and not mask.any():
            raise ValueError(f"{dv}: empty {region} mask")
    return masks


def collect(source, output, *, dry_run=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    plan = []
    for holo in acquisitions(source):
        hd, dv = processed_folders(holo)
        m0 = export_path(hd, f"{holo.stem}_HD_output.h5")
        if m0 is None:
            raise ValueError(f"{hd}: missing the HoloDoppler HDF5 export")
        destination = output / holo.stem
        if destination.exists():
            raise FileExistsError(destination)
        dv_h5 = export_path(dv, f"{holo.stem}_DV.h5")
        with h5py.File(m0, "r") as handle:
            key = next((key for key in M0_DATASETS if key in handle), None)
            frames = handle[key] if key else None
            if (not isinstance(frames, h5py.Dataset) or frames.ndim != 3
                    or not frames.size or frames.dtype.kind not in "uif"):
                raise ValueError(f"{m0}: expected a numeric flat-field M0 video in T,H,W order")
            with (h5py.File(dv_h5, "r") if dv_h5 else nullcontext({})) as segmentation:
                masks = load_masks(hd, dv, frames.shape[1:], segmentation)
        plan.append((destination, m0, key, masks))

    for destination, source_h5, key, masks in plan:
        if "roi" not in masks:
            print(f"{destination.name}: supply --circle at preparation if you have no ROI mask")
        print(f"{source_h5} -> {destination}", flush=True)
        if dry_run:
            continue
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".collect-", dir=output) as temp:
            recording = Path(temp) / "recording"
            mask_dir = recording / "masks"
            mask_dir.mkdir(parents=True)
            with h5py.File(source_h5, "r") as handle, h5py.File(recording / "m0.h5", "w") as result:
                handle.copy(key, result, name="moment0ff", without_attrs=True)
            for name, mask in masks.items():
                ok, data = cv2.imencode(".png", mask.astype(np.uint8) * 255)
                if not ok:
                    raise OSError(f"Cannot encode {name} mask for {destination.name}")
                (mask_dir / f"{name}.png").write_bytes(data.tobytes())
            if destination.exists():
                raise FileExistsError(destination)
            recording.rename(destination)
