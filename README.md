# Phase2Patch: Self-Supervised Denoising via Cardiac Quasi-Periodicity in Retinal and Choroidal Laser Doppler Holography

🔗 **Links**  
- 📄 [Paper: ArXiv Version](https://arxiv.org/abs/2612.27019)
- 📊 [Public Dataset](https://zenodo.org/records/25208083)

## Description

![Phase2Patch pipeline](figures/pipeline.png)

Phase2Patch is a self-supervised denoising method that leverages cardiac quasi-periodicity to denoise registered LDH videos without clean references. It adapts the Noise2Noise approach by selecting phase-matched frames from different cycles as surrogates for noisy pairs, and combines it with the blindspot denoising approach, by replacing target patches in the noisy frame with patches from the donor frames.

Phase2Patch restores Doppler power videos using a separate U-Net for each recording. During training, phase-matched patches from other cardiac cycles replace parts of a target frame. The loss is the mean squared error over those pixels. At inference, the model takes each original frame as input. It requires no clean-reference and no noise model.

Although it is designed for Laser Doppler Holography, Phase2Patch should work for any pseudo-periodic registered videos with identifiable recurrent features. In particular, it should be suited for other imaging modalities that resolve cardiac blood-flow dynamics, such as laser speckle flowgraphy and time-resolved Doppler OCT.

## Results

https://github.com/user-attachments/assets/239cb694-d699-4396-88e0-963a221d5b77

![Choroid denoising comparison](figures/choroid_comparison.png)
![Denoising comparison](figures/denoising_comparison.png)

Phase2Patch achieves good balance between spatio-temporal denoising and signal preservation. Quantitative evaluation of this tradeoff per method can be found in the paper. 512x320 frames are reshaped as squares, for better visualization. 

## Setup

In bash, from this repository:

```bash
py -3.12 -m venv .venv
source .venv/Scripts/activate
python -m pip install -e .
```

On standard 64-bit Windows CPython 3.10–3.15, the editable install selects the official PyTorch CUDA 13.2 wheel automatically.

Standalone Phase2Patch needs PyTorch, with a CUDA build for GPU training.

## Reproduce the article

For the full benchmark, install this package with `python -m pip install -e '.[stbn]'` and configure the official STBN checkout and VapourSynth with BM3DCUDA. The STBN checkout uses the upstream PWC flow weights cached by PyTorch as `pwc-default`. Set these paths before running the benchmark:

```bash
export DOPPLER_STBN_REPOSITORY="path/to/STBN"
export LDH_BM3D_PLUGIN="path/to/bm3dcuda.dll"
```

`LDH_BM3D_PLUGIN` can be omitted if VapourSynth already loads BM3DCUDA. The article uses BM3DCUDA R2.17, two stages, spatial-only filtering, and a normalized noise parameter of 0.08.

Run the article benchmark on the seven pseudonymized retinal recordings from the extracted Zenodo dataset.

```bash
ldh_denoising article "path/to/ldh_denoising_benchmark" \
  --raw "path/to/extracted_zenodo_dataset"
```

The command prepares the retinal recordings at 144.67578125 fps under `prepared_real/` and generates clean, noisy, and independent Noise2Noise targets under `prepared_synthetic/`. Both benchmarks and the article tables and figures use the release IDs.

Every learned method trains on the recording being denoised and uses the checkpoint at exactly 8,000 optimizer updates. Phase2Patch uses 128 16 × 16 patches per frame. The real cohort also evaluates the four replacement ablations and the 4, 8, 32 and 64 pixel patch sizes.

Use the same command after an interruption. Completed method/recording pairs are reused. An interrupted learned run restarts from its latest saved training state. 

CUDA BM3D can vary at the pixel level between runs. STBN uses a CUDA backward operation without a deterministic implementation. Record the compute environment when comparing reruns.

New article runs use this directory structure.

```text
ldh_denoising_benchmark/
├── prepared_real/
├── prepared_synthetic/
├── real/
│   ├── methods/
│   │   └── phase2patch/001_R/
│   └── results/
│       ├── comparison_figures/
│       ├── comparison_videos/
│       └── table_tradeoffs/
├── synthetic/                   # Same methods/ and results/ structure
├── article_figures/
├── article_tables.tex
├── metrics.csv
├── protocol.json
└── tables.csv
```

| Output | Location under the run directory |
| --- | --- |
| All six metrics by method, recording and reference mode, with artery and vein columns for signal metrics | `metrics.csv` |
| Mean, sample standard deviation and count for each metric, with training and denoising times | `tables.csv` |
| The three publication tables | `article_tables.tex` |
| Generated publication figures 2–5 and the method diagram when bundled | `article_figures/` |
| Nine metric-pair plots and grouped panels | `{real,synthetic}/results/table_tradeoffs/` |
| Per-recording comparison and ablation figures | `{real,synthetic}/results/comparison_figures/<recording>/` |
| Native-resolution video mosaics | `{real,synthetic}/results/comparison_videos/<recording>/` |
| Per-recording checkpoints, denoised arrays, metrics, waveforms, timing and progress scores | `{real,synthetic}/methods/<method>/<recording>/` |

Use a fresh output directory for this workflow. With `--synthetic`, the article command reads the supplied prepared synthetic cohort in place.

Add `--individual-videos` to request a noisy/denoised/reference video for each method and recording. A real-recording comparison has a blank ground-truth slot. SSIM in comparison figures and tables is averaged inside the imaging diaphragm ROI after a five-pixel erosion. PSNR/uPSNR and off-harmonic reduction retain their full-frame supports. An undefined metric is blank in the CSV and excluded from its aggregate count. For example, the unbiased MSE can be nonpositive, leaving uPSNR undefined.

## Use as a development/research tool

### Collect data

After Holodoppler and Dopplerview processing, run:

```bash
ldh_denoising collect --input "holo_path_list.txt" --output "/path/to/raw"
```

List one `.holo` path per line. Relative paths are resolved from the list file's directory. Blank lines and lines beginning with `#` are ignored. For `name.holo`, the collector looks for `name_HD/` and `name_DV/` inside the neighbouring `name/` directory or directly next to the acquisition. It reads flat-field M0 from `name_HD_output.h5` and reads the retinal and choroidal masks from `name_DV.h5` or exported PNGs. Manual retinal masks take precedence when available.

Each collected folder contains `m0.h5` and `masks/`, ready for `prepare`. If the source has no ROI mask, supply `--circle` during preparation. Use `collect --dry-run` to validate the inputs before copying. Each acquisition needs a unique output folder name.

### Prepare recordings and synthesize speckle

```bash
ldh_denoising prepare --input "path/to/raw" --output "path/to/prepared_real" --native-height 320 --circle 255 255 260
ldh_denoising synthesize --input "path/to/prepared_real" --output "path/to/prepared_synthetic"
```

Each raw recording folder contains `m0.npy` or an M0 HDF5 export, artery, vein and choroid masks, and `roi.npy` or `roi.png`. Existing `manual/` and `pseudo/` annotation names are supported. The public Zenodo dataset supplies `roi.png`, `choroidal_vessels.png`, `retinal_artery_manual.png`, and `retinal_vein_manual.png` in each `masks/` folder, together with the available choroidal subtypes. For native recordings, preparation clips those manual masks to the ROI before computing the background. If a ROI is missing, supply the aperture in source-image pixels with `--circle CX CY RADIUS`. Set `--fps` from the acquisition metadata when it differs from the default. `--native-height 320` reverses the square export's vertical cubic resize. If the rendered moment0 frames were not interpolated to square dimension, omit it. Inspect the prepared recording's `signals.csv` and `cycles.png` before training.

Synthesis uses the filtered regional traces, spatially correlated 80-look speckle with \(\sigma=0.65\) pixels, and an independent noisy target for Noise2Noise.

### Use or tune Phase2Patch on one recording

```bash
record="path/to/prepared_real/001_R"
run="path/to/phase2patch_run"
ldh_denoising train "$record" "$run" --device cuda --updates 8000 --patch-size 16
ldh_denoising denoise "$record" "$run/denoised.npy" --checkpoint "$run/fixed.pt" --device cuda
```

To experiment, use a fresh output directory and adjust `--updates`, `--patch-size` or `--learning-rate`. To fine-tune weights from an earlier run, pass its `fixed.pt` to `ldh_denoising train --checkpoint`. It starts a fresh optimizer on the new recording. To score a subset of methods or work with a different dataset, use `ldh_denoising benchmark --help`. To render a comparison again with a custom crop, frame or arterial segment, use `ldh_denoising figure --help`.

## Command reference

`ldh_denoising --help` lists the commands. Every command accepts `-h` or `--help`. If the package is already installed in your environment, rerun `python -m pip install -e .` to install the new command. Device values follow PyTorch syntax, such as `cpu`, `cuda` or `cuda:0`. `auto` selects CUDA when available and CPU otherwise. The article command requires CUDA, and BM3D requires the VapourSynth CUDA plugin regardless of the PyTorch device selected for the learned methods.

### `collect`

| Parameter | Default or requirement | Purpose |
| --- | --- | --- |
| `--input LIST` | Required | UTF-8 text file containing the `.holo` paths. |
| `--output DIR` | Required | Root for the collected raw recordings. |
| `--dry-run` | Off | Validate and list the sources without writing files. |

### `prepare`

| Parameter | Default or requirement | Purpose |
| --- | --- | --- |
| `--input DIR` | Required | One raw recording or its cohort directory. |
| `--output DIR` | Required | Root for prepared recording folders. |
| `--fps FPS` | `37000 / 256` | Rendered M0 frame rate in frames per second. |
| `--native-height HEIGHT` | Stored frame height | Recover native height from a square render. |
| `--circle CX CY RADIUS` | Uses the stored ROI | Fallback imaging aperture, in pixels of the stored image. |

### `synthesize`

| Parameter | Default or requirement | Purpose |
| --- | --- | --- |
| `--input DIR` | Required | One prepared recording or its cohort directory. |
| `--output DIR` | Required | New directory for synthetic recordings and their clean and paired targets. |

### `train`

| Parameter | Default or requirement | Purpose |
| --- | --- | --- |
| `RECORD` | Required | One prepared recording folder. |
| `OUTPUT` | Required | Directory for `fixed.pt` and interrupted-run state. |
| `--method METHOD` | `phase2patch` | Any learned method or replacement variant listed below. |
| `--updates N` | `8000` | Number of optimizer updates. |
| `--patch-size PIXELS` | `16` | Patch side for patch-replacement strategies. |
| `--learning-rate RATE` | Method-specific | Override the learning rate. Defaults are `5e-5` for Phase2Patch and its ablations, `1e-4` for UDVD, and `3e-4` for the other learned baselines. |
| `--checkpoint FILE` | Random initialization | Initialize from saved weights with a fresh optimizer. |
| `--device DEVICE` | `auto` | PyTorch device. |

### `denoise`

| Parameter | Default or requirement | Purpose |
| --- | --- | --- |
| `RECORD` | Required | One prepared recording folder. |
| `OUTPUT` | Required | New `.npy` file for the denoised video. |
| `--method METHOD` | `phase2patch` | Any learned method, replacement variant, or classical method listed below. |
| `--checkpoint FILE` | Required for learned methods | Matching trained weights. |
| `--window FRAMES` | `11` | Positive odd window for `temporal_average`. |
| `--device DEVICE` | `auto` | PyTorch device. |

### `article`

| Parameter | Default or requirement | Purpose |
| --- | --- | --- |
| `OUTPUT` | Required | Run directory for the two article benchmarks and publication outputs. |
| `--raw DIR` | Required | Extracted Zenodo dataset root or its `retinal/` or `retina/` directory. |
| `--synthetic DIR` | Generated from the real cohort | Matching prepared synthetic cohort. |
| `--device DEVICE` | `cuda` | CUDA device. `auto` is supported when CUDA is available. |
| `--score-every N` | `2000` | Updates between intermediate scores in `progress.json`. Use `0` for final scores only. |
| `--individual-videos` | Off | Also write videos for each denoising method and recording. |

### `benchmark`

| Parameter | Default or requirement | Purpose |
| --- | --- | --- |
| `OUTPUT` | Required | Run directory for scores, models and comparison outputs. |
| `--real DIR` | At least one of `--real` or `--synthetic` is required | Prepared real recording or cohort. |
| `--synthetic DIR` | At least one of `--real` or `--synthetic` is required | Prepared synthetic recording or cohort. |
| `--methods METHOD [METHOD ...]` | All applicable methods | Limit the run to the listed methods. Accepts the learned methods, replacement variants, classical methods and `noisy_input`. |
| `--updates N` | `8000` | Optimizer update budget for learned methods. |
| `--device DEVICE` | `cuda` | PyTorch device. |
| `--score-every N` | `2000` | Updates between intermediate scores in `progress.json`. Use `0` for final scores only. |
| `--individual-videos` | Off | Also write videos for each denoising method and recording. |

### `figure`

| Parameter | Default or requirement | Purpose |
| --- | --- | --- |
| `RECORD` | Required | One prepared recording folder. |
| `COHORT_RESULTS` | Required | The run's `real/` or `synthetic/` folder. |
| `OUTPUT` | Required | Destination filename. The command writes PNG and PDF versions. |
| `--frame INDEX` | Stored article framing or middle frame | Zero-based frame index for the image panels. |
| `--crop X0 Y0 X1 Y1` | Stored article crop or a crop near the segment | Bounding box in native pixels with exclusive upper bounds. |
| `--segment LABEL` | Stored article segment or largest labelled artery segment | Arterial segment for waveform evaluation in the figure. |

### Method identifiers

- **Learned methods:** `phase2patch`, `noise2noise`, `neighbor2neighbor`, `blind2unblind`, `structn2v`, `udvd`, `stbn`.
- **Replacement variants:** `full_frame`, `random_patch`, `average_patch`, `zero_patch`.
- **Classical methods:** `temporal_average`, `bm3d`.

Noise2Noise requires paired synthetic observations. The benchmark includes it only on synthetic data and runs the replacement and patch-size ablations only on real data.
