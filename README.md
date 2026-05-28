# FEMA FIS Streambed Profile Extraction

Automated extraction of streambed elevation profiles from FEMA Flood Insurance Study (FIS) profile charts. Uses a trained U-Net model to segment the streambed line from rasterized PDF pages, then calibrates pixel coordinates to station (ft) and elevation (ft NAVD88) using OCR-read axis labels.

## Overview

FEMA FIS reports contain multi-page profile charts showing the streambed and flood frequency profiles for each studied reach. This tool digitizes those streambed profiles automatically — replacing tedious manual digitization with a two-stage AI pipeline.

**Stage 1 — Segmentation:** A U-Net convolutional network trained on labeled FIS chart images identifies the streambed line in each chart image. A SAM (Segment Anything Model) fallback is available for new study areas before training data is available.

**Stage 2 — Calibration:** OCR reads the station and elevation axis tick labels and fits a linear pixel-to-coordinate transform. Station clipping uses the floodway cross-section table to constrain each extracted profile to its mapped reach.

**Output:** One CSV per profile page (`station_ft`, `elevation_ft`) plus a diagnostic overlay PNG showing the extracted line on the original chart image.

## Repository Contents

| Script | Purpose |
|--------|---------|
| `extract_fis_profiles_sam.py` | **Main extractor** — runs the full pipeline on a folder of FIS PDFs |
| `train_streambed_model.py` | U-Net training script — trains on labeled images from `generate_training_data.py` |
| `generate_training_data.py` | Builds a labeled training dataset from manually-verified profile extractions |
| `fema_floodway_tables.py` | Parses floodway summary tables from FIS PDFs → `floodway_data.csv` |
| `fema_fis_extract.py` | Extracts floodway and BFE table data from FEMA NFHL geodatabases |
| `fema_downloader.py` | Downloads FIS PDFs and NFHL data from the FEMA Map Service Center |
| `parse_floodway_tables.py` | Lower-level floodway table parser utilities |
| `validate_profiles.py` | Profile validation and QC utilities |

## Requirements

```
pip install pymupdf segment-geospatial opencv-python torch torchvision pytesseract pillow pandas numpy
```

**Tesseract OCR** is required for axis label reading on pages with non-selectable (vectorized) text:
- Windows: https://github.com/UB-Mannheim/tesseract/wiki
- Linux/macOS: `sudo apt install tesseract-ocr` / `brew install tesseract`

A CUDA-capable GPU is strongly recommended for training and speeds up inference, but CPU works for both.

## Quick Start

### 1. Prepare inputs

Download FIS PDFs for your study county using `fema_downloader.py`, or place them manually in `fema_output/`. Files should be named with a consistent prefix (default glob: `FIS_*.pdf`).

Extract the floodway cross-section table:

```bash
python fema_floodway_tables.py
```

This produces `fema_output/floodway_data.csv` with columns `stream_name`, `distance_ft`, and associated floodway data. It is used to clip each extracted profile to the correct reach extent.

### 2. Run extraction (SAM fallback — no training required)

Set `MODEL_PATH = None` in the CONFIG block of `extract_fis_profiles_sam.py`, then:

```bash
python extract_fis_profiles_sam.py
```

Results are written to `fema_output/streambed_profiles/`.

### 3. Train a U-Net for your study area (recommended)

After verifying a set of SAM-extracted profiles are correct, build a training dataset and train:

```bash
python generate_training_data.py   # builds training_data/images/ and training_data/masks/
python train_streambed_model.py    # trains U-Net; saves training_data/streambed_unet_best.pth
```

Then set `MODEL_PATH = SCRIPT_DIR / 'training_data' / 'streambed_unet_best.pth'` and re-run the extractor. The trained model runs ~10× faster than SAM and is more consistent.

### 4. Review outputs

Each processed page produces:
- `FIS_<panel>_p<NNN>_streambed.csv` — station/elevation point pairs
- `FIS_<panel>_p<NNN>_diagnostic.png` — overlay of extracted line on the original chart

Inspect the diagnostic PNGs to identify any pages that need manual correction.

## Configuration

All settings live in the `CONFIG` block at the top of `extract_fis_profiles_sam.py`. No command-line arguments are used.

```python
# Point at your PDF folder (or set PDF_DIR = None and fill in PDFS list)
PDF_DIR  = SCRIPT_DIR / 'fema_output'
PDF_GLOB = 'FIS_*.pdf'

# Floodway CSV from fema_floodway_tables.py (set None to disable station clipping)
FLOODWAY_CSV = SCRIPT_DIR / 'fema_output' / 'floodway_data.csv'

# Tesseract path (None = use system PATH)
TESSERACT_CMD = None
# Example (Windows): TESSERACT_CMD = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Elevation axis range — ADJUST FOR YOUR STUDY AREA
ELV_MIN_VAL = 0       # ft NAVD88  (use 0 for coastal studies)
ELV_MAX_VAL = 2000    # ft NAVD88  (increase for high-elevation studies)

# Process a page subset for testing (None = all pages)
PAGE_RANGE = None     # e.g. (7, 15) to run only pages 7–15
```

## Adapting to a New Study Area

1. Set `PDF_DIR` to your FIS PDF folder
2. Run `fema_floodway_tables.py` to generate `floodway_data.csv` for your study, or set `FLOODWAY_CSV = None` to skip station clipping on first runs
3. Adjust `ELV_MIN_VAL` / `ELV_MAX_VAL` if your study's elevations fall outside 0–2000 ft NAVD88
4. Run the extractor with `MODEL_PATH = None` (SAM) to generate initial extractions
5. Verify a representative sample of diagnostic PNGs, then train a U-Net for faster, more consistent results

## Performance

Tested on Wayne County, MI (FEMA panel series 26163C):

| Metric | Value |
|--------|-------|
| PDFs processed | 3 panels |
| Profile pages extracted | 288 |
| U-Net validation IoU | 0.961 |
| Backend | U-Net (epoch 59) |
| Calibration method | OCR (vectorized text pages) |

## Notes

- The trained `.pth` model file is not included in this repository (too large for git). Train your own using the workflow above, or contact the repository owner for the Wayne County model.
- `training_data/`, `fema_output/`, and all `.csv`/`.pth` files are excluded by `.gitignore`.
- Station clipping uses the floodway XS distance range from `floodway_data.csv` plus a configurable buffer (`STATION_CLIP_BUFFER`, default 200 ft). Pages whose stream is not in the floodway table are clipped to the detected flood-profile line extent instead.
