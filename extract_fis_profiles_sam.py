"""
Extract streambed profiles from FEMA FIS PDFs using AI image segmentation.

Replaces PDF vector-path parsing with a fully raster-based pipeline:
  1. Render each profile page to an image with PyMuPDF
  2. Detect chart plot-area boundary from the rendered image (OpenCV contour analysis)
  3. Segment the streambed using either:
       a) Trained U-Net (MODEL_PATH set) — fast, deterministic, domain-specific
       b) SAM auto-segmentation (MODEL_PATH = None) — general-purpose, no training required
  4. Calibrate pixel coordinates to station / elevation via OCR axis labels

Dependencies:
  pip install pymupdf segment-geospatial opencv-python torch torchvision pytesseract pillow pandas

Optional (for OCR calibration — required when FIS text is not selectable):
  Install Tesseract: https://github.com/UB-Mannheim/tesseract/wiki

Training workflow (optional but recommended for new study areas):
  1. python generate_training_data.py   — build labeled dataset from existing correct profiles
  2. python train_streambed_model.py    — train U-Net; saves streambed_unet_best.pth
  3. Set MODEL_PATH below to the .pth file; re-run this script

Usage (no arguments):
  python extract_fis_profiles_sam.py

Adapting to a new flood insurance study:
  1. Set PDF_DIR to the folder containing your FIS profile PDFs (or fill in PDFS list)
  2. Set FLOODWAY_CSV to the output of fema_floodway_tables.py for your study
     (or set to None to disable station clipping — recommended for first runs)
  3. If elevations in your study are outside 0–2000 ft NAVD88, adjust ELV_MIN_VAL / ELV_MAX_VAL
  4. Optionally train a new U-Net on your study's pages for best accuracy
"""
import fitz
import numpy as np
from pathlib import Path
from collections import defaultdict
from scipy.ndimage import median_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import re
import cv2

SCRIPT_DIR = Path(__file__).resolve().parent

# ── CONFIG ────────────────────────────────────────────────────────────────────
# All paths default to locations relative to this script.
# Override any path with an absolute Path() for a different layout.

# ── Input PDFs ────────────────────────────────────────────────────────────────
# Option A (recommended): point PDF_DIR at a folder and set PDF_GLOB.
#   All matching files are processed in sorted order.
# Option B: set PDF_DIR = None and list files explicitly in PDFS.
PDF_DIR  = SCRIPT_DIR / 'fema_output'   # folder to scan; set None to use PDFS list
PDF_GLOB = 'FIS_*.pdf'                  # glob pattern within PDF_DIR

PDFS = [                                # used only when PDF_DIR is None
    SCRIPT_DIR / 'fema_output' / 'FIS_Wayne_MI_26163CV003A.pdf',
    SCRIPT_DIR / 'fema_output' / 'FIS_Wayne_MI_26163CV003B.pdf',
    SCRIPT_DIR / 'fema_output' / 'FIS_Wayne_MI_26163CV004A.pdf',
]

# ── Output / ancillary paths ──────────────────────────────────────────────────
OUTD         = SCRIPT_DIR / 'fema_output' / 'streambed_profiles'
# floodway_data.csv is produced by fema_floodway_tables.py.
# Set to None to disable station clipping (useful for initial runs or studies
# without a floodway table).
FLOODWAY_CSV = SCRIPT_DIR / 'fema_output' / 'floodway_data.csv'

# ── Tesseract OCR ─────────────────────────────────────────────────────────────
# Set to the full path of tesseract.exe if it is not on your system PATH.
# Leave as None to use whichever tesseract is found on PATH.
# Example (Windows): TESSERACT_CMD = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
TESSERACT_CMD = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

SCALE     = 300 / 72    # px per PDF pt — full-resolution render for diagnostics/calibration
SAM_SCALE = 150 / 72    # px per PDF pt — SAM input (2× downsampled for speed)

# ── Model selection ───────────────────────────────────────────────────────────
# Set MODEL_PATH to use the trained U-Net (recommended after running
# generate_training_data.py + train_streambed_model.py).
# Set to None to fall back to SAM auto-segmentation.
MODEL_PATH = SCRIPT_DIR / 'training_data' / 'streambed_unet_best.pth'

# SAM fallback (used only when MODEL_PATH is None or file does not exist):
# 'vit_b' (375 MB, fast), 'vit_l' (1.2 GB), 'vit_h' (2.4 GB, best accuracy)
SAM_MODEL_TYPE     = 'vit_b'
SAM_CHECKPOINT_DIR = SCRIPT_DIR / 'sam_checkpoints'

# Chart boundary fallback fractions — used only when automatic detection fails.
# Expressed as fractions of image width/height so they scale with any FIS format.
# The defaults work for standard FEMA FIS landscape profile pages.
CHART_COL_MIN_FRAC = 0.05   # chart left edge as fraction of image width
CHART_COL_MAX_FRAC = 0.97   # chart right edge
CHART_ROW_MIN_FRAC = 0.20   # chart top edge (below title)
CHART_ROW_MAX_FRAC = 0.87   # chart bottom edge (above station labels)

# Streambed mask selection criteria (applied to SAM masks):
MASK_MIN_WIDTH_FRAC  = 0.45   # mask must span this fraction of chart width
MASK_MIN_ASPECT      = 4.0    # mask bbox must be this much wider than tall
MASK_MAX_INTENSITY   = 140    # mean pixel intensity of masked region (0=black, 255=white)
MASK_MIN_ROW_FRAC    = 0.25   # mask center row must be at least this far down in chart

# Profile detection: a page is a profile chart if it has ≥2 wide (>50% width) dark lines
MIN_WIDE_LINES = 2

# Axis calibration label criteria
# Station axis: labels must be multiples of STA_MOD and >= STA_MIN_VAL.
# STA_MOD = 100 works for most FIS studies (labels at 0, 100, 200 ... ft).
# For very short reaches labeled at 50-ft intervals, lower STA_MOD to 50.
STA_MIN_VAL   = 100
STA_MOD       = 100
STA_COL_MIN   = 100
STA_COL_MAX   = 6000
# Elevation axis: labels must be multiples of ELV_MOD within [ELV_MIN_VAL, ELV_MAX_VAL].
# *** ADJUST FOR YOUR STUDY AREA ***
#   Inland / high-relief (most of US):  ELV_MIN_VAL = 0,   ELV_MAX_VAL = 5000
#   Coastal / low-lying (0–50 ft NAVD): ELV_MIN_VAL = 0,   ELV_MAX_VAL = 200
#   Default covers 0–2000 ft — suitable for most FEMA studies.
ELV_MOD       = 10
ELV_MIN_VAL   = 0
ELV_MAX_VAL   = 2000
ELV_ROW_MIN   = 10
ELV_ROW_MAX   = 6000
OCR_STA_ROW_FRAC = (0.88, 1.00)
OCR_STA_COL_FRAC = (0.05, 0.95)
OCR_ELV_COL_FRAC = (0.00, 0.10)
OCR_ELV_ROW_FRAC = (0.05, 0.95)
OCR_SCALE        = 150 / 72

PAGE_RANGE = None      # (start, end) 1-based inclusive; None = all profile pages
OVERWRITE   = True   # set False to skip pages whose CSV already exists (resume mode)
UNET_BATCH  = 8      # tiles per forward pass — increase if GPU memory allows
NAME_OCR_SCALE = 200 / 72   # render scale for stream-name OCR

# Station clipping: how far (ft) outside the floodway XS range to allow.
# Points outside [dist_min - STATION_CLIP_BUFFER, dist_max + STATION_CLIP_BUFFER]
# are dropped.  Set to None to disable clipping.
STATION_CLIP_BUFFER = 200   # ft

# ── END CONFIG ────────────────────────────────────────────────────────────────

# Apply Tesseract path override if configured
if TESSERACT_CMD is not None:
    try:
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_CMD)
    except ImportError:
        pass


# ── SAM model loading (via geoai / samgeo) ───────────────────────────────────

def load_sam_model():
    """
    Load SAM using the geoai environment's samgeo.SamGeo class.
    samgeo handles checkpoint download automatically (to ~/.cache/torch/hub or
    a custom checkpoint_dir).  We access its underlying mask_generator
    directly so we can run in-memory inference on numpy arrays.
    """
    from samgeo import SamGeo

    SAM_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    sam_kwargs = dict(
        points_per_side=32,
        pred_iou_thresh=0.86,
        stability_score_thresh=0.90,
        min_mask_region_area=200,
    )

    # SamGeo downloads the checkpoint if not present, registers it with
    # segment_anything, and exposes self.mask_generator for in-memory use.
    sam = SamGeo(
        model_type=SAM_MODEL_TYPE,
        automatic=True,
        checkpoint_dir=str(SAM_CHECKPOINT_DIR),
        sam_kwargs=sam_kwargs,
    )

    device = sam.device
    print(f'  SAM model ({SAM_MODEL_TYPE}) loaded on {device} via samgeo {sam.__module__}')

    # sam.mask_generator is a SamAutomaticMaskGenerator — supports .generate(image_array)
    return sam.mask_generator


# ── Image rendering ───────────────────────────────────────────────────────────

def render_page(page, scale):
    """Render a PDF page to a (H, W, 3) uint8 RGB numpy array at given scale."""
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale))
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        arr = arr[:, :, :3]
    return arr


# ── Chart area detection ──────────────────────────────────────────────────────

def detect_chart_bbox(img_arr):
    """
    Detect the chart plot-area bounding box from the rendered image.

    Strategy: find the outermost large-area black rectangle that forms the
    chart border, using contour analysis on the thresholded image.
    Falls back to fractional defaults (CHART_*_FRAC) if detection fails.

    Returns (col_min, col_max, row_min, row_max) in image pixels.
    """
    H, W = img_arr.shape[:2]
    gray = cv2.cvtColor(img_arr, cv2.COLOR_RGB2GRAY)

    # Isolate dark pixels (chart border, lines)
    _, binary = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)

    # Morphological closing to connect gaps in the border lines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    best_area = 0
    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)
            area = w * h
            if (w > 0.4 * W and h > 0.25 * H         # large enough to be the chart
                    and area > best_area
                    and area < 0.95 * W * H):          # not the whole page
                best_area = area
                best = (x, x + w, y, y + h)

    if best is not None:
        return best

    # Fallback: fractional defaults
    return (
        int(CHART_COL_MIN_FRAC * W),
        int(CHART_COL_MAX_FRAC * W),
        int(CHART_ROW_MIN_FRAC * H),
        int(CHART_ROW_MAX_FRAC * H),
    )


# ── Legend box detection ──────────────────────────────────────────────────────

def detect_legend_left_col(img_arr, chart_bbox):
    """
    Detect the pixel column of the left edge of the LEGEND box inside the
    chart area.  The legend box is a solid-bordered white rectangle in the
    lower-right portion of the chart.

    Strategy: in the lower 50% of the chart, scan columns from right to left
    and find the leftmost column where a tall vertical dark line exists —
    that is the legend box left border.

    Returns the column index in the full image, or None if not found.
    """
    col_min, col_max, row_min, row_max = chart_bbox
    chart_h = row_max - row_min
    chart_w = col_max - col_min

    # Focus on lower 50%, right 60% of chart (where legend always lives)
    r0 = row_min + int(0.50 * chart_h)
    r1 = row_max
    c0 = col_min + int(0.40 * chart_w)
    c1 = col_max

    crop = img_arr[r0:r1, c0:c1]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)

    # Dark pixels (legend border lines are black)
    dark = (gray < 80).astype(np.uint8)
    crop_h, crop_w = dark.shape

    # For each column, count how many dark pixels span the column vertically.
    # The legend left border is a nearly-full-height dark column.
    dark_frac_per_col = dark.sum(axis=0) / max(crop_h, 1)

    # Scan from right to left; take the leftmost column with >25% dark rows
    THRESHOLD = 0.25
    candidates = np.where(dark_frac_per_col > THRESHOLD)[0]
    if len(candidates) == 0:
        return None

    legend_col_in_crop = int(candidates.min())
    return c0 + legend_col_in_crop   # full-image column


# ── Flood-profile line extent detection ──────────────────────────────────────

def detect_flood_profile_extent(img_arr, chart_bbox):
    """
    Detect the left and right column extent of the flood-profile lines
    (solid/dashed dark horizontal lines in the upper portion of the chart).

    Strategy:
      1. Crop the upper 70% of the chart (above the streambed zone).
      2. Apply a horizontal morphological opening to isolate long horizontal
         dark segments (flood profile lines, not text or grid ticks).
      3. Find the minimum and maximum column that contains such a segment.

    Returns (col_left, col_right) in full-image pixel coordinates, or None.
    """
    col_min, col_max, row_min, row_max = chart_bbox
    chart_h = row_max - row_min
    chart_w = col_max - col_min

    # Focus on upper 70% of chart — flood profiles live here
    r0 = row_min + int(0.05 * chart_h)   # skip top border
    r1 = row_min + int(0.70 * chart_h)
    crop = img_arr[r0:r1, col_min:col_max]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)

    # Threshold dark pixels
    _, dark = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)

    # Horizontal opening: keep only runs of dark pixels ≥ 20% of chart width
    # (flood profile lines span the full data area; short runs are text/ticks)
    min_run = max(5, int(0.20 * chart_w))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_run, 1))
    opened = cv2.morphologyEx(dark, cv2.MORPH_OPEN, h_kernel)

    # Exclude outer 3% margins (chart border lines)
    crop_h_o, crop_w = opened.shape
    margin = max(2, int(0.03 * crop_w))
    opened[:, :margin]  = 0
    opened[:, -margin:] = 0

    # Find column extent of surviving dark pixels
    col_proj = opened.sum(axis=0)
    active_cols = np.where(col_proj > 0)[0]
    if len(active_cols) == 0:
        return None

    # Must span at least 20% of chart width to be a real flood profile line
    span = int(active_cols.max()) - int(active_cols.min())
    if span < int(0.20 * chart_w):
        return None

    return col_min + int(active_cols.min()), col_min + int(active_cols.max())


# ── Profile-chart detection ───────────────────────────────────────────────────

def is_profile_chart(img_arr, chart_bbox):
    """
    Return True if this page looks like a profile chart.

    A profile page has ≥MIN_WIDE_LINES horizontally-spanning dark bands
    within the chart area. Detected by row-projection of dark pixels.
    """
    col_min, col_max, row_min, row_max = chart_bbox
    crop = img_arr[row_min:row_max, col_min:col_max]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    # Dark pixel count per row
    dark_per_row = (gray < 80).sum(axis=1)
    chart_w = col_max - col_min
    # A "line row" has dark pixels across > 30% of chart width
    line_rows = (dark_per_row > 0.30 * chart_w).astype(np.uint8)
    # Count connected groups of such rows (= distinct horizontal lines)
    n_labels, _ = cv2.connectedComponents(line_rows.reshape(-1, 1))
    n_lines = n_labels - 1   # subtract background
    return n_lines >= MIN_WIDE_LINES


# ── SAM-based streambed segmentation ─────────────────────────────────────────

def segment_streambed_sam(img_arr, chart_bbox, mask_generator):
    """
    Use SAM auto-mask generation to isolate the streambed line.

    The streambed is identified as the lowest (highest row index), widest,
    darkest elongated mask within the chart area.

    Returns a dict {col_in_full_image: row_in_full_image} representing the
    bottom edge of the streambed mask at each column. Empty dict on failure.
    """
    col_min, col_max, row_min, row_max = chart_bbox
    chart_h = row_max - row_min
    chart_w = col_max - col_min

    # Crop to chart area and ensure uint8 RGB (SAM requirement)
    crop = img_arr[row_min:row_max, col_min:col_max].copy()
    if crop.dtype != np.uint8:
        crop = crop.astype(np.uint8)

    # Run SAM — returns list of annotation dicts
    anns = mask_generator.generate(crop)

    if not anns:
        return {}

    # ── Filter masks to candidate streambed segments ──────────────────────
    candidates = []
    for ann in anns:
        seg  = ann['segmentation']          # bool (H, W)
        bx, by, bw, bh = ann['bbox']        # XYWH in crop coords

        # 1. Must span a large fraction of the chart width
        if bw < MASK_MIN_WIDTH_FRAC * chart_w:
            continue

        # 2. Must be elongated (much wider than tall — it's a line, not a blob)
        if bh < 1 or bw / bh < MASK_MIN_ASPECT:
            continue

        # 3. Must be dark (mean intensity of masked pixels)
        masked_pixels = crop[seg]
        if masked_pixels.size == 0:
            continue
        mean_intensity = float(masked_pixels.mean())
        if mean_intensity > MASK_MAX_INTENSITY:
            continue

        # 4. Center row must be in the lower portion (not header/title)
        center_row_frac = (by + bh / 2) / chart_h
        if center_row_frac < MASK_MIN_ROW_FRAC:
            continue

        candidates.append((center_row_frac, seg, bx, by, bw, bh, mean_intensity))

    if not candidates:
        return {}

    # Among candidates, pick the one with the highest center row
    # (lowest on the page = streambed, not a flood profile above it).
    # Break ties by preferring darker masks (lower mean intensity).
    candidates.sort(key=lambda x: (-x[0], x[6]))  # descend by row, ascend by intensity
    _, best_seg, _, _, _, _, _ = candidates[0]

    # ── Extract the bottom edge of the selected mask ──────────────────────
    # The bottom edge of the streambed mask corresponds to the streambed line
    # itself (for an open-stroke line the mask is thin; for a filled polygon
    # mode the bottom edge is also correct since the polygon sits below it).
    mask_rows, mask_cols = np.where(best_seg)
    if mask_rows.size == 0:
        return {}

    envelope = {}
    for ci_crop in np.unique(mask_cols):
        rows_at_col = mask_rows[mask_cols == ci_crop]
        ri_crop = int(rows_at_col.max())   # bottom edge of line at this column
        # Map back to full-image coordinates
        ci_full = ci_crop + col_min
        ri_full = ri_crop + row_min
        envelope[ci_full] = max(envelope.get(ci_full, -np.inf), ri_full)

    return envelope


# ── Axis calibration (identical to vector-path version) ──────────────────────

def mb_to_img(mx, my, media_w, media_h):
    """Mediabox coords (PDF pts) → image pixel (col, row) at full SCALE."""
    if media_w >= media_h:
        return mx * SCALE, (media_h - my) * SCALE
    else:
        return (media_h - my) * SCALE, mx * SCALE


def _ocr_boxes(img_arr, row0, row1, col0, col1):
    """Return [(text, cx, cy), ...] for each word box in the given crop region."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return []
    crop = img_arr[row0:row1, col0:col1]
    pil  = Image.fromarray(crop)
    cfg  = '--psm 6 -c tessedit_char_whitelist=0123456789-, '
    data = pytesseract.image_to_data(
        pil, config=cfg, output_type=pytesseract.Output.DICT, timeout=15)
    boxes = []
    for i, txt in enumerate(data['text']):
        txt = txt.strip()
        if not txt:
            continue
        bx = data['left'][i] + data['width'][i] / 2 + col0
        by = data['top'][i]  + data['height'][i] / 2 + row0
        boxes.append((txt, bx, by))
    return boxes


def get_axis_calibration_text(page, media_w, media_h):
    """Extract calibration from PDF text spans (selectable text)."""
    blocks = page.get_text('dict', flags=0)['blocks']
    sta_pts, elv_pts = [], []
    for b in blocks:
        if b['type'] != 0:
            continue
        for line in b['lines']:
            for span in line['spans']:
                txt = span['text'].strip().replace(',', '')
                try:
                    val = int(txt)
                except ValueError:
                    continue
                mx0, my0, mx1, my1 = span['bbox']
                ic, ir = mb_to_img((mx0 + mx1) / 2, (my0 + my1) / 2, media_w, media_h)
                if val >= STA_MIN_VAL and val % STA_MOD == 0 and STA_COL_MIN <= ic <= STA_COL_MAX:
                    sta_pts.append((val, ic))
                elif val % ELV_MOD == 0 and ELV_MIN_VAL <= val <= ELV_MAX_VAL and ELV_ROW_MIN <= ir <= ELV_ROW_MAX:
                    elv_pts.append((val, ir))
    if len(sta_pts) < 2 or len(elv_pts) < 2:
        return None, None
    sta_by_val = defaultdict(list)
    for v, c in sta_pts:
        sta_by_val[v].append(c)
    elv_by_val = defaultdict(list)
    for v, r in elv_pts:
        elv_by_val[v].append(r)
    sta_arr = np.array([(v, float(np.median(cs))) for v, cs in sta_by_val.items()])
    elv_arr = np.array([(v, float(np.median(rs))) for v, rs in elv_by_val.items()])
    return np.polyfit(sta_arr[:, 1], sta_arr[:, 0], 1), np.polyfit(elv_arr[:, 1], elv_arr[:, 0], 1)


def get_axis_calibration_ocr(page, img=None):
    """OCR-based calibration for pages with vectorized (non-selectable) text."""
    if img is None:
        pix = page.get_pixmap(matrix=fitz.Matrix(OCR_SCALE, OCR_SCALE))
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 4:
            img = img[:, :, :3]
    H, W = img.shape[:2]

    sr0, sr1 = int(OCR_STA_ROW_FRAC[0] * H), int(OCR_STA_ROW_FRAC[1] * H)
    sc0, sc1 = int(OCR_STA_COL_FRAC[0] * W), int(OCR_STA_COL_FRAC[1] * W)
    er0, er1 = int(OCR_ELV_ROW_FRAC[0] * H), int(OCR_ELV_ROW_FRAC[1] * H)
    ec0, ec1 = int(OCR_ELV_COL_FRAC[0] * W), int(OCR_ELV_COL_FRAC[1] * W)

    sta_boxes = _ocr_boxes(img, sr0, sr1, sc0, sc1)
    elv_boxes = _ocr_boxes(img, er0, er1, ec0, ec1)
    elv_boxes += _ocr_boxes(img, er0, er1, int(0.90 * W), W)

    scale_ratio = SCALE / OCR_SCALE
    sta_pts, elv_pts = [], []

    for txt, bx, by in sta_boxes:
        try:
            val = int(txt.replace(',', ''))
        except ValueError:
            continue
        if val >= STA_MIN_VAL and val % STA_MOD == 0:
            sta_pts.append((val, bx * scale_ratio))

    for txt, bx, by in elv_boxes:
        try:
            val = int(txt.replace(',', ''))
        except ValueError:
            continue
        if ELV_MIN_VAL <= val <= ELV_MAX_VAL and val % ELV_MOD == 0:
            elv_pts.append((val, by * scale_ratio))

    if len(sta_pts) < 2 or len(elv_pts) < 2:
        return None, None

    sta_by_val = defaultdict(list)
    for v, c in sta_pts:
        sta_by_val[v].append(c)
    elv_by_val = defaultdict(list)
    for v, r in elv_pts:
        elv_by_val[v].append(r)

    sta_arr = np.array([(v, float(np.median(cs))) for v, cs in sta_by_val.items()])
    elv_arr = np.array([(v, float(np.median(rs))) for v, rs in elv_by_val.items()])

    if len(sta_arr) < 2 or len(elv_arr) < 2:
        return None, None

    # Robust outlier rejection for elevation
    if len(elv_arr) >= 3:
        coeff_pre = np.polyfit(elv_arr[:, 1], elv_arr[:, 0], 1)
        resid = np.abs(elv_arr[:, 0] - (coeff_pre[0] * elv_arr[:, 1] + coeff_pre[1]))
        thr = max(3 * np.median(resid), 5.0)
        keep = resid <= thr
        if keep.sum() >= 2:
            elv_arr = elv_arr[keep]

    return np.polyfit(sta_arr[:, 1], sta_arr[:, 0], 1), np.polyfit(elv_arr[:, 1], elv_arr[:, 0], 1)


def get_axis_calibration(page, media_w, media_h, img_ocr=None):
    """Try PDF text first, then OCR fallback."""
    result = get_axis_calibration_text(page, media_w, media_h)
    if result[0] is not None:
        return result[0], result[1], 'text'
    result = get_axis_calibration_ocr(page, img=img_ocr)
    if result[0] is not None:
        return result[0], result[1], 'ocr'
    return None, None, None


# ── Coordinate scaling between SAM-scale and SCALE images ────────────────────

def sam_to_full_scale(col_sam, row_sam):
    """Convert pixel coordinates from SAM_SCALE image to full SCALE image."""
    ratio = SCALE / SAM_SCALE
    return col_sam * ratio, row_sam * ratio


# ── Trained U-Net inference ───────────────────────────────────────────────────

def load_unet_model(model_path):
    """
    Load the trained U-Net checkpoint saved by train_streambed_model.py.
    Returns (model, crop_h, crop_w) or None if the file is missing.
    """
    import torch
    # Import the UNet class from the training script
    import importlib.util, sys
    spec = importlib.util.spec_from_file_location(
        'train_streambed_model',
        Path(__file__).parent / 'train_streambed_model.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ckpt = torch.load(str(model_path), map_location='cpu')
    model = mod.UNet(in_channels=3, out_channels=1, base_ch=ckpt.get('base_ch', 16))
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    crop_h = ckpt.get('crop_h', 320)
    crop_w = ckpt.get('crop_w', 640)
    val_iou = ckpt.get('val_iou', float('nan'))
    print(f'  U-Net loaded  (epoch {ckpt["epoch"]}, val IoU={val_iou:.4f}, crop={crop_h}x{crop_w})')
    return model, crop_h, crop_w


def segment_streambed_unet(img_arr, chart_bbox, unet_model, crop_h, crop_w):
    """
    Run the trained U-Net over the chart area with a sliding window and
    assemble the full-resolution streambed mask.

    Strides by half the crop width so each column is covered by ≥2 windows;
    predictions are averaged before thresholding to reduce edge artefacts.

    Returns a dict {col: row} of the bottom edge per column, same format as
    segment_streambed_sam().
    """
    import torch
    import torch.nn.functional as F

    col_min, col_max, row_min, row_max = chart_bbox
    chart_h = row_max - row_min
    chart_w = col_max - col_min

    # Crop to chart area
    crop_full = img_arr[row_min:row_max, col_min:col_max].astype(np.float32) / 255.0
    H, W = crop_full.shape[:2]

    # Accumulation buffers for averaging overlapping window predictions
    prob_sum   = np.zeros((H, W), dtype=np.float32)
    count_map  = np.zeros((H, W), dtype=np.float32)

    stride_w = max(1, crop_w // 2)

    # Cover the full chart height with overlapping row bands so the flat
    # bottom section (which sits lower than the sloping reaches) is always
    # inside at least one window.  Step by half the crop height.
    stride_h  = max(1, crop_h // 2)
    row_starts = list(range(0, max(1, H - crop_h + 1), stride_h))
    if not row_starts or row_starts[-1] + crop_h < H:
        row_starts.append(max(0, H - crop_h))
    row_centers = [r + crop_h // 2 for r in row_starts]

    # Collect all sliding-window tiles, then run in batches for efficiency
    tiles, positions = [], []
    for rc in row_centers:
        r0 = max(0, rc - crop_h // 2)
        r1 = r0 + crop_h
        if r1 > H:
            r1 = H; r0 = max(0, r1 - crop_h)

        c0 = 0
        while c0 < W:
            c1 = c0 + crop_w
            if c1 > W:
                c0 = max(0, W - crop_w); c1 = W

            window = crop_full[r0:r1, c0:c1]
            pad_h  = crop_h - window.shape[0]
            pad_w  = crop_w - window.shape[1]
            if pad_h > 0 or pad_w > 0:
                window = np.pad(window, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')

            tiles.append(window.transpose(2, 0, 1).astype(np.float32))
            positions.append((r0, r1, c0, c1))

            if c1 >= W:
                break
            c0 += stride_w

    with torch.no_grad():
        for i in range(0, len(tiles), UNET_BATCH):
            batch   = torch.from_numpy(np.stack(tiles[i:i + UNET_BATCH]))
            probs_b = torch.sigmoid(unet_model(batch)).squeeze(1).numpy()
            for j, (r0, r1, c0, c1) in enumerate(positions[i:i + UNET_BATCH]):
                probs   = probs_b[j]
                valid_h = min(r1 - r0, H - r0)
                valid_w = min(c1 - c0, W - c0)
                prob_sum[r0:r0+valid_h, c0:c0+valid_w] += probs[:valid_h, :valid_w]
                count_map[r0:r0+valid_h, c0:c0+valid_w] += 1.0

    count_map = np.maximum(count_map, 1.0)
    prob_map  = prob_sum / count_map
    mask      = (prob_map > 0.5).astype(np.uint8)

    # Zero out the bottom 15% of the chart crop — that zone contains the
    # horizontal axis border and station label area, not the streambed.
    axis_row = int(0.85 * H)
    mask[axis_row:, :] = 0
    # Also zero out the top 15% (title / flood profile header area)
    mask[:int(0.15 * H), :] = 0

    if mask.sum() == 0:
        return {}

    # Extract the bottom edge of the PRIMARY prediction cluster per column.
    # Raw max() would pick up isolated pixels below the streambed (e.g. the
    # bottoms of legend text letters).  Instead, per column we walk down the
    # sorted predicted rows and stop at the first gap > CLUSTER_GAP_PX —
    # everything above that gap is the main streambed cluster.
    CLUSTER_GAP_PX = 8
    envelope = {}
    mask_rows, mask_cols = np.where(mask)
    for ci_crop in np.unique(mask_cols):
        rows_at_col = np.sort(mask_rows[mask_cols == ci_crop])
        split_idx = len(rows_at_col)
        for k in range(1, len(rows_at_col)):
            if rows_at_col[k] - rows_at_col[k - 1] > CLUSTER_GAP_PX:
                split_idx = k
                break
        ri_crop = int(rows_at_col[split_idx - 1])
        ci_full  = ci_crop + col_min
        ri_full  = ri_crop + row_min
        envelope[ci_full] = max(envelope.get(ci_full, -np.inf), ri_full)

    # Gap filling: linearly interpolate short gaps (≤150 px).
    MAX_GAP_FILL_PX   = 150
    # Continuity: any gap larger than this breaks the line into separate segments.
    MAX_CONTINUITY_PX = 200
    if envelope:
        all_cols = sorted(envelope.keys())
        filled = dict(envelope)
        prev_col, prev_row = None, None
        for ci in all_cols:
            if prev_col is not None and 1 < ci - prev_col <= MAX_GAP_FILL_PX:
                for gap_c in range(prev_col + 1, ci):
                    t = (gap_c - prev_col) / (ci - prev_col)
                    filled[gap_c] = prev_row + t * (filled[ci] - prev_row)
            prev_col, prev_row = ci, filled[ci]
        envelope = filled

        # Keep only the longest continuous segment (no column gap > MAX_CONTINUITY_PX).
        all_cols = sorted(envelope.keys())
        if len(all_cols) > 1:
            # Find segment boundaries
            breaks = [i for i in range(1, len(all_cols))
                      if all_cols[i] - all_cols[i - 1] > MAX_CONTINUITY_PX]
            seg_starts = [0] + [b for b in breaks]
            seg_ends   = [b for b in breaks] + [len(all_cols)]
            # Largest segment by column span
            best_start, best_end, best_span = 0, len(all_cols), 0
            for s, e in zip(seg_starts, seg_ends):
                span = all_cols[e - 1] - all_cols[s]
                if span > best_span:
                    best_span = span
                    best_start, best_end = s, e
            keep_cols = set(all_cols[best_start:best_end])
            envelope = {c: r for c, r in envelope.items() if c in keep_cols}

    return envelope


# ── Main loop ─────────────────────────────────────────────────────────────────

OUTD.mkdir(parents=True, exist_ok=True)

# ── Load floodway XS data for station clipping ────────────────────────────────
_fw_df = None
if STATION_CLIP_BUFFER is not None and FLOODWAY_CSV.exists():
    _fw_df = pd.read_csv(FLOODWAY_CSV)
    _fw_summary = _fw_df.groupby('stream_name').agg(
        dist_min=('distance_ft', 'min'),
        dist_max=('distance_ft', 'max'),
    ).reset_index()
    print(f'Loaded floodway XS data: {len(_fw_df)} rows, {_fw_df["stream_name"].nunique()} streams')
else:
    _fw_summary = None
    if STATION_CLIP_BUFFER is not None:
        print(f'WARN: FLOODWAY_CSV not found at {FLOODWAY_CSV} — station clipping disabled')


def extract_stream_name_from_page(page, img_name=None):
    """
    Extract the stream name from the PDF page and match it against floodway
    stream names.  Tries selectable text first; falls back to full-page OCR
    (since FIS profile pages have vectorized text).

    Returns the best-matching floodway stream_name string, or None.
    """
    if _fw_summary is None:
        return None

    # 1. Try selectable PDF text
    text = page.get_text('text').upper()

    # 2. OCR fallback — full page at OCR_SCALE, filter to lines with stream keywords
    title_only_for_unregistered = ''   # set inside try if OCR succeeds
    if not text.strip():
        try:
            import pytesseract
            from PIL import Image as PILImage
            if img_name is not None:
                img = img_name
            else:
                pix = page.get_pixmap(matrix=fitz.Matrix(NAME_OCR_SCALE, NAME_OCR_SCALE))
                img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width, pix.n)[:, :, :3]
            H_img, W_img = img.shape[:2]

            keywords = {'DRAIN', 'CREEK', 'BRANCH', 'DITCH', 'RIVER', 'SLOUGH', 'TRIBUTARY'}
            # Negative context — lines containing these are annotation labels, not the title
            neg_context = {'CONFLUENCE', 'TRIBUTARY OF', 'BACKWATER', 'LIMIT OF'}

            def ocr_region(crop_img, psm=6):
                raw_lines = pytesseract.image_to_string(
                    PILImage.fromarray(crop_img), config=f'--psm {psm}').split('\n')
                kept = []
                for ln in raw_lines:
                    u = ln.upper()
                    if any(kw in u for kw in keywords) and not any(neg in u for neg in neg_context):
                        kept.append(u)
                return ' '.join(kept)

            # 1. Try right 18% title block — stream name is rotated 90° there
            title_col = int(0.82 * W_img)
            title_crop = img[:, title_col:]
            title_rot  = np.rot90(title_crop, k=1)   # rotate CCW to horizontal
            title_text = ocr_region(title_rot, psm=6)

            # 2. Full-page fallback for the match score only (no unregistered trigger)
            full_text = ocr_region(img, psm=3) if not title_text.strip() else title_text
            text = full_text

            # The __UNREGISTERED__ sentinel is only triggered by the title block
            # (not full-page OCR) to avoid false positives from tributary labels
            title_only_for_unregistered = title_text
        except Exception:
            pass

    if not text.strip():
        return None

    # Try matching against floodway stream names first.
    # Score = fraction of stream name words (len≥4) found in the text.
    best_stream, best_score = None, 0.0
    for sname in _fw_summary['stream_name']:
        words = [w for w in sname.upper().split() if len(w) >= 4]
        if not words:
            continue
        hits = sum(1 for w in words if w in text)
        score = hits / len(words)
        if score > best_score:
            best_score = score
            best_stream = sname

    # If a good floodway match was found, use it.
    if best_score >= 0.5:
        return best_stream

    # No floodway match. If the text contains a word that is a stream-type keyword
    # but NOT present in any floodway stream name (e.g. "TRIBUTARY"), this page
    # likely has an unregistered stream — signal that so XS clipping is skipped
    # and the flood-profile-extent fallback is used instead.
    kw_set = {'DRAIN', 'CREEK', 'BRANCH', 'DITCH', 'RIVER', 'SLOUGH', 'TRIBUTARY'}
    all_fw_words = set()
    for sname in _fw_summary['stream_name']:
        all_fw_words.update(w.upper() for w in sname.split())
    # Only use title-block text for unregistered detection (not full-page fallback)
    # Use full-page OCR text for sentinel (title-block OCR alone is too sparse).
    # This is safe because registered streams return early via score>=0.5 and never reach here.
    ocr_words = set(text.split())
    truly_absent = (ocr_words & kw_set) - all_fw_words - {'DRAIN', 'CREEK', 'BRANCH'}
    if truly_absent:
        return '__UNREGISTERED__'

    return None


def clip_to_xs_range(stations, elevations, cols, rows, stream_name):
    """
    Clip arrays to the floodway XS station range for the given stream.
    Falls back to station-overlap matching if stream_name is None.
    Returns (stations, elevations, cols, rows, resolved_stream_name).
    """
    # '__UNREGISTERED__' means OCR found a stream name not in the floodway table
    # (e.g. "TRIBUTARY NO. 1") — skip clipping and overlap fallback entirely
    # so the flood-profile-extent fallback in enforce_xs_span can take over.
    if stream_name == '__UNREGISTERED__':
        return stations, elevations, cols, rows, None

    if _fw_summary is None or len(stations) == 0:
        return stations, elevations, cols, rows, stream_name

    buf = STATION_CLIP_BUFFER

    if stream_name is not None:
        # Direct lookup by name
        row = _fw_summary[_fw_summary['stream_name'] == stream_name]
        if row.empty:
            stream_name = None   # fall through to overlap matching
        else:
            best = row.iloc[0]

    if stream_name is None:
        # Fallback: pick stream whose XS cross-sections are most covered by
        # the page's station range.  This handles nested ranges correctly
        # (e.g. a short stream whose full XS range falls inside a longer one).
        sta_min, sta_max = float(stations.min()), float(stations.max())
        # Count XS within [sta_min-buf, sta_max+buf] per stream
        xs_in_range = _fw_df[
            (_fw_df['distance_ft'] >= sta_min - buf) &
            (_fw_df['distance_ft'] <= sta_max + buf)
        ].groupby('stream_name').size().reset_index(name='xs_count')

        if xs_in_range.empty:
            return stations, elevations, cols, rows, None

        # Weight: prefer stream that is MORE fully covered (fraction of its XS on this page)
        xs_total = _fw_df.groupby('stream_name').size().reset_index(name='xs_total')
        xs_in_range = xs_in_range.merge(xs_total, on='stream_name')
        xs_in_range = xs_in_range.merge(_fw_summary, on='stream_name')
        xs_in_range['coverage_frac'] = xs_in_range['xs_count'] / xs_in_range['xs_total']
        # Tie-break: more XS is better; coverage_frac is primary
        xs_in_range = xs_in_range.sort_values(
            ['coverage_frac', 'xs_count'], ascending=False)
        best_row = xs_in_range.iloc[0]
        stream_name = best_row['stream_name']
        best = _fw_summary[_fw_summary['stream_name'] == stream_name].iloc[0]

    clip_min = best['dist_min'] - buf
    clip_max = best['dist_max'] + buf

    keep = (stations >= clip_min) & (stations <= clip_max)
    if keep.sum() < 2:
        return stations, elevations, cols, rows, stream_name

    return stations[keep], elevations[keep], cols[keep], rows[keep], stream_name


def enforce_xs_span(stations, elevations, cols, rows, stream_name, sta_coeff, elv_coeff,
                    legend_col_full=None, flood_extent_full=None):
    """
    Extrapolate the detected line so it reaches every cross-section station
    for this stream that falls within the page's station range.

    Uses a linear fit through the nearest N points at each end for extrapolation.
    Returns updated (stations, elevations, cols, rows).
    """
    if len(stations) < 2:
        return stations, elevations, cols, rows

    xs_min, xs_max = None, None

    # XS stations for this stream that are within the page's detected range ± buffer
    if _fw_df is not None and stream_name is not None:
        page_min = float(stations.min())
        page_max = float(stations.max())
        buf = STATION_CLIP_BUFFER
        xs_on_page = _fw_df[
            (_fw_df['stream_name'] == stream_name) &
            (_fw_df['distance_ft'] >= page_min - buf) &
            (_fw_df['distance_ft'] <= page_max + buf)
        ]['distance_ft'].values
        if len(xs_on_page) > 0:
            xs_min = float(xs_on_page.min())
            xs_max = float(xs_on_page.max())

    # If no XS data and no flood extent / legend, nothing to do
    if xs_min is None and flood_extent_full is None and legend_col_full is None:
        return stations, elevations, cols, rows

    # Number of endpoint points to use for slope estimation
    N_FIT = min(10, len(stations))

    def extrapolate(sta_arr, elv_arr, col_arr, row_arr, target_sta, side):
        """Extend arrays to target_sta using a linear fit at the given side."""
        if side == 'left':
            fit_sta = sta_arr[:N_FIT]
            fit_elv = elv_arr[:N_FIT]
        else:
            fit_sta = sta_arr[-N_FIT:]
            fit_elv = elv_arr[-N_FIT:]

        if len(fit_sta) < 2 or np.ptp(fit_sta) < 1:
            slope_elv = 0.0
        else:
            slope_elv = np.polyfit(fit_sta, fit_elv, 1)[0]

        # Generate new station points from current edge to target
        edge_sta = float(sta_arr[0] if side == 'left' else sta_arr[-1])
        edge_elv = float(elv_arr[0] if side == 'left' else elv_arr[-1])

        if side == 'left':
            new_sta = np.arange(target_sta, edge_sta, 1.0 / sta_coeff[0])
            if len(new_sta) == 0:
                return sta_arr, elv_arr, col_arr, row_arr
        else:
            new_sta = np.arange(edge_sta + 1.0 / sta_coeff[0], target_sta + 1.0 / sta_coeff[0],
                                1.0 / sta_coeff[0])
            if len(new_sta) == 0:
                return sta_arr, elv_arr, col_arr, row_arr

        new_elv = edge_elv + slope_elv * (new_sta - edge_sta)
        new_col = (new_sta - sta_coeff[1]) / sta_coeff[0]
        new_row = (new_elv - elv_coeff[1]) / elv_coeff[0]

        if side == 'left':
            return (np.concatenate([new_sta, sta_arr]),
                    np.concatenate([new_elv, elv_arr]),
                    np.concatenate([new_col,  col_arr]),
                    np.concatenate([new_row,  row_arr]))
        else:
            return (np.concatenate([sta_arr, new_sta]),
                    np.concatenate([elv_arr, new_elv]),
                    np.concatenate([col_arr,  new_col]),
                    np.concatenate([row_arr,  new_row]))

    # Determine left/right target stations.
    # For streams in the floodway table, XS range is authoritative — use it directly.
    # For streams NOT in the table (xs_min/xs_max are None), fall back to the
    # flood profile line extent, then the legend box left edge.
    if xs_min is not None:
        target_left  = xs_min
        target_right = xs_max
    elif flood_extent_full is not None:
        fp_col_left, fp_col_right = flood_extent_full
        target_left  = sta_coeff[0] * fp_col_left  + sta_coeff[1]
        target_right = sta_coeff[0] * fp_col_right + sta_coeff[1]
    elif legend_col_full is not None:
        target_left  = None
        target_right = sta_coeff[0] * legend_col_full + sta_coeff[1]
    else:
        return stations, elevations, cols, rows

    # Extend left if needed
    if target_left is not None and stations[0] > target_left + 1:
        stations, elevations, cols, rows = extrapolate(
            stations, elevations, cols, rows, target_left, 'left')

    # Extend right: only extend toward target_right if detected line is already
    # past the midpoint between its left end and the target — prevents wild
    # extrapolation when the model only found a short fragment.
    if target_right is not None and stations[-1] < target_right - 1:
        midpoint = float(stations[0]) + (target_right - float(stations[0])) * 0.4
        if stations[-1] >= midpoint:
            stations, elevations, cols, rows = extrapolate(
                stations, elevations, cols, rows, target_right, 'right')

    return stations, elevations, cols, rows


# Select extraction backend
_use_unet = MODEL_PATH is not None and Path(MODEL_PATH).exists()
if _use_unet:
    print('Loading trained U-Net model...')
    _unet_model, _unet_crop_h, _unet_crop_w = load_unet_model(MODEL_PATH)
    print('U-Net ready.\n')
    _backend = 'unet'
else:
    if MODEL_PATH is not None:
        print(f'MODEL_PATH set but file not found: {MODEL_PATH}')
        print('Falling back to SAM auto-segmentation.\n')
    print('Loading SAM model...')
    mask_generator = load_sam_model()
    print('SAM model ready.\n')
    _backend = 'sam'

# Resolve PDF list from directory glob or explicit list
if PDF_DIR is not None:
    _pdf_list = sorted(PDF_DIR.glob(PDF_GLOB))
    if not _pdf_list:
        print(f'WARN: no files matching "{PDF_GLOB}" found in {PDF_DIR}')
else:
    _pdf_list = [Path(p) for p in PDFS]

for pdf_path in _pdf_list:
    print(f'\n{"="*60}')
    print(f'PDF: {pdf_path.name}')
    doc = fitz.open(str(pdf_path))

    for pg_idx in range(len(doc)):
        pg_num = pg_idx + 1
        if PAGE_RANGE and not (PAGE_RANGE[0] <= pg_num <= PAGE_RANGE[1]):
            continue

        try:
            page    = doc[pg_idx]
            mb      = page.mediabox
            media_w, media_h = mb.width, mb.height

            # Render once at full SCALE; derive lower-res images by downsampling.
            # This eliminates 2-3 redundant fitz renders per page.
            img_full = render_page(page, SCALE)
            img_sam  = cv2.resize(img_full,
                                  None,
                                  fx=SAM_SCALE / SCALE,
                                  fy=SAM_SCALE / SCALE,
                                  interpolation=cv2.INTER_AREA)
            img_name_ocr = cv2.resize(img_full,
                                      None,
                                      fx=NAME_OCR_SCALE / SCALE,
                                      fy=NAME_OCR_SCALE / SCALE,
                                      interpolation=cv2.INTER_AREA)
            H_sam, W_sam = img_sam.shape[:2]

            # Detect chart boundary in the SAM-scale image
            chart_bbox_sam = detect_chart_bbox(img_sam)

            # Skip non-profile pages early (fast check, no SAM call)
            if not is_profile_chart(img_sam, chart_bbox_sam):
                continue

            stem = f'{pdf_path.stem}_p{pg_num:03d}'
            if not OVERWRITE and (OUTD / f'{stem}_streambed.csv').exists():
                continue

            print(f'\n--- page {pg_num} (media={media_w:.0f}x{media_h:.0f}) ---')

            # Axis calibration (uses full SCALE / OCR_SCALE internally)
            sta_coeff, elv_coeff, cal_method = get_axis_calibration(page, media_w, media_h, img_ocr=img_sam)
            if sta_coeff is None:
                print('  WARN: axis calibration failed — skipping')
                continue

            print(f'  calibration: {cal_method}')
            print(f'  sta  slope={sta_coeff[0]:.4f}  intercept={sta_coeff[1]:.1f}')
            print(f'  elev slope={elv_coeff[0]:.4f}  intercept={elv_coeff[1]:.1f}')

            # Segment the streambed using the selected backend
            if _backend == 'unet':
                envelope_sam = segment_streambed_unet(
                    img_sam, chart_bbox_sam, _unet_model, _unet_crop_h, _unet_crop_w)
                backend_label = 'unet'
            else:
                envelope_sam = segment_streambed_sam(img_sam, chart_bbox_sam, mask_generator)
                backend_label = f'SAM-{SAM_MODEL_TYPE}'

            if not envelope_sam:
                print(f'  WARN: {backend_label} found no streambed candidate — skipping')
                continue

            # Scale envelope from SAM coords → full SCALE coords
            ratio = SCALE / SAM_SCALE
            envelope_full = {
                int(c * ratio): r * ratio
                for c, r in envelope_sam.items()
            }

            cols = np.array(sorted(envelope_full.keys()), dtype=float)
            rows = np.array([envelope_full[int(c)] for c in cols], dtype=float)

            # Median smoother
            if len(rows) > 7:
                rows = median_filter(rows, size=7, mode='reflect')

            # Outlier filter: remove points that jump UP (smaller row = higher on chart)
            # relative to the local rolling median — these are the model latching onto a
            # flood-profile line above the streambed.
            # Window = 101 pts; threshold = 25 px at full SCALE (~1.5 ft at typical 0.017 px/ft).
            if len(rows) > 51:
                OUTL_WIN = 101
                OUTL_THR = 25   # pixels above local median → outlier
                local_med = median_filter(rows, size=OUTL_WIN, mode='nearest')
                # row < local_med - threshold means the point is ABOVE the median line
                keep = rows >= local_med - OUTL_THR
                if keep.sum() >= 2:
                    # Re-interpolate removed points from their neighbours
                    rows_clean = rows.copy()
                    rows_clean[~keep] = np.interp(cols[~keep], cols[keep], rows[keep])
                    rows = rows_clean

            stations   = sta_coeff[0] * cols + sta_coeff[1]
            elevations = elv_coeff[0] * rows + elv_coeff[1]

            sort_idx   = np.argsort(stations)
            cols       = cols[sort_idx]
            rows       = rows[sort_idx]
            stations   = stations[sort_idx]
            elevations = elevations[sort_idx]

            # Clip to floodway XS station range
            page_stream = extract_stream_name_from_page(page, img_name=img_name_ocr)
            if page_stream == '__UNREGISTERED__':
                print('  Stream: unregistered (not in floodway table) — using flood profile extent')
            elif page_stream:
                print(f'  Stream (from page text): "{page_stream}"')
            else:
                print('  Stream: not identified from page text — using station overlap fallback')
            stations, elevations, cols, rows, matched_stream = clip_to_xs_range(
                stations, elevations, cols, rows, page_stream)
            if matched_stream:
                print(f'  XS clip: stream="{matched_stream}"  '
                      f'clipped to {stations.min():.0f}-{stations.max():.0f} ft')

            # Detect flood-profile line extent and legend left edge (SAM-scale → full-scale)
            ratio = SCALE / SAM_SCALE
            fp_extent_sam   = detect_flood_profile_extent(img_sam, chart_bbox_sam)
            flood_ext_full  = (int(fp_extent_sam[0] * ratio), int(fp_extent_sam[1] * ratio)) \
                              if fp_extent_sam is not None else None
            legend_col_sam  = detect_legend_left_col(img_sam, chart_bbox_sam)
            legend_col_full = int(legend_col_sam * ratio) if legend_col_sam is not None else None

            # Enforce span: extrapolate to reach first/last XS station on page;
            # flood profile line extent and legend box are used as fallbacks/anchors
            stations, elevations, cols, rows = enforce_xs_span(
                stations, elevations, cols, rows, matched_stream, sta_coeff, elv_coeff,
                legend_col_full=legend_col_full, flood_extent_full=flood_ext_full)

            print(f'  Extracted {len(stations)} points')
            print(f'  Station range:   {stations.min():.0f} - {stations.max():.0f} ft')
            print(f'  Elevation range: {elevations.min():.1f} - {elevations.max():.1f} ft')

            csv_path = OUTD / f'{stem}_streambed.csv'
            pd.DataFrame({'station_ft': stations, 'elevation_ft': elevations}).to_csv(
                csv_path, index=False, float_format='%.2f')

            fig, ax = plt.subplots(figsize=(16, 7))
            ax.imshow(img_full)
            ax.scatter(cols, rows, s=1, c='red', linewidths=0, label=f'streambed ({backend_label})')
            ax.set_xlim(0, img_full.shape[1])
            ax.set_ylim(img_full.shape[0], 0)
            ax.set_title(
                f'{pdf_path.stem}  page {pg_num}  [{cal_method}]  [{backend_label}]  |  '
                f'sta {stations.min():.0f}-{stations.max():.0f} ft  |  '
                f'elev {elevations.min():.1f}-{elevations.max():.1f} ft'
            )
            ax.legend(markerscale=6, loc='upper right')
            ax.axis('off')
            fig.tight_layout(pad=0.3)
            fig.savefig(OUTD / f'{stem}_diagnostic.png', dpi=120)
            plt.close(fig)

            print(f'  Saved {stem}')

        except Exception as exc:
            print(f'  ERROR page {pg_num}: {exc}')
            import traceback; traceback.print_exc()

    doc.close()

print('\nDone.')
