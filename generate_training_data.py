"""
Generate training data for the streambed U-Net model.

For each PASS or WARN page in profile_validation.csv:
  1. Renders the source PDF page at SAM_SCALE
  2. Detects the chart boundary (OpenCV contours, same as SAM script)
  3. Converts the streambed CSV (station_ft, elevation_ft) back to pixel coords
     using the axis calibration, then burns a thick binary line mask
  4. Saves  <stem>_image.npy  and  <stem>_mask.npy  to TRAIN_DIR

Output layout:
  training_data/
    images/   <stem>_image.npy   float32 [H, W, 3] normalised 0-1
    masks/    <stem>_mask.npy    uint8   [H, W]     0 or 1
    meta.csv  page, pdf, status, chart_bbox, n_pts

Requires: pymupdf, numpy, pandas, opencv-python, pytesseract (for calibration)
"""
from pathlib import Path
import fitz
import numpy as np
import pandas as pd
import cv2
from collections import defaultdict
import re

# pytesseract for axis calibration
try:
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
except ImportError:
    pass

# ── CONFIG ────────────────────────────────────────────────────────────────────

PDFS = {
    'FIS_Wayne_MI_26163CV003A': Path(r'D:\Claude\00_Data\Data_FEMA_Data_Download\fema_output\FIS_Wayne_MI_26163CV003A.pdf'),
    'FIS_Wayne_MI_26163CV004A': Path(r'D:\Claude\00_Data\Data_FEMA_Data_Download\fema_output\FIS_Wayne_MI_26163CV004A.pdf'),
}
PROFILE_DIR     = Path(r'D:\Claude\00_Data\Data_FEMA_Data_Download\fema_output\streambed_profiles')
VALIDATION_CSV  = Path(r'D:\Claude\00_Data\Data_FEMA_Data_Download\fema_output\profile_validation.csv')
TRAIN_DIR       = Path(r'D:\Claude\00_Data\Data_FEMA_Data_Download\training_data')

# Include PASS and WARN pages as training examples; exclude FAIL and UNMATCHED
INCLUDE_STATUSES = {'PASS', 'WARN'}

# Render scale for training images (matches SAM script's SAM_SCALE)
SAM_SCALE = 150 / 72
SCALE     = 300 / 72   # used internally for calibration only

# Line mask burn width (px at SAM_SCALE) — matches the visual streambed line width
MASK_LINE_WIDTH_PX = 6

# Chart boundary fractions (fallback when contour detection fails)
CHART_COL_MIN_FRAC = 0.05
CHART_COL_MAX_FRAC = 0.97
CHART_ROW_MIN_FRAC = 0.20
CHART_ROW_MAX_FRAC = 0.87

# Axis calibration — kept identical to SAM script
OCR_SCALE        = 150 / 72
OCR_STA_ROW_FRAC = (0.88, 1.00)
OCR_STA_COL_FRAC = (0.05, 0.95)
OCR_ELV_COL_FRAC = (0.00, 0.10)
OCR_ELV_ROW_FRAC = (0.05, 0.95)
STA_MIN_VAL = 100;  STA_MOD = 100
ELV_MIN_VAL = 400;  ELV_MAX_VAL = 2000;  ELV_MOD = 10

# ── END CONFIG ────────────────────────────────────────────────────────────────


# ── helpers (copied verbatim from SAM script) ─────────────────────────────────

def render_page(page, scale):
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale))
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    return arr[:, :, :3] if pix.n == 4 else arr


def detect_chart_bbox(img_arr):
    H, W = img_arr.shape[:2]
    gray = cv2.cvtColor(img_arr, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_area = None, 0
    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)
            area = w * h
            if w > 0.4 * W and h > 0.25 * H and area > best_area and area < 0.95 * W * H:
                best_area = area
                best = (x, x + w, y, y + h)
    if best is not None:
        return best
    return (int(CHART_COL_MIN_FRAC * W), int(CHART_COL_MAX_FRAC * W),
            int(CHART_ROW_MIN_FRAC * H), int(CHART_ROW_MAX_FRAC * H))


def mb_to_img_full(mx, my, media_w, media_h):
    """Mediabox -> full-SCALE pixel coords."""
    if media_w >= media_h:
        return mx * SCALE, (media_h - my) * SCALE
    return (media_h - my) * SCALE, mx * SCALE


def _ocr_boxes(img_arr, r0, r1, c0, c1):
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return []
    pil  = Image.fromarray(img_arr[r0:r1, c0:c1])
    cfg  = '--psm 6 -c tessedit_char_whitelist=0123456789-, '
    data = pytesseract.image_to_data(pil, config=cfg,
                                     output_type=pytesseract.Output.DICT, timeout=15)
    return [(t.strip(), data['left'][i] + data['width'][i] / 2 + c0,
             data['top'][i] + data['height'][i] / 2 + r0)
            for i, t in enumerate(data['text']) if t.strip()]


def get_axis_calibration_text(page, media_w, media_h):
    sta_pts, elv_pts = [], []
    for b in page.get_text('dict', flags=0)['blocks']:
        if b['type'] != 0:
            continue
        for line in b['lines']:
            for span in line['spans']:
                try:
                    val = int(span['text'].strip().replace(',', ''))
                except ValueError:
                    continue
                ic, ir = mb_to_img_full((span['bbox'][0] + span['bbox'][2]) / 2,
                                        (span['bbox'][1] + span['bbox'][3]) / 2,
                                        media_w, media_h)
                if val >= STA_MIN_VAL and val % STA_MOD == 0 and 100 <= ic <= 6000:
                    sta_pts.append((val, ic))
                elif ELV_MIN_VAL <= val <= ELV_MAX_VAL and val % ELV_MOD == 0:
                    elv_pts.append((val, ir))
    if len(sta_pts) < 2 or len(elv_pts) < 2:
        return None, None
    by_val = lambda pts: {v: np.median([c for _, c in g])
                          for v, g in itertools.groupby(sorted(pts), key=lambda x: x[0])}
    import itertools
    sta_arr = np.array(list(by_val(sta_pts).items()))
    elv_arr = np.array(list(by_val(elv_pts).items()))
    return np.polyfit(sta_arr[:, 1], sta_arr[:, 0], 1), np.polyfit(elv_arr[:, 1], elv_arr[:, 0], 1)


def get_axis_calibration_ocr(page):
    pix = page.get_pixmap(matrix=fitz.Matrix(OCR_SCALE, OCR_SCALE))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        img = img[:, :, :3]
    H, W = img.shape[:2]
    scale_ratio = SCALE / OCR_SCALE

    sta_boxes = _ocr_boxes(img, int(OCR_STA_ROW_FRAC[0]*H), int(OCR_STA_ROW_FRAC[1]*H),
                           int(OCR_STA_COL_FRAC[0]*W), int(OCR_STA_COL_FRAC[1]*W))
    elv_boxes  = (_ocr_boxes(img, int(OCR_ELV_ROW_FRAC[0]*H), int(OCR_ELV_ROW_FRAC[1]*H),
                              int(OCR_ELV_COL_FRAC[0]*W), int(OCR_ELV_COL_FRAC[1]*W))
                + _ocr_boxes(img, int(OCR_ELV_ROW_FRAC[0]*H), int(OCR_ELV_ROW_FRAC[1]*H),
                              int(0.90*W), W))

    sta_pts, elv_pts = [], []
    for txt, bx, by in sta_boxes:
        try:
            v = int(txt.replace(',', ''))
        except ValueError:
            continue
        if v >= STA_MIN_VAL and v % STA_MOD == 0:
            sta_pts.append((v, bx * scale_ratio))
    for txt, bx, by in elv_boxes:
        try:
            v = int(txt.replace(',', ''))
        except ValueError:
            continue
        if ELV_MIN_VAL <= v <= ELV_MAX_VAL and v % ELV_MOD == 0:
            elv_pts.append((v, by * scale_ratio))

    if len(sta_pts) < 2 or len(elv_pts) < 2:
        return None, None

    by_val = defaultdict(list)
    for v, c in sta_pts:
        by_val[v].append(c)
    sta_arr = np.array([(v, float(np.median(cs))) for v, cs in by_val.items()])

    by_val2 = defaultdict(list)
    for v, r in elv_pts:
        by_val2[v].append(r)
    elv_arr = np.array([(v, float(np.median(rs))) for v, rs in by_val2.items()])

    if len(sta_arr) < 2 or len(elv_arr) < 2:
        return None, None

    if len(elv_arr) >= 3:
        c = np.polyfit(elv_arr[:, 1], elv_arr[:, 0], 1)
        res = np.abs(elv_arr[:, 0] - (c[0]*elv_arr[:, 1] + c[1]))
        keep = res <= max(3*np.median(res), 5.0)
        if keep.sum() >= 2:
            elv_arr = elv_arr[keep]

    return np.polyfit(sta_arr[:, 1], sta_arr[:, 0], 1), np.polyfit(elv_arr[:, 1], elv_arr[:, 0], 1)


def get_axis_calibration(page, media_w, media_h):
    r = get_axis_calibration_text(page, media_w, media_h)
    if r[0] is not None:
        return r[0], r[1], 'text'
    r = get_axis_calibration_ocr(page)
    if r[0] is not None:
        return r[0], r[1], 'ocr'
    return None, None, None


# ── mask burning ──────────────────────────────────────────────────────────────

def stations_to_pixel_mask(df, sta_coeff, elv_coeff, img_h, img_w):
    """
    Convert a streambed DataFrame (station_ft, elevation_ft) to a binary mask.

    Inverts the axis calibration:
      col = (station_ft  - sta_coeff[1]) / sta_coeff[0]
      row = (elevation_ft - elv_coeff[1]) / elv_coeff[0]
    All coords are in full-SCALE pixels; then scaled down to SAM_SCALE.
    Returns uint8 mask (img_h, img_w) with 1 where the streambed line is.
    """
    scale_ratio = SAM_SCALE / SCALE

    stations   = df['station_ft'].values
    elevations = df['elevation_ft'].values

    # Invert calibration: full-SCALE pixels
    cols_full = (stations   - sta_coeff[1]) / sta_coeff[0]
    rows_full = (elevations - elv_coeff[1]) / elv_coeff[0]

    # Scale to SAM image coords
    cols_sam = cols_full * scale_ratio
    rows_sam = rows_full * scale_ratio

    mask = np.zeros((img_h, img_w), dtype=np.uint8)

    # Draw the line by connecting adjacent points
    pts = np.stack([cols_sam, rows_sam], axis=1).astype(np.float32)
    for i in range(len(pts) - 1):
        p0 = tuple(np.clip(pts[i],   [0, 0], [img_w - 1, img_h - 1]).astype(int))
        p1 = tuple(np.clip(pts[i+1], [0, 0], [img_w - 1, img_h - 1]).astype(int))
        cv2.line(mask, p0, p1, color=1, thickness=MASK_LINE_WIDTH_PX)

    return mask


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    val = pd.read_csv(VALIDATION_CSV)
    val = val[val['status'].isin(INCLUDE_STATUSES)].copy()
    print(f'Found {len(val)} PASS/WARN pages to use as training data')

    img_dir  = TRAIN_DIR / 'images'
    mask_dir = TRAIN_DIR / 'masks'
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    meta_rows = []
    skipped   = 0

    # Group by PDF stem
    for pdf_stem, pdf_path in PDFS.items():
        doc = fitz.open(str(pdf_path))
        subset = val[val['page_file'].str.startswith(pdf_stem)]

        for _, row in subset.iterrows():
            page_file = row['page_file']
            # Extract page number from filename e.g. _p007_
            m = re.search(r'_p(\d+)_', page_file)
            if not m:
                skipped += 1
                continue
            pg_num = int(m.group(1))

            # Load streambed CSV
            csv_path = PROFILE_DIR / page_file
            if not csv_path.exists():
                print(f'  SKIP {page_file} — CSV not found')
                skipped += 1
                continue
            df = pd.read_csv(csv_path)
            if df.empty or len(df) < 5:
                skipped += 1
                continue

            try:
                page     = doc[pg_num - 1]
                mb       = page.mediabox
                media_w, media_h = mb.width, mb.height

                # Axis calibration (needed to invert station/elevation -> pixels)
                sta_coeff, elv_coeff, cal_method = get_axis_calibration(page, media_w, media_h)
                if sta_coeff is None:
                    print(f'  SKIP {page_file} — calibration failed')
                    skipped += 1
                    continue

                # Render at SAM_SCALE
                img_arr = render_page(page, SAM_SCALE)
                H, W    = img_arr.shape[:2]

                # Chart boundary
                chart_bbox = detect_chart_bbox(img_arr)

                # Build binary mask
                mask = stations_to_pixel_mask(df, sta_coeff, elv_coeff, H, W)

                # Sanity check: mask should have some foreground pixels in chart area
                col_min, col_max, row_min, row_max = chart_bbox
                mask_in_chart = mask[row_min:row_max, col_min:col_max]
                if mask_in_chart.sum() < 50:
                    print(f'  SKIP {page_file} — mask nearly empty (calibration mismatch)')
                    skipped += 1
                    continue

                stem = page_file.replace('_streambed.csv', '')
                np.save(img_dir  / f'{stem}_image.npy', img_arr.astype(np.float32) / 255.0)
                np.save(mask_dir / f'{stem}_mask.npy',  mask)

                meta_rows.append({
                    'stem':       stem,
                    'pdf':        pdf_stem,
                    'page':       pg_num,
                    'status':     row['status'],
                    'cal_method': cal_method,
                    'chart_bbox': str(chart_bbox),
                    'n_pts':      len(df),
                    'img_h':      H,
                    'img_w':      W,
                })
                print(f'  OK  {stem}  ({len(df)} pts, cal={cal_method})')

            except Exception as e:
                print(f'  ERROR {page_file}: {e}')
                skipped += 1

        doc.close()

    meta_df = pd.DataFrame(meta_rows)
    meta_df.to_csv(TRAIN_DIR / 'meta.csv', index=False)

    print(f'\n{"="*50}')
    print(f'Saved {len(meta_rows)} training samples to {TRAIN_DIR}')
    print(f'Skipped {skipped} pages')
    print(f'  images: {img_dir}')
    print(f'  masks:  {mask_dir}')
    print(f'  meta:   {TRAIN_DIR / "meta.csv"}')


if __name__ == '__main__':
    main()
