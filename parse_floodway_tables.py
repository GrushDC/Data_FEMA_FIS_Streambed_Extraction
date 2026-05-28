"""
parse_floodway_tables.py
Extract FLOODWAY DATA tables from FEMA FIS PDF (Wayne County, MI).

Pages 70-102 contain floodway tables printed landscape (page rotated 90°).
In PyMuPDF coords the page is 792 wide × 612 tall.
Data rows run along the x-axis; table columns map to y-bands.

Column y-band centres (approximate, measured from probe):
  Cross section label : y ≈ 688–697
  Distance (ft)       : y ≈ 595–640
  Regulatory WSE (ft) : y ≈ 270–315

Stream name           : x ≈ 540–565, long vertical span
"""

import re
import fitz
import pandas as pd
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
PDF_PATH   = r'D:\Claude\00_Data\Data_FEMA_Data_Download\fema_output\FIS_Wayne_MI_26163.pdf'
OUT_CSV    = r'D:\Claude\00_Data\Data_FEMA_Data_Download\fema_output\floodway_data.csv'
TABLE_PAGES = range(70, 103)   # 1-based page numbers

# y-band thresholds (in the rotated page's coordinate space)
Y_XSEC_LO,  Y_XSEC_HI  = 680, 702   # cross-section label band
Y_DIST_LO,  Y_DIST_HI  = 592, 645   # distance band
Y_REG_LO,   Y_REG_HI   = 265, 320   # regulatory WSE band

# x-range where data rows live (avoids header text at x < 165)
X_DATA_LO = 165
X_DATA_HI = 560

# x-range where stream name appears (rightmost rotated label)
X_STREAM_LO = 535
X_STREAM_HI = 575

# cross-section label pattern: one or two capital letters only
RE_XSEC = re.compile(r'^[A-Z]{1,2}$')
# numeric value (may include comma thousands separator)
RE_NUM  = re.compile(r'^[\d,]+\.?\d*$')

# ── Helpers ───────────────────────────────────────────────────────────────────

def get_spans(page):
    """Return list of (x0, y0, x1, y1, text) for all non-empty spans."""
    spans = []
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines', []):
            for span in line.get('spans', []):
                txt = span['text'].strip()
                if txt:
                    b = span['bbox']
                    spans.append((b[0], b[1], b[2], b[3], txt))
    return spans


def stream_name_from_spans(spans):
    """Extract stream name from the rightmost vertical label."""
    candidates = [s for s in spans
                  if X_STREAM_LO <= s[0] <= X_STREAM_HI
                  and (s[3] - s[1]) > 50]          # must be a tall span
    if not candidates:
        return None
    # Pick the one with x0 closest to 543
    candidates.sort(key=lambda s: abs(s[0] - 543))
    return candidates[0][4].strip()


def parse_page(spans):
    """
    Return a dict: {x_midpoint: {'xsec': str, 'dist': float, 'wse': float}}
    keyed by the approximate x-centre of each data column.
    """
    # Collect candidates in each band
    xsec_hits = {}   # x_bin -> label
    dist_hits = {}
    wse_hits  = {}

    def x_bin(x0, x1):
        return round((x0 + x1) / 2 / 11.7) * 11.7   # snap to ~11.7 pt grid

    for (x0, y0, x1, y1, txt) in spans:
        if x0 < X_DATA_LO or x0 > X_DATA_HI:
            continue
        cx = round((x0 + x1) / 2)

        if Y_XSEC_LO <= y0 and y1 <= Y_XSEC_HI + 5:
            if RE_XSEC.match(txt):
                xsec_hits[cx] = txt

        if Y_DIST_LO <= y0 and y1 <= Y_DIST_HI + 5:
            clean = txt.replace(',', '')
            if RE_NUM.match(clean):
                dist_hits[cx] = float(clean)

        if Y_REG_LO <= y0 and y1 <= Y_REG_HI + 5:
            clean = txt.replace(',', '')
            try:
                wse_hits[cx] = float(clean)
            except ValueError:
                pass

    # Merge by matching cx values (within tolerance)
    rows = {}
    for cx, label in xsec_hits.items():
        rows[cx] = {'xsec': label, 'dist': None, 'wse': None}

    def nearest(hits, cx, tol=8):
        best, bdist = None, tol + 1
        for k, v in hits.items():
            d = abs(k - cx)
            if d < bdist:
                best, bdist = v, d
        return best

    for cx in list(rows.keys()):
        rows[cx]['dist'] = nearest(dist_hits, cx)
        rows[cx]['wse']  = nearest(wse_hits,  cx)

    return rows


# ── Main ──────────────────────────────────────────────────────────────────────

doc = fitz.open(PDF_PATH)
records = []
current_stream = None
seen_streams = {}

for page_num in TABLE_PAGES:
    page = doc[page_num - 1]
    spans = get_spans(page)

    stream = stream_name_from_spans(spans)
    if stream:
        current_stream = stream

    if not current_stream:
        continue

    rows = parse_page(spans)
    for cx_key in sorted(rows.keys()):
        r = rows[cx_key]
        if r['xsec'] and r['dist'] is not None and r['wse'] is not None:
            records.append({
                'stream_name':       current_stream,
                'cross_section':     r['xsec'],
                'distance_ft':       r['dist'],
                'regulatory_wse_ft': r['wse'],
            })

doc.close()

# ── Output ────────────────────────────────────────────────────────────────────
df = pd.DataFrame(records)
Path(OUT_CSV).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT_CSV, index=False)

print(f"Written {len(df)} rows to {OUT_CSV}\n")
print("-- Summary by stream ------------------------------------------")
for stream, grp in df.groupby('stream_name', sort=False):
    n  = len(grp)
    d0, d1 = grp['distance_ft'].min(), grp['distance_ft'].max()
    w0, w1 = grp['regulatory_wse_ft'].min(), grp['regulatory_wse_ft'].max()
    print(f"  {stream}")
    print(f"    {n} cross sections  |  dist {d0:,.0f}–{d1:,.0f} ft  |  WSE {w0:.1f}–{w1:.1f} ft NAVD")

print()
print("-- CSV head ---------------------------------------------------")
print(df.head(20).to_string(index=False))
