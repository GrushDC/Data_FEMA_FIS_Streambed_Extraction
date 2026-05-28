#!/usr/bin/env python3
"""
FEMA FIS Data Extractor — Ecorse River
========================================
Extracts data from the Wayne County FIS PDF:
  TABLE 9  — peak discharges (text-parsed, Ecorse Creek section)
  TABLE 16 — floodway data: distance, WSE, width, velocity (page 94)
  Profile figure from TABLE 16 data
  PNG images of every page that mentions the stream name

Outputs (all written to OUTPUT_DIR):
  FIS_Ecorse_River.xlsx        — all tables + embedded profile figure
  FIS_Ecorse_profile.png       — standalone profile figure
  FIS_page_<N>.png             — rendered images of Ecorse-relevant pages

Run
---
    python fema_fis_extract.py
"""

import io
import logging
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import pdfplumber
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

# ═══════════════════════════════════════════════════════════════════════════
# Configuration — edit these
# ═══════════════════════════════════════════════════════════════════════════

FIS_PDF    = "fema_output/FIS_Wayne_MI_26163.pdf"
STREAM     = "Ecorse"          # case-insensitive keyword filter
OUTPUT_DIR = "fema_output"     # all outputs written here

# ═══════════════════════════════════════════════════════════════════════════

def _make_log() -> logging.Logger:
    log = logging.getLogger("fis_extract")
    if not log.handlers:
        log.setLevel(logging.INFO)
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(logging.Formatter(
            "%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S"))
        log.addHandler(ch)
    return log


# ── Helpers ────────────────────────────────────────────────────────────────

def _to_num(s) -> float:
    s = str(s or "").strip()
    if not s or re.match(r'^\*+$', s):
        return np.nan
    # Handle split values like "444/431" — take the first
    s = s.split("/")[0]
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return np.nan


def _page_text(page) -> str:
    return (page.extract_text() or "").replace("\x00", " ")


# ── Find Ecorse pages ──────────────────────────────────────────────────────

def find_stream_pages(pdf, stream_kw: str) -> list[int]:
    """Return 0-based page indices where the stream keyword appears."""
    return [i for i, pg in enumerate(pdf.pages)
            if stream_kw.upper() in _page_text(pg).upper()]


# ── TABLE 9: Peak Discharge Text Parser ───────────────────────────────────

# Matches a data row: text description + 4-5 numbers/asterisks at end
# e.g.  "Upstream of confluence with 50.09 3,165 4,100 4,410 5,160"
_DATA_ROW = re.compile(
    r'^(.+?)\s+'
    r'(\*[\d/]*|[\d,]+(?:\.\d+)?(?:/[\d,]+)?)\s+'
    r'(\*[\d/]*|[\d,/]+)\s+'
    r'(\*[\d/]*|[\d,/]+)\s+'
    r'(\*[\d/]*|[\d,/]+)'
    r'(?:\s+(\*[\d/]*|[\d,/]+))?'
    r'\s*$'
)
_SKIP_HDR = re.compile(
    r'^(TABLE\s+\d|Peak Discharges|Drainage|Annual|Flooding Source|Chance|'
    r'\(cfs\)|\(Sq\.)', re.I)
_STREAM_HDR = re.compile(r'^[A-Z][A-Za-z\s\-/]+$')  # all-text line, likely a stream name


def parse_peak_discharges(pdf, stream_kw: str,
                           log: logging.Logger) -> pd.DataFrame:
    """
    Text-parse TABLE 9 for all rows belonging to streams whose name
    contains stream_kw.  Returns a clean DataFrame.
    """
    rows = []
    _HDR_WORDS = {"Peak", "Discharges", "Drainage", "Annual", "Flooding",
                  "Source", "Chance", "Area"}

    for pi, page in enumerate(pdf.pages):
        text = _page_text(page)
        if "TABLE 9" not in text:
            continue
        if stream_kw.upper() not in text.upper():
            continue

        lines      = [l.strip() for l in text.split("\n") if l.strip()]
        cur_stream = ""
        loc_parts  = []

        for line in lines:
            # Skip header boilerplate
            if _SKIP_HDR.match(line):
                continue
            if set(line.split()) <= _HDR_WORDS:
                continue

            m = _DATA_ROW.match(line)
            if m:
                desc_tail = m.group(1).strip()
                vals = [_to_num(m.group(i)) for i in range(2, 7)]

                # Piece together location from buffered continuation lines
                if loc_parts:
                    loc = " ".join(loc_parts + [desc_tail])
                    loc_parts = []
                else:
                    loc = desc_tail

                valid = [v for v in vals if not np.isnan(v)]
                if len(valid) >= 3:
                    # 5-column row: drainage_area, 10%, 2%, 1%, 0.2%
                    rows.append({
                        "Stream":             cur_stream,
                        "Location":           loc,
                        "Drainage_Area_sqmi": vals[0],
                        "Q_10pct_cfs":        vals[1],
                        "Q_2pct_cfs":         vals[2],
                        "Q_1pct_cfs":         vals[3],
                        "Q_0_2pct_cfs":       vals[4] if len(valid) > 3 else np.nan,
                    })
            else:
                # No data numbers — stream name header or location continuation
                if (not re.search(r"\d", line)
                        and len(line.split()) <= 8
                        and len(line) < 70):
                    cur_stream = line
                    loc_parts  = []
                elif cur_stream:
                    loc_parts.append(line)

        log.info(f"  Page {pi+1}: {len(rows)} total rows")

    if not rows:
        log.warning(f"  No TABLE 9 rows parsed (check page range)")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    mask = df["Stream"].str.upper().str.contains(stream_kw.upper(), na=False)
    filtered = df[mask].reset_index(drop=True)
    log.info(f"  TABLE 9: {len(df)} rows total, {len(filtered)} for '{stream_kw}'")
    return filtered


# ── TABLE 16: Floodway Data ────────────────────────────────────────────────

def extract_floodway_data(pdf, stream_kw: str,
                           log: logging.Logger) -> pd.DataFrame:
    """
    Extract structured floodway table (TABLE 16) from pages whose heading
    explicitly names the stream.  Tries pdfplumber table extraction first;
    falls back to regex text-line parsing.
    """
    target_pages = []
    for i, page in enumerate(pdf.pages):
        text = _page_text(page).upper()
        if stream_kw.upper() in text and "FLOODWAY" in text and "DISTANCE" in text:
            target_pages.append(i)
        # Also include pages titled with stream name + TABLE 16 header
        if (stream_kw.upper() in text
                and "TABLE" in text
                and "FLOOD" in text
                and "WIDTH" in text):
            if i not in target_pages:
                target_pages.append(i)

    log.info(f"  Candidate floodway pages: {[p+1 for p in target_pages]}")
    if not target_pages:
        log.warning("  No floodway table pages found")
        return pd.DataFrame()

    frames = []
    for pi in target_pages:
        page = pdf.pages[pi]
        extracted = None

        # Try line-based table extraction
        for ts in [
            {"vertical_strategy": "lines", "horizontal_strategy": "lines",
             "snap_tolerance": 6},
            {"vertical_strategy": "text",  "horizontal_strategy": "text",
             "snap_tolerance": 4},
        ]:
            tbls = page.extract_tables(table_settings=ts) or []
            for tbl in tbls:
                if len(tbl) < 3:
                    continue
                cleaned = [[str(c or "").strip() for c in row] for row in tbl if row]
                # Score: does it look like a floodway table?
                flat = " ".join(" ".join(r) for r in cleaned[:5]).lower()
                score = sum(1 for kw in ["distance", "width", "velocity",
                                         "elevation", "cross", "section"]
                            if kw in flat)
                if score >= 2:
                    extracted = cleaned
                    break
            if extracted:
                break

        if not extracted:
            extracted = _parse_floodway_text(page, stream_kw)

        df = _build_floodway_df(extracted, pi + 1) if extracted else None

        # If pdfplumber produced a table but the parsed result is empty or tiny,
        # the cells likely contain newline-joined values (all rows merged into one).
        # Fall back to the text parser in that case.
        if (df is None or len(df) < 3) and extracted is not None:
            text_raw = _parse_floodway_text(page, stream_kw)
            if text_raw:
                df_text = _build_floodway_df(text_raw, pi + 1)
                if df_text is not None and (df is None or len(df_text) > len(df)):
                    df = df_text

        if df is not None:
            frames.append(df)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True).drop_duplicates()
    log.info(f"  Floodway data: {len(combined)} rows extracted")
    return combined


def _parse_floodway_text(page, stream_kw: str) -> list[list[str]] | None:
    """
    Text-line parser for TABLE 16 floodway data.

    The Wayne County (and similar) FIS PDFs have two quirks that defeat a simple
    regex approach:
      1. pdfplumber extracts XS letters A and B at the bottom of the page
         (they sit in a narrow left column the renderer reads last).
      2. Footnote superscript digits are merged into WSE numbers by the text
         extractor, e.g. the value 574.6 with footnote ² appears as "574.62".
         The clean value appears as the next token, so effectively the WSE
         column is duplicated for all but the backwater-controlled rows.

    Column structure after cleaning:
      8 numeric tokens  →  dist, width, area, vel, reg_wse, fw_wse_noted, fw_wse, increase
      9 numeric tokens  →  dist, width, area, vel, prior_study, reg_wse, fw_wse_noted, fw_wse, increase
    We keep reg_wse and fw_wse (clean); fw_wse_noted is discarded.
    """
    text = _page_text(page)
    lines = [l.strip() for l in text.split("\n") if l.strip()]

    header = ["Cross_Section", "Distance_ft", "Floodway_Width_ft", "Area_sqft",
              "Velocity_fps", "Prior_Study_Width_ft",
              "WSE_Regulatory_ft", "WSE_WithFloodway_ft", "Increase_ft"]
    data_rows: list[list] = []

    # Pre-collect orphaned single-letter XS IDs (pdfplumber often extracts
    # these out-of-order from a narrow left column).
    orphan_letters = [ln for ln in lines if re.match(r'^[A-Z]$', ln)]

    in_data = False
    for line in lines:
        # Start capturing after the stream-name header (all-caps, no digits)
        if (stream_kw.upper() in line.upper()
                and not re.search(r'\d', line)
                and len(line.split()) <= 6):
            in_data = True
            continue
        if not in_data:
            continue
        # Stop at footnote lines or page-metadata lines
        if re.match(r'^[12]\s+[A-Z]', line) or "FEDERAL" in line:
            break

        tokens = line.split()
        if not tokens:
            continue

        # Split optional leading XS letter from numeric tokens
        xs_id = ""
        if re.match(r'^[A-Z]$', tokens[0]):
            xs_id = tokens[0]
            num_tokens = tokens[1:]
        else:
            num_tokens = tokens

        # Parse numeric values; strip embedded footnote superscripts from WSE
        # values.  Footnotes attach as a trailing digit to X.X-format elevations,
        # e.g. "574.62" = elevation 574.6 + footnote marker 2.
        vals: list[float] = []
        for t in num_tokens:
            t_clean = re.sub(r'(\d{3,4}\.\d)\d$', r'\1', t)
            try:
                vals.append(float(t_clean.replace(",", "")))
            except ValueError:
                continue

        # Need at minimum: dist, width, area, vel, reg_wse, fw_wse, increase
        if len(vals) < 7:
            continue

        # Map to columns.  After footnote-stripping the WSE column is doubled
        # (both the noted and clean values become equal), so we skip the first
        # copy and use the second (index offsets below).
        if len(vals) == 8:
            # dist[0] width[1] area[2] vel[3] reg_wse[4] fw_noted[5] fw_clean[6] inc[7]
            data_rows.append([xs_id,
                               vals[0], vals[1], vals[2], vals[3],
                               "",      vals[4], vals[6], vals[7]])
        elif len(vals) >= 9:
            # dist[0] width[1] area[2] vel[3] prior[4] reg[5] fw_noted[6] fw_clean[7] inc[8]
            data_rows.append([xs_id,
                               vals[0], vals[1], vals[2], vals[3],
                               vals[4], vals[5], vals[7], vals[8]])
        else:
            # 7 values — no duplicated WSE column (rare / already clean)
            data_rows.append([xs_id,
                               vals[0], vals[1], vals[2], vals[3],
                               "",      vals[4], vals[5], vals[6]])

    if not data_rows:
        return None

    # Assign orphaned XS letters (A, B …) to rows that lack an ID, in order
    letter_iter = iter(orphan_letters)
    for row in data_rows:
        if not row[0]:
            try:
                row[0] = next(letter_iter)
            except StopIteration:
                break

    return [header] + data_rows


def _build_floodway_df(raw: list[list[str]], page_num: int) -> pd.DataFrame | None:
    """Clean and type the raw floodway table rows."""
    if not raw or len(raw) < 3:
        return None

    # Find best header row
    best_idx, best_score = 0, 0
    for i, row in enumerate(raw[:8]):
        flat = " ".join(str(c) for c in row).lower()
        s = sum(1 for kw in ["distance", "width", "velocity",
                             "elevation", "cross", "section", "area"]
                if kw in flat)
        if s > best_score:
            best_score, best_idx = s, i

    if best_score < 2:
        return None

    # Merge up to 3 header rows
    header_rows = []
    for j in range(best_idx, min(best_idx + 3, len(raw))):
        if j > best_idx and re.search(r"\d{3,}", " ".join(str(c) for c in raw[j])):
            break
        header_rows.append(raw[j])

    ncols = max(len(r) for r in header_rows)
    cols = []
    for ci in range(ncols):
        parts = []
        for hr in header_rows:
            v = str(hr[ci]).strip() if ci < len(hr) else ""
            if v and v not in parts:
                parts.append(v)
        cols.append(" ".join(parts).strip() or f"Col{ci}")

    data_start = best_idx + len(header_rows)
    data = [[str(c) for c in (row + [""] * ncols)[:ncols]]
            for row in raw[data_start:] if any(row)]

    if not data:
        return None

    df = pd.DataFrame(data, columns=cols)
    df.insert(0, "Source_Page", page_num)

    # Standardise key column names
    rename = {}
    for col in df.columns:
        cl = col.lower()
        if re.search(r"cross.?sect|^col0$|^xs\b", cl):
            rename[col] = "Cross_Section"
        elif re.search(r"dist|feet above", cl):
            rename[col] = "Distance_ft"
        elif re.search(r"width.*fleet|width.*ft|^width", cl) and "prior" not in cl and "study" not in cl:
            rename[col] = "Floodway_Width_ft"
        elif re.search(r"area", cl):
            rename[col] = "Area_sqft"
        elif re.search(r"veloc", cl):
            rename[col] = "Velocity_fps"
        elif re.search(r"without.*flood|regulatory.*elev|wsel.*without|prior.*study", cl) and "width" not in cl:
            rename[col] = "WSE_Regulatory_ft"
        elif re.search(r"with.*flood|wsel.*with", cl):
            rename[col] = "WSE_WithFloodway_ft"
    df = df.rename(columns=rename)

    # Coerce numeric columns
    for col in ("Distance_ft", "Floodway_Width_ft", "Area_sqft",
                "Velocity_fps", "WSE_Regulatory_ft", "WSE_WithFloodway_ft"):
        if col in df.columns:
            df[col] = df[col].apply(_to_num)

    # Drop rows with no distance
    if "Distance_ft" in df.columns:
        df = df[df["Distance_ft"].notna()].copy()

    return df if not df.empty else None


# ── Profile Figure ─────────────────────────────────────────────────────────

def plot_profile(df: pd.DataFrame, stream_name: str,
                 out_path: Path, log: logging.Logger):
    """
    Longitudinal profile from TABLE 16 floodway data.
    x = Distance_ft from confluence, y = WSE (NAVD88).
    """
    dist_col = next((c for c in df.columns if "Distance" in c), None)
    wse_col  = next((c for c in df.columns
                     if "Regulatory" in c or "WSE" in c), None)
    wfw_col  = next((c for c in df.columns
                     if "WithFloodway" in c or "With" in c and "WSE" in c), None)

    if dist_col is None or wse_col is None:
        log.warning("  Cannot plot profile — Distance_ft or WSE column not found")
        return

    plot_df = df[[c for c in [dist_col, wse_col, wfw_col] if c]].copy()
    plot_df = plot_df.dropna(subset=[dist_col, wse_col]).sort_values(dist_col)

    if len(plot_df) < 2:
        log.warning("  Not enough data points for profile plot")
        return

    fig, ax = plt.subplots(figsize=(13, 5))
    sta_mi = plot_df[dist_col] / 5280.0

    ax.plot(sta_mi, plot_df[wse_col], color="#E53935", lw=2.0,
            label="1% Annual Chance WSE (Regulatory)", zorder=4)

    if wfw_col and wfw_col in plot_df.columns:
        valid = plot_df[wfw_col].notna()
        if valid.any():
            ax.plot(sta_mi[valid], plot_df.loc[valid, wfw_col],
                    color="#1565C0", lw=1.5, ls="--",
                    label="1% Annual Chance WSE (With Floodway)", zorder=3)

    ax.set_xlabel("Distance from Detroit River Confluence (miles)", fontsize=11)
    ax.set_ylabel("Water Surface Elevation (ft, NAVD 88)", fontsize=11)
    ax.set_title(f"Longitudinal Profile — {stream_name}\n"
                 f"Source: FEMA FIS Wayne County, MI  •  TABLE 16 Floodway Data",
                 fontsize=12, fontweight="bold")
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    ax.grid(True, which="major", color="#CCCCCC", lw=0.5)
    ax.grid(True, which="minor", color="#EEEEEE", lw=0.3)
    ax.minorticks_on()
    ax.legend(fontsize=10, framealpha=0.9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Profile figure: {out_path.name}")


# ── Page Image Rendering ───────────────────────────────────────────────────

def render_pages(pdf, page_indices: list[int],
                 out_dir: Path, log: logging.Logger) -> list[Path]:
    """Render PDF pages to PNG using pdfplumber's built-in renderer."""
    saved = []
    for pi in page_indices:
        out_path = out_dir / f"FIS_page_{pi+1:03d}.png"
        try:
            img = pdf.pages[pi].to_image(resolution=150)
            img.save(str(out_path), format="PNG")
            saved.append(out_path)
            log.info(f"  Page image: {out_path.name}")
        except Exception as e:
            log.warning(f"  Could not render page {pi+1}: {e}")
    return saved


# ── Excel Output ───────────────────────────────────────────────────────────

_H_FILL = PatternFill("solid", fgColor="1F4E79")
_H_FONT = Font(color="FFFFFF", bold=True, size=10)
_A_FILL = PatternFill("solid", fgColor="DCE6F1")
_BORDER = Border(left=Side("thin"), right=Side("thin"),
                 top=Side("thin"),  bottom=Side("thin"))


def _df_to_sheet(ws, df: pd.DataFrame, title: str = ""):
    if title:
        ws.append([title])
        ws.cell(ws.max_row, 1).font = Font(bold=True, size=12)
        ws.append([])
    if df.empty:
        ws.append(["(no data extracted)"])
        return
    ws.append(list(df.columns))
    hr = ws.max_row
    for ci in range(1, len(df.columns) + 1):
        c = ws.cell(hr, ci)
        c.fill, c.font = _H_FILL, _H_FONT
        c.alignment = Alignment(horizontal="center", wrap_text=True)
        c.border = _BORDER
    for ri, row in enumerate(df.itertuples(index=False)):
        ws.append(list(row))
        fill = _A_FILL if ri % 2 == 0 else PatternFill()
        for ci in range(1, len(df.columns) + 1):
            c = ws.cell(ws.max_row, ci)
            c.fill, c.border = fill, _BORDER
            c.alignment = Alignment(horizontal="left")
    for ci in range(1, len(df.columns) + 1):
        col_letter = ws.cell(1, ci).column_letter
        ws.column_dimensions[col_letter].width = 22


def save_excel(peak_df: pd.DataFrame, flood_df: pd.DataFrame,
               profile_png: Path | None, out_path: Path,
               log: logging.Logger):
    wb = Workbook()

    # Sheet 1: Peak Discharges
    ws = wb.active
    ws.title = "Peak Discharges"
    _df_to_sheet(ws, peak_df, "TABLE 9 — Peak Discharges (cfs)")

    # Sheet 2: Floodway Data
    ws2 = wb.create_sheet("Floodway Data")
    _df_to_sheet(ws2, flood_df, "TABLE 16 — Ecorse Creek Floodway Data")

    # Sheet 3: Profile Figure
    if profile_png and profile_png.exists():
        ws3 = wb.create_sheet("Longitudinal Profile")
        ws3["A1"] = "Ecorse Creek — Longitudinal Profile (1% Annual Chance WSE)"
        ws3["A1"].font = Font(bold=True, size=12)
        img = XLImage(str(profile_png))
        img.anchor = "A3"
        ws3.add_image(img)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    log.info(f"  Excel workbook: {out_path.name}")


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    log = _make_log()
    log.info("=" * 60)
    log.info(f"FIS Extractor — {STREAM}")
    log.info(f"PDF : {FIS_PDF}")
    log.info("=" * 60)

    pdf_path = Path(FIS_PDF)
    if not pdf_path.exists():
        log.error(f"PDF not found: {pdf_path}")
        sys.exit(1)

    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    pdf_bytes = pdf_path.read_bytes()

    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        log.info(f"\nPDF pages: {len(pdf.pages)}")

        # Find pages mentioning Ecorse
        ecorse_pages = find_stream_pages(pdf, STREAM)
        log.info(f"Pages mentioning '{STREAM}': "
                 f"{[p+1 for p in ecorse_pages]}")

        # TABLE 9: Peak discharges
        log.info("\nParsing TABLE 9 — peak discharges ...")
        peak_df = parse_peak_discharges(pdf, STREAM, log)

        # TABLE 16: Floodway data
        log.info("\nExtracting TABLE 16 — floodway data ...")
        flood_df = extract_floodway_data(pdf, STREAM, log)

        # Render Ecorse pages as images
        log.info(f"\nRendering {len(ecorse_pages)} page images ...")
        rendered = render_pages(pdf, ecorse_pages, out_dir, log)

    # Profile figure from floodway data
    profile_png = out_dir / f"FIS_{STREAM}_profile.png"
    if not flood_df.empty:
        log.info("\nBuilding profile figure ...")
        plot_profile(flood_df, f"{STREAM} Creek", profile_png, log)
    else:
        log.warning("Skipping profile figure — no floodway data extracted")
        profile_png = None

    # Save Excel
    xl_path = out_dir / f"FIS_{STREAM}_River.xlsx"
    log.info("\nWriting Excel workbook ...")
    save_excel(peak_df, flood_df, profile_png, xl_path, log)

    log.info("\n" + "=" * 60)
    log.info("Done.")
    log.info(f"  Excel     : {xl_path}")
    if profile_png and profile_png.exists():
        log.info(f"  Profile   : {profile_png.name}")
    log.info(f"  Page PNGs : {len(rendered)} images")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
