# fema_floodway_tables.py
# Parse FEMA FIS "TABLE 16 — FLOODWAY DATA" pages from the Wayne County CV
# appendices into a structured dict that ties (stream, cross-section letter)
# to its 1-percent-annual-chance flood water-surface elevation ("WITH FLOODWAY"
# column).  These ground-truth values let us validate the digitized profile
# plates produced by fema_all_plates_ppt.py.
#
# Output schema:
#   {
#     "MCLAUGHREY DRAIN": {
#         "datum_note": "Feet above confluence with Lower River Rouge",
#         "rows": [
#             {"xs": "A", "distance_ft": 6074, "wse_with_floodway_ft": 662.5,
#              "wse_regulatory_ft": 662.4, "wse_without_floodway_ft": 662.4,
#              "increase_ft": 0.1},
#             ...
#         ],
#     },
#     ...
#   }
#
# Saves the dict to fema_output/floodway_data.json so other scripts (e.g. the
# digitizer's validation step) can load it without re-parsing the PDFs.

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pdfplumber

# Force UTF-8 stdout (Windows console default cp1252 chokes on unicode arrows)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CV_DIR = Path("fema_output")
OUT_PATH = CV_DIR / "floodway_data.json"

CV_PDFS = sorted(CV_DIR.glob("FIS_Wayne_MI_26163CV*.pdf"))


# ─────────────────────────────────────────────────────────────────────────────
# CELL-LEVEL HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _split_cell(cell: str | None) -> list[str]:
    """Split a multi-line table cell on newlines (pdfplumber's row separator)."""
    if not cell:
        return []
    return [p.strip() for p in cell.split("\n") if p.strip()]


def _to_float(s: str) -> float | None:
    """Parse a number that may have commas, footnote digits, or stray chars."""
    if not s:
        return None
    # Drop trailing footnote digit(s) like "574.42" → ambiguous; FIS convention
    # uses superscript notes; only digits AFTER the decimal that don't fit the
    # normal precision.  We accept anything that re finds.
    m = re.match(r"-?\d{1,3}(?:,\d{3})*(?:\.\d+)?", s)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def _to_int(s: str) -> int | None:
    """Parse an integer that may have commas (e.g. '6,074')."""
    if not s:
        return None
    m = re.match(r"-?\d{1,3}(?:,\d{3})*", s)
    if not m:
        return None
    try:
        return int(m.group(0).replace(",", ""))
    except ValueError:
        return None


def _normalise_stream(name: str) -> str:
    """Uppercase, collapse whitespace, strip trailing/leading punctuation."""
    name = re.sub(r"\s+", " ", name).strip().upper()
    name = name.strip(" .-,:")
    return name


# ─────────────────────────────────────────────────────────────────────────────
# PAGE-LEVEL PARSING
# ─────────────────────────────────────────────────────────────────────────────

def _is_floodway_page(page) -> bool:
    text = (page.extract_text() or "").upper()
    return "FLOODWAY DATA" in text and "TABLE" in text


def _stream_from_title(page) -> str | None:
    """
    The title block at the bottom of every TABLE 16 page contains the stream
    name.  pdfplumber's first table (Table 0) usually contains a row like
        ['', '', 'MCLAUGHREY DRAIN']
    in its third element.  We use that as the canonical stream name.
    """
    tbls = page.extract_tables() or []
    if not tbls:
        return None
    # Table 0 (the title block) has 3 rows × 3 cols; the bottom-right cell is
    # the stream name.
    t0 = tbls[0]
    if len(t0) >= 3 and len(t0[-1]) >= 3:
        candidate = t0[-1][-1]
        if candidate:
            return _normalise_stream(candidate)
    return None


def _datum_from_first_table(page) -> str | None:
    """Pull the footnote (e.g. 'Feet above confluence with X') for distance units."""
    tbls = page.extract_tables() or []
    if not tbls:
        return None
    blob = tbls[0][0][0] if tbls[0] and tbls[0][0] else ""
    if not blob:
        return None
    # Footnote lines look like "1 Feet above confluence with X" or
    # "1 Miles above mouth at Lake Erie"
    for ln in blob.split("\n"):
        ln = ln.strip()
        m = re.match(r"^1\s+(Feet above .+|Miles above .+|Feet downstream .+)",
                     ln, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    return None


def _parse_data_table(page) -> list[dict]:
    """
    Parse Table 1 (the structured 10-column data table).  Returns a list of
    dict rows, one per cross-section letter.
    """
    tbls = page.extract_tables() or []
    if len(tbls) < 2:
        return []
    t1 = tbls[1]
    if len(t1) < 3:
        return []

    data_row = t1[2]                                  # the newline-joined row
    if len(data_row) < 10:
        return []

    xs_col       = _split_cell(data_row[0])           # stream + letters
    distance_col = _split_cell(data_row[1])
    width_col    = _split_cell(data_row[2])
    area_col     = _split_cell(data_row[3])
    velocity_col = _split_cell(data_row[4])
    reduced_col  = _split_cell(data_row[5])
    reg_col      = _split_cell(data_row[6])
    nofw_col     = _split_cell(data_row[7])
    withfw_col   = _split_cell(data_row[8])
    incr_col     = _split_cell(data_row[9])

    # The first entries of xs_col are the stream name (possibly multi-word)
    # split across lines, e.g. ["JOHNSON DRAIN", "TRIBUTARY", "A", "B", ...]
    # We identify cross-section labels as ALL-CAPS single-letter or two-letter
    # tokens (A, B, ..., Z, AA, AB, AC...).
    letter_re = re.compile(r"^[A-Z]{1,2}$")
    xs_letters = [s for s in xs_col if letter_re.match(s)]
    n = len(xs_letters)
    if n == 0:
        return []

    # Distance/value columns may be shorter than n if the cell is empty for
    # some rows; align them by taking the LAST n values where possible.
    def _tail(col: list[str], n: int) -> list[str | None]:
        out = list(col)
        if len(out) > n:
            out = out[-n:]
        while len(out) < n:
            out.append(None)
        return out

    distances  = _tail(distance_col, n)
    widths     = _tail(width_col,    n)
    areas      = _tail(area_col,     n)
    velocities = _tail(velocity_col, n)
    reduced    = _tail(reduced_col,  n)
    reg_w      = _tail(reg_col,      n)
    nofw_w     = _tail(nofw_col,     n)
    withfw_w   = _tail(withfw_col,   n)
    incr       = _tail(incr_col,     n)

    rows = []
    for i, xs in enumerate(xs_letters):
        rows.append({
            "xs":                      xs,
            "distance_ft":             _to_float(distances[i]),
            "width_ft":                _to_int(widths[i]),
            "section_area_sqft":       _to_int(areas[i]),
            "mean_velocity_fps":       _to_float(velocities[i]),
            "wse_regulatory_ft":       _to_float(reg_w[i]),
            "wse_without_floodway_ft": _to_float(nofw_w[i]),
            "wse_with_floodway_ft":    _to_float(withfw_w[i]),
            "increase_ft":             _to_float(incr[i]),
        })
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# DRIVER
# ─────────────────────────────────────────────────────────────────────────────

def parse_all() -> dict:
    """
    Walk every CV PDF, find every TABLE 16 page, and merge all rows into a
    single dict keyed by stream name.  Streams that span multiple pages
    (HURON RIVER, etc.) are concatenated automatically.
    """
    streams: dict[str, dict] = {}

    for pdf_path in CV_PDFS:
        n_floodway = n_with_stream = n_with_rows = 0
        print(f"  Scanning {pdf_path.name}...")
        with pdfplumber.open(str(pdf_path)) as pdf:
            for pg_i, page in enumerate(pdf.pages):
                if not _is_floodway_page(page):
                    continue
                n_floodway += 1
                stream = _stream_from_title(page)
                if not stream:
                    continue
                n_with_stream += 1
                rows = _parse_data_table(page)
                if not rows:
                    continue
                n_with_rows += 1
                # Skip "(CONTINUED)" sub-name when merging
                key = re.sub(r"\s*\(CONTINUED\)\s*$", "", stream).strip()

                entry = streams.setdefault(key, {
                    "datum_note": _datum_from_first_table(page),
                    "source_pages": [],
                    "rows": [],
                })
                entry["source_pages"].append(f"{pdf_path.name}:p{pg_i+1}")
                entry["rows"].extend(rows)
        print(f"    floodway pages={n_floodway}  with stream name={n_with_stream}  with parsed rows={n_with_rows}")

    # Sort each stream's rows by cross-section letter (A < B < ... < Z < AA < ...)
    def _xs_sort_key(xs):
        return (len(xs), xs)
    for s in streams.values():
        s["rows"].sort(key=lambda r: _xs_sort_key(r["xs"]))

    return streams


def main():
    print(f"Parsing FLOODWAY DATA tables from {len(CV_PDFS)} CV PDFs...")
    streams = parse_all()

    print(f"\n{'='*70}")
    print(f"Found data for {len(streams)} streams:")
    print(f"{'='*70}")
    for name in sorted(streams):
        n_rows  = len(streams[name]["rows"])
        n_pages = len(streams[name]["source_pages"])
        print(f"  {name:<40s}  {n_rows:>3d} cross-sections   ({n_pages} page{'s' if n_pages>1 else ''})")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as fh:
        json.dump(streams, fh, indent=2)
    print(f"\nWrote → {OUT_PATH}")

    # Spot-check: print MCLAUGHREY DRAIN if present (the example we examined)
    if "MCLAUGHREY DRAIN" in streams:
        print(f"\nSpot-check: MCLAUGHREY DRAIN")
        for r in streams["MCLAUGHREY DRAIN"]["rows"]:
            print(f"  XS {r['xs']:<3s}  dist={r['distance_ft']!s:>9s} ft  "
                  f"WSE-with-FW = {r['wse_with_floodway_ft']} ft NAVD")


if __name__ == "__main__":
    main()
