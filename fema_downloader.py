#!/usr/bin/env python3
"""
FEMA Data Downloader
====================
Reads fema_download_control.xlsx (3 sheets: Settings, OpenFEMA, NFHL)
and downloads:
  - OpenFEMA datasets  (https://www.fema.gov/api/open)
  - NFHL ArcGIS layers (https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer)

Usage
-----
    python fema_downloader.py                          # uses fema_download_control.xlsx
    python fema_downloader.py my_control.xlsx          # custom control file
    python fema_downloader.py --list-nfhl              # print all NFHL layer names/IDs
    python fema_downloader.py --list-openfema          # print all OpenFEMA dataset names
"""

import argparse
import io
import json
import logging
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, date
from pathlib import Path

import urllib3
import pandas as pd
import requests
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils.dataframe import dataframe_to_rows

# ── API base URLs ──────────────────────────────────────────────────────────
OPENFEMA_BASE = "https://www.fema.gov/api/open"
NFHL_BASE     = "https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer"
NFHL_PRELIM   = "https://hazards.fema.gov/arcgis/rest/services/PrelimPending/Prelim_NFHL/MapServer"
NFHL_PENDING  = "https://hazards.fema.gov/arcgis/rest/services/PrelimPending/Pending_NFHL/MapServer"
_FCC_BLOCK_URL = "https://geo.fcc.gov/api/census/block/find"

FEMA_MSC_SEARCH   = "https://msc.fema.gov/portal/availability/searchProducts"
FEMA_MSC_DOWNLOAD = "https://msc.fema.gov/portal/downloadProduct"
FEMA_MSC_ARCGIS   = "https://p4.msc.fema.gov/arcgis/rest/services"

# ── Known NFHL layer catalogue ─────────────────────────────────────────────
NFHL_LAYERS = {
    0:  "NFHL Availability",
    1:  "FIRM Panels",
    2:  "LOMRs (Letters of Map Revision)",
    3:  "LOMAs (Letters of Map Amendment)",
    4:  "Topographic Low Confidence Areas",
    5:  "Datum Conversion Points",
    6:  "Political Jurisdictions",
    7:  "PLSS (Township/Range/Section)",
    8:  "Seclusion Areas",
    9:  "Alluvial Fans",
    10: "Profile Baselines",
    11: "Coastal Transects",
    12: "Coastal Gages",
    13: "Stream Gages",
    14: "Cross Sections (S_XS)",
    15: "River Mile Markers",
    16: "Nodes",
    17: "Hydrologic Reaches",
    18: "Water Lines",
    19: "Water Areas",
    20: "Base Flood Elevations (S_BFE)",
    21: "Primary Frontal Dunes",
    22: "General Structures",
    23: "Limit of Moderate Wave Action",
    24: "High Water Marks",
    25: "Levees",
    26: "Subbasins",
    27: "Floodways (S_FLD_HAZ_AR — Floodway only)",
    28: "Flood Hazard Areas (S_FLD_HAZ_AR — all zones)",
    29: "Base Index",
    30: "Submittal Info",
    31: "CBRS (Coastal Barrier Resources)",
    32: "Special Flood Hazard Areas",
    33: "Flood Hazard Zone Labels",
}

# ── Known OpenFEMA datasets ─────────────────────────────────────────────────
OPENFEMA_DATASETS = {
    # NFIP
    "FimaNfipPolicies":                             ("v2", "NFIP policy transactions since 2009"),
    "FimaNfipClaims":                               ("v2", "NFIP claim transactions since 1978"),
    "FimaNfipMultipleLosses":                       ("v1", "Properties with 2+ NFIP losses"),
    # Disasters
    "DisasterDeclarationsSummaries":                ("v2", "All federal disaster declarations since 1953"),
    "FemaWebDisasterDeclarations":                  ("v1", "Web-formatted disaster declarations"),
    "FemaWebDisasterSummaries":                     ("v1", "Disaster summaries (web)"),
    # Hazard Mitigation
    "HazardMitigationGrantProgramDisasterSummaries":("v2", "HMGP disaster-level grant summaries"),
    "HazardMitigationAssistanceMitigatedProperties":("v4", "Mitigated properties (HMGP/FMA/PDM)"),
    "HazardMitigationAssistanceSubapplications":    ("v2", "HMA sub-applications"),
    # Public Assistance
    "PublicAssistanceFundedProjectsDetails":        ("v1", "PA-funded project details"),
    "PublicAssistanceFundedProjectsSummaries":      ("v2", "PA project summaries"),
    "PublicAssistanceApplicants":                   ("v1", "PA applicant info"),
    # Individual Assistance
    "IndividualAssistanceHousingRegistrantsLargeDisasters": ("v1", "IA housing registrant data"),
    # Mission Assignments
    "MissionAssignmentsByState":                    ("v1", "Federal mission assignments"),
}


# ═══════════════════════════════════════════════════════════════════════════
# Logging
# ═══════════════════════════════════════════════════════════════════════════

def setup_logging(output_dir: Path, level: str = "INFO") -> logging.Logger:
    log = logging.getLogger("fema_dl")
    log.setLevel(getattr(logging, level.upper(), logging.INFO))
    fmt = logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s",
                            datefmt="%H:%M:%S")
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.addHandler(ch)
    output_dir.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(output_dir / "fema_downloader.log", encoding="utf-8")
    fh.setFormatter(fmt)
    log.addHandler(fh)
    return log


# ═══════════════════════════════════════════════════════════════════════════
# Control File — Load
# ═══════════════════════════════════════════════════════════════════════════

def load_settings(wb) -> dict:
    """Read the Settings sheet into a plain dict."""
    ws = wb["Settings"]
    s = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0]:
            s[str(row[0]).strip()] = str(row[1]).strip() if row[1] is not None else ""

    # ── Bounding box (new primary input) ──────────────────────────────────
    bbox_keys = ("BBox_West", "BBox_South", "BBox_East", "BBox_North")
    has_bbox  = all(s.get(k, "") for k in bbox_keys)
    if has_bbox:
        try:
            s["_bbox"] = tuple(float(s[k]) for k in bbox_keys)
        except ValueError:
            has_bbox = False

    # ── Fallback to manual FIPS (backward compat) ─────────────────────────
    if not has_bbox:
        s.setdefault("FIPS_County",  "26163")
        s.setdefault("State_FIPS",   "26")
        s.setdefault("State_Abbrev", "MI")
        s.setdefault("County_Name",  "Wayne")

    # ── Shared defaults ────────────────────────────────────────────────────
    s.setdefault("Date_Start",       "1978-01-01")
    s.setdefault("Date_End",         date.today().isoformat())
    s.setdefault("Output_Dir",       "./fema_output")
    s.setdefault("Max_Records",      "0")
    s.setdefault("Page_Size",        "10000")
    s.setdefault("NFHL_Page_Size",   "2000")
    s.setdefault("Request_Delay_s",  "0.25")
    s.setdefault("Log_Level",        "INFO")
    s.setdefault("NFHL_Service",     "effective")
    s.setdefault("SSL_Verify",       "FALSE")
    s.setdefault("Build_Geodatabase","TRUE")
    s.setdefault("Output_EPSG",      "4326")
    s.setdefault("Download_FIS",     "FALSE")

    s["DATE_START"] = s["Date_Start"]
    s["DATE_END"]   = s["Date_End"]
    return s


def _find_header_row(ws, required_col: str) -> int:
    """Return the 1-based row number of the first row containing required_col."""
    for row in ws.iter_rows():
        vals = [str(c.value or "").strip() for c in row]
        if required_col in vals:
            return row[0].row
    return 1


def load_openfema_rows(wb) -> list[dict]:
    ws = wb["OpenFEMA"]
    hrow = _find_header_row(ws, "Dataset_Name")
    headers = [c.value for c in next(
        ws.iter_rows(min_row=hrow, max_row=hrow))]
    rows = []
    for row in ws.iter_rows(min_row=hrow + 1, values_only=True):
        if not any(row):
            continue
        d = {h: (str(v).strip() if v is not None else "")
             for h, v in zip(headers, row)}
        rows.append(d)
    return rows


def load_nfhl_rows(wb) -> list[dict]:
    ws = wb["NFHL"]
    hrow = _find_header_row(ws, "Layer_ID")
    headers = [c.value for c in next(
        ws.iter_rows(min_row=hrow, max_row=hrow))]
    rows = []
    for row in ws.iter_rows(min_row=hrow + 1, values_only=True):
        if not any(row):
            continue
        d = {h: (str(v).strip() if v is not None else "")
             for h, v in zip(headers, row)}
        rows.append(d)
    return rows


# ═══════════════════════════════════════════════════════════════════════════
# Template Substitution
# ═══════════════════════════════════════════════════════════════════════════

def apply_template(text: str, settings: dict) -> str:
    """Replace {FIPS5}, {STATE}, {COUNTY}, etc. with values from settings."""
    for key, val in settings.items():
        if not isinstance(val, str):
            continue
        text = text.replace(f"{{{key}}}", val)
    return text


def is_enabled(row: dict) -> bool:
    v = str(row.get("Enabled", "")).strip().upper()
    return v in ("TRUE", "YES", "Y", "1", "X")


# ═══════════════════════════════════════════════════════════════════════════
# HTTP Helpers
# ═══════════════════════════════════════════════════════════════════════════

# SSL verification — disable if behind a corporate proxy with self-signed certs
# Controlled via Settings sheet: SSL_Verify = TRUE | FALSE
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "FEMA-Downloader/1.0 (research)"})
_SESSION.verify = False   # overridden in run() once settings are loaded


def _get_json(url: str, params: dict, retries: int = 4,
              delay: float = 0.25, timeout: int = 60) -> dict | list | None:
    for attempt in range(retries):
        try:
            r = _SESSION.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except requests.exceptions.HTTPError:
            code = r.status_code
            if code in (429, 500, 502, 503, 504):
                wait = 2 ** attempt * 3
                time.sleep(wait)
            else:
                raise
        except Exception:
            if attempt < retries - 1:
                time.sleep(delay * (attempt + 1))
    return None


# ═══════════════════════════════════════════════════════════════════════════
# County Resolution (TIGERweb + FIPS fallback)
# ═══════════════════════════════════════════════════════════════════════════

def _query_counties_from_bbox(bbox: tuple, log) -> list[dict]:
    """
    Identify all counties intersecting a bounding box by sampling 9 representative
    points (corners, edge midpoints, centre) and querying the FCC Census Block API.

    Returns list of dicts with keys: fips5, state_fips, county_fips3,
    state_abbrev, county_name  — deduplicated by FIPS5, ordered by discovery.
    """
    west, south, east, north = bbox
    cx = (west + east)   / 2.0
    cy = (south + north) / 2.0

    # 9 sample points: centre first (most likely to hit a county), then corners
    # and edge midpoints to catch counties that only clip a corner of the bbox
    sample_points = [
        (cy, cx),                                   # centre
        (north, west), (north, cx), (north, east),  # top row
        (cy,   west),               (cy,   east),   # mid row (skip centre)
        (south, west), (south, cx), (south, east),  # bottom row
    ]

    log.info(f"  Sampling {len(sample_points)} points across bbox "
             f"({west}, {south}, {east}, {north}) via FCC Census Block API...")

    seen: dict[str, dict] = {}
    for lat, lon in sample_points:
        data = _get_json(_FCC_BLOCK_URL,
                         {"latitude": lat, "longitude": lon, "format": "json"},
                         timeout=15)
        if not data or data.get("status") != "OK":
            continue
        county_info = data.get("County", {})
        state_info  = data.get("State",  {})
        fips5 = str(county_info.get("FIPS", "") or "").zfill(5)
        if not fips5 or len(fips5) != 5 or fips5.lstrip("0") == "" or fips5 in seen:
            continue   # skip invalid (e.g. "00000" for water bodies)
        # Strip common suffix patterns so County_Name stays short (e.g. "Wayne" not "Wayne County")
        raw_name = str(county_info.get("name", "") or "")
        name = raw_name[:-7] if raw_name.endswith(" County") else raw_name
        seen[fips5] = {
            "fips5":        fips5,
            "state_fips":   fips5[:2],
            "county_fips3": fips5[2:],
            "state_abbrev": str(state_info.get("code",  "") or ""),
            "county_name":  name,
        }
        time.sleep(0.1)   # gentle rate-limiting on FCC API

    counties = list(seen.values())
    if counties:
        log.info(f"  Found {len(counties)} county/counties: "
                 + ", ".join(f"{c['county_name']} ({c['fips5']})"
                             for c in counties))
    else:
        log.warning("  FCC API returned no county data for any sample point in bbox")
    return counties


def resolve_counties(settings: dict, log) -> None:
    """
    Populate template variables into settings in-place.

    If BBox_* keys are present (bbox mode):
      - Queries Census TIGERweb for all intersecting counties
      - Sets FIPS5, STATE_FIPS, COUNTY_FIPS3, STATE, COUNTY, County_Name
      - Sets FIPS5_LIST (comma-joined), FIPS5_FILTER (OData expr, all counties)
      - Sets _nfhl_geo_params (dict) for spatial NFHL queries

    Otherwise (manual FIPS mode):
      - Derives all template vars from FIPS_County / State_FIPS /
        State_Abbrev / County_Name already in settings
    """
    if "_bbox" in settings:
        # ── Bounding box mode ──────────────────────────────────────────────
        counties = _query_counties_from_bbox(settings["_bbox"], log)
        if not counties:
            log.warning("  No counties found — falling back to Wayne County, MI "
                        "defaults.  Check bbox coordinates and SSL_Verify setting.")
            counties = [{"fips5": "26163", "state_fips": "26",
                         "county_fips3": "163",
                         "state_abbrev": "MI", "county_name": "Wayne"}]

        primary = counties[0]
        settings["FIPS5"]        = primary["fips5"]
        settings["STATE_FIPS"]   = primary["state_fips"]
        settings["COUNTY_FIPS3"] = primary["county_fips3"]
        settings["STATE"]        = primary["state_abbrev"]

        if len(counties) == 1:
            settings["COUNTY"]      = primary["county_name"]
            settings["County_Name"] = primary["county_name"]
        else:
            names = ", ".join(c["county_name"] for c in counties)
            settings["COUNTY"]      = names
            settings["County_Name"] = names

        fips5_list = [c["fips5"] for c in counties]
        settings["FIPS5_LIST"] = ",".join(fips5_list)

        if len(fips5_list) == 1:
            settings["FIPS5_FILTER"] = f"countyCode eq '{fips5_list[0]}'"
        else:
            clauses = " or ".join(f"countyCode eq '{f}'" for f in fips5_list)
            settings["FIPS5_FILTER"] = f"({clauses})"

        # Spatial params used to filter NFHL ArcGIS REST requests
        west, south, east, north = settings["_bbox"]
        settings["_nfhl_geo_params"] = {
            "geometry":      f"{west},{south},{east},{north}",
            "geometryType":  "esriGeometryEnvelope",
            "inSR":          "4326",
            "spatialRel":    "esriSpatialRelIntersects",
        }
        settings["_counties"] = counties

    else:
        # ── Manual FIPS mode ──────────────────────────────────────────────
        fips5 = settings.get("FIPS_County", "26163").strip().zfill(5)
        settings["FIPS5"]        = fips5
        settings["STATE_FIPS"]   = settings.get("State_FIPS",   fips5[:2]).zfill(2)
        settings["COUNTY_FIPS3"] = fips5[2:]
        settings["STATE"]        = settings.get("State_Abbrev", "XX")
        settings["COUNTY"]       = settings.get("County_Name",  "Unknown")
        settings["County_Name"]  = settings.get("County_Name",  "Unknown")
        settings["FIPS5_LIST"]   = fips5
        settings["FIPS5_FILTER"] = f"countyCode eq '{fips5}'"
        settings["_counties"]    = [{
            "fips5":        fips5,
            "state_fips":   settings["STATE_FIPS"],
            "county_fips3": settings["COUNTY_FIPS3"],
            "state_abbrev": settings["STATE"],
            "county_name":  settings["County_Name"],
        }]


# ═══════════════════════════════════════════════════════════════════════════
# OpenFEMA Downloader
# ═══════════════════════════════════════════════════════════════════════════

def _build_openfema_filter(row: dict, settings: dict) -> str:
    """Combine the auto county filter with any user-supplied additional filter."""
    base_filter = apply_template(row.get("Base_Filter", ""), settings)
    extra_filter = apply_template(row.get("Additional_Filter", ""), settings)

    parts = [p.strip() for p in [base_filter, extra_filter] if p.strip()]
    return " and ".join(parts)


def download_openfema(row: dict, settings: dict,
                      out_dir: Path, log: logging.Logger) -> dict:
    """
    Download one OpenFEMA dataset.  Returns summary dict.
    """
    name     = row["Dataset_Name"]
    version  = row.get("API_Version") or OPENFEMA_DATASETS.get(name, ("v2", ""))[0]
    fmt      = (row.get("Output_Format") or "csv").lower().strip()
    outfile  = row.get("Output_Filename") or f"{name}.{fmt}"
    max_rec  = int(row.get("Max_Records") or settings.get("Max_Records", "0") or 0)
    page_sz  = int(settings.get("Page_Size", "10000"))
    delay    = float(settings.get("Request_Delay_s", "0.25"))
    filt     = _build_openfema_filter(row, settings)

    url = f"{OPENFEMA_BASE}/{version}/{name}"
    out_path = out_dir / outfile

    log.info(f"  OpenFEMA - {name} ({version})")
    if filt:
        log.info(f"    filter : {filt}")
    log.info(f"    output : {out_path}")

    all_records: list[dict] = []
    skip = 0
    total_count = None

    status = "ok"
    while True:
        top = page_sz if max_rec == 0 else min(page_sz, max_rec - skip)
        if top <= 0:
            break

        params: dict = {
            "$top":    top,
            "$skip":   skip,
            "$format": "jsona",         # compact JSON array — fastest
            "$inlinecount": "allpages",
        }
        if filt:
            params["$filter"] = filt

        try:
            data = _get_json(url, params)
        except Exception as e:
            log.warning(f"    request error at offset {skip}: {e}")
            if all_records:
                log.warning(f"    saving {len(all_records):,} partial records")
                status = "partial"
            break

        if data is None:
            log.warning(f"    request failed at offset {skip} (no response after retries)")
            if all_records:
                log.warning(f"    saving {len(all_records):,} partial records")
                status = "partial"
            break

        # jsona returns a list; some endpoints wrap in a dict
        if isinstance(data, dict):
            if total_count is None:
                total_count = data.get("metadata", {}).get("count", None)
            records = data.get(name) or data.get("data") or []
        elif isinstance(data, list):
            records = data
        else:
            records = []

        if not records:
            break

        all_records.extend(records)
        skip += len(records)

        if total_count is None:
            cp = {"$count": "true", "$top": 0}
            if filt:
                cp["$filter"] = filt
            try:
                cd = _get_json(url, cp)
                if isinstance(cd, dict):
                    total_count = cd.get("metadata", {}).get("count") or 0
            except Exception:
                pass

        pct = f"{skip/total_count*100:.0f}%" if total_count else f"{skip} records"
        log.info(f"    fetched {skip:,} records  ({pct})")

        if len(records) < top:
            break   # last page

        time.sleep(delay)

    if not all_records:
        log.warning(f"    no records returned for {name}")
        return {"dataset": name, "records": 0, "file": str(out_path), "status": "empty"}

    df = pd.DataFrame(all_records)
    _save_dataframe(df, out_path, fmt, log)

    return {"dataset": name, "records": len(df), "file": str(out_path),
            "columns": len(df.columns), "status": status}


def _save_dataframe(df: pd.DataFrame, path: Path, fmt: str,
                    log: logging.Logger):
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = fmt.lower()
    if fmt == "csv":
        df.to_csv(path, index=False)
    elif fmt in ("xlsx", "excel"):
        df.to_excel(path, index=False)
    elif fmt == "parquet":
        df.to_parquet(path, index=False)
    elif fmt == "json":
        df.to_json(path, orient="records", indent=2)
    else:
        df.to_csv(path, index=False)
    log.info(f"    saved  {len(df):,} rows x {len(df.columns)} cols -> {path.name}")


# ═══════════════════════════════════════════════════════════════════════════
# NFHL ArcGIS REST Downloader
# ═══════════════════════════════════════════════════════════════════════════

def _nfhl_service_url(settings: dict) -> str:
    svc = settings.get("NFHL_Service", "effective").lower()
    if svc == "preliminary":
        return NFHL_PRELIM
    if svc == "pending":
        return NFHL_PENDING
    return NFHL_BASE


def _build_nfhl_where(row: dict, settings: dict) -> str:
    """Build SQL WHERE clause, substituting template vars."""
    where = row.get("Where_Clause", "").strip()
    if not where:
        # Bbox mode: spatial geometry filter handles extent — no DFIRM_ID needed
        if settings.get("_nfhl_geo_params"):
            return "1=1"
        # Manual FIPS mode: auto-generate DFIRM_ID prefix filter
        layer_id = int(row.get("Layer_ID", 0))
        where = _default_nfhl_where(layer_id, settings)
    else:
        where = apply_template(where, settings)
    return where or "1=1"


def _default_nfhl_where(layer_id: int, settings: dict) -> str:
    """Best-effort default WHERE for common layers."""
    fips5 = settings["FIPS5"]
    state = settings["STATE_FIPS"]
    county3 = settings["COUNTY_FIPS3"]

    # Layers that use DFIRM_ID prefix
    dfirm_layers = {1, 2, 3, 4, 6, 10, 11, 14, 17, 18, 19, 20, 22, 24, 25, 27, 28, 29, 32, 33}
    # Layers that use STATE_FIPS / CO_FIPS
    state_layers = {5, 7, 8, 9, 12, 13, 15, 16, 21, 23, 26, 30, 31}

    if layer_id in dfirm_layers:
        return f"DFIRM_ID LIKE '{fips5}%'"
    elif layer_id in state_layers:
        return f"DFIRM_ID LIKE '{fips5}%'"
    return f"DFIRM_ID LIKE '{fips5}%'"


def _esri_to_geojson(esri_response: dict) -> dict:
    """Convert ArcGIS JSON FeatureSet to a GeoJSON FeatureCollection."""
    geojson = {"type": "FeatureCollection", "features": []}
    sr = esri_response.get("spatialReference", {}).get("wkid", 4326)

    for feat in esri_response.get("features", []):
        attrs = feat.get("attributes", {})
        geom  = feat.get("geometry")

        gj_geom = None
        if geom:
            if "rings" in geom:
                gj_geom = {"type": "Polygon" if len(geom["rings"]) == 1
                           else "MultiPolygon",
                           "coordinates": geom["rings"]}
                if len(geom["rings"]) > 1:
                    gj_geom = {"type": "MultiPolygon",
                               "coordinates": [[r] for r in geom["rings"]]}
                else:
                    gj_geom = {"type": "Polygon",
                               "coordinates": geom["rings"]}
            elif "paths" in geom:
                if len(geom["paths"]) == 1:
                    gj_geom = {"type": "LineString",
                               "coordinates": geom["paths"][0]}
                else:
                    gj_geom = {"type": "MultiLineString",
                               "coordinates": geom["paths"]}
            elif "x" in geom and "y" in geom:
                gj_geom = {"type": "Point",
                           "coordinates": [geom["x"], geom["y"]]}

        geojson["features"].append({
            "type": "Feature",
            "geometry":   gj_geom,
            "properties": attrs,
        })

    return geojson


def _esri_to_dataframe(esri_response: dict) -> pd.DataFrame:
    """Convert ArcGIS JSON FeatureSet to a flat DataFrame (no geometry)."""
    rows = [f.get("attributes", {}) for f in esri_response.get("features", [])]
    return pd.DataFrame(rows)


def download_nfhl_layer(row: dict, settings: dict,
                        out_dir: Path, log: logging.Logger) -> dict:
    """
    Download one NFHL layer.  Returns summary dict.
    """
    layer_id    = int(row["Layer_ID"])
    layer_name  = row.get("Layer_Name") or NFHL_LAYERS.get(layer_id, f"Layer_{layer_id}")
    out_fmt     = (row.get("Output_Format") or "geojson").lower().strip()
    out_fields   = row.get("Out_Fields") or "*"
    include_geo  = str(row.get("Include_Geometry", "TRUE")).upper() not in ("FALSE", "NO", "0")
    outfile      = row.get("Output_Filename") or f"{layer_name.replace(' ', '_')}.{out_fmt}"
    where        = _build_nfhl_where(row, settings)
    # Per-layer page size override, else global NFHL setting
    page_sz      = int(row.get("Layer_Page_Size") or
                       settings.get("NFHL_Page_Size", "2000") or 2000)
    geom_prec    = row.get("Geometry_Precision", "").strip()   # empty = server default
    delay        = float(settings.get("Request_Delay_s", "0.25"))
    svc_url      = _nfhl_service_url(settings)
    max_rec      = int(row.get("Max_Records") or settings.get("Max_Records", "0") or 0)

    url      = f"{svc_url}/{layer_id}/query"
    out_path = out_dir / outfile

    log.info(f"  NFHL   - Layer {layer_id}: {layer_name}")
    log.info(f"    where  : {where}")
    log.info(f"    output : {out_path}  (page_sz={page_sz})")

    all_features: list[dict] = []
    offset       = 0
    total_count  = None
    status       = "ok"

    # Adjust geometry flag based on format
    if out_fmt in ("csv", "xlsx", "excel"):
        include_geo = False

    # In bbox mode with no custom WHERE, spatial envelope filter replaces DFIRM_ID
    use_geo_filter = (bool(settings.get("_nfhl_geo_params"))
                      and not row.get("Where_Clause", "").strip())

    while True:
        fetch = page_sz if max_rec == 0 else min(page_sz, max_rec - offset)
        if fetch <= 0:
            break

        params = {
            "where":             where,
            "outFields":         out_fields,
            "f":                 "json",
            "resultOffset":      offset,
            "resultRecordCount": fetch,
            "returnGeometry":    str(include_geo).lower(),
            "outSR":             "4326",
        }
        if include_geo and geom_prec:
            params["geometryPrecision"] = geom_prec
        if use_geo_filter:
            params.update(settings["_nfhl_geo_params"])

        data = _get_json(url, params)
        if data is None:
            if all_features:
                log.warning(f"    request failed at offset {offset} — saving {len(all_features):,} partial features")
                status = "partial"
            else:
                log.warning(f"    request failed at offset {offset}")
            break

        if "error" in data:
            msg = data.get("error", {})
            log.warning(f"    API error: {msg}")
            if all_features:
                log.warning(f"    saving {len(all_features):,} partial features")
                status = "partial"
            break

        features = data.get("features", [])
        if not features:
            break

        all_features.extend(features)
        offset += len(features)

        exceeded = data.get("exceededTransferLimit", False)

        if total_count is None:
            # Get count
            cp = {"where": where, "returnCountOnly": "true", "f": "json"}
            cd = _get_json(url, cp)
            total_count = cd.get("count", 0) if cd else 0

        pct = f"{offset/total_count*100:.0f}%" if total_count else ""
        log.info(f"    fetched {offset:,} features  "
                 f"({f'{pct}' if pct else f'{offset} total'})")

        if not exceeded and len(features) < fetch:
            break

        time.sleep(delay)

    if not all_features:
        log.warning(f"    no features returned for layer {layer_id}")
        return {"layer": layer_name, "layer_id": layer_id,
                "features": 0, "file": str(out_path), "status": "empty"}

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Save
    if out_fmt == "geojson" and include_geo:
        # Reassemble into a FeatureSet-like dict for conversion
        fs = {"features": all_features,
              "spatialReference": {"wkid": 4326}}
        gj = _esri_to_geojson(fs)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(gj, f, separators=(",", ":"))
        log.info(f"    saved  {len(all_features):,} features -> {out_path.name}")
    else:
        # Flatten to DataFrame
        rows_flat = [feat.get("attributes", {}) for feat in all_features]
        df = pd.DataFrame(rows_flat)
        _save_dataframe(df, out_path,
                        "csv" if out_fmt == "geojson" else out_fmt, log)

    return {"layer": layer_name, "layer_id": layer_id,
            "features": len(all_features), "file": str(out_path),
            "status": status}


# ═══════════════════════════════════════════════════════════════════════════
# FIS PDF Download (FEMA Map Service Center)
# ═══════════════════════════════════════════════════════════════════════════

# Separate session with a browser-like UA — MSC portal rejects non-browser agents
_MSC_SESSION = requests.Session()
_MSC_SESSION.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                                            "AppleWebKit/537.36 Chrome/124 Safari/537.36"})
_MSC_SESSION.verify = False


def search_fema_products(fips5: str) -> list[dict]:
    """
    Locate downloadable FIS PDFs for a county via three strategies.
    Returns list of candidates: {productID, url, name, strategy}.
    """
    fips = fips5.zfill(5)
    candidates = []

    # Strategy 1: MSC searchProducts JSON endpoint
    import json as _json
    search_req = _json.dumps({
        "getProducts": {"productType": ["FIS_COUNTYWIDE"], "countyFips": fips}
    })
    try:
        r = _MSC_SESSION.get(FEMA_MSC_SEARCH,
                             params={"searchRequest": search_req}, timeout=30)
        if r.ok:
            data = r.json()
            items = (data if isinstance(data, list)
                     else data.get("products") or data.get("items") or [])
            for item in (items if isinstance(items, list) else []):
                if not isinstance(item, dict):
                    continue
                pid = item.get("productID") or item.get("id") or ""
                url = (item.get("url") or item.get("downloadURL")
                       or f"{FEMA_MSC_DOWNLOAD}?productID={pid}")
                if pid:
                    candidates.append({"productID": pid, "url": url,
                                       "name": item.get("name", pid),
                                       "strategy": "MSC-API"})
    except Exception:
        pass

    # Strategy 2: ArcGIS FIRMette MapServer
    if not candidates:
        try:
            r = _MSC_SESSION.get(
                f"{FEMA_MSC_ARCGIS}/FIRMette_Download/MapServer/0/query",
                params={"where": f"FIPS='{fips}'",
                        "outFields": "ProductID,DownloadURL,EffectiveDate",
                        "f": "json"},
                timeout=30)
            if r.ok:
                for feat in r.json().get("features", []):
                    attrs = feat.get("attributes", {})
                    pid = attrs.get("ProductID", "")
                    url = attrs.get("DownloadURL",
                                    f"{FEMA_MSC_DOWNLOAD}?productID={pid}")
                    if pid:
                        candidates.append({"productID": pid, "url": url,
                                           "name": pid, "strategy": "ArcGIS"})
        except Exception:
            pass

    # Strategy 3: constructed product IDs from known naming convention
    for suffix in ["CV000A", "CV001A", "CV000B", "C0001A"]:
        pid = f"{fips}{suffix}"
        candidates.append({"productID": pid,
                            "url": f"{FEMA_MSC_DOWNLOAD}?productID={pid}",
                            "name": f"Constructed ({pid})",
                            "strategy": "constructed"})

    return candidates


def download_fis_pdf(url: str, out_path: Path) -> tuple[bool, str]:
    """Download and validate one FIS PDF. Returns (success, message)."""
    try:
        r = _MSC_SESSION.get(url, stream=True, timeout=180)
        if r.status_code == 404:
            return False, "HTTP 404"
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}"
        if "html" in r.headers.get("Content-Type", "").lower():
            return False, "server returned HTML (product may not exist)"

        out_path.parent.mkdir(parents=True, exist_ok=True)
        downloaded = 0
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(65536):
                f.write(chunk)
                downloaded += len(chunk)

        if out_path.stat().st_size < 5000:
            out_path.unlink(missing_ok=True)
            return False, "file too small to be a valid PDF"
        if out_path.read_bytes()[:5] != b"%PDF-":
            out_path.unlink(missing_ok=True)
            return False, "not a valid PDF"

        return True, f"{downloaded:,} bytes"
    except Exception as e:
        return False, str(e)


def download_fis_county(county: dict, out_dir: Path,
                         log: logging.Logger) -> dict:
    fips5       = county["fips5"]
    county_name = county["county_name"]
    state       = county["state_abbrev"]
    fname       = f"FIS_{county_name}_{state}_{fips5}.pdf"
    out_path    = out_dir / fname

    log.info(f"  FIS PDF - {county_name}, {state} ({fips5})")

    candidates = search_fema_products(fips5)
    for cand in candidates:
        ok, msg = download_fis_pdf(cand["url"], out_path)
        if ok:
            size_mb = out_path.stat().st_size / 1_048_576
            log.info(f"    OK  [{cand['strategy']}]  {size_mb:.1f} MB  -> {fname}")
            return {"fips": fips5, "county": county_name, "state": state,
                    "file": str(out_path), "size_mb": round(size_mb, 1),
                    "product_id": cand["productID"], "strategy": cand["strategy"],
                    "status": "ok"}
        log.debug(f"    {cand['strategy']} / {cand['productID']}: {msg}")

    log.warning(f"    FIS not found for {county_name} ({fips5}) after "
                f"{len(candidates)} attempts")
    return {"fips": fips5, "county": county_name, "state": state,
            "file": "", "size_mb": 0, "product_id": "", "strategy": "",
            "status": "not found"}


# ═══════════════════════════════════════════════════════════════════════════
# Summary Report
# ═══════════════════════════════════════════════════════════════════════════

_H_FILL = PatternFill("solid", fgColor="1F4E79")
_H_FONT = Font(color="FFFFFF", bold=True, size=10)
_A_FILL = PatternFill("solid", fgColor="DCE6F1")
_BORDER = Border(left=Side("thin"), right=Side("thin"),
                 top=Side("thin"),  bottom=Side("thin"))


def write_summary(results_of: list[dict], results_nfhl: list[dict],
                  geo_results: dict,
                  settings: dict, out_dir: Path, elapsed: float,
                  results_fis: list[dict] | None = None):
    wb = Workbook()
    ws = wb.active
    ws.title = "Download Summary"

    # Title
    ws["A1"] = "FEMA Download Summary"
    ws["A1"].font = Font(bold=True, size=14)
    fips_display = settings.get("FIPS5_LIST", settings.get("FIPS5", ""))
    ws["A2"] = (f"Run: {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  "
                f"County: {settings.get('County_Name','')}, {settings.get('STATE','')}  |  "
                f"FIPS: {fips_display}  |  Elapsed: {elapsed:.1f}s")
    ws["A2"].font = Font(italic=True, size=10)
    ws.append([])

    def _write_section(ws, title, rows, cols):
        ws.append([title])
        r = ws.max_row
        ws.cell(r, 1).font = Font(bold=True, size=12)
        ws.append(cols)
        hr = ws.max_row
        for ci, _ in enumerate(cols, 1):
            c = ws.cell(hr, ci)
            c.fill, c.font = _H_FILL, _H_FONT
            c.alignment = Alignment(horizontal="center", wrap_text=True)
            c.border = _BORDER
        for ri, row in enumerate(rows):
            ws.append([row.get(k, "") for k in cols])
            fill = _A_FILL if ri % 2 == 0 else PatternFill()
            for ci in range(1, len(cols) + 1):
                c = ws.cell(ws.max_row, ci)
                c.fill, c.border = fill, _BORDER
                c.alignment = Alignment(horizontal="left")
        for ci in range(1, len(cols) + 1):
            ws.column_dimensions[ws.cell(1, ci).column_letter].width = 22
        ws.append([])

    _write_section(ws, "OpenFEMA Downloads", results_of,
                   ["dataset", "records", "columns", "file", "status"])
    _write_section(ws, "NFHL Layer Downloads", results_nfhl,
                   ["layer_id", "layer", "features", "file", "status"])
    if results_fis:
        _write_section(ws, "FIS PDF Downloads", results_fis,
                       ["fips", "county", "state", "product_id",
                        "size_mb", "strategy", "file", "status"])

    # Geodatabase outputs
    ws.append(["Geodatabase Outputs"])
    ws.cell(ws.max_row, 1).font = Font(bold=True, size=12)
    for label, path in [("ESRI File GDB (.gdb)", geo_results.get("gdb")),
                        ("GeoPackage  (.gpkg)",  geo_results.get("gpkg"))]:
        val = str(path) if path else "not created"
        ws.append([label, val])
        ws.cell(ws.max_row, 1).font = Font(bold=True, size=9)
    ws.append([])

    # Settings recap
    ws2 = wb.create_sheet("Settings Used")
    ws2.append(["Parameter", "Value"])
    for k, v in settings.items():
        ws2.append([k, str(v) if not isinstance(v, (str, int, float, bool, type(None))) else v])

    path = out_dir / "fema_download_summary.xlsx"
    wb.save(path)
    return path


# ═══════════════════════════════════════════════════════════════════════════
# Geodatabase / GeoPackage Builder
# ═══════════════════════════════════════════════════════════════════════════

try:
    import geopandas as gpd
    _GPKG_AVAILABLE = True
except ImportError:
    _GPKG_AVAILABLE = False

# Drivers supported by fiona/GDAL for spatial output
_GDB_DRIVER  = "OpenFileGDB"   # ESRI File Geodatabase (open spec) — writable in GDAL 3.6+
_GPKG_DRIVER = "GPKG"          # OGC GeoPackage — single-file multi-layer


def _safe_layer_name(name: str) -> str:
    """Sanitise a string to a valid GDB/GPKG layer name."""
    s = re.sub(r"[^\w]", "_", name)
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:60] or "layer"


def build_geodatabases(out_dir: Path, settings: dict,
                       log: logging.Logger) -> dict[str, Path | None]:
    """
    Scan *out_dir* for GeoJSON files produced in this run and write them
    into both an ESRI File Geodatabase (.gdb) and a GeoPackage (.gpkg).

    CRS is taken from Output_EPSG in settings (default 4326).
    Returns {'gdb': Path | None, 'gpkg': Path | None}.
    """
    if not _GPKG_AVAILABLE:
        log.warning("geopandas not installed — skipping geodatabase export")
        return {"gdb": None, "gpkg": None}

    import fiona

    geojson_files = sorted(out_dir.glob("*.geojson"))
    if not geojson_files:
        log.info("No GeoJSON files found — skipping geodatabase export")
        return {"gdb": None, "gpkg": None}

    # Target CRS from settings
    raw_epsg = settings.get("Output_EPSG", "4326").strip()
    try:
        target_epsg = int(raw_epsg) if raw_epsg else 4326
    except ValueError:
        log.warning(f"Invalid Output_EPSG '{raw_epsg}' — defaulting to 4326")
        target_epsg = 4326
    target_crs = f"EPSG:{target_epsg}"

    county = re.sub(r"\W+", "_", settings.get("County_Name", "County")).strip("_")
    state  = settings.get("STATE", "XX")
    # For multi-county bbox, join all FIPS codes with hyphens
    fips   = re.sub(r"\W+", "-", settings.get("FIPS5_LIST",
                                               settings.get("FIPS5", "00000")))
    stem   = f"FEMA_NFHL_{county}_{state}_{fips}_EPSG{target_epsg}"

    gdb_path  = out_dir / f"{stem}.gdb"
    gpkg_path = out_dir / f"{stem}.gpkg"

    # Check which drivers are actually writable
    avail = fiona.supported_drivers
    can_gdb  = "OpenFileGDB" in avail and "w" in avail["OpenFileGDB"].lower()
    can_gpkg = "GPKG"        in avail and "w" in avail["GPKG"].lower()

    if not can_gdb and not can_gpkg:
        log.warning("No writable spatial drivers found — skipping geodatabase export")
        return {"gdb": None, "gpkg": None}

    log.info(f"\nBuilding geodatabases from {len(geojson_files)} GeoJSON file(s)  "
             f"[output CRS: {target_crs}]...")

    # Remove stale outputs so we start fresh
    import shutil
    if gdb_path.exists():
        shutil.rmtree(gdb_path)
    if gpkg_path.exists():
        gpkg_path.unlink()

    results = {"gdb": None, "gpkg": None}
    layers_written = []

    for gj_path in geojson_files:
        layer_name = _safe_layer_name(gj_path.stem)
        log.info(f"  Reading {gj_path.name} ...")

        try:
            gdf = gpd.read_file(gj_path)
        except Exception as e:
            log.warning(f"    Could not read {gj_path.name}: {e}")
            continue

        if gdf.empty:
            log.warning(f"    {gj_path.name} is empty — skipping")
            continue

        # Source is always WGS84 (outSR=4326 from download)
        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326")

        # Reproject if target differs from source
        src_epsg = gdf.crs.to_epsg()
        if src_epsg != target_epsg:
            log.info(f"    Reprojecting EPSG:{src_epsg} -> {target_crs} ...")
            gdf = gdf.to_crs(target_crs)

        n_feat = len(gdf)
        n_cols = len(gdf.columns)

        # ── ESRI File Geodatabase ──────────────────────────────────────
        if can_gdb:
            try:
                gdf.to_file(str(gdb_path), layer=layer_name,
                            driver=_GDB_DRIVER)
                log.info(f"    GDB  -> {layer_name}  ({n_feat:,} features, "
                         f"{n_cols} fields)")
                results["gdb"] = gdb_path
            except Exception as e:
                log.warning(f"    GDB write failed for {layer_name}: {e}")

        # ── GeoPackage ────────────────────────────────────────────────
        if can_gpkg:
            try:
                # 'append' mode so we accumulate layers in one .gpkg
                mode = "a" if gpkg_path.exists() else "w"
                gdf.to_file(str(gpkg_path), layer=layer_name,
                            driver=_GPKG_DRIVER, mode=mode)
                log.info(f"    GPKG -> {layer_name}  ({n_feat:,} features, "
                         f"{n_cols} fields)")
                results["gpkg"] = gpkg_path
            except Exception as e:
                log.warning(f"    GPKG write failed for {layer_name}: {e}")

        layers_written.append({"layer": layer_name, "source": gj_path.name,
                                "features": n_feat, "fields": n_cols})

    # ── Log layer inventory ────────────────────────────────────────────
    if layers_written:
        log.info(f"\n  Geodatabase layers written: {len(layers_written)}")
        for lyr in layers_written:
            log.info(f"    {lyr['layer']:<35} {lyr['features']:>8,} features  "
                     f"({lyr['source']})")
        if results["gdb"]:
            log.info(f"  GDB  : {results['gdb']}")
        if results["gpkg"]:
            log.info(f"  GPKG : {results['gpkg']}")
    else:
        log.warning("  No layers were written to geodatabases")

    return results


# ═══════════════════════════════════════════════════════════════════════════
# List Helpers (--list-nfhl / --list-openfema)
# ═══════════════════════════════════════════════════════════════════════════

def list_nfhl_layers():
    print("\nNFHL Layer Catalogue")
    print("=" * 55)
    for lid, name in sorted(NFHL_LAYERS.items()):
        print(f"  {lid:3d}  {name}")
    print()


def list_openfema_datasets():
    print("\nOpenFEMA Datasets")
    print("=" * 70)
    for name, (ver, desc) in sorted(OPENFEMA_DATASETS.items()):
        print(f"  {name}  ({ver})")
        print(f"       {desc}")
    print()


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def run(control_path: Path):
    t0 = time.time()

    wb = load_workbook(control_path, data_only=True)
    settings = load_settings(wb)
    of_rows  = load_openfema_rows(wb)
    nh_rows  = load_nfhl_rows(wb)

    out_dir = Path(apply_template(settings["Output_Dir"], settings))
    log = setup_logging(out_dir, settings.get("Log_Level", "INFO"))

    # Apply SSL setting globally to the session
    ssl_verify = settings.get("SSL_Verify", "FALSE").upper() not in ("FALSE", "NO", "0")
    _SESSION.verify = ssl_verify
    if not ssl_verify:
        log.info("SSL verification disabled (SSL_Verify=FALSE in Settings)")

    # Resolve county FIPS / template variables (TIGERweb lookup or manual FIPS)
    resolve_counties(settings, log)

    log.info("=" * 60)
    log.info("FEMA Data Downloader")
    log.info(f"Control file : {control_path}")
    if "_bbox" in settings:
        w, s, e, n = settings["_bbox"]
        log.info(f"Bbox         : W={w}  S={s}  E={e}  N={n}")
    log.info(f"County/ies   : {settings['County_Name']}, {settings['STATE']}  "
             f"(FIPS {settings['FIPS5_LIST']})")
    log.info(f"Output dir   : {out_dir}")
    log.info("=" * 60)

    # Lock to keep multi-line per-dataset log blocks from interleaving
    log_lock = threading.Lock()

    # ── OpenFEMA (parallel) ───────────────────────────────────────────────
    of_enabled = [r for r in of_rows if is_enabled(r)]
    log.info(f"\nOpenFEMA: {len(of_enabled)} dataset(s) enabled")

    def _of_worker(idx, row):
        try:
            res = download_openfema(row, settings, out_dir, log)
        except Exception as e:
            with log_lock:
                log.error(f"  FAILED ({row.get('Dataset_Name','?')}): {e}")
            res = {"dataset": row["Dataset_Name"], "records": 0,
                   "file": "", "status": f"error: {e}"}
        with log_lock:
            log.info(f"[{idx}/{len(of_enabled)}] done: {row['Dataset_Name']}")
        return res

    results_of = []
    if of_enabled:
        with ThreadPoolExecutor(max_workers=4) as ex:
            futures = [ex.submit(_of_worker, i, r)
                       for i, r in enumerate(of_enabled, 1)]
            for fut in as_completed(futures):
                results_of.append(fut.result())

    # ── NFHL (parallel) ───────────────────────────────────────────────────
    nh_enabled = [r for r in nh_rows if is_enabled(r)]
    log.info(f"\nNFHL: {len(nh_enabled)} layer(s) enabled")

    def _nfhl_worker(idx, row):
        lid = row.get("Layer_ID", "?")
        lname = row.get("Layer_Name") or NFHL_LAYERS.get(int(lid), f"Layer_{lid}")
        try:
            res = download_nfhl_layer(row, settings, out_dir, log)
        except Exception as e:
            with log_lock:
                log.error(f"  FAILED (Layer {lid} {lname}): {e}")
            res = {"layer": lname, "layer_id": lid, "features": 0,
                   "file": "", "status": f"error: {e}"}
        with log_lock:
            log.info(f"[{idx}/{len(nh_enabled)}] done: Layer {lid}: {lname}")
        return res

    results_nfhl = []
    if nh_enabled:
        with ThreadPoolExecutor(max_workers=4) as ex:
            futures = [ex.submit(_nfhl_worker, i, r)
                       for i, r in enumerate(nh_enabled, 1)]
            for fut in as_completed(futures):
                results_nfhl.append(fut.result())

    # ── FIS PDFs ──────────────────────────────────────────────────────────
    results_fis = []
    if settings.get("Download_FIS", "FALSE").upper() not in ("FALSE", "NO", "0"):
        counties = settings.get("_counties", [])
        log.info(f"\nFIS PDFs: {len(counties)} county/counties")
        for county in counties:
            try:
                res = download_fis_county(county, out_dir, log)
            except Exception as e:
                log.error(f"  FIS FAILED ({county.get('county_name','?')}): {e}")
                res = {"fips": county.get("fips5", ""), "county": county.get("county_name", ""),
                       "state": county.get("state_abbrev", ""), "file": "", "size_mb": 0,
                       "product_id": "", "strategy": "", "status": f"error: {e}"}
            results_fis.append(res)

    # ── Geodatabases ──────────────────────────────────────────────────────
    build_geo = settings.get("Build_Geodatabase", "TRUE").upper() not in ("FALSE", "NO", "0")
    geo_results = {"gdb": None, "gpkg": None}
    if build_geo:
        try:
            geo_results = build_geodatabases(out_dir, settings, log)
        except Exception as e:
            log.error(f"Geodatabase build error: {e}")

    # ── Summary ───────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    summary_path = write_summary(results_of, results_nfhl, geo_results,
                                 settings, out_dir, elapsed, results_fis)

    log.info("\n" + "=" * 60)
    log.info("Download complete")
    log.info(f"  OpenFEMA : {sum(1 for r in results_of  if r['status']=='ok')}/"
             f"{len(results_of)} ok")
    log.info(f"  NFHL     : {sum(1 for r in results_nfhl if r['status']=='ok')}/"
             f"{len(results_nfhl)} ok")
    if results_fis:
        log.info(f"  FIS PDFs : {sum(1 for r in results_fis if r['status']=='ok')}/"
                 f"{len(results_fis)} ok")
    if geo_results["gdb"]:
        log.info(f"  GDB      : {geo_results['gdb']}")
    if geo_results["gpkg"]:
        log.info(f"  GPKG     : {geo_results['gpkg']}")
    log.info(f"  Elapsed  : {elapsed:.1f}s")
    log.info(f"  Summary  : {summary_path}")
    log.info("=" * 60)

    return results_of, results_nfhl


def main():
    parser = argparse.ArgumentParser(
        description="Download FEMA OpenFEMA and NFHL data from a control file.")
    parser.add_argument("control_file", nargs="?",
                        default="fema_download_control.xlsx",
                        help="Path to control file (default: fema_download_control.xlsx)")
    parser.add_argument("--list-nfhl",     action="store_true",
                        help="Print all available NFHL layer IDs and names, then exit")
    parser.add_argument("--list-openfema", action="store_true",
                        help="Print all OpenFEMA dataset names, then exit")
    args = parser.parse_args()

    if args.list_nfhl:
        list_nfhl_layers()
        return
    if args.list_openfema:
        list_openfema_datasets()
        return

    ctrl = Path(args.control_file)
    if not ctrl.exists():
        print(f"Control file not found: {ctrl}")
        print("Run  make_control_file.py  to generate a template, or specify a path.")
        sys.exit(1)

    run(ctrl)


if __name__ == "__main__":
    main()
