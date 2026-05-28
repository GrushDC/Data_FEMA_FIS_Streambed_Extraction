import pandas as pd
from pathlib import Path

# --- Config ---
PROFILE_DIR  = r'D:\Claude\00_Data\Data_FEMA_Data_Download\fema_output\streambed_profiles'
FLOODWAY_CSV = r'D:\Claude\00_Data\Data_FEMA_Data_Download\fema_output\floodway_data.csv'
OUT_CSV      = r'D:\Claude\00_Data\Data_FEMA_Data_Download\fema_output\profile_validation.csv'

STATION_BUFFER = 500  # ft — station match tolerance
WARN_MARGIN    = 20   # ft — margin below which status=WARN

# --- 1. Load floodway data (individual XS rows) ---
fw = pd.read_csv(FLOODWAY_CSV)
print(f"Loaded {len(fw)} floodway XS rows, {fw['stream_name'].nunique()} streams")

# Stream-level summary for station-range matching
stream_summary = fw.groupby('stream_name').agg(
    dist_min=('distance_ft', 'min'),
    dist_max=('distance_ft', 'max'),
    wse_min=('regulatory_wse_ft', 'min'),
    wse_max=('regulatory_wse_ft', 'max'),
).reset_index()

# --- 2. Load profile CSVs (CV003A and CV004A only) ---
profile_dir = Path(PROFILE_DIR)
csv_files = sorted(
    f for f in profile_dir.glob('*_streambed.csv')
    if 'CV003A' in f.name or 'CV004A' in f.name
)
print(f"Found {len(csv_files)} profile CSVs\n")

# --- 3 & 4. Match and validate each profile ---
results = []

for csv_path in csv_files:
    try:
        df = pd.read_csv(csv_path)
        sta = df['station_ft'].dropna()
        elv = df['elevation_ft'].dropna()
        if sta.empty or elv.empty:
            results.append({
                'page_file': csv_path.name, 'stream_name': 'NO_DATA',
                'page_sta_min': None, 'page_sta_max': None,
                'page_elv_min': None, 'page_elv_max': None,
                'local_wse_min': None, 'margin_ft': None, 'status': 'UNMATCHED'
            })
            continue

        sta_min, sta_max = sta.min(), sta.max()
        elv_min, elv_max = elv.min(), elv.max()
        elv_median = elv.median()

        # Candidate streams: station overlap with buffer
        cands = stream_summary[
            (stream_summary['dist_min'] <= sta_max + STATION_BUFFER) &
            (stream_summary['dist_max'] >= sta_min - STATION_BUFFER)
        ].copy()

        if cands.empty:
            results.append({
                'page_file': csv_path.name, 'stream_name': 'UNMATCHED',
                'page_sta_min': sta_min, 'page_sta_max': sta_max,
                'page_elv_min': elv_min, 'page_elv_max': elv_max,
                'local_wse_min': None, 'margin_ft': None, 'status': 'UNMATCHED'
            })
            continue

        # Pick stream where median elevation is furthest below global wse_min
        # (best plausibility match for multi-stream pages)
        cands = cands.copy()
        cands['elv_margin'] = cands['wse_min'] - elv_median
        best = cands.loc[cands['elv_margin'].idxmax()]
        stream_name = best['stream_name']

        # --- KEY FIX: use station-localized WSE ---
        # Find floodway XS for this stream within the profile's station range
        local_xs = fw[
            (fw['stream_name'] == stream_name) &
            (fw['distance_ft'] >= sta_min - STATION_BUFFER) &
            (fw['distance_ft'] <= sta_max + STATION_BUFFER)
        ]
        if local_xs.empty:
            # Fall back to nearest XS outside the range
            stream_xs = fw[fw['stream_name'] == stream_name].copy()
            stream_xs['dist_gap'] = stream_xs['distance_ft'].apply(
                lambda d: max(sta_min - d, d - sta_max, 0))
            local_xs = stream_xs.nsmallest(3, 'dist_gap')

        local_wse_min = local_xs['regulatory_wse_ft'].min()
        margin_ft = local_wse_min - elv_max  # positive = streambed below flood

        if margin_ft > WARN_MARGIN:
            status = 'PASS'
        elif margin_ft > 0:
            status = 'WARN'
        else:
            status = 'FAIL'

        results.append({
            'page_file': csv_path.name, 'stream_name': stream_name,
            'page_sta_min': sta_min, 'page_sta_max': sta_max,
            'page_elv_min': elv_min, 'page_elv_max': elv_max,
            'local_wse_min': local_wse_min, 'margin_ft': margin_ft,
            'status': status
        })

    except Exception as e:
        results.append({
            'page_file': csv_path.name, 'stream_name': f'ERROR: {e}',
            'page_sta_min': None, 'page_sta_max': None,
            'page_elv_min': None, 'page_elv_max': None,
            'local_wse_min': None, 'margin_ft': None, 'status': 'FAIL'
        })

# --- 5a. Write output CSV ---
out_df = pd.DataFrame(results, columns=[
    'page_file', 'stream_name', 'page_sta_min', 'page_sta_max',
    'page_elv_min', 'page_elv_max', 'local_wse_min', 'margin_ft', 'status'
])
out_df.to_csv(OUT_CSV, index=False, float_format='%.2f')
print(f"Wrote {len(out_df)} rows to {OUT_CSV}\n")

# --- 5b. Summary ---
counts = out_df['status'].value_counts()
print("=== VALIDATION SUMMARY ===")
for s in ['PASS', 'WARN', 'FAIL', 'UNMATCHED']:
    print(f"  {s}: {counts.get(s, 0)}")

fails = out_df[out_df['status'] == 'FAIL']
if not fails.empty:
    print("\n--- FAIL pages ---")
    for _, r in fails.iterrows():
        print(f"  {r['page_file']}  stream={r['stream_name']}  "
              f"sta={r['page_sta_min']:.0f}-{r['page_sta_max']:.0f}  "
              f"elv_max={r['page_elv_max']:.1f}  local_wse={r['local_wse_min']:.1f}  "
              f"margin={r['margin_ft']:.1f} ft")

warns = out_df[out_df['status'] == 'WARN']
if not warns.empty:
    print("\n--- WARN pages (0 < margin <= 20 ft) ---")
    for _, r in warns.iterrows():
        print(f"  {r['page_file']}  stream={r['stream_name']}  "
              f"sta={r['page_sta_min']:.0f}-{r['page_sta_max']:.0f}  "
              f"elv_max={r['page_elv_max']:.1f}  local_wse={r['local_wse_min']:.1f}  "
              f"margin={r['margin_ft']:.1f} ft")

unmatched = out_df[out_df['status'] == 'UNMATCHED']
if not unmatched.empty:
    print("\n--- UNMATCHED pages ---")
    for _, r in unmatched.iterrows():
        print(f"  {r['page_file']}  sta=[{r['page_sta_min']:.0f}, {r['page_sta_max']:.0f}]  "
              f"elv={r['page_elv_min']:.1f}-{r['page_elv_max']:.1f} ft")
