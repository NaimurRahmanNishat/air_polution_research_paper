# src/1_download_data.py
import calendar
import re
import time
import xml.etree.ElementTree as ET
from urllib.parse import quote
from urllib.request import urlopen, urlretrieve
import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from common import SATPM_DIR, BOUNDARY_DIR, WEATHER_DIR, START_YEAR, END_YEAR

SATPM_BASE = "https://satpmdata.s3.us-east-1.amazonaws.com/"
CANDIDATE_PREFIXES = [
    "V6GL03/CNNPM25c0p10/Monthly/AS/",
    "V6GL03/CNNPM25/Monthly/AS/",
]

ADM2_FILE = BOUNDARY_DIR / "geoBoundaries-BGD-ADM2.geojson"
ADM3_FILE = BOUNDARY_DIR / "geoBoundaries-BGD-ADM3.geojson"

NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/monthly/point"
NASA_PARAMS = "T2M,RH2M,PRECTOTCORR,WS10M,ALLSKY_SFC_SW_DWN,PS"


def list_s3_nc_keys(prefix: str) -> list[str]:
    keys = []
    token = None
    while True:
        url = f"{SATPM_BASE}?list-type=2&prefix={quote(prefix)}"
        if token:
            url += f"&continuation-token={quote(token)}"
        with urlopen(url, timeout=120) as resp:
            tree = ET.parse(resp)
        for elem in tree.iter():
            if elem.tag.endswith("Key") and elem.text and elem.text.endswith(".nc"):
                keys.append(elem.text)
        is_trunc = any(e.tag.endswith("IsTruncated") and e.text == "true" for e in tree.iter())
        next_tok = next((e.text for e in tree.iter() if e.tag.endswith("NextContinuationToken") and e.text), None)
        if is_trunc and next_tok:
            token = next_tok
        else:
            break
    return keys


def download_satpm_1998_2024():
    print("\n[1/3] Checking SatPM2.5 V6GL03 (1998-2024)...")
    existing = [f for f in SATPM_DIR.glob("*.nc") if f.stat().st_size > 1000]
    if len(existing) >= 324:
        print(f"  -> All {len(existing)} SatPM .nc files already downloaded. Skipping!")
        return

    keys = []
    used_prefix = None
    for prefix in CANDIDATE_PREFIXES:
        found = list_s3_nc_keys(prefix)
        if found:
            keys, used_prefix = found, prefix
            break

    wanted = sorted({
        k for k in keys
        if (m := re.search(r"(\d{6})-\d{6}", k)) and START_YEAR <= int(m.group(1)[:4]) <= END_YEAR
    })
    print(f"  -> Using {used_prefix} | Files: {len(wanted)}")
    for i, key in enumerate(wanted, 1):
        target = SATPM_DIR / key.split("/")[-1]
        if target.exists() and target.stat().st_size > 1000:
            continue
        part = target.with_suffix(".part")
        urlretrieve(SATPM_BASE + quote(key), part)
        part.rename(target)
        print(f"     {i}/{len(wanted)}  {target.name}")


def download_geoboundaries():
    print("\n[2/3] Checking Bangladesh ADM2 & ADM3 Boundaries...")
    fallbacks = {
        "ADM2": "https://github.com/wmgeolab/geoBoundaries/raw/9469f09/releaseData/gbOpen/BGD/ADM2/geoBoundaries-BGD-ADM2.geojson",
        "ADM3": "https://github.com/wmgeolab/geoBoundaries/raw/9469f09/releaseData/gbOpen/BGD/ADM3/geoBoundaries-BGD-ADM3.geojson",
    }
    for level, out_path in [("ADM2", ADM2_FILE), ("ADM3", ADM3_FILE)]:
        if out_path.exists():
            print(f"  -> Already exists: {out_path.name}")
            continue
        try:
            dl_url = requests.get(f"https://www.geoboundaries.org/api/current/gbOpen/BGD/{level}/", timeout=60).json().get("gjDownloadURL", fallbacks[level])
        except Exception:
            dl_url = fallbacks[level]
        r = requests.get(dl_url, timeout=120)
        r.raise_for_status()
        out_path.write_bytes(r.content)
        print(f"  -> Downloaded: {out_path.name}")


def fetch_nasa_power_retry(lat: float, lon: float, max_retries: int = 5) -> dict:
    params = {
        "parameters": NASA_PARAMS,
        "community": "RE",
        "longitude": lon,
        "latitude": lat,
        "start": START_YEAR,
        "end": END_YEAR,
        "format": "JSON",
    }
    for att in range(1, max_retries + 1):
        try:
            r = requests.get(NASA_POWER_URL, params=params, timeout=60)
            if r.status_code == 200:
                return r.json()
            print(f"     [HTTP {r.status_code}] Retrying in {5 * att}s...")
            time.sleep(5 * att)
        except requests.RequestException as e:
            print(f"     [Network Error] {e} | Retrying in {5 * att}s...")
            time.sleep(5 * att)
    raise RuntimeError("NASA POWER API failed after retries.")


def download_monthly_weather_1998_2024():
    print("\n[3/3] Fetching Monthly Weather (1998-2024) for 64 Districts via NASA POWER...")
    out_pq = WEATHER_DIR / "weather_adm2_monthly_1998_2024.parquet"
    if out_pq.exists():
        print(f"  -> Already exists: {out_pq.name}")
        return

    cache_dir = WEATHER_DIR / "cache_nasa"
    cache_dir.mkdir(parents=True, exist_ok=True)

    gdf_adm2 = gpd.read_file(ADM2_FILE).to_crs("EPSG:4326")
    name_col = "shapeName" if "shapeName" in gdf_adm2.columns else gdf_adm2.columns[0]
    id_col = "shapeID" if "shapeID" in gdf_adm2.columns else None

    monthly_frames = []
    for idx, row in gdf_adm2.iterrows():
        dname = str(row[name_col])
        did = str(row[id_col]) if id_col else f"DIST_{idx:02d}"
        safe_name = re.sub(r"[^A-Za-z0-9_-]", "_", dname)
        cache_file = cache_dir / f"{idx:02d}_{safe_name}.csv"

        if cache_file.exists():
            monthly_frames.append(pd.read_csv(cache_file))
            continue

        c = row.geometry.centroid
        lat, lon = round(float(c.y), 4), round(float(c.x), 4)
        print(f"  [{idx+1:02d}/{len(gdf_adm2)}] Fetching {dname} ({lat}, {lon})...")

        data = fetch_nasa_power_retry(lat, lon)
        param_dict = data["properties"]["parameter"]

        ym_keys = sorted(
            k for k in param_dict["T2M"].keys()
            if len(k) == 6 and 1 <= int(k[4:6]) <= 12
        )

        rows = []
        for ym in ym_keys:
            yr, mo = int(ym[:4]), int(ym[4:6])
            days_in_mo = calendar.monthrange(yr, mo)[1]

            def clean_val(v):
                return np.nan if (v is None or v <= -900) else float(v)

            t2m = clean_val(param_dict["T2M"].get(ym))
            rh2m = clean_val(param_dict["RH2M"].get(ym))
            prec_day = clean_val(param_dict["PRECTOTCORR"].get(ym))
            ws10m = clean_val(param_dict["WS10M"].get(ym))
            sw_kwh = clean_val(param_dict["ALLSKY_SFC_SW_DWN"].get(ym))
            ps_kpa = clean_val(param_dict["PS"].get(ym))

            rows.append({
                "year": yr,
                "month": mo,
                "temp_mean_C": round(t2m, 3) if not np.isnan(t2m) else np.nan,
                "rh_mean_pct": round(rh2m, 3) if not np.isnan(rh2m) else np.nan,
                "precip_total_mm": round(prec_day * days_in_mo, 3) if not np.isnan(prec_day) else np.nan,
                "wind_speed_ms": round(ws10m, 3) if not np.isnan(ws10m) else np.nan,
                "solar_rad_MJm2": round(sw_kwh * 3.6, 3) if not np.isnan(sw_kwh) else np.nan,
                "pressure_msl_hPa": round(ps_kpa * 10.0, 3) if not np.isnan(ps_kpa) else np.nan,
                "district_name": dname,
                "district_id": did,
            })

        df_m = pd.DataFrame(rows)
        df_m.to_csv(cache_file, index=False)
        monthly_frames.append(df_m)
        time.sleep(0.25)

    df_all = pd.concat(monthly_frames, ignore_index=True)
    df_all.to_parquet(out_pq, index=False)
    print(f"  -> Saved NASA POWER monthly weather ({len(df_all):,} rows): {out_pq.name}")


if __name__ == "__main__":
    download_satpm_1998_2024()
    download_geoboundaries()
    download_monthly_weather_1998_2024()
    print("\n[DONE] Step 1 completed successfully!")
