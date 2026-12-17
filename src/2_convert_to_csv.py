# src/2_convert_to_csv.py
import re
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
from shapely.geometry import box
from common import (
    SATPM_DIR, BOUNDARY_DIR, WEATHER_DIR, PROCESSED_DIR,
    TRAIN_START_YEAR, TRAIN_END_YEAR, VAL_YEAR, TEST_YEAR, assign_bd_season
)


def extract_zonal_satpm(gdf_polygons: gpd.GeoDataFrame, name_col: str, id_col: str,
                        lats: np.ndarray, lons: np.ndarray, nc_files: list,
                        lat_col: str, lon_col: str, var_name: str, label: str) -> pd.DataFrame:
    dlat = float(np.abs(np.diff(lats)).mean())
    dlon = float(np.abs(np.diff(lons)).mean())

    grid_rows = []
    for i, la in enumerate(lats):
        for j, lo in enumerate(lons):
            grid_rows.append({
                "i": i, "j": j, "lat": float(la), "lon": float(lo),
                "geometry": box(lo - dlon / 2, la - dlat / 2, lo + dlon / 2, la + dlat / 2),
            })
    grid_gdf = gpd.GeoDataFrame(grid_rows, crs="EPSG:4326")

    masks = []
    for idx, row in gdf_polygons.iterrows():
        hits = grid_gdf[grid_gdf.intersects(row.geometry)]
        if len(hits) == 0:
            c = row.geometry.centroid
            dist2 = (grid_gdf["lat"] - c.y) ** 2 + (grid_gdf["lon"] - c.x) ** 2
            hits = grid_gdf.iloc[[dist2.idxmin()]]
        masks.append({
            "unit_name": row[name_col],
            "unit_id": row[id_col] if id_col else f"{label}_{idx:03d}",
            "lat": round(row.geometry.centroid.y, 5),
            "lon": round(row.geometry.centroid.x, 5),
            "ij": (hits["i"].values, hits["j"].values),
        })

    records, corrupted = [], []
    for f_idx, fpath in enumerate(nc_files, 1):
        m = re.search(r"(\d{6})-\d{6}", fpath.name)
        ym = m.group(1) if m else "000000"
        year, month = int(ym[:4]), int(ym[4:6])

        try:
            with xr.open_dataset(fpath) as ds:
                arr = ds.sortby([lat_col, lon_col])[var_name].sel(
                    {lat_col: slice(20.4, 26.9), lon_col: slice(87.9, 92.8)}
                ).values
                if arr.ndim == 3:
                    arr = arr[0]
        except Exception as e:
            corrupted.append((fpath.name, str(e)))
            continue

        for u in masks:
            vals = arr[u["ij"][0], u["ij"][1]]
            vals = vals[~np.isnan(vals)]
            records.append({
                "unit_id": u["unit_id"],
                "unit_name": u["unit_name"],
                "lat": u["lat"],
                "lon": u["lon"],
                "year": year,
                "month": month,
                "year_month": f"{year:04d}-{month:02d}",
                "pm25": round(float(np.mean(vals)), 3) if len(vals) else np.nan,
            })

        if f_idx % 36 == 0 or f_idx == len(nc_files):
            print(f"  -> [{label}] Processed {f_idx}/{len(nc_files)} files...")

    if corrupted:
        print(f"  -> WARNING [{label}]: {len(corrupted)} corrupted files: {corrupted}")

    return pd.DataFrame(records)


def assign_split(year: int) -> str:
    if TRAIN_START_YEAR <= year <= TRAIN_END_YEAR:
        return "train"
    if year == VAL_YEAR:
        return "val"
    if year == TEST_YEAR:
        return "test"
    return "unused"


def main():
    print("=== STEP 2: CONVERT SATPM V6GL03 (.nc) -> DISTRICTS & UPAZILAS CSV ===")
    nc_files = sorted(SATPM_DIR.glob("*.nc"))
    if not nc_files:
        raise FileNotFoundError(f"No .nc files found in {SATPM_DIR}")
    print(f"Found {len(nc_files)} NetCDF files.")

    gdf_adm2 = gpd.read_file(BOUNDARY_DIR / "geoBoundaries-BGD-ADM2.geojson").to_crs("EPSG:4326")
    gdf_adm3 = gpd.read_file(BOUNDARY_DIR / "geoBoundaries-BGD-ADM3.geojson").to_crs("EPSG:4326")

    with xr.open_dataset(nc_files[0]) as ds0:
        var_name = list(ds0.data_vars)[0]
        coords = list(ds0.coords)
        lat_col = "lat" if "lat" in coords else [c for c in coords if "lat" in c.lower()][0]
        lon_col = "lon" if "lon" in coords else [c for c in coords if "lon" in c.lower()][0]
        sub0 = ds0.sortby([lat_col, lon_col]).sel({lat_col: slice(20.4, 26.9), lon_col: slice(87.9, 92.8)})
        lats, lons = sub0[lat_col].values, sub0[lon_col].values

    print(f"Detected variable='{var_name}' | BD crop={len(lats)}x{len(lons)} grid")

    d_name_col = "shapeName" if "shapeName" in gdf_adm2.columns else gdf_adm2.columns[0]
    d_id_col = "shapeID" if "shapeID" in gdf_adm2.columns else None
    df_dist = extract_zonal_satpm(gdf_adm2, d_name_col, d_id_col, lats, lons, nc_files, lat_col, lon_col, var_name, "ADM2_DIST")

    u_name_col = "shapeName" if "shapeName" in gdf_adm3.columns else gdf_adm3.columns[0]
    u_id_col = "shapeID" if "shapeID" in gdf_adm3.columns else None
    df_upz = extract_zonal_satpm(gdf_adm3, u_name_col, u_id_col, lats, lons, nc_files, lat_col, lon_col, var_name, "ADM3_UPZ")

    upz_unique = df_upz[["unit_id", "lat", "lon"]].drop_duplicates("unit_id")
    upz_pts = gpd.GeoDataFrame(
        {"unit_id": upz_unique["unit_id"]},
        geometry=gpd.points_from_xy(upz_unique["lon"], upz_unique["lat"]),
        crs="EPSG:4326"
    )
    adm2_lookup = gdf_adm2[[d_name_col, "geometry"]].rename(columns={d_name_col: "district_name"})

    joined = gpd.sjoin(upz_pts, adm2_lookup, how="left", predicate="within").drop(columns=["index_right"])
    joined = joined.drop_duplicates("unit_id").reset_index(drop=True)

    if joined["district_name"].isna().any():
        miss_uids = set(joined.loc[joined["district_name"].isna(), "unit_id"])
        nearest = (
            gpd.sjoin_nearest(
                upz_pts[upz_pts["unit_id"].isin(miss_uids)].to_crs("EPSG:32646"),
                adm2_lookup.to_crs("EPSG:32646"),
                how="left",
            )
            .drop(columns=["index_right"])
            .drop_duplicates("unit_id")
        )
        uid_to_dist = dict(zip(nearest["unit_id"], nearest["district_name"]))
        joined.loc[joined["district_name"].isna(), "district_name"] = (
            joined.loc[joined["district_name"].isna(), "unit_id"].map(uid_to_dist)
        )

    w_df = pd.read_parquet(WEATHER_DIR / "weather_adm2_monthly_1998_2024.parquet")

    df_dist = df_dist.merge(
        w_df.drop(columns=["district_id"]),
        left_on=["unit_name", "year", "month"],
        right_on=["district_name", "year", "month"],
        how="left"
    ).drop(columns=["district_name"])
    df_dist["season"] = df_dist["month"].map(assign_bd_season)
    df_dist["split"] = df_dist["year"].map(assign_split)
    df_dist = df_dist.sort_values(["unit_name", "year", "month"]).reset_index(drop=True)
    out_dist_csv = PROCESSED_DIR / "satpm_districts_monthly_1998_2024.csv"
    df_dist.to_csv(out_dist_csv, index=False)

    df_upz = df_upz.merge(joined[["unit_id", "district_name"]], on="unit_id", how="left")
    df_upz = df_upz.merge(
        w_df.drop(columns=["district_id"]),
        on=["district_name", "year", "month"],
        how="left"
    )
    df_upz["season"] = df_upz["month"].map(assign_bd_season)
    df_upz["split"] = df_upz["year"].map(assign_split)
    df_upz = df_upz.sort_values(["unit_name", "year", "month"]).reset_index(drop=True)
    out_upz_csv = PROCESSED_DIR / "satpm_upazilas_monthly_1998_2024.csv"
    df_upz.to_csv(out_upz_csv, index=False)

    print(f"\n  -> Saved Districts CSV ({len(df_dist):,} rows): {out_dist_csv}")
    print(f"  -> Saved Upazilas  CSV ({len(df_upz):,} rows): {out_upz_csv}")
    print("\n[DONE] Step 2 completed successfully!")


if __name__ == "__main__":
    main()
