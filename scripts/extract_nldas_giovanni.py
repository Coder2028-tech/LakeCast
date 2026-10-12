from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import earthaccess

API_URL = "https://api.giovanni.earthdata.nasa.gov/timeseries"

COORDS_PATH = "data/site_coords.csv"
RANGES_PATH = "data/nldas_required_ranges.csv" 
OUT_PATH = "data/nldas_features.csv"
DONE_PATH = "data/nldas_sites_done.txt"        

TIME_START = "2015-01-01T00:00:00"
TIME_END = "2025-12-31T23:00:00"

VARIABLES = {
    "nldas_tair":   ("NLDAS_FORA0125_H_2_0_Tair",   "mean"),
    "nldas_precip": ("NLDAS_FORA0125_H_2_0_Rainf",  "sum"),
    "nldas_swdown": ("NLDAS_FORA0125_H_2_0_SWdown", "mean"),
    "nldas_wind_e": ("NLDAS_FORA0125_H_2_0_Wind_E", "mean"),
    "nldas_wind_n": ("NLDAS_FORA0125_H_2_0_Wind_N", "mean"),
}

MAX_RETRIES = 4
RETRY_BACKOFF = 15          
BETWEEN_REQUESTS = 1.0     
TIMEOUT = 300
UNDEF = -9999       


def get_token() -> str:
    earthaccess.login(strategy="interactive", persist=True)
    return earthaccess.get_edl_token()["access_token"]

def fetch_series(data_id: str, lat: float, lon: float, token: str) -> pd.Series | None:
    params = {
        "data": data_id,
        "location": f"[{round(lat, 4)},{round(lon, 4)}]",
        "time": f"{TIME_START}/{TIME_END}",
    }
    headers = {"Authorization": f"Bearer {token}"}
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.get(API_URL, params=params, headers=headers, timeout=TIMEOUT)
            if r.status_code == 200:
                return parse_response(r.text)
            if r.status_code in (401, 403):
                raise PermissionError(f"auth {r.status_code}")
            wait = RETRY_BACKOFF * attempt
            print(f"      [retry {attempt}/{MAX_RETRIES}] {data_id} status {r.status_code} -> {wait}s")
            time.sleep(wait)
        except PermissionError:
            raise  
        except requests.exceptions.RequestException as e:
            wait = RETRY_BACKOFF * attempt
            print(f"      [retry {attempt}/{MAX_RETRIES}] {data_id}: {e} -> {wait}s")
            time.sleep(wait)
    print(f"      [give up] {data_id} at ({lat},{lon})")
    return None


def parse_response(text: str) -> pd.Series | None:
    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if ln.strip().lower().startswith("timestamp"):
            start = i + 1
            break
    if start is None:
        return None
    rows = []
    for ln in lines[start:]:
        if not ln.strip() or "," not in ln:
            continue
        ts, val = ln.rsplit(",", 1)
        try:
            v = float(val)
        except ValueError:
            continue
        rows.append((ts.strip(), v))
    if not rows:
        return None
    s = pd.Series(
        {pd.to_datetime(ts): v for ts, v in rows}
    ).sort_index()
    s = s.replace(UNDEF, np.nan)
    return s


def daily_aggregate(hourly: pd.Series, how: str) -> pd.Series:
    g = hourly.groupby(hourly.index.normalize())
    return g.sum(min_count=1) if how == "sum" else g.mean()


def main():
    coords = pd.read_csv(COORDS_PATH)
    try:
        ranges = pd.read_csv(RANGES_PATH)
        needed = set(ranges["lake"].unique())
    except FileNotFoundError:
        print("WARNING: nldas_required_ranges.csv not found; using ALL coord sites")
        needed = set(coords["lake"].unique())

    sites = coords[coords["lake"].isin(needed)].drop_duplicates("lake").reset_index(drop=True)
    print(f"{len(sites)} sites to extract")

    done = set()
    if Path(DONE_PATH).exists():
        done = set(Path(DONE_PATH).read_text().splitlines())
        print(f"resuming: {len(done)} sites already done")

    out_path = Path(OUT_PATH)
    first_write = not out_path.exists()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    token = get_token()

    for idx, row in sites.iterrows():
        lake, lat, lon = row["lake"], row["latitude"], row["longitude"]
        if lake in done:
            continue
        print(f"[{idx + 1}/{len(sites)}] {lake} ({lat:.3f},{lon:.3f})")

        daily_cols = {}
        ok = True
        for short, (data_id, how) in VARIABLES.items():
            try:
                series = fetch_series(data_id, lat, lon, token)
            except PermissionError:
                print("      token expired, refreshing...")
                token = get_token()
                series = fetch_series(data_id, lat, lon, token)
            if series is None:
                ok = False
                break
            daily_cols[short] = daily_aggregate(series, how)
            time.sleep(BETWEEN_REQUESTS)

        if not ok or not daily_cols:
            print(f"      skipped {lake} (incomplete)")
            continue

        df = pd.DataFrame(daily_cols)
        if "nldas_wind_e" in df and "nldas_wind_n" in df:
            df["nldas_wind"] = np.hypot(df["nldas_wind_e"], df["nldas_wind_n"])
            df = df.drop(columns=["nldas_wind_e", "nldas_wind_n"])
        df = df.reset_index().rename(columns={"index": "date"})
        df.insert(0, "lake", lake)

        df.to_csv(out_path, mode="a", header=first_write, index=False)
        first_write = False

        with open(DONE_PATH, "a") as fh:
            fh.write(lake + "\n")

    print(f"\nDone. Daily NLDAS features -> {OUT_PATH}")
    print("Next: build with --weather data/nldas_features.csv")
    print("Remember: change build line 119 gate from nldas_hours>=168 to nldas_days>=5")


if __name__ == "__main__":
    main()