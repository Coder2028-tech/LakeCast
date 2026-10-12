from __future__ import annotations

import io
import time
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://www.waterqualitydata.us/data/Station/search"
SITE_TYPES = ["Lake, Reservoir, Impoundment"]

STATE_FIPS = [
    "01", "02", "04", "05", "06", "08", "09", "10", "11", "12", "13", "15",
    "16", "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27",
    "28", "29", "30", "31", "32", "33", "34", "35", "36", "37", "38", "39",
    "40", "41", "42", "44", "45", "46", "47", "48", "49", "50", "51", "53",
    "54", "55", "56",
]

OUT_PATH = Path("data/site_coords.csv")

SITE_COL = "MonitoringLocationIdentifier"
LAT_COL = "LatitudeMeasure"
LON_COL = "LongitudeMeasure"

MAX_RETRIES = 4
RETRY_BACKOFF = 10
TIMEOUT = 180


def fetch_state(statecode: str) -> pd.DataFrame:
    params = {
        "statecode": f"US:{statecode}",
        "siteType": SITE_TYPES,
        "mimeType": "csv",
        "zip": "no",
    }
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(BASE_URL, params=params, timeout=TIMEOUT)
            resp.raise_for_status()
        except requests.exceptions.RequestException as e:
            wait = RETRY_BACKOFF * attempt
            print(f"  [retry {attempt}/{MAX_RETRIES}] US:{statecode}: {e} -> {wait}s")
            time.sleep(wait)
            continue
        if not resp.text.strip():
            return pd.DataFrame()
        try:
            df = pd.read_csv(io.StringIO(resp.text), low_memory=False)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
        cols = [SITE_COL, LAT_COL, LON_COL]
        if not all(c in df.columns for c in cols):
            print(f"  US:{statecode}: missing coord columns, skipping")
            return pd.DataFrame()
        out = df[cols].rename(columns={
            SITE_COL: "lake", LAT_COL: "latitude", LON_COL: "longitude",
        })
        out["latitude"] = pd.to_numeric(out["latitude"], errors="coerce")
        out["longitude"] = pd.to_numeric(out["longitude"], errors="coerce")
        return out.dropna(subset=["lake", "latitude", "longitude"])
    print(f"  [give up] US:{statecode}")
    return pd.DataFrame()


def main() -> None:
    parts = []
    for sc in STATE_FIPS:
        print(f"US:{sc} ...")
        df = fetch_state(sc)
        if not df.empty:
            parts.append(df)
            print(f"  {len(df)} sites")
        time.sleep(0.3)

    if not parts:
        print("No station data pulled.")
        return

    allsites = pd.concat(parts, ignore_index=True).drop_duplicates("lake")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    allsites.to_csv(OUT_PATH, index=False)
    print(f"\nSaved {len(allsites)} unique site coordinates -> {OUT_PATH}")


if __name__ == "__main__":
    main()