from __future__ import annotations

import io
import time
from pathlib import Path

import pandas as pd
import requests

BASE_URL = (
    "https://waterqualitydata.us/data/Result/search"  # apex host; the www cert is currently broken
)
SITE_TYPES = ["Lake, Reservoir, Impoundment"]
# The Water Quality Portal's certificate is currently broken for every host (the
# browser warns too), so verification is turned off. Acceptable ONLY because this is
# public, read-only government data with no login and nothing sensitive. Set back to
# True once the portal fixes its certificate.
VERIFY_SSL = False
import urllib3

if not VERIFY_SSL:
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Extra bloom-driver characteristics (names as the WQP uses them).
CHARACTERISTICS = {
    "nitrogen": ["Nitrogen", "Total Nitrogen, mixed forms", "Nitrate", "Nitrate + Nitrite"],
    "secchi": ["Depth, Secchi disk depth"],
    "dissolved_oxygen": ["Dissolved oxygen (DO)"],
    "ph": ["pH"],
}

YEARS = list(range(2015, 2026))
STATE_FIPS = [
    "01",
    "02",
    "04",
    "05",
    "06",
    "08",
    "09",
    "10",
    "11",
    "12",
    "13",
    "15",
    "16",
    "17",
    "18",
    "19",
    "20",
    "21",
    "22",
    "23",
    "24",
    "25",
    "26",
    "27",
    "28",
    "29",
    "30",
    "31",
    "32",
    "33",
    "34",
    "35",
    "36",
    "37",
    "38",
    "39",
    "40",
    "41",
    "42",
    "44",
    "45",
    "46",
    "47",
    "48",
    "49",
    "50",
    "51",
    "53",
    "54",
    "55",
    "56",
]

OUT_DIR = Path("data/wqp_chem_states")
FINAL_OUT = Path("data/chem_features.csv")
SITE_COL, NAME_COL, DATE_COL, VALUE_COL = (
    "MonitoringLocationIdentifier",
    "MonitoringLocationName",
    "ActivityStartDate",
    "ResultMeasureValue",
)
MAX_RETRIES, RETRY_BACKOFF, BETWEEN, TIMEOUT = 4, 10, 0.3, 180


def _fetch_year(statecode, name, year):
    params = {
        "statecode": f"US:{statecode}",
        "siteType": SITE_TYPES,
        "characteristicName": name,
        "startDateLo": f"01-01-{year}",
        "startDateHi": f"12-31-{year}",
        "mimeType": "csv",
        "zip": "no",
    }
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(BASE_URL, params=params, timeout=TIMEOUT, verify=VERIFY_SSL)
            resp.raise_for_status()
        except requests.exceptions.HTTPError as e:
            code = getattr(e.response, "status_code", None)
            if code and 400 <= code < 500:  # bad request won't succeed on retry: skip it fast
                print(f"      [skip {code}] {name} {year} US:{statecode}")
                return pd.DataFrame()
            w = RETRY_BACKOFF * attempt
            print(f"      [retry {attempt}] {name} {year}: {e} -> {w}s")
            time.sleep(w)
            continue
        except requests.exceptions.RequestException as e:
            w = RETRY_BACKOFF * attempt
            print(f"      [retry {attempt}] {name} {year}: {e} -> {w}s")
            time.sleep(w)
            continue
        if not resp.text.strip():
            return pd.DataFrame()
        try:
            return pd.read_csv(io.StringIO(resp.text), low_memory=False)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
    print(f"      [give up] {name} {year} US:{statecode}")
    return pd.DataFrame()


def fetch_state_characteristic(statecode, names):
    frames = []
    for name in names:
        for year in YEARS:
            df = _fetch_year(statecode, name, year)
            if not df.empty and all(c in df.columns for c in [SITE_COL, DATE_COL, VALUE_COL]):
                cols = [SITE_COL, DATE_COL, VALUE_COL]
                if NAME_COL in df.columns:
                    cols.insert(1, NAME_COL)
                frames.append(df[cols])
                print(f"      {name} {year}: {len(df)} rows")
            time.sleep(BETWEEN)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_state_data(statecode):
    print(f"\n=== US:{statecode} ===")
    feature_frames = []
    for feature, names in CHARACTERISTICS.items():
        print(f"  {feature} ...")
        raw = fetch_state_characteristic(statecode, names)
        if raw.empty:
            print(f"    no {feature} data")
            continue
        keep = raw.rename(
            columns={SITE_COL: "lake", NAME_COL: "lake_name", DATE_COL: "date", VALUE_COL: feature}
        )
        keep["date"] = pd.to_datetime(keep["date"], errors="coerce")
        keep[feature] = pd.to_numeric(keep[feature], errors="coerce")
        keep = keep.dropna(subset=["date", feature, "lake"])
        keep = keep.groupby(["lake", "date"], as_index=False).agg({feature: "mean"})
        print(f"    -> {len(keep)} site-date rows for {feature}")
        feature_frames.append(keep)
    if not feature_frames:
        return pd.DataFrame()
    merged = feature_frames[0]
    for frame in feature_frames[1:]:
        merged = merged.merge(frame, on=["lake", "date"], how="outer")
    for f in CHARACTERISTICS:
        if f not in merged.columns:
            merged[f] = pd.NA
    merged = merged.dropna(how="all", subset=list(CHARACTERISTICS.keys()))
    return (
        merged[["lake", "date"] + list(CHARACTERISTICS.keys())]
        .sort_values(["lake", "date"])
        .reset_index(drop=True)
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for statecode in STATE_FIPS:
        ckpt = OUT_DIR / f"state_{statecode}.csv"
        if ckpt.exists() and sum(1 for _ in open(ckpt)) > 1:  # only skip non-empty checkpoints
            print(f"US:{statecode} already done, skipping")
            continue
        sdf = build_state_data(statecode)
        if not sdf.empty:
            sdf.to_csv(ckpt, index=False)
        else:
            print(f"  US:{statecode}: no data / all fetches failed, will retry on next run")
    parts = []
    for c in sorted(OUT_DIR.glob("state_*.csv")):
        try:
            p = pd.read_csv(c, parse_dates=["date"])
        except pd.errors.EmptyDataError:
            continue
        if not p.empty:
            parts.append(p)
    if not parts:
        print("No data pulled.")
        return
    national = pd.concat(parts, ignore_index=True).sort_values(["lake", "date"])
    national.to_csv(FINAL_OUT, index=False)
    print(f"\nSaved {len(national)} rows / {national['lake'].nunique()} sites -> {FINAL_OUT}")
    print("\nNon-null per feature:")
    print(national[list(CHARACTERISTICS.keys())].notna().sum())


if __name__ == "__main__":
    main()
