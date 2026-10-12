from __future__ import annotations

import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

RANGES_PATH = "data/nldas_required_ranges.csv"  
COORDS_PATH = "data/site_coords.csv"            
OUT_PATH = "data/nldas_features.csv"
GRID_CACHE = Path("data/nldas_daily_cache")     

WINDOW_DAYS = 7

GES_DISC_ROOT = "https://hydro1.gesdisc.eosdis.nasa.gov/data/NLDAS"
PRODUCT_SHORT = "NLDAS_FORA0125_D"
PRODUCT_VERSION = "2.0"
FILE_VERSION = "020"
EARTHDATA_AUTH_HOST = "urs.earthdata.nasa.gov"

MAX_RETRIES = 4
RETRY_BACKOFF = 10
TIMEOUT = 120

class EarthdataSession(requests.Session):
    AUTH_HOST = EARTHDATA_AUTH_HOST

    def __init__(self, username=None, password=None):
        super().__init__()
        self.headers.update({"User-Agent": "BloomCastNJ/0.1"})
        self.trust_env = True
        if username and password:
            self.auth = (username, password)

    def rebuild_auth(self, prepared_request, response):
        headers = prepared_request.headers
        if "Authorization" not in headers:
            return
        orig = requests.utils.urlparse(response.request.url)
        redir = requests.utils.urlparse(prepared_request.url)
        if (orig.hostname != redir.hostname
                and redir.hostname != self.AUTH_HOST
                and orig.hostname != self.AUTH_HOST):
            del headers["Authorization"]


def load_env(path=".env"):
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k in {"EARTHDATA_USERNAME", "EARTHDATA_PASSWORD"} and v:
            os.environ.setdefault(k, v)


def make_session():
    load_env()
    u = os.getenv("EARTHDATA_USERNAME")
    p = os.getenv("EARTHDATA_PASSWORD")
    if not (u and p):
        raise RuntimeError("Set EARTHDATA_USERNAME and EARTHDATA_PASSWORD (env or .env).")
    return EarthdataSession(u, p)


def needed_dates(ranges: pd.DataFrame) -> list[datetime]:
    days = set()
    for row in ranges.itertuples(index=False):
        start = pd.to_datetime(row.start)
        end = pd.to_datetime(row.end)
        d = start
        while d <= end:
            days.add(d.normalize())
            d += timedelta(days=1)
    return sorted(days)


def file_name(ts: datetime) -> str:
    return f"{PRODUCT_SHORT}.A{ts:%Y%m%d}.{FILE_VERSION}.nc"


def file_url(ts: datetime) -> str:
    coll = f"{PRODUCT_SHORT}.{PRODUCT_VERSION}"
    return "/".join([GES_DISC_ROOT, coll, f"{ts:%Y}", f"{ts:%j}", file_name(ts)])


def local_path(ts: datetime) -> Path:
    return GRID_CACHE / f"{ts:%Y}" / file_name(ts)


def download_day(ts: datetime, session) -> Path | None:
    dest = local_path(ts)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = file_url(ts)
    print(f"      trying: {url}")
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with session.get(url, stream=True, allow_redirects=True, timeout=TIMEOUT) as r:
                if r.status_code == 404:
                    print(f"    [missing] {ts:%Y-%m-%d} (no NLDAS file)")
                    return None
                r.raise_for_status()
                if "text/html" in r.headers.get("content-type", "").lower():
                    raise RuntimeError("got HTML, not data (check Earthdata auth/approval)")
                tmp = dest.with_suffix(dest.suffix + ".part")
                with tmp.open("wb") as fh:
                    for chunk in r.iter_content(1024 * 1024):
                        if chunk:
                            fh.write(chunk)
                tmp.replace(dest)
                return dest
        except Exception as e:
            wait = RETRY_BACKOFF * attempt
            print(f"    [retry {attempt}/{MAX_RETRIES}] {ts:%Y-%m-%d}: {e} -> {wait}s")
            time.sleep(wait)
    print(f"    [give up] {ts:%Y-%m-%d}")
    return None


def extract_day(path: Path, sites: pd.DataFrame):
    try:
        import xarray as xr
    except ImportError as e:
        raise RuntimeError("pip install xarray netcdf4 to read NLDAS grids") from e

    ds = xr.open_dataset(path)
    try:
        lat_name = next(n for n in ("lat", "latitude", "y") if n in ds.coords or n in ds.variables)
        lon_name = next(n for n in ("lon", "longitude", "x") if n in ds.coords or n in ds.variables)
    except StopIteration:
        ds.close()
        raise RuntimeError("could not find lat/lon coords in NLDAS grid")

    lats = xr.DataArray(sites["latitude"].to_numpy(), dims="site")
    lons = xr.DataArray(sites["longitude"].to_numpy(), dims="site")

    out = {}

    def grab(varnames):
        for v in varnames:
            if v in ds:
                return ds[v].sel({lat_name: lats, lon_name: lons}, method="nearest").to_numpy()
        return None

    tair = grab(["Tair", "TMP", "tair"])
    swd = grab(["SWdown", "DSWRF", "swdown"])
    rain = grab(["Rainf", "APCP", "rainf", "precip"])
    we = grab(["Wind_E", "UGRD", "wind_e"])
    wn = grab(["Wind_N", "VGRD", "wind_n"])
    wind = None
    if we is not None and wn is not None:
        wind = np.hypot(we, wn)

    ds.close()

    for i, lake in enumerate(sites["lake"].to_numpy()):
        rec = {}
        if tair is not None: rec["nldas_tair"] = float(np.ravel(tair)[i])
        if swd is not None:  rec["nldas_swdown"] = float(np.ravel(swd)[i])
        if rain is not None: rec["nldas_precip"] = float(np.ravel(rain)[i])
        if wind is not None: rec["nldas_wind"] = float(np.ravel(wind)[i])
        out[lake] = rec
    return out


def main():
    ranges = pd.read_csv(RANGES_PATH)
    coords = pd.read_csv(COORDS_PATH)
    needed_sites = set(ranges["lake"].unique())
    sites = coords[coords["lake"].isin(needed_sites)].drop_duplicates("lake").reset_index(drop=True)
    print(f"{len(sites)} sites with coordinates (of {len(needed_sites)} needed)")

    days = needed_dates(ranges)
    print(f"{len(days)} unique daily grids to fetch (deduplicated across windows)")

    session = make_session()
    GRID_CACHE.mkdir(parents=True, exist_ok=True)

    out_path = Path(OUT_PATH)
    first_write = not out_path.exists()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_dates = set()
    if out_path.exists():
        try:
            prev = pd.read_csv(out_path, usecols=["date"], parse_dates=["date"])
            done_dates = set(prev["date"].dt.normalize().unique())
            print(f"resuming: {len(done_dates)} dates already extracted")
        except Exception:
            pass

    for i, ts in enumerate(days, 1):
        if np.datetime64(ts) in done_dates:
            continue
        print(f"[{i}/{len(days)}] {ts:%Y-%m-%d}")
        path = download_day(ts, session)
        if path is None:
            continue
        try:
            recs = extract_day(path, sites)
        except Exception as e:
            print(f"    extract failed: {e}")
            continue
        day_rows = [{"lake": lake, "date": ts, **rec} for lake, rec in recs.items()]
        day_df = pd.DataFrame(day_rows)
        day_df.to_csv(out_path, mode="a", header=first_write, index=False)
        first_write = False

    print(f"\nDaily NLDAS values written -> {OUT_PATH}")
    print("Next: build_training_dataset.py --weather data/nldas_features.csv")
    print("(the build aggregates these daily values into 7-day windows)")


if __name__ == "__main__":
    main()