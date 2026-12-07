"""Download hourly ERA5 cloud cover at every ground station.

The series come from the Open-Meteo historical archive with `models=era5`,
which serves the ERA5 reanalysis (Hersbach et al. 2020) at its native 0.25 deg
grid, nearest grid point to each site.  No account or key is needed.  One
compact file per site is written to data/era5/<short>.npz and is committed, so
the paper reproduces without network access.

Stored per site:
    hours   int32   hours since 1970-01-01T00:00Z, contiguous
    tcc     uint8   total cloud cover, percent
    lcc     uint8   low cloud cover, percent
    mcc     uint8   mid-level cloud cover, percent
    hcc     uint8   high cloud cover, percent

Run:  python scripts/fetch_cloud.py --first 2005 --last 2024
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.stations import EUROPE_NETWORK, INDIA_ALL                    # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "era5")
API = "https://archive-api.open-meteo.com/v1/archive"
UA = {"User-Agent": "satqkd-scheduling-sim/1.0"}


def fetch(lat: float, lon: float, y0: int, y1: int) -> dict:
    q = urllib.parse.urlencode({
        "latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}",
        "start_date": f"{y0}-01-01", "end_date": f"{y1}-12-31",
        "hourly": "cloud_cover,cloud_cover_low,cloud_cover_mid,cloud_cover_high",
        "models": "era5", "timezone": "UTC",
    })
    for attempt in range(6):
        try:
            req = urllib.request.Request(f"{API}?{q}", headers=UA)
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read())
        except Exception as exc:                          # rate limit, timeout
            wait = 20 * (attempt + 1)
            print(f"    retry in {wait} s ({exc})")
            time.sleep(wait)
    raise RuntimeError("download failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=2005)
    ap.add_argument("--last", type=int, default=2024)
    ap.add_argument("--chunk", type=int, default=5, help="years per request")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    for st in INDIA_ALL + EUROPE_NETWORK:
        path = os.path.join(OUT, f"{st.short}.npz")
        if os.path.exists(path):
            print(f"  {st.short:<11} exists, skipping")
            continue
        hours, grid = [], None
        cols = {"tcc": "cloud_cover", "lcc": "cloud_cover_low",
                "mcc": "cloud_cover_mid", "hcc": "cloud_cover_high"}
        data = {k: [] for k in cols}
        for y0 in range(args.first, args.last + 1, args.chunk):
            y1 = min(y0 + args.chunk - 1, args.last)
            d = fetch(st.lat_deg, st.lon_deg, y0, y1)
            h = d["hourly"]
            t = np.array(h["time"], dtype="datetime64[h]")
            hours.append(t.astype("int64").astype(np.int32))
            for k, name in cols.items():
                data[k].append(np.array([0 if v is None else v for v in h[name]]))
            grid = (d["latitude"], d["longitude"])
            time.sleep(2.0)
        hours = np.concatenate(hours)
        assert np.all(np.diff(hours) == 1), "series is not contiguous"
        np.savez_compressed(
            path, hours=hours, grid_lat=grid[0], grid_lon=grid[1],
            **{k: np.clip(np.concatenate(v), 0, 100).astype(np.uint8)
               for k, v in data.items()})
        print(f"  {st.short:<11} {len(hours)} h, grid point "
              f"{grid[0]:.2f}N {grid[1]:.2f}E -> {path}")


if __name__ == "__main__":
    main()
