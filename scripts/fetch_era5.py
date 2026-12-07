"""Download ERA5 cloud cover over India (or Europe) for the study period.

Requires a free Copernicus CDS account and an API key in ~/.cdsapirc:

    url: https://cds.climate.copernicus.eu/api
    key: <your-uid>:<your-api-key>

Registration approval can take a day or two -- start this early.

Run:
    python scripts/fetch_era5.py --years 2019 2020 2021 2022 2023 2024
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "era5")

AREAS = {                      # north, west, south, east
    "india": [37.0, 68.0, 6.0, 98.0],
    "europe": [52.0, -19.0, 26.0, 20.0],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int,
                    default=[2019, 2020, 2021, 2022, 2023, 2024])
    ap.add_argument("--region", default="india", choices=sorted(AREAS))
    ap.add_argument("--variables", nargs="+",
                    default=["total_cloud_cover", "high_cloud_cover"])
    args = ap.parse_args()

    try:
        import cdsapi
    except ImportError:
        sys.exit("pip install cdsapi")

    os.makedirs(OUT, exist_ok=True)
    c = cdsapi.Client()
    for year in args.years:
        path = os.path.join(OUT, f"{args.region}_{year}.nc")
        if os.path.exists(path):
            print(f"  {path} exists, skipping")
            continue
        print(f"  requesting {args.region} {year} ...")
        c.retrieve(
            "reanalysis-era5-single-levels",
            {
                "product_type": "reanalysis",
                "variable": args.variables,
                "year": str(year),
                "month": [f"{m:02d}" for m in range(1, 13)],
                "day": [f"{d:02d}" for d in range(1, 32)],
                "time": [f"{h:02d}:00" for h in range(24)],
                "area": AREAS[args.region],
                "grid": [0.25, 0.25],
                "format": "netcdf",
            },
            path,
        )
        print(f"  -> {path}")

    print("\nPoint the experiment scripts at these with --era5 data/era5/india_2023.nc")


if __name__ == "__main__":
    main()
