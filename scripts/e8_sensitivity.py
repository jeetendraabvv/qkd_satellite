"""E8 -- sensitivity of the baseline comparison to the modelling choices.

Each condition changes one thing relative to the main study and reruns the
whole battery (B1-B5, reference, certified bound) on its own held-out episodes.

Run:  python scripts/e8_sensitivity.py --episodes 200 --workers 32
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.common import TABLES, setup                              # noqa: E402
from scripts.e3_baselines import battery_summary                      # noqa: E402

CONDITIONS = {
    "main": {},
    "mask_15": dict(mask=15.0),
    "mask_25": dict(mask=25.0),
    "alt_600": dict(alt_km=600.0),
    "all_passes": dict(night_only=False),
    "month_apr": dict(month=4),
    "month_jul": dict(month=7),
    "month_oct": dict(month=10),
    "horizon_72h": dict(episode_hours=72.0),
    "lag_3h": dict(forecast_lag_s=3 * 3600.0),
    "lag_6h": dict(forecast_lag_s=6 * 3600.0),
    "noise_0.30": dict(forecast_noise=0.30),
    "synthetic": dict(weather="synthetic", inter_regional=0.0),
    "synthetic_anticorr": dict(weather="synthetic", inter_regional=-0.35),
    "aperture_1m": dict(aperture_m=1.0),
    "europe": dict(network="europe"),
    "europe_jul": dict(network="europe", month=7),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    path = args.out or os.path.join(TABLES, "e8_sensitivity.json")
    table = {}
    for name, over in CONDITIONS.items():
        if args.only and name not in args.only:
            continue
        out = battery_summary(setup(**over), args.episodes, args.workers)
        table[name] = out
        r = out["results"]
        ref = r["B6_reference"]["distilled_bits"]["mean"]
        print(f"{name:<20} ref {ref:.3e}  ref/UB {out['reference_over_bound']*100:5.1f}%  "
              + "  ".join(f"{n[:2]} {r[n]['distilled_bits']['mean']/max(ref,1)*100:5.1f}%"
                          for n in r if n not in ("B6_reference", "UB")), flush=True)
        with open(path, "w") as fh:
            json.dump({"args": vars(args), "table": table}, fh, indent=1)
    print(f"written: {path}")


if __name__ == "__main__":
    main()
