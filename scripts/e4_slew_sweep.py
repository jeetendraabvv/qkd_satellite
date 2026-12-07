"""E4 -- slew-rate sweep, for the Indian network and the European control.

Every policy, including the perfect-information reference and the certified
bound, is recomputed at each slew rate with that rate's dead times.

Run:  python scripts/e4_slew_sweep.py --episodes 200 --workers 32
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.common import TABLES, setup                              # noqa: E402
from scripts.e3_baselines import battery_summary                      # noqa: E402

SLEW_RATES = [0.25, 0.5, 1.0, 2.0, 5.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--networks", nargs="+", default=["india", "europe"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    table = {}
    for net in args.networks:
        table[net] = {}
        for omega in SLEW_RATES:
            out = battery_summary(setup(network=net, slew=omega),
                                  args.episodes, args.workers)
            table[net][str(omega)] = out
            r = out["results"]
            print(f"{net:<7} omega={omega:<5}" + "".join(
                f"  {n[:2]} {r[n]['distilled_bits']['mean']:.3e}"
                f" ({r[n]['handovers']['mean']:.1f})"
                for n in ("B1_static", "B3_greedy_rate", "B5_prop_fair",
                          "B6_reference")), flush=True)

    path = args.out or os.path.join(TABLES, "e4_slew_sweep.json")
    with open(path, "w") as fh:
        json.dump({"args": vars(args), "table": table}, fh, indent=1)
    print(f"written: {path}")


if __name__ == "__main__":
    main()
