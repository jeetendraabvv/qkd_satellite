"""E3 -- the baseline battery under one experimental condition.

Runs B1-B5, the perfect-information reference B6 and the certified upper bound
UB on the same held-out episodes (same orbit day, same weather day, same
hidden cloud), so every comparison is paired.

For every policy the same schedule is also scored three ways, which separates
the effect of WHERE the terminal pointed from the effect of HOW the key is
accounted:

    key_asymptotic_bits   asymptotic rate integrated over the contact
    key_per_pass_bits     finite key, each pass at each station distilled alone
    distilled_bits        finite key, each station's passes pooled (the objective)

Any setup key can be overridden, e.g.
    python scripts/e3_baselines.py --episodes 200 --workers 32
    python scripts/e3_baselines.py --set network=europe --out results/tables/e3_europe.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.common import (TABLES, DEFAULT_SETUP, mean_ci, paired_test,  # noqa: E402
                            print_table, run_battery, setup, summarize)


def parse_overrides(pairs) -> dict:
    out = {}
    for p in pairs or []:
        k, v = p.split("=", 1)
        d = DEFAULT_SETUP[k]
        if isinstance(d, bool):
            out[k] = v.lower() in ("1", "true", "yes")
        elif isinstance(d, float) or d is None:
            out[k] = float(v)
        elif isinstance(d, int):
            out[k] = int(v)
        else:
            out[k] = v
    return out


def battery_summary(s: dict, episodes: int, workers: int, n_random: int = 24) -> dict:
    """Run the battery and reduce it to the statistics the paper reports."""
    t0 = time.time()
    raw = run_battery(s, episodes, workers=workers, n_random=n_random)
    res = {}
    for name, runs in raw.items():
        if name == "UB":
            res[name] = {"distilled_bits": {
                **mean_ci([r["distilled_bits"] for r in runs]),
                "values": [r["distilled_bits"] for r in runs]}}
        else:
            res[name] = summarize(runs)
    ref = res["B6_reference"]["distilled_bits"]["values"]
    tests = {name: paired_test(res[name]["distilled_bits"]["values"], ref)
             for name in res if name not in ("B6_reference", "UB")}
    return {"setup": s, "episodes": episodes, "results": res,
            "vs_reference": tests,
            "reference_over_bound": res["B6_reference"]["distilled_bits"]["mean"]
            / max(res["UB"]["distilled_bits"]["mean"], 1.0),
            "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    s = setup(**parse_overrides(args.set))
    out = battery_summary(s, args.episodes, args.workers)
    print(f"setup: { {k: v for k, v in s.items() if v != DEFAULT_SETUP[k]} or 'main'}")
    print_table(out["results"])
    print(f"\n  reference / certified bound = {out['reference_over_bound']*100:.1f}%")
    print(f"\n{'policy':<16}{'asymptotic':>13}{'per pass':>13}{'pooled':>13}"
          f"{'sampled':>13}{'raw sifted':>13}")
    for n, r in out["results"].items():
        if n != "UB":
            print(f"{n:<16}{r['key_asymptotic_bits']['mean']:13.3e}"
                  f"{r['key_per_pass_bits']['mean']:13.3e}"
                  f"{r['distilled_bits']['mean']:13.3e}"
                  f"{r['distilled_bits_sampled']['mean']:13.3e}"
                  f"{r['raw_sifted_total']['mean']:13.3e}")

    path = args.out or os.path.join(TABLES, "e3_baselines.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nwritten: {path}  ({out['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
