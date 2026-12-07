"""E10: scaling with the number of ground stations, and decision cost.

Runs the full battery on nested Indian networks of 2 to 8 stations and times
one decision of the finite-key planner.

Run:  python scripts/e10_scaling.py --episodes 200 --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.common import EVAL_SEED0, TABLES, build_env, setup       # noqa: E402
from scripts.e3_baselines import battery_summary                      # noqa: E402
from src.baselines import HEURISTICS, run_policy                      # noqa: E402

NETWORKS = ["india_n2", "india_n3", "india_n4", "india_n5", "india", "india_all"]


def decision_cost(s: dict, episodes: int = 20) -> dict:
    """Wall time of the finite-key planner per decision and per re-plan."""
    env = build_env(s)
    pol_cls = HEURISTICS["FK_planner"]
    calls, replans, t_call, t_replan = 0, 0, 0.0, []
    for i in range(episodes):
        pol = pol_cls()
        inner = pol._replan

        def timed(*a, _inner=inner, **k):
            t = time.perf_counter()
            _inner(*a, **k)
            t_replan.append(time.perf_counter() - t)
        pol._replan = timed

        def wrapped(env_, t_, _pol=pol):
            nonlocal calls, t_call
            t = time.perf_counter()
            a = _pol(env_, t_)
            t_call += time.perf_counter() - t
            calls += 1
            return a
        run_policy(env, wrapped, seed=EVAL_SEED0 + i)
    replans = len(t_replan)
    return {"decisions": calls, "replans": replans,
            "ms_per_decision": 1e3 * t_call / max(calls, 1),
            "ms_per_replan_mean": 1e3 * float(np.mean(t_replan)) if replans else 0.0,
            "ms_per_replan_max": 1e3 * float(np.max(t_replan)) if replans else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(TABLES, "e10_scaling.json"))
    args = ap.parse_args()

    table = {}
    for net in NETWORKS:
        s = setup(network=net)
        out = battery_summary(s, args.episodes, args.workers)
        out["n_stations"] = len(build_env(s).sc.stations)
        out["decision_cost"] = decision_cost(s)
        table[net] = out
        r = out["results"]
        ref = r["B6_reference"]["distilled_bits"]["mean"]
        print(f"{net:<10} N={out['n_stations']}  ref {ref:.3e}  "
              f"ref/UB {out['reference_over_bound']*100:5.1f}%  "
              + "  ".join(f"{n[:2]} {r[n]['distilled_bits']['mean']/max(ref,1)*100:5.1f}%"
                          for n in r if n not in ("B6_reference", "UB"))
              + f"  replan {out['decision_cost']['ms_per_replan_mean']:.1f} ms",
              flush=True)
        with open(args.out, "w") as fh:
            json.dump({"args": vars(args), "table": table}, fh, indent=1)
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
