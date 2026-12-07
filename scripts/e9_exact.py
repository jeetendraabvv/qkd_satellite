"""E9: the reference B6 and the bound UB against the exact optimum.

The exact perfect-information optimum of the finite-key objective is found by
enumerating every feasible schedule.  That is possible only on small
instances, so this experiment uses nested sub-networks of two and three
northern stations and a coarser decision grid (20 s and 30 s).  The dead-time
model, the minimum dwell and the finite-key accounting are unchanged.  B6, UB,
the heuristics and the finite-key planner are run on the same instances.

Run:  python scripts/e9_exact.py --episodes 200 --workers 8
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.common import EVAL_SEED0, TABLES, build_env, setup       # noqa: E402
from src.baselines import (HEURISTICS, exact_optimum,                  # noqa: E402
                           reference_and_bound, run_policy)

INSTANCES = {
    "n2_dt20": dict(network="india_n2", dt_s=20.0),
    "n2_dt20_slew0.5": dict(network="india_n2", dt_s=20.0, slew=0.5),
    "n2_dt20_jul": dict(network="india_n2", dt_s=20.0, month=7),
    "n2_dt10": dict(network="india_n2", dt_s=10.0),
    "n3_dt30": dict(network="india_n3", dt_s=30.0),
    "n3_dt20": dict(network="india_n3", dt_s=20.0),
    "n3_dt30_slew0.5": dict(network="india_n3", dt_s=30.0, slew=0.5),
}
POLICIES = ("B3_greedy_rate", "B5_prop_fair", "FK_planner")
_ENV = None


def _init(s):
    global _ENV
    _ENV = build_env(s)


def _one(args):
    seed, limit = args
    _ENV.reset(seed=seed)
    opt, n_sched = exact_optimum(_ENV, limit)
    info, ub = reference_and_bound(_ENV, seed)
    row = {"seed": seed, "opt": opt, "schedules": n_sched,
           "B6": info["distilled_bits"], "UB": ub,
           "steps": info["episode_steps"]}
    for name in POLICIES:
        row[name] = run_policy(_ENV, HEURISTICS[name](), seed=seed)["distilled_bits"]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=3_000_000)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out", default=os.path.join(TABLES, "e9_exact.json"))
    args = ap.parse_args()

    table = {}
    for name, over in INSTANCES.items():
        if args.only and name not in args.only:
            continue
        s, t0 = setup(**over), time.time()
        tasks = [(EVAL_SEED0 + i, args.limit) for i in range(args.episodes)]
        if args.workers > 1:
            with mp.get_context("fork").Pool(args.workers, initializer=_init,
                                             initargs=(s,)) as pool:
                rows = pool.map(_one, tasks, chunksize=1)
        else:
            _init(s)
            rows = [_one(t) for t in tasks]
        ok = [r for r in rows if r["opt"] is not None]
        opt = np.array([r["opt"] for r in ok])
        b6 = np.array([r["B6"] for r in ok])
        ub = np.array([r["UB"] for r in ok])
        assert np.all(b6 <= opt + 2.0), "reference above the exact optimum"
        assert np.all(ub + 2.0 >= opt), "bound below the exact optimum"
        pos = opt > 0
        summ = {
            "setup": s, "episodes": len(rows), "solved": len(ok),
            "with_key": int(pos.sum()),
            "max_schedules": int(max(r["schedules"] for r in ok)) if ok else 0,
            "opt_mean": float(opt.mean()),
            "B6_over_opt": float(b6.sum() / max(opt.sum(), 1.0)),
            "B6_optimal_fraction": float(np.mean(b6[pos] >= opt[pos] * (1 - 1e-9)))
            if pos.any() else 1.0,
            "B6_worst_ratio": float((b6[pos] / opt[pos]).min()) if pos.any() else 1.0,
            "opt_over_UB": float(opt.sum() / max(ub.sum(), 1.0)),
            "seconds": time.time() - t0,
        }
        for p in POLICIES:
            v = np.array([r[p] for r in ok])
            assert np.all(v <= opt + 2.0), f"{p} above the exact optimum"
            summ[p + "_over_opt"] = float(v.sum() / max(opt.sum(), 1.0))
        table[name] = {"summary": summ, "rows": rows}
        print(f"{name:<18} solved {len(ok)}/{len(rows)}  "
              f"B6/OPT {summ['B6_over_opt']*100:6.2f}%  "
              f"optimal in {summ['B6_optimal_fraction']*100:5.1f}%  "
              f"worst {summ['B6_worst_ratio']*100:5.1f}%  "
              f"OPT/UB {summ['opt_over_UB']*100:5.1f}%  "
              + "  ".join(f"{p[:2]} {summ[p + '_over_opt']*100:5.1f}%" for p in POLICIES)
              + f"  ({summ['seconds']:.0f} s)", flush=True)
        with open(args.out, "w") as fh:
            json.dump({"args": vars(args), "table": table}, fh, indent=1)
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
