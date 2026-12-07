"""E11: which parts of the finite-key planner matter.

Variants, each on the same held-out episodes as the batteries:
  full          the planner as used in the paper
  no_recourse   scores every plan as a commitment, with no fallback if the
                first station turns out to be clouded
  no_future     ignores counts expected from later passes (future_share = 0)
  plan_once     plans at the start of a pass and never re-plans on new belief
  single        may only commit a pass to one station (max_subset = 1)
  surrogate     scores candidates by the additive surrogate, not by the
                finite-key length (no threshold awareness)

Run:  python scripts/e11_planner_ablation.py --episodes 200 --workers 8
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.common import (EVAL_SEED0, TABLES, build_env, mean_ci,    # noqa: E402
                            paired_test, setup)
from src.baselines import FiniteKeyPlanner, run_policy                # noqa: E402

VARIANTS = {
    "full": {},
    "no_recourse": dict(recourse=False),
    "no_future": dict(future_share=0.0),
    "plan_once": dict(replan_tol=np.inf),
    "single": dict(max_subset=1),
    "surrogate": dict(score="surrogate"),
}
CONDITIONS = {
    "main": {},
    "horizon_72h": dict(episode_hours=72.0),
    "month_jul": dict(month=7),
    "europe": dict(network="europe"),
    "aperture_0.3m": dict(aperture_m=0.3),
    "slew_0.25": dict(slew=0.25),
    "n2": dict(network="india_n2"),
}
_ENV = None


def _init(s):
    global _ENV
    _ENV = build_env(s)


def _one(seed):
    return {n: run_policy(_ENV, FiniteKeyPlanner(**kw), seed=seed)["distilled_bits"]
            for n, kw in VARIANTS.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(TABLES, "e11_planner_ablation.json"))
    args = ap.parse_args()

    table = {}
    for cname, over in CONDITIONS.items():
        s = setup(**over)
        seeds = [EVAL_SEED0 + i for i in range(args.episodes)]
        with mp.get_context("fork").Pool(args.workers, initializer=_init,
                                         initargs=(s,)) as pool:
            rows = pool.map(_one, seeds, chunksize=1)
        vals = {n: [r[n] for r in rows] for n in VARIANTS}
        table[cname] = {"setup": s, "results": {
            n: {**mean_ci(v), "values": v,
                "vs_full": paired_test(v, vals["full"])} for n, v in vals.items()}}
        print(f"{cname:<12}" + "  ".join(
            f"{n} {np.mean(v):.3e} (x{np.sum(v)/max(np.sum(vals['full']),1):.3f})"
            for n, v in vals.items()), flush=True)
        with open(args.out, "w") as fh:
            json.dump({"args": vars(args), "table": table}, fh, indent=1)
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
