"""E7 -- the closed-form break-even rule against a numerical evaluation.

The closed-form rule says a handover from station a to station b pays when

    T_re(a, b)  <  T_rem * (1 - R_a / R_b),

with R the INSTANTANEOUS key rates and T_rem the remaining co-visible time.  It
treats both rates as constant over the rest of the window.  Real rates change
with elevation by more than an order of magnitude within a pass, so this script
checks the rule against the same decision made with the time-varying clear-sky
rates integrated to the end of the pass:

    switch  iff  integral of R_b after the dead time  >  integral of R_a.

Every co-visible instant of the held-out geometry and every ordered pair of
co-visible stations is one decision.

Run:  python scripts/e7_breakeven.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.common import TABLES, build_env, setup                    # noqa: E402


def analyse(s: dict, stride: int = 2) -> dict:
    env = build_env(s)
    sc, dt = env.sc, env.sc.geom.dt_s
    rows = {k: [] for k in ("ana", "num", "regret_ana", "ratio", "b_rising",
                            "t_rem", "dead")}
    for a0, a1 in sc.segments:
        R = sc.rate_clear[a0:a1]                       # (n, N) bit/s, clear sky
        vis = sc.visible[a0:a1]
        n = a1 - a0
        tail = np.cumsum(R[::-1], axis=0)[::-1] * dt   # key from step i to the end
        tail = np.vstack([tail, np.zeros((1, sc.n))])
        for i in range(0, n, stride):
            up = np.flatnonzero(vis[i])
            for a in up:
                for b in up:
                    if a == b or R[i, a] <= 0 or R[i, b] <= 0:
                        continue
                    dead = sc.retarget_seconds(a0 + i, a + 1, b + 1)
                    t_rem = float((vis[i:, a] & vis[i:, b]).sum() * dt)
                    ana = dead < t_rem * (1.0 - R[i, a] / R[i, b])
                    k_lock = min(i + int(np.ceil(dead / dt)), n)
                    g_sw, g_st = tail[k_lock, b], tail[i, a]
                    num = g_sw > g_st
                    best = max(g_sw, g_st)
                    got = g_sw if ana else g_st
                    rows["ana"].append(ana)
                    rows["num"].append(num)
                    rows["regret_ana"].append((best - got) / max(best, 1e-9))
                    rows["ratio"].append(R[i, a] / R[i, b])
                    rows["b_rising"].append(sc.delev[a0 + i, b] > 0)
                    rows["t_rem"].append(t_rem)
                    rows["dead"].append(dead)
    r = {k: np.array(v) for k, v in rows.items()}
    ana, num = r["ana"].astype(bool), r["num"].astype(bool)

    def block(m):
        if m.sum() == 0:
            return None
        return {"decisions": int(m.sum()),
                "agreement": float((ana[m] == num[m]).mean()),
                "rule_switches_wrongly": float((ana[m] & ~num[m]).mean()),
                "rule_stays_wrongly": float((~ana[m] & num[m]).mean()),
                "numerical_switch_fraction": float(num[m].mean()),
                "mean_key_lost_by_rule": float(r["regret_ana"][m].mean())}

    better = r["ratio"] < 1.0
    rising = r["b_rising"].astype(bool)
    return {"setup": s,
            "all": block(np.ones_like(ana)),
            "candidate_better_now": block(better),
            "candidate_worse_now_but_rising": block(~better & rising),
            "candidate_worse_now_and_setting": block(~better & ~rising),
            "candidate_better_now_and_rising": block(better & rising),
            "candidate_better_now_but_setting": block(better & ~rising)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = {}
    for omega in (0.25, 1.0, 5.0):
        out[str(omega)] = analyse(setup(slew=omega))
        print(f"\nomega = {omega} deg/s")
        for k, v in out[str(omega)].items():
            if k != "setup" and v:
                print(f"  {k:<34} n={v['decisions']:>7}  agree {v['agreement']*100:5.1f}%  "
                      f"wrong switch {v['rule_switches_wrongly']*100:5.1f}%  "
                      f"wrong stay {v['rule_stays_wrongly']*100:5.1f}%  "
                      f"key lost {v['mean_key_lost_by_rule']*100:5.1f}%")
    path = args.out or os.path.join(TABLES, "e7_breakeven.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nwritten: {path}")


if __name__ == "__main__":
    main()
