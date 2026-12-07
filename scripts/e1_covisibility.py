"""E1 -- co-visibility census and handover-profitability gate.

This is the GO/NO-GO experiment described in RESEARCH_PLAN.md section 4.
It answers, with real orbital propagation and no QKD assumptions:

  Q1  How often are >=2 Indian ground stations simultaneously above the mask?
  Q2  How long are those co-visible windows, and what look-angle separation
      does the optical terminal have to slew through?
  Q3  Given a slew rate, what fraction of network passes admit a *profitable*
      handover (i.e. a window longer than the retarget dead time)?

Run:
    python scripts/e1_covisibility.py --days 365 --network india_all
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from skyfield.api import load                                        # noqa: E402

from src.geometry import (compute_geometry, find_network_passes,     # noqa: E402
                          study_satellite, get_satellite_by_catnr)
from src.stations import get_network                                 # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")


def coarse_census(sat, stations, ts, t0, days: int, dt_s: float,
                  masks=(10.0, 15.0, 20.0, 25.0, 30.0), chunk_days: int = 5):
    """Chunked year-long elevation census (no separation tensor -> low memory)."""
    n = len(stations)
    tot = {m: np.zeros(n) for m in masks}
    pair = {m: np.zeros((n, n)) for m in masks}
    nup_hist = {m: np.zeros(n + 1, dtype=np.int64) for m in masks}
    passes_per_station = {m: 0 for m in masks}
    net_pass_count = 0
    net_pass_lengths = []
    max_elev_per_pass = []

    done = 0.0
    while done < days:
        span = min(chunk_days, days - done)
        t_chunk = ts.tt_jd(t0.tt + done)
        g = compute_geometry(sat, stations, t_chunk, span * 86400.0, dt_s,
                             ts=ts, with_separation=False)
        elev = g.elevation_deg
        for m in masks:
            up = elev >= m
            tot[m] += up.sum(axis=0) * dt_s
            nup_hist[m] += np.bincount(up.sum(axis=1), minlength=n + 1)
            for a in range(n):
                for b in range(a + 1, n):
                    s = float((up[:, a] & up[:, b]).sum()) * dt_s
                    pair[m][a, b] += s
                    pair[m][b, a] += s
        segs = find_network_passes(g, 10.0, min_len=2)
        net_pass_count += len(segs)
        for a, b in segs:
            net_pass_lengths.append((b - a) * dt_s)
            max_elev_per_pass.append(elev[a:b].max(axis=0))
        done += span

    return {
        "seconds_above": tot,
        "pair_seconds": pair,
        "n_up_hist": nup_hist,
        "net_pass_count": net_pass_count,
        "net_pass_lengths": np.array(net_pass_lengths),
        "max_elev_per_pass": np.array(max_elev_per_pass) if max_elev_per_pass
        else np.zeros((0, n)),
    }


def handover_analysis(sat, stations, ts, t0, days: int, mask: float,
                      slew_rates=(0.25, 0.5, 1.0, 2.0, 5.0),
                      settle_s: float = 3.0, acquire_s: float = 10.0,
                      max_passes: int = 400, chunk_days: int = 2):
    """Fine (1 s) analysis of network passes: separation angles and profitability."""
    n = len(stations)
    records = []
    done = 0.0
    while done < days and len(records) < max_passes:
        span = min(chunk_days, days - done)
        t_chunk = ts.tt_jd(t0.tt + done)
        g = compute_geometry(sat, stations, t_chunk, span * 86400.0, 1.0,
                             ts=ts, with_separation=True)
        for a, b in find_network_passes(g, mask, min_len=10):
            if len(records) >= max_passes:
                break
            up = g.elevation_deg[a:b] >= mask
            n_up = up.sum(axis=1)
            covis_s = int((n_up >= 2).sum())
            rec = {
                "duration_s": int(b - a),
                "covis_s": covis_s,
                "n_stations_seen": int((up.any(axis=0)).sum()),
                "max_elev": g.elevation_deg[a:b].max(axis=0).tolist(),
            }
            if covis_s > 0:
                idx = np.where(n_up >= 2)[0]
                seps, profitable = [], {r: False for r in slew_rates}
                for t in idx[:: max(1, len(idx) // 50)]:
                    vis = np.where(up[t])[0]
                    for i in range(len(vis)):
                        for j in range(i + 1, len(vis)):
                            seps.append(float(g.sep_deg[a + t, vis[i], vis[j]]))
                rec["sep_deg_mean"] = float(np.mean(seps)) if seps else 0.0
                rec["sep_deg_max"] = float(np.max(seps)) if seps else 0.0
                # profitability: is any co-visible window longer than the dead time?
                for r in slew_rates:
                    dead = rec["sep_deg_mean"] / r + settle_s + acquire_s
                    # need dead time plus a useful dwell (>= 60 s) inside the window
                    profitable[r] = covis_s > dead + 60.0
                rec["profitable"] = {str(r): bool(v) for r, v in profitable.items()}
            else:
                rec["sep_deg_mean"] = 0.0
                rec["sep_deg_max"] = 0.0
                rec["profitable"] = {str(r): False for r in slew_rates}
            records.append(rec)
        done += span
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--fine-days", type=int, default=30,
                    help="days analysed at 1 s resolution for the handover study")
    ap.add_argument("--dt", type=float, default=30.0, help="coarse census step (s)")
    ap.add_argument("--network", default="india_all")
    ap.add_argument("--alt-km", type=float, default=500.0)
    ap.add_argument("--catnr", type=int, default=None,
                    help="use a real CelesTrak object instead of a synthetic SSO")
    ap.add_argument("--mask", type=float, default=20.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ts = load.timescale()
    t0 = ts.utc(2026, 1, 1)
    stations = get_network(args.network)
    names = [s.short for s in stations]

    if args.catnr:
        sat = get_satellite_by_catnr(args.catnr, ts)
    else:
        sat = study_satellite(args.alt_km, ts=ts)
    print(f"satellite: {sat}\nstations : {names}\n")

    t_start = time.time()
    print(f"[1/2] coarse census: {args.days} d at {args.dt:.0f} s ...")
    cen = coarse_census(sat, stations, ts, t0, args.days, args.dt)
    t_coarse = time.time() - t_start

    print(f"[2/2] fine handover analysis: {args.fine_days} d at 1 s ...")
    t1 = time.time()
    recs = handover_analysis(sat, stations, ts, t0, args.fine_days, args.mask)
    t_fine = time.time() - t1

    # ---------------- report ----------------
    print("\n" + "=" * 78)
    print("E1  CO-VISIBILITY CENSUS")
    print("=" * 78)
    for m in (10.0, 15.0, 20.0, 25.0, 30.0):
        hrs = cen["seconds_above"][m] / 3600.0
        print(f"\n-- mask {m:.0f} deg --")
        print("  hours visible per station over %d d:" % args.days)
        for nm, h in zip(names, hrs):
            print(f"    {nm:<12s} {h:8.2f} h   ({h / args.days * 60:5.1f} min/day)")
        hist = cen["n_up_hist"][m]
        frac = hist / max(hist.sum(), 1)
        print("  fraction of time with k stations simultaneously up:")
        for k in range(min(len(hist), 5)):
            print(f"    k={k}: {frac[k]*100:6.2f}%")
        print(f"    k>=2: {frac[2:].sum()*100:6.2f}%")

    print(f"\n-- pairwise co-visible hours (mask {args.mask:.0f} deg, {args.days} d) --")
    P = cen["pair_seconds"][args.mask] / 3600.0
    print("            " + "".join(f"{n[:8]:>10}" for n in names))
    for i, nm in enumerate(names):
        print(f"{nm[:10]:<12}" + "".join(f"{P[i, j]:10.2f}" for j in range(len(names))))

    print("\n" + "=" * 78)
    print("E1  HANDOVER PROFITABILITY GATE")
    print("=" * 78)
    n_rec = len(recs)
    if n_rec:
        covis = np.array([r["covis_s"] for r in recs])
        print(f"  network passes analysed (mask {args.mask:.0f} deg): {n_rec}")
        print(f"  passes with >=2 stations co-visible: "
              f"{(covis > 0).sum()} ({(covis > 0).mean()*100:.1f}%)")
        print(f"  median co-visible window when it exists: "
              f"{np.median(covis[covis > 0]) if (covis > 0).any() else 0:.0f} s")
        seps = np.array([r["sep_deg_mean"] for r in recs if r["covis_s"] > 0])
        if len(seps):
            print(f"  mean look-angle separation: {seps.mean():.1f} deg "
                  f"(p90 {np.percentile(seps, 90):.1f} deg)")
        print("\n  PROFITABLE handover fraction vs slew rate:")
        for r in ("0.25", "0.5", "1.0", "2.0", "5.0"):
            f = np.mean([rec["profitable"].get(r, False) for rec in recs])
            flag = "GO " if f >= 0.10 else "no "
            print(f"    omega = {r:>4s} deg/s : {f*100:5.1f} %   [{flag}]")
        gate = np.mean([rec["profitable"].get("1.0", False) for rec in recs])
        verdict = ("PROCEED -- intra-pass handover can be the primary claim"
                   if gate >= 0.10 else
                   "PIVOT -- make cross-pass finite-key scheduling the primary claim")
        print(f"\n  >>> GATE (omega = 1 deg/s): {gate*100:.1f}% of passes "
              f"admit a profitable handover")
        print(f"  >>> {verdict}")

    print(f"\nruntime: coarse {t_coarse:.1f} s, fine {t_fine:.1f} s, "
          f"total {t_coarse + t_fine:.1f} s")

    out = args.out or os.path.join(RESULTS, "tables", "e1_covisibility.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump({
            "args": vars(args),
            "stations": names,
            "hours_above": {str(k): (v / 3600.0).tolist()
                            for k, v in cen["seconds_above"].items()},
            "pair_hours": {str(k): (v / 3600.0).tolist()
                           for k, v in cen["pair_seconds"].items()},
            "n_up_hist": {str(k): v.tolist() for k, v in cen["n_up_hist"].items()},
            "net_pass_count": cen["net_pass_count"],
            "handover_records": recs,
            "runtime_s": {"coarse": t_coarse, "fine": t_fine},
        }, fh, indent=2)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
