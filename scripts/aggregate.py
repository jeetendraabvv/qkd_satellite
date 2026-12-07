"""Combine the PPO runs with the baseline battery into the paper's statistics.

Every PPO result file was evaluated on the same held-out episodes as the
matching battery, so all comparisons here are paired episode by episode.

For each group of training seeds this reports

  * key per day as a percentage of the perfect-information reference B6 and of
    the certified bound UB, per seed, with the mean and a t-interval ACROSS
    SEEDS;
  * the paired comparison with the strongest heuristic: ratio of means with a
    bootstrap interval over episodes, Wilcoxon signed-rank p, for the
    seed-averaged policy and for every seed separately.

Run:  python scripts/aggregate.py     -> results/tables/summary.json
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.common import TABLES, paired_test                         # noqa: E402

HEUR = ["B1_static", "B2_greedy_elev", "B3_greedy_rate", "B4_round_robin",
        "B5_prop_fair"]


def load(name):
    p = os.path.join(TABLES, name)
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def t_interval(x) -> dict:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return {"mean": float(x.mean()), "ci95": 0.0, "n": len(x),
                "min": float(x.min()), "max": float(x.max())}
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return {"mean": float(x.mean()), "ci95": float(h), "sd": float(x.std(ddof=1)),
            "n": len(x), "min": float(x.min()), "max": float(x.max())}


def holm(pvals) -> list:
    """Holm step-down adjusted p-values (family-wise error control)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj.tolist()


def planner_rows(batteries: dict) -> dict:
    """The finite-key planner against the heuristics and the reference in
    every condition for which a battery exists."""
    rows = {}
    for name, bat in batteries.items():
        if bat is None or "FK_planner" not in bat["results"]:
            continue
        res = bat["results"]
        ref = np.array(res["B6_reference"]["distilled_bits"]["values"])
        ub = np.array(res["UB"]["distilled_bits"]["values"])
        fk = np.array(res["FK_planner"]["distilled_bits"]["values"])
        best = max(HEUR, key=lambda k: res[k]["distilled_bits"]["mean"])
        hb = np.array(res[best]["distilled_bits"]["values"])
        rows[name] = {
            "key_per_day": float(fk.mean()),
            "pct_of_reference": float(fk.sum() / max(ref.sum(), 1.0) * 100),
            "pct_of_bound": float(fk.sum() / max(ub.sum(), 1.0) * 100),
            "strongest_heuristic": best,
            "heuristic_pct_of_reference": float(hb.sum() / max(ref.sum(), 1.0) * 100),
            "vs_heuristic": paired_test(fk, hb),
            "vs_reference": paired_test(fk, ref),
            "episodes_above_reference": float((fk > ref + 1).mean()),
            "handovers": res["FK_planner"]["handovers"]["mean"],
            "zero_key_days": res["FK_planner"].get("zero_key_days"),
            "jain_of_mean": res["FK_planner"].get("jain_of_mean"),
        }
    names = list(rows)
    ps = [rows[n]["vs_heuristic"]["wilcoxon_p"] for n in names]
    ps = [1.0 if np.isnan(p) else p for p in ps]
    for n, a in zip(names, holm(ps)):
        rows[n]["vs_heuristic"]["holm_p"] = a
    return rows


def seeds_of(pattern):
    runs = []
    for p in sorted(glob.glob(os.path.join(TABLES, pattern))):
        with open(p) as fh:
            runs.append(json.load(fh))
    return runs


def group(runs, battery, n_eps=None) -> dict:
    """Statistics of one group of seeds against one battery."""
    if not runs or battery is None:
        return None
    res = battery["results"]
    ref = np.array(res["B6_reference"]["distilled_bits"]["values"])
    ub = np.array(res["UB"]["distilled_bits"]["values"])
    best = max(HEUR, key=lambda k: res[k]["distilled_bits"]["mean"])
    hb = np.array(res[best]["distilled_bits"]["values"])
    vals = np.array([r["result"]["distilled_bits"]["values"] for r in runs])
    assert vals.shape[1] == len(ref), "PPO and battery episodes differ"
    per_seed = [paired_test(v, hb) for v in vals]
    out = {
        "n_seeds": len(runs), "episodes": int(len(ref)),
        "strongest_heuristic": best,
        "key_per_day": t_interval(vals.mean(axis=1)),
        "pct_of_reference": t_interval(vals.sum(axis=1) / ref.sum() * 100),
        "pct_of_bound": t_interval(vals.sum(axis=1) / ub.sum() * 100),
        "pct_of_reference_per_seed": (vals.sum(axis=1) / ref.sum() * 100).tolist(),
        "vs_heuristic_seed_mean": paired_test(vals.mean(axis=0), hb),
        "vs_heuristic_per_seed": per_seed,
        "seeds_above_heuristic": int(sum(t["ratio"] > 1 for t in per_seed)),
        "seeds_significant_p05": int(sum(t["ratio"] > 1 and t["wilcoxon_p"] < 0.05
                                         for t in per_seed)),
        "episodes_above_reference": float((vals > ref[None, :] + 1).mean()),
        "max_over_bound": float((vals / np.maximum(ub[None, :], 1)).max()),
        "train_minutes": t_interval([r["train_seconds"] / 60 for r in runs]),
    }
    for k in ("handovers", "acquisitions", "dead_time_fraction",
              "handover_time_fraction", "block_completion_rate", "jain_of_mean",
              "zero_key_days", "raw_sifted_total", "key_asymptotic_bits",
              "key_per_pass_bits"):
        v = [r["result"][k]["mean"] if isinstance(r["result"][k], dict)
             else r["result"][k] for r in runs]
        out[k] = t_interval(v)
    out["per_station_bits_mean"] = np.mean(
        [r["result"]["per_station_bits_mean"] for r in runs], axis=0).tolist()
    if "timing" in runs[0]:
        out["timing"] = {k: (float(np.mean([r["timing"][k] for r in runs]))
                             if isinstance(runs[0]["timing"][k], (int, float))
                             else runs[0]["timing"][k]) for k in runs[0]["timing"]}
    return out


def main():
    e3 = load("e3_baselines.json")
    e8 = load("e8_sensitivity.json")
    sens = e8["table"] if e8 else {}
    out = {}

    out["main"] = group(seeds_of("ppo_india_m1_era5_none_seed*.json"), e3)
    for a in ("no_block", "no_forecast", "no_shaping", "myopic"):
        out[f"ablate_{a}"] = group(
            seeds_of(f"ppo_india_m1_era5_{a}_seed*.json"), e3)
    out["synthetic_trained"] = group(
        seeds_of("ppo_india_m1_synthetic_none_seed*.json"), e3)
    out["july"] = group(seeds_of("ppo_india_m7_era5_none_seed*.json"),
                        sens.get("month_jul"))
    out["europe"] = group(seeds_of("ppo_europe_m1_era5_none_seed*.json"),
                          sens.get("europe"))
    out["h72"] = group(seeds_of("ppo_india_m1_era5_none_h72_seed*.json"),
                       sens.get("horizon_72h"))
    out["h72_no_block"] = group(
        seeds_of("ppo_india_m1_era5_no_block_h72_seed*.json"),
        sens.get("horizon_72h"))

    # the 24 h policy scored, without retraining, under changed conditions
    main_runs = seeds_of("ppo_india_m1_era5_none_seed*.json")
    out["transfer"] = {}
    for name in (main_runs[0].get("transfer", {}) if main_runs else {}):
        fake = [{"result": r["transfer"][name], "train_seconds": r["train_seconds"]}
                for r in main_runs]
        out["transfer"][name] = group(fake, sens.get(name))

    # paired ablation contrasts on common seeds (ablation minus full model)
    full = {r["args"]["seed"]: r for r in main_runs}
    out["ablation_contrast"] = {}
    for a in ("no_block", "no_forecast", "no_shaping", "myopic"):
        runs = seeds_of(f"ppo_india_m1_era5_{a}_seed*.json")
        d = [(r["result"]["distilled_bits"]["mean"]
              / full[r["args"]["seed"]]["result"]["distilled_bits"]["mean"] - 1) * 100
             for r in runs if r["args"]["seed"] in full]
        if d:
            out["ablation_contrast"][a] = t_interval(d)

    # the finite-key planner in every condition, Holm-adjusted across them
    e4 = load("e4_slew_sweep.json") or {}
    bats = {"main": e3, **sens}
    for net, sweep in (e4.get("table") or {}).items():
        for slew, bat in sweep.items():
            if isinstance(bat, dict) and "results" in bat:
                bats[f"slew_{net}_{slew}"] = bat
    out["planner"] = planner_rows(bats)

    # main condition: the learned policy against the planner, and a Holm
    # correction over the family of comparisons the paper draws from it
    if out["main"] and e3 and "FK_planner" in e3["results"]:
        res = e3["results"]
        fk = np.array(res["FK_planner"]["distilled_bits"]["values"])
        vals = np.array([r["result"]["distilled_bits"]["values"] for r in main_runs])
        out["main"]["vs_planner_seed_mean"] = paired_test(vals.mean(axis=0), fk)
        out["main"]["seeds_above_planner"] = int(
            sum(v.sum() > fk.sum() for v in vals))
        fam = {f"planner_vs_{h}": paired_test(
            fk, res[h]["distilled_bits"]["values"])["wilcoxon_p"] for h in HEUR}
        fam["ppo_vs_" + out["main"]["strongest_heuristic"]] = \
            out["main"]["vs_heuristic_seed_mean"]["wilcoxon_p"]
        fam["ppo_vs_planner"] = out["main"]["vs_planner_seed_mean"]["wilcoxon_p"]
        keys = list(fam)
        out["main_family_holm"] = dict(zip(keys, holm([fam[k] for k in keys])))
        out["main_family_raw"] = fam

    with open(os.path.join(TABLES, "summary.json"), "w") as fh:
        json.dump(out, fh, indent=1)

    def line(name, g):
        if not g:
            return
        v = g["vs_heuristic_seed_mean"]
        print(f"{name:<22} n={g['n_seeds']:<2} "
              f"%ref {g['pct_of_reference']['mean']:5.1f} +/- {g['pct_of_reference']['ci95']:4.1f} "
              f"[{g['pct_of_reference']['min']:5.1f},{g['pct_of_reference']['max']:5.1f}]  "
              f"%UB {g['pct_of_bound']['mean']:5.1f}  "
              f"vs {g['strongest_heuristic'][:2]}: x{v['ratio']:.3f} "
              f"[{v['ratio_ci95'][0]:.3f},{v['ratio_ci95'][1]:.3f}] p={v['wilcoxon_p']:.2g}  "
              f"seeds> {g['seeds_above_heuristic']}/{g['n_seeds']} "
              f"(sig {g['seeds_significant_p05']})  hand {g['handovers']['mean']:.1f}")

    for k, g in out.items():
        if k in ("transfer", "ablation_contrast", "planner", "main_family_holm",
                 "main_family_raw"):
            continue
        line(k, g)
    for k, g in out["transfer"].items():
        line("transfer:" + k, g)
    for k, g in out["ablation_contrast"].items():
        print(f"contrast {k:<12} {g['mean']:+6.1f}% +/- {g['ci95']:.1f}  (n={g['n']})")
    for k, r in out["planner"].items():
        v = r["vs_heuristic"]
        print(f"planner {k:<22} %ref {r['pct_of_reference']:5.1f}  "
              f"best heur {r['strongest_heuristic'][:2]} "
              f"{r['heuristic_pct_of_reference']:5.1f}  x{v['ratio']:.3f} "
              f"[{v['ratio_ci95'][0]:.3f},{v['ratio_ci95'][1]:.3f}] "
              f"holm p={v['holm_p']:.2g}")
    for k, v in out.get("main_family_holm", {}).items():
        print(f"holm  {k:<28} p={v:.3g}")
    print("written: results/tables/summary.json")


if __name__ == "__main__":
    main()
