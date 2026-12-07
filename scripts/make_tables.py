"""Write the body rows of every results table of the paper as LaTeX.

Reads results/tables/*.json and writes results/latex/<table>.tex, one file of
table rows per table, which the manuscript includes with \\input.  Also prints
the handful of derived numbers the prose quotes.

Run:  python scripts/make_tables.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.common import RESULTS, TABLES                            # noqa: E402

OUT = os.path.join(RESULTS, "latex")
HEUR = ["B1_static", "B2_greedy_elev", "B3_greedy_rate", "B4_round_robin",
        "B5_prop_fair"]
LABEL = {"B1_static": "B1 static", "B2_greedy_elev": "B2 max elevation",
         "B3_greedy_rate": "B3 max rate", "B4_round_robin": "B4 round robin",
         "B5_prop_fair": "B5 proportional fair",
         "FK_planner": "FK planner (this work)", "B6_reference": "B6 reference"}


def load(name):
    p = os.path.join(TABLES, name)
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def write(name, rows):
    with open(os.path.join(OUT, name + ".tex"), "w") as fh:
        fh.write("\n".join(rows) + "\n")
    print(f"  {name}.tex  ({len(rows)} rows)")


def sci(x, d=2):
    return f"\\num{{{x:.{d}e}}}"


def thousands(x):
    return f"{x:,.0f}".replace(",", "\\,")


def pct(x, d=0):
    return f"{x:.{d}f}\\,\\%"


def best_heur(res):
    return max(HEUR, key=lambda k: res[k]["distilled_bits"]["mean"])


def t_cliff(e5, e6):
    write("cliff", [f"{r['loss_db']:.0f} & {sci(10 ** (-r['loss_db'] / 10))} & "
                    f"{thousands(r['asym_bps'])} & {r['cliff_s']:.1f} \\\\"
                    for r in e5["cliff"]])
    write("aperture", [
        f"{r['diameter_m']:.1f} & {r['loss_db_90']:.2f} & {r['loss_db_30']:.2f} & "
        f"{thousands(r['rate_bps_90'])} & {r['cliff_s_90']:.1f} & "
        + f"{r['cliff_s_30']:,.1f}".replace(",", "\\,") + " \\\\"
        for r in e6["rows"]])


def t_main(e3, sm):
    res = e3["results"]
    ref = res["B6_reference"]["distilled_bits"]["mean"]
    ub = res["UB"]["distilled_bits"]["mean"]
    u = 1e6
    rows = []
    for n in HEUR + ["FK_planner", "B6_reference"]:
        r = res[n]
        rows.append(f"{LABEL[n]} & {sci(r['raw_sifted_total']['mean'])} & "
                    f"{sci(r['key_asymptotic_bits']['mean'])} & "
                    f"{sci(r['key_per_pass_bits']['mean'])} & "
                    f"{sci(r['distilled_bits']['mean'])} & "
                    f"{r['distilled_bits']['mean'] / r['key_asymptotic_bits']['mean']:.2f} \\\\")
    write("decomposition", rows)

    def row(n):
        r, d = res[n], res[n]["distilled_bits"]
        return (f"{LABEL[n]} & ${d['mean'] / u:.2f} \\pm {d['ci95'] / u:.2f}$ & "
                f"{d['mean'] / ref * 100:.1f} & {d['mean'] / ub * 100:.1f} & "
                f"{r['acquisitions']['mean']:.1f} & {r['handovers']['mean']:.1f} & "
                f"{pct(r['dead_time_fraction']['mean'] * 100)} & "
                f"{r['jain_of_mean']:.2f} & {pct(r['zero_key_days'] * 100)} \\\\")
    rows = [row(n) for n in HEUR] + ["\\midrule"]
    g = sm.get("main") if sm else None
    if g:
        k = g["key_per_day"]
        rows += [f"PPO, {g['n_seeds']} seeds & ${k['mean'] / u:.2f} \\pm {k['ci95'] / u:.2f}$ & "
                 f"${g['pct_of_reference']['mean']:.1f} \\pm {g['pct_of_reference']['ci95']:.1f}$ & "
                 f"{g['pct_of_bound']['mean']:.1f} & {g['acquisitions']['mean']:.1f} & "
                 f"{g['handovers']['mean']:.1f} & {pct(g['dead_time_fraction']['mean'] * 100)} & "
                 f"{g['jain_of_mean']['mean']:.2f} & {pct(g['zero_key_days']['mean'] * 100)} \\\\"]
    rows += [row("FK_planner"), "\\midrule", row("B6_reference"),
             f"UB certified bound & {ub / u:.2f} & {ub / ref * 100:.0f} & 100 & & & & & \\\\"]
    write("main", rows)


def t_slew(e4):
    rows = []
    for net in ("india", "europe"):
        tab = e4["table"][net]
        oms = sorted(tab, key=float)
        for i, om in enumerate(oms):
            r = tab[om]["results"]
            lead = f"\\multirow{{{len(oms)}}}{{*}}{{{net.capitalize()}}}" if i == 0 else ""
            cells = " & ".join(
                f"{r[n]['distilled_bits']['mean'] / 1e6:.2f} ({r[n]['handovers']['mean']:.1f})"
                for n in ("B1_static", "B3_greedy_rate", "B5_prop_fair",
                          "FK_planner", "B6_reference"))
            rows.append(f"{lead} & {float(om):g} & {cells} \\\\")
        if net == "india":
            rows.append("\\midrule")
    write("slew", rows)


def t_ablation(sm):
    g = sm["main"]
    best = g["strongest_heuristic"][:2]

    def line(label, x, contrast, n_above):
        p = x["pct_of_reference"]
        return (f"{label} & ${p['mean']:.1f} \\pm {p['ci95']:.1f}$ & "
                f"{p['min']:.0f} to {p['max']:.0f} & {contrast} & "
                f"{n_above} of {x['n_seeds']} \\\\")
    rows = [line(f"Full model ({g['n_seeds']} seeds)", g, "--",
                 g["seeds_above_heuristic"])]
    for a, lab in (("no_block", "No block state in observation"),
                   ("no_forecast", "No forecast in observation"),
                   ("no_shaping", "No reward shaping"),
                   ("myopic", "Myopic, $\\gamma = 0$")):
        x, c = sm.get(f"ablate_{a}"), sm["ablation_contrast"].get(a)
        if x:
            rows.append(line(lab, x, f"${c['mean']:+.0f} \\pm {c['ci95']:.0f}$\\,\\%",
                             x["seeds_above_heuristic"]))
    write("ablation", rows)
    return best


SENS = [("main", "Main"), ("mask_15", "Mask \\SI{15}{\\degree}"),
        ("mask_25", "Mask \\SI{25}{\\degree}"),
        ("alt_600", "Altitude \\SI{600}{\\kilo\\metre}"),
        ("all_passes", "Day and night passes"), ("month_apr", "April"),
        ("month_jul", "July"), ("month_oct", "October"),
        ("horizon_72h", "Horizon \\SI{72}{\\hour}"),
        ("lag_3h", "Forecast lag \\SI{3}{\\hour}"),
        ("lag_6h", "Forecast lag \\SI{6}{\\hour}"),
        ("noise_0.30", "Forecast error doubled"), ("synthetic", "Synthetic cloud"),
        ("synthetic_anticorr", "Synthetic, anti-correlated regions"),
        ("aperture_1m", "Ground aperture \\SI{1}{\\metre}"),
        ("europe", "Europe, January"), ("europe_jul", "Europe, July")]


def t_sensitivity(e8, sm):
    tab, rows = e8["table"], []
    retr = {"month_jul": "july", "europe": "europe", "horizon_72h": "h72"}
    for key, lab in SENS:
        if key not in tab:
            continue
        r = tab[key]["results"]
        ref = r["B6_reference"]["distilled_bits"]["mean"]

        def p(n):
            return pct(r[n]["distilled_bits"]["mean"] / ref * 100)

        def ppo(g):
            if not g:
                return "--"
            q = g["pct_of_reference"]
            return f"${q['mean']:.0f} \\pm {q['ci95']:.0f}$\\,\\%"
        tr = sm["main"] if key == "main" else sm["transfer"].get(key)
        rows.append(f"{lab} & {ref / 1e6:.2f} & "
                    f"{pct(tab[key]['reference_over_bound'] * 100)} & {p('B1_static')} & "
                    f"{p(best_heur(r))} & {p('FK_planner')} & {ppo(tr)} & "
                    f"{ppo(sm.get(retr.get(key, '')))} \\\\")
    write("sensitivity", rows)


def t_exact(e9):
    lab = {"n2_dt20": "2 stations, \\SI{20}{\\second}",
           "n2_dt10": "2 stations, \\SI{10}{\\second}",
           "n2_dt20_slew0.5": "2 stations, \\SI{20}{\\second}, \\SI{0.5}{\\degree\\per\\second}",
           "n2_dt20_jul": "2 stations, \\SI{20}{\\second}, July",
           "n3_dt30": "3 stations, \\SI{30}{\\second}",
           "n3_dt20": "3 stations, \\SI{20}{\\second}",
           "n3_dt30_slew0.5": "3 stations, \\SI{30}{\\second}, \\SI{0.5}{\\degree\\per\\second}"}
    rows = []
    for k, l in lab.items():
        if k not in e9["table"]:
            continue
        s = e9["table"][k]["summary"]
        rows.append(f"{l} & {s['solved']} & {sci(s['max_schedules'], 1)} & "
                    f"{s['B6_over_opt'] * 100:.2f} & {pct(s['B6_optimal_fraction'] * 100)} & "
                    f"{s['opt_over_UB'] * 100:.1f} & {s['B5_prop_fair_over_opt'] * 100:.1f} & "
                    f"{s['FK_planner_over_opt'] * 100:.1f} \\\\")
    write("exact", rows)


def t_scaling(e10):
    tab, rows = e10["table"], []
    for k in sorted(tab, key=lambda k: tab[k]["n_stations"]):
        r, c = tab[k]["results"], tab[k]["decision_cost"]
        ref = r["B6_reference"]["distilled_bits"]["mean"]
        rows.append(f"{tab[k]['n_stations']} & {ref / 1e6:.2f} & "
                    f"{pct(tab[k]['reference_over_bound'] * 100)} & "
                    f"{pct(r['B1_static']['distilled_bits']['mean'] / ref * 100)} & "
                    f"{pct(r[best_heur(r)]['distilled_bits']['mean'] / ref * 100)} & "
                    f"{pct(r['FK_planner']['distilled_bits']['mean'] / ref * 100)} & "
                    f"{c['ms_per_replan_mean']:.0f} & {c['ms_per_replan_max']:.0f} \\\\")
    write("scaling", rows)


def t_planner_ablation(e11):
    tab = e11["table"]
    conds = [c for c in ("main", "horizon_72h", "month_jul", "europe",
                         "aperture_0.3m", "slew_0.25", "n2") if c in tab]
    lab = {"full": "Full planner", "no_recourse": "No recourse",
           "no_future": "No future term", "plan_once": "Plan once per pass",
           "single": "One station per pass",
           "surrogate": "Additive score (no threshold)"}
    rows = []
    for v, l in lab.items():
        cells = []
        for c in conds:
            r = tab[c]["results"]
            if v == "full":
                cells.append(f"{r[v]['mean'] / 1e6:.2f}")
            else:
                cells.append(f"{(r[v]['vs_full']['ratio'] - 1) * 100:+.1f}\\,\\%")
        rows.append(f"{l} & " + " & ".join(cells) + " \\\\")
        if v == "full":
            rows.append("\\midrule")
    write("planner_ablation", rows)
    print("   columns:", conds)


def main():
    os.makedirs(OUT, exist_ok=True)
    e3, e4, e5, e6 = (load(f) for f in ("e3_baselines.json", "e4_slew_sweep.json",
                                        "e5_finite_key.json", "e6_aperture.json"))
    e8, e9, e10, e11 = (load(f) for f in ("e8_sensitivity.json", "e9_exact.json",
                                          "e10_scaling.json",
                                          "e11_planner_ablation.json"))
    sm = load("summary.json")
    t_cliff(e5, e6)
    t_main(e3, sm)
    t_slew(e4)
    if sm and sm.get("main"):
        t_ablation(sm)
        t_sensitivity(e8, sm)
    for f, d in ((t_exact, e9), (t_scaling, e10), (t_planner_ablation, e11)):
        if d:
            f(d)


if __name__ == "__main__":
    main()
