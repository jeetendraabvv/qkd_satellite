"""E5 -- the finite-key threshold.

Pointing time needed before the composable secret length turns positive, as a
function of link loss and of the protocol operating point.  The comparison of
raw sifted counts against distilled key across schedulers, which this script
used to hold, is now part of scripts/e3_baselines.py, where every schedule is
scored under asymptotic, per-pass and pooled accounting.

Run:  python scripts/e5_finite_key.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.common import CALIBRATED_QKD, TABLES                     # noqa: E402
from src.qkd import (QKDParams, asymptotic_key_rate_bps,              # noqa: E402
                     block_threshold_pulses)


def part_cliff():
    print("=" * 78)
    print("1.  THE FINITE-KEY CLIFF")
    print("=" * 78)
    p = CALIBRATED_QKD
    print(f"  operating point: mu={p.mu}, nu1={p.nu1}, p_z={p.p_z}, "
          f"f_rep={p.f_rep_hz/1e6:.0f} MHz, eps_sec={p.eps_sec:g}")
    print(f"\n{'loss dB':>9}{'asymptotic bps':>17}{'cliff (s)':>12}"
          f"{'cliff (sifted)':>17}")
    rows = []
    for loss in (20, 22, 25, 28, 30, 33, 35, 38):
        eta = 10 ** (-loss / 10.0)
        cliff_pulses = block_threshold_pulses(eta, p)
        rows.append(dict(loss_db=loss,
                         asym_bps=float(asymptotic_key_rate_bps(eta, p)),
                         cliff_s=float(cliff_pulses / p.f_rep_hz)))
        print(f"{loss:9d}{rows[-1]['asym_bps']:17.1f}{rows[-1]['cliff_s']:12.1f}"
              f"{cliff_pulses * p.p_z**2 * 1e-3:17.3e}")
    print("\n  A LEO pass offers roughly 200-400 s above the mask, of which only")
    print("  a fraction is at high elevation.  Wherever 'cliff (s)' exceeds that,")
    print("  a single pass cannot close a block and key MUST be carried across")
    print("  passes -- which is precisely the state no published scheduler holds.")

    print("\n  Cliff sensitivity to the protocol operating point (25 dB link):")
    eta = 10 ** (-2.5)
    print(f"{'p_z':>6}" + "".join(f"{f'({a},{b},{c})':>16}"
                                  for a, b, c in ((0.7, 0.2, 0.1),
                                                  (0.6, 0.25, 0.15),
                                                  (0.5, 0.3, 0.2))))
    sens = {}
    for pz in (0.5, 0.6, 0.7, 0.8, 0.9):
        line = f"{pz:>6}"
        for a, b, c in ((0.7, 0.2, 0.1), (0.6, 0.25, 0.15), (0.5, 0.3, 0.2)):
            q = QKDParams(p_z=pz, p_mu=a, p_nu1=b, p_nu2=c,
                          e_detector=p.e_detector,
                          dark_count_prob=p.dark_count_prob)
            v = block_threshold_pulses(eta, q) / q.f_rep_hz
            sens[f"{pz}_{a}"] = float(v)
            line += f"{v:15.1f}s"
        print(line)
    return rows, sens


def main():
    cliff_rows, sens = part_cliff()
    out = os.path.join(TABLES, "e5_finite_key.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump({"cliff": cliff_rows, "cliff_sensitivity": sens}, fh, indent=2)
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
