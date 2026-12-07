"""Independent check of the finite-key layer against SatQuMA.

SatQuMA (Sidhu et al., University of Strathclyde,
https://github.com/cnqo-qcomms/SatQuMA) implements the same two-decoy
efficient-BB84 bound of Lim et al. (2014).  This script feeds identical
detection and error counts to SatQuMA's own routines (Hoeffding option, block
error correction) and to `src.qkd.secret_key_length`, over a grid of channel
transmittance and block size, and reports the difference.

SatQuMA draws the key from the basis it calls X and estimates parameters in Z;
this code does the opposite, so the two bases are swapped on the way in.

Run:  git clone https://github.com/cnqo-qcomms/SatQuMA /tmp/SatQuMA
      python scripts/check_satquma.py --satquma /tmp/SatQuMA
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts.common import CALIBRATED_QKD, TABLES                     # noqa: E402
from src.qkd import BlockCounts, secret_key_length                    # noqa: E402


def satquma_length(bc: BlockCounts, p, F, M, clip: bool = False) -> float:
    mu, P = p.intensities, p.probs
    eps_s, eps_c = p.eps_sec, p.eps_cor
    nK, nP = bc.n_z, bc.n_x                    # key basis, parameter basis
    mK, mP = bc.m_z, bc.m_x
    nKmin, nKplus = F.nXZpm_HB(mu, P, nK, nK.sum(), eps_s)
    nPmin, nPplus = F.nXZpm_HB(mu, P, nP, nP.sum(), eps_s)
    mPmin, mPplus = F.mXZpm_HB(mu, P, mP, mP.sum(), eps_s)
    tiny = 1e-60
    sK0 = max(F.s0(mu, P, nKmin), tiny)
    sP0 = max(F.s0(mu, P, nPmin), tiny)
    sK1 = max(F.s1(mu, P, nKmin, nKplus, sK0), tiny)
    sP1 = max(F.s1(mu, P, nPmin, nPplus, sP0), tiny)
    if clip:      # a count cannot be negative; SatQuMA does not use this
        mPmin = np.maximum(mPmin, 0.0)
    vP1 = min(max(F.vxz1(mu, P, mPmin, mPplus), tiny), mP.sum())
    ratio = min(vP1 / sP1, 1 - 1e-12)
    qber = mK.sum() / nK.sum()
    leak = p.f_ec * nK.sum() * M.h(qber)
    phi = min(ratio + M.gamma(eps_s, ratio, sP1, sK1), 0.5)
    ell = (sK0 + sK1 * (1 - M.h(phi)) - leak
           - 6 * math.log(21.0 / eps_s, 2) - math.log(2.0 / eps_c, 2))
    return max(ell, 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--satquma", required=True, help="path to a SatQuMA clone")
    ap.add_argument("--out", default=os.path.join(TABLES, "satquma_check.json"))
    args = ap.parse_args()
    sys.path.insert(0, os.path.abspath(args.satquma))
    from key.protocols import func_efficient_BB84 as F
    from key import maths as M

    p = CALIBRATED_QKD
    rows = []
    for loss_db in (20, 25, 30, 35, 40):
        eta = 10 ** (-loss_db / 10)
        for log_n in np.arange(8.0, 12.01, 0.25):
            bc = BlockCounts()
            bc.add(eta, 10 ** log_n, p)
            ours = secret_key_length(bc, p)
            theirs = satquma_length(bc, p, F, M)
            rows.append({"loss_db": loss_db, "log10_pulses": float(log_n),
                         "ours": ours, "satquma": float(theirs),
                         "satquma_clipped": float(
                             satquma_length(bc, p, F, M, clip=True))})
    both = [r for r in rows if r["ours"] > 0 and r["satquma"] > 0]
    rel = np.array([r["ours"] / r["satquma"] - 1 for r in both])
    one = [r for r in rows if (r["ours"] > 0) != (r["satquma"] > 0)]
    # threshold block size per loss, on a fine grid, for both codes
    thr = {}
    for loss_db in (20, 25, 30, 35, 40):
        eta = 10 ** (-loss_db / 10)
        t = {}
        for name in ("ours", "satquma"):
            lo, hi = 1e6, 1e14
            for _ in range(60):
                mid = math.sqrt(lo * hi)
                bc = BlockCounts()
                bc.add(eta, mid, p)
                v = secret_key_length(bc, p) if name == "ours" \
                    else satquma_length(bc, p, F, M)
                lo, hi = (lo, mid) if v > 0 else (mid, hi)
            t[name] = hi
        thr[loss_db] = t
    clipped = max(abs(r["ours"] - r["satquma_clipped"]) for r in rows)
    summ = {
        "max_abs_diff_bits_with_same_clipping": float(clipped),
        "points": len(rows), "both_positive": len(both),
        "positive_in_one_code_only": len(one),
        "rel_diff_median": float(np.median(rel)),
        "rel_diff_min": float(rel.min()), "rel_diff_max": float(rel.max()),
        "rel_diff_large_blocks_max_abs": float(max(
            abs(r["ours"] / r["satquma"] - 1) for r in both
            if r["log10_pulses"] >= 10.5)),
        "threshold_pulses": thr,
        "threshold_ratio_ours_over_satquma": {
            k: v["ours"] / v["satquma"] for k, v in thr.items()},
    }
    print(f"{len(rows)} blocks, {len(both)} with key in both codes, "
          f"{len(one)} with key in one code only")
    print(f"  (ours / SatQuMA - 1): median {summ['rel_diff_median']*100:+.2f}%, "
          f"range [{summ['rel_diff_min']*100:+.2f}%, {summ['rel_diff_max']*100:+.2f}%]")
    print(f"  blocks of >= 10^10.5 pulses: |diff| <= "
          f"{summ['rel_diff_large_blocks_max_abs']*100:.2f}%")
    print(f"  with the lower error bound clipped at zero in both: "
          f"max |diff| = {clipped:.1f} bits")
    for k, v in summ["threshold_ratio_ours_over_satquma"].items():
        print(f"  threshold at {k} dB: ours / SatQuMA = {v:.3f}")
    assert summ["rel_diff_large_blocks_max_abs"] < 0.01, \
        "the two codes disagree on large blocks"
    with open(args.out, "w") as fh:
        json.dump({"summary": summ, "rows": rows}, fh, indent=1)
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
