"""Numerical check of the two additive majorants of the finite-key length.

For random pooled blocks (one to six intervals of random loss and duration)
verifies

    ell(block) <= sum_i n_i * u(eta_i)                         (asymptotic)
    ell(block) <= sum_i n_i * [s0 + rho * s1 - leak](eta_i)     (finite size)

where rho is evaluated at a block size no smaller than the block's own.  These
inequalities are what make `Planner.upper_bound` a certified bound.

Run:  python scripts/check_bound.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.common import CALIBRATED_QKD                            # noqa: E402
from src.qkd import (BlockCounts, finite_size_factor,                # noqa: E402
                     key_upper_bound_per_pulse, key_upper_bound_terms,
                     secret_key_length)


def main(trials: int = 20000):
    p, rng = CALIBRATED_QKD, np.random.default_rng(0)
    worst1 = worst2 = -np.inf
    tight = []
    for _ in range(trials):
        bc, etas, ns = BlockCounts(), [], []
        for _ in range(rng.integers(1, 7)):
            eta, n = 10 ** (-rng.uniform(1.8, 4.5)), 10 ** rng.uniform(7.5, 11.5)
            bc.add(eta, n, p)
            etas.append(eta)
            ns.append(n)
        etas, ns = np.array(etas), np.array(ns)
        ell = secret_key_length(bc, p)
        ub1 = float(np.sum(key_upper_bound_per_pulse(etas, p) * ns))
        rho = finite_size_factor(bc.sifted_z * rng.uniform(1.0, 3.0), etas.max(), p)
        s0, s1, leak = key_upper_bound_terms(etas, p)
        ub2 = float(np.sum(np.maximum(s0 + rho * s1 - leak, 0.0) * ns))
        worst1, worst2 = max(worst1, ell - ub1), max(worst2, ell - ub2)
        if ell > 0:
            tight.append(ell / min(ub1, ub2))
    print(f"{trials} random pooled blocks")
    print(f"  max(ell - asymptotic majorant)  = {worst1:.1f} bits")
    print(f"  max(ell - finite-size majorant) = {worst2:.1f} bits")
    print(f"  ell / bound where ell > 0: median {np.median(tight):.2f}, "
          f"max {np.max(tight):.3f}")
    assert worst1 <= 0 and worst2 <= 0, "a majorant was violated"
    print("  both inequalities hold on every block")


if __name__ == "__main__":
    main()
