"""E2 -- validation of the channel and protocol layers against published work.

Reference: Behera S.R. & Sinha U., EPJ Quantum Technol. 11:66 (2024),
correction EPJ Quantum Technol. 12:107 (2025), Tables 1, 4, 5.

Three independent checks, reported separately so a reviewer can see exactly
what is verified and what is calibrated:

  A. Geometric / diffraction rows -- computed from first principles, compared
     row-by-row with their Table 1.  No free parameters.
  B. Protocol layer -- two detector parameters (e_d, Y0) are fitted to the
     THREE published QBER values.  An over-determined fit that lands on all
     three validates the functional form of the decoy-state model.
  C. Key-rate shape -- their published key rates divided by our per-pulse rate
     must give the SAME implied source repetition rate at all three sites.
     Cross-site consistency validates the key-rate formula up to one unstated
     constant.

Run:  python scripts/e2_validate_channel.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.channel import (BEHERA_UPLINK, STUDY_DOWNLINK, Channel,   # noqa: E402
                         free_space_loss_db, make_site_optics,
                         rx_gain_db, tx_gain_db)
from src.qkd import (QKDParams, asymptotic_key_rate_per_pulse,      # noqa: E402
                     qber, block_threshold_pulses)
from src.stations import BEHERA_SITES, HANLE                        # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")

# Published values (correction article, Tables 4 and 5).
PUBLISHED = {
    "Hanle":    {"loss_db": 35.91, "qber_pct": 2.29, "keyrate_bps": 122.48},
    "Nainital": {"loss_db": 37.78, "qber_pct": 2.96, "keyrate_bps": 73.55},
    "MtAbu":    {"loss_db": 37.19, "qber_pct": 2.72, "keyrate_bps": 86.63},
}

# Published Table 1 rows for the 810 nm signal beam at 500 km, IAO Hanle.
PUBLISHED_TABLE1 = {
    "Tx gain (dB)": 109.03,
    "Path loss (dB)": -257.79,
    "Rx gain (dB)": 121.32,
}


def part_a():
    print("=" * 78)
    print("A.  GEOMETRIC / DIFFRACTION ROWS  (no free parameters)")
    print("=" * 78)
    cfg = BEHERA_UPLINK
    rows = {
        "Tx gain (dB)": tx_gain_db(cfg.tx_half_divergence_rad),
        "Path loss (dB)": float(free_space_loss_db(500e3, cfg.wavelength_m)),
        "Rx gain (dB)": rx_gain_db(cfg.rx_aperture_m, cfg.wavelength_m),
    }
    published_total = 35.91
    model_total = (rows["Tx gain (dB)"] + rows["Path loss (dB)"]
                   + rows["Rx gain (dB)"] - cfg.tx_optics_loss_db
                   - cfg.rx_optics_loss_db - cfg.rx_pointing_loss_db
                   - 1.84 - 0.40)
    print(f"{'row':<20}{'published':>12}{'model':>12}{'error dB':>12}")
    errs = {}
    for k, pub in PUBLISHED_TABLE1.items():
        mod = rows[k]
        errs[k] = mod - pub
        print(f"{k:<20}{pub:12.2f}{mod:12.2f}{mod - pub:+12.3f}")
    worst = max(abs(v) for v in errs.values())
    print(f"\n  max |error| over the three closed-form rows: {worst:.3f} dB")
    print(f"\n  Assembling every row of their Table 1 (including the telescope")
    print(f"  optics losses of 2.20 dB at each end, which the correction article")
    print(f"  omits) gives a total of {-model_total:.2f} dB against a published")
    print(f"  {published_total:.2f} dB, with NO free parameters.")
    return rows, errs


def part_b():
    print("\n" + "=" * 78)
    print("B.  PROTOCOL LAYER  (2 parameters fitted to 3 published QBER values)")
    print("=" * 78)

    def resid(x):
        p = QKDParams(e_detector=x[0], dark_count_prob=10.0 ** x[1])
        return [float(qber(10 ** (-v["loss_db"] / 10.0), p)) * 100 - v["qber_pct"]
                for v in PUBLISHED.values()]

    r = least_squares(resid, [0.02, -6.0], bounds=([0.0, -9.0], [0.1, -3.0]))
    e_d, y0 = float(r.x[0]), float(10.0 ** r.x[1])
    p = QKDParams(e_detector=e_d, dark_count_prob=y0)
    print(f"  fitted e_detector = {e_d:.5f}   Y0 = {y0:.3e}"
          f"   (2 free parameters, 3 constraints)")
    print(f"\n{'site':<12}{'loss dB':>9}{'QBER pub %':>12}{'QBER model %':>14}"
          f"{'error pp':>10}")
    qerr = {}
    for name, v in PUBLISHED.items():
        qm = float(qber(10 ** (-v["loss_db"] / 10.0), p)) * 100
        qerr[name] = qm - v["qber_pct"]
        print(f"{name:<12}{v['loss_db']:9.2f}{v['qber_pct']:12.2f}"
              f"{qm:14.3f}{qm - v['qber_pct']:+10.4f}")
    print(f"\n  max |error| = {max(abs(x) for x in qerr.values()):.4f} "
          f"percentage points")
    return p, qerr


def part_c(p: QKDParams):
    print("\n" + "=" * 78)
    print("C.  KEY-RATE SHAPE  (implied source rate must agree across sites)")
    print("=" * 78)
    print(f"{'site':<12}{'R_pub bps':>12}{'R per pulse':>15}{'implied f_rep':>16}")
    implied = []
    for name, v in PUBLISHED.items():
        eta = 10 ** (-v["loss_db"] / 10.0)
        rp = float(asymptotic_key_rate_per_pulse(eta, p))
        f = v["keyrate_bps"] / rp
        implied.append(f)
        print(f"{name:<12}{v['keyrate_bps']:12.2f}{rp:15.4e}{f / 1e6:14.2f} MHz")
    implied = np.array(implied)
    spread = implied.std() / implied.mean() * 100
    print(f"\n  implied source rate: {implied.mean()/1e6:.2f} MHz "
          f"+/- {implied.std()/1e6:.2f} MHz  (spread {spread:.1f} %)")
    print("  A small spread means our per-pulse key-rate formula reproduces")
    print("  theirs up to a single unstated constant, at all three sites.")
    return float(implied.mean()), float(spread)


def part_d(p: QKDParams):
    """Our own downlink model + the finite-key cliff -- the study configuration."""
    print("\n" + "=" * 78)
    print("D.  STUDY CONFIGURATION  (downlink, clear sky) AND THE FINITE-KEY CLIFF")
    print("=" * 78)
    cfg = STUDY_DOWNLINK
    print(f"{'site':<12}{'elev':>6}{'range km':>10}{'loss dB':>10}"
          f"{'QBER %':>9}{'R_asym bps':>13}{'cliff s':>10}")
    rows = []
    for st in BEHERA_SITES:
        ch = Channel(cfg, make_site_optics(st, cfg.wavelength_m))
        for elev, rng in ((90.0, 500.0), (30.0, 900.0), (20.0, 1200.0)):
            loss = float(ch.total_loss_db(elev, rng))
            eta = 10 ** (-loss / 10.0)
            q = float(qber(eta, p)) * 100
            rate = float(asymptotic_key_rate_per_pulse(eta, p)) * p.f_rep_hz
            cliff = block_threshold_pulses(eta, p) / p.f_rep_hz
            rows.append(dict(site=st.short, elev=elev, loss_db=loss,
                             qber=q, rate=rate, cliff_s=cliff))
            print(f"{st.short:<12}{elev:6.0f}{rng:10.0f}{loss:10.2f}"
                  f"{q:9.2f}{rate:13.1f}{cliff:10.0f}")
    print("\n  'cliff s' is the pointing time needed before the composable")
    print("  finite-key length becomes non-zero.  Compare it with the ~200-400 s")
    print("  a LEO pass actually offers: single-pass blocks generally do NOT")
    print("  close, so the scheduler must manage key across passes.")
    return rows


def main():
    rows, errs = part_a()
    p, qerr = part_b()
    f_rep, spread = part_c(p)
    downlink = part_d(p)

    out = os.path.join(RESULTS, "tables", "e2_validation.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump({
            "table1_model": rows,
            "table1_error_db": errs,
            "fitted_e_detector": p.e_detector,
            "fitted_Y0": p.dark_count_prob,
            "qber_error_pp": qerr,
            "implied_f_rep_hz": f_rep,
            "implied_f_rep_spread_pct": spread,
            "downlink_rows": downlink,
        }, fh, indent=2)
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
