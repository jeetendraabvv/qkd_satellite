"""E6 -- sensitivity of schedulability to ground telescope diameter.

Aperture is the strongest single lever on the finite-key cliff, and it moves the
cliff much harder than it moves the asymptotic rate.  Doubling the diameter
scales collected power by area, so the rate goes up by roughly four to five,
but the cliff at moderate elevation falls by an order of magnitude, because the
cliff depends on block statistics rather than on mean photon number alone.  That
gap is the reason an asymptotic analysis and a composable one can lead to
opposite procurement decisions.

Detector parameters are the ones fitted in E2 against the published quantum bit
error rates, so this script depends on e2_validate_channel.py having been run,
or falls back to the same values inline.

Run:  python scripts/e6_aperture.py
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.channel import STUDY_DOWNLINK, Channel, make_site_optics   # noqa: E402
from src.qkd import (QKDParams, asymptotic_key_rate_per_pulse,      # noqa: E402
                     block_threshold_pulses)
from src.stations import HANLE                                      # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results", "tables")

# Fitted in E2 against the three published QBER values.  Kept here as a literal
# so this script runs standalone; e2_validate_channel.py writes the same pair.
E_DETECTOR = 0.00993
Y0 = 3.487e-6

DIAMETERS = (0.3, 0.5, 0.8, 1.0, 1.5)
GEOMETRIES = ((90.0, 500.0), (30.0, 900.0))    # (elevation deg, slant range km)


def detector_params() -> QKDParams:
    """Prefer the E2 output if it exists, so the two scripts cannot drift."""
    path = os.path.join(RESULTS, "e2_validation.json")
    if os.path.exists(path):
        with open(path) as fh:
            d = json.load(fh)
        return QKDParams(e_detector=d["fitted_e_detector"],
                         dark_count_prob=d["fitted_Y0"])
    return QKDParams(e_detector=E_DETECTOR, dark_count_prob=Y0)


def main():
    p = detector_params()
    print("=" * 78)
    print("E6.  GROUND APERTURE SWEEP AT HANLE")
    print("=" * 78)
    print(f"  e_detector = {p.e_detector:.5f}   Y0 = {p.dark_count_prob:.3e}"
          f"   f_rep = {p.f_rep_hz/1e6:.0f} MHz")
    print(f"\n{'D (m)':>7}{'loss zen':>10}{'loss 30deg':>12}"
          f"{'rate zen':>12}{'T* zen (s)':>13}{'T* 30deg (s)':>15}")

    rows = []
    for d in DIAMETERS:
        cfg = dataclasses.replace(STUDY_DOWNLINK, rx_aperture_m=d)
        ch = Channel(cfg, make_site_optics(HANLE, cfg.wavelength_m))
        row = {"diameter_m": d}
        for elev, rng in GEOMETRIES:
            loss = float(ch.total_loss_db(elev, rng))
            eta = 10.0 ** (-loss / 10.0)
            row[f"loss_db_{elev:.0f}"] = loss
            row[f"rate_bps_{elev:.0f}"] = (
                float(asymptotic_key_rate_per_pulse(eta, p)) * p.f_rep_hz)
            row[f"cliff_s_{elev:.0f}"] = block_threshold_pulses(eta, p) / p.f_rep_hz
        rows.append(row)
        print(f"{d:7.1f}{row['loss_db_90']:10.2f}{row['loss_db_30']:12.2f}"
              f"{row['rate_bps_90']:12.0f}{row['cliff_s_90']:13.1f}"
              f"{row['cliff_s_30']:15.1f}")

    base = next(r for r in rows if r["diameter_m"] == 0.5)
    doubled = next(r for r in rows if r["diameter_m"] == 1.0)
    rate_gain = doubled["rate_bps_90"] / base["rate_bps_90"]
    cliff_gain = base["cliff_s_30"] / doubled["cliff_s_30"]
    print(f"\n  0.5 m -> 1.0 m raises the zenith rate by {rate_gain:.1f}x")
    print(f"  and shortens the 30 deg cliff by {cliff_gain:.0f}x.")
    print("  The second number is the operationally important one, because it")
    print("  decides whether a moderate-elevation contact can close a block at")
    print("  all within one pass.")

    out = os.path.join(RESULTS, "e6_aperture.json")
    os.makedirs(RESULTS, exist_ok=True)
    with open(out, "w") as fh:
        json.dump({
            "site": HANLE.short,
            "e_detector": p.e_detector,
            "dark_count_prob": p.dark_count_prob,
            "f_rep_hz": p.f_rep_hz,
            "geometries": [{"elev_deg": e, "range_km": r} for e, r in GEOMETRIES],
            "rows": rows,
            "rate_gain_0p5_to_1p0": rate_gain,
            "cliff_gain_0p5_to_1p0_at_30deg": cliff_gain,
        }, fh, indent=2)
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
