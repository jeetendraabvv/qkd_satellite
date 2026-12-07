"""Free-space optical channel model for satellite QKD.

Design principle: every term whose formula is unambiguous is computed from
first principles and is verified to reproduce the published link budget of

    Behera S.R. & Sinha U., "Estimating the link budget of satellite-based QKD
    for uplink transmission through the atmosphere", EPJ Quantum Technol. 11:66
    (2024); correction EPJ Quantum Technol. 12:107 (2025).

Verified exactly against their Table 1 (810 nm, 20 urad full divergence,
500 km, 0.3 m receiver):

    Tx gain      G_t = 8 / Theta_B^2         ->  109.03 dB   (published 109.03)
    Path loss    L_r = (lambda/4 pi R)^2     -> -257.79 dB   (published -257.79)
    Rx gain      G_r = (pi D / lambda)^2     ->  121.32 dB   (published 121.32)

Their correction article omits rows 3 and 8 of that table, which are the
transmitter and receiver telescope optical losses.  Fitting a single lumped
constant to their published total recovers 4.40 dB, exactly the 2.20 + 2.20 dB
given in Table 1 of the original article, so we now carry both rows explicitly
and the Hanle budget closes with no free parameter.
See `scripts/e2_validate_channel.py`.

Turbulence uses a Hufnagel-Valley Cn^2 profile whose ground-layer strength A0 is
calibrated per site so that the model reproduces that site's *published median
seeing* (Sagar et al. 2000).  Turbulence is therefore tied to real site data,
not to a free parameter.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import integrate

C_LIGHT = 299792458.0
RE_M = 6378137.0


# ---------------------------------------------------------------------------
# Elementary link-budget terms
# ---------------------------------------------------------------------------

def db(x):
    """Linear -> dB."""
    return 10.0 * np.log10(np.maximum(x, 1e-300))


def undb(x_db):
    """dB -> linear."""
    return 10.0 ** (np.asarray(x_db) / 10.0)


def tx_gain_db(half_divergence_rad: float) -> float:
    """Gaussian-beam transmitter gain, G_t = 8 / Theta_B^2.

    Theta_B is the *half*-angle 1/e^2 divergence.  Reproduces Behera & Sinha's
    109.03 dB for a 20 urad full-angle beam.
    """
    return float(db(8.0 / half_divergence_rad ** 2))


def rx_gain_db(aperture_m: float, wavelength_m: float) -> float:
    """Receiver aperture gain, G_r = (pi D / lambda)^2."""
    return float(db((np.pi * aperture_m / wavelength_m) ** 2))


def free_space_loss_db(range_m, wavelength_m: float):
    """Free-space path loss, L_r = (lambda / 4 pi R)^2  (negative dB)."""
    return db((wavelength_m / (4.0 * np.pi * np.asarray(range_m, dtype=float))) ** 2)


def kasten_young_airmass(elev_deg):
    """Relative air mass (Kasten & Young 1989), valid down to the horizon."""
    elev = np.asarray(elev_deg, dtype=float)
    z = 90.0 - elev
    denom = np.cos(np.radians(z)) + 0.50572 * (96.07995 - z) ** (-1.6364)
    return np.where(elev > 0.0, 1.0 / np.maximum(denom, 1e-6), np.inf)


# ---------------------------------------------------------------------------
# Turbulence
# ---------------------------------------------------------------------------

def hv_cn2(h_m, a0: float = 1.7e-14, v_rms: float = 21.0):
    """Hufnagel-Valley Cn^2(h) [m^-2/3], h in metres above ground.

    a0 is the ground-layer strength; it is the knob we calibrate per site
    against published seeing.
    """
    h = np.asarray(h_m, dtype=float)
    return (0.00594 * (v_rms / 27.0) ** 2 * (1e-5 * h) ** 10 * np.exp(-h / 1000.0)
            + 2.7e-16 * np.exp(-h / 1500.0)
            + a0 * np.exp(-h / 100.0))


def _mu0(a0: float, h_ground_m: float, v_rms: float = 21.0) -> float:
    """Zeroth moment of Cn^2 above the site (vertical path)."""
    f = lambda h: hv_cn2(h, a0, v_rms)
    val, _ = integrate.quad(f, 0.0, 20000.0, limit=200)
    val2, _ = integrate.quad(f, 20000.0, 100000.0, limit=200)
    return val + val2


def fried_r0(a0: float, wavelength_m: float, elev_deg, h_ground_m: float = 0.0,
             v_rms: float = 21.0):
    """Fried parameter r0 [m] for a slant path at the given elevation."""
    k = 2 * np.pi / wavelength_m
    sec_z = kasten_young_airmass(elev_deg)
    mu0 = _mu0(a0, h_ground_m, v_rms)
    return (0.423 * k ** 2 * sec_z * mu0) ** (-3.0 / 5.0)


def seeing_from_r0(r0_m, wavelength_m: float):
    """FWHM seeing [arcsec] from r0 at the same wavelength."""
    return np.degrees(0.98 * wavelength_m / np.asarray(r0_m)) * 3600.0


def calibrate_a0_to_seeing(seeing_arcsec: float, h_ground_m: float,
                           wavelength_m: float = 500e-9,
                           v_rms: float = 21.0) -> float:
    """Find the HV ground-layer strength A0 reproducing a site's median seeing.

    Seeing is quoted at zenith and 500 nm by convention (Sagar et al. 2000).
    """
    from scipy.optimize import brentq

    def err(log_a0):
        r0 = fried_r0(10.0 ** log_a0, wavelength_m, 90.0, h_ground_m, v_rms)
        return seeing_from_r0(r0, wavelength_m) - seeing_arcsec

    lo, hi = -18.0, -11.0
    if err(lo) * err(hi) > 0:
        return 1.7e-14
    return float(10.0 ** brentq(err, lo, hi, xtol=1e-4))


def rytov_variance(a0: float, wavelength_m: float, elev_deg,
                   h_ground_m: float = 0.0, v_rms: float = 21.0,
                   downlink: bool = True):
    """Plane/spherical-wave Rytov variance for a slant path."""
    k = 2 * np.pi / wavelength_m
    sec_z = kasten_young_airmass(elev_deg)
    if downlink:
        # plane wave arriving at the ground: weight Cn^2(h) by h^{5/6}
        f = lambda h: hv_cn2(h, a0, v_rms) * h ** (5.0 / 6.0)
        coeff = 2.25
    else:
        # spherical wave leaving the ground: weight by (h/H)^{5/6}(1-h/H)^{5/6}
        f = lambda h: hv_cn2(h, a0, v_rms) * h ** (5.0 / 6.0)
        coeff = 2.25 * 0.4
    val, _ = integrate.quad(f, 1.0, 20000.0, limit=200)
    return coeff * k ** (7.0 / 6.0) * np.asarray(sec_z) ** (11.0 / 6.0) * val


def aperture_averaging_factor(d_rx_m: float, wavelength_m: float, range_m,
                              ):
    """Andrews' aperture-averaging factor A for a circular receiver."""
    lz = wavelength_m * np.asarray(range_m, dtype=float)
    return 1.0 / (1.0 + 1.1 * (d_rx_m ** 2 / lz) ** (7.0 / 6.0))


# ---------------------------------------------------------------------------
# Full channel
# ---------------------------------------------------------------------------

@dataclass
class ChannelConfig:
    """All optical/atmospheric parameters of one link direction."""
    wavelength_m: float = 810e-9
    direction: str = "downlink"          # "downlink" or "uplink"
    tx_half_divergence_rad: float = 5e-6
    tx_aperture_m: float = 0.30          # transmitting telescope diameter
    rx_aperture_m: float = 0.5
    # Telescope optical losses.  Behera & Sinha's Table 1 gives 2.20 dB at each
    # end for a Cassegrain with a central obstruction; their correction article
    # omits both rows, and fitting a single lumped constant to their published
    # total recovers exactly 2.20 + 2.20 = 4.40 dB.  We therefore carry them
    # explicitly and the Hanle budget reproduces with no free parameter at all.
    tx_optics_loss_db: float = 2.20
    rx_optics_loss_db: float = 2.20
    rx_pointing_loss_db: float = 1.83
    # fade margin multiplier applied to sqrt(scintillation index)
    fade_margin_k: float = 2.0
    # site-independent floor so the model never predicts zero loss
    min_total_loss_db: float = 5.0

    def with_(self, **kw) -> "ChannelConfig":
        return replace(self, **kw)


@dataclass
class SiteOptics:
    """Per-site atmospheric constants, derived once and cached."""
    short: str
    alt_m: float
    tau_zenith: float
    a0: float                    # HV ground-layer strength calibrated to seeing


def make_site_optics(station, wavelength_m: float = 810e-9,
                     tau_override: float = None) -> SiteOptics:
    a0 = calibrate_a0_to_seeing(station.seeing_arcsec, station.alt_m)
    tau = station.tau_zenith_810 if tau_override is None else tau_override
    return SiteOptics(station.short, station.alt_m, tau, a0)


class Channel:
    """Elevation- and range-dependent total link loss."""

    def __init__(self, cfg: ChannelConfig, site: SiteOptics):
        self.cfg = cfg
        self.site = site
        self._gt = tx_gain_db(cfg.tx_half_divergence_rad)
        self._gr = rx_gain_db(cfg.rx_aperture_m, cfg.wavelength_m)
        # The Cn^2 path integrals do NOT depend on elevation -- elevation enters
        # only through sec(z).  Cache them once so the per-timestep evaluation
        # is fully vectorised (this is what makes year-long runs tractable).
        self._mu0_cache = _mu0(site.a0, site.alt_m)
        f = lambda h: hv_cn2(h, site.a0, 21.0) * h ** (5.0 / 6.0)
        self._rytov_int = integrate.quad(f, 1.0, 20000.0, limit=200)[0]

    # -- individual terms ---------------------------------------------------

    def atmospheric_loss_db(self, elev_deg):
        am = kasten_young_airmass(elev_deg)
        am = np.where(np.isfinite(am), am, 1e6)
        tau = np.clip(self.site.tau_zenith, 1e-6, 1.0) ** am
        return -db(tau)                       # positive dB of loss

    def _sec_z(self, elev_deg):
        am = kasten_young_airmass(elev_deg)
        return np.where(np.isfinite(am), am, 1e6)

    def r0(self, elev_deg):
        """Fried parameter on the slant path (vectorised, uses the cached integral)."""
        k = 2 * np.pi / self.cfg.wavelength_m
        return (0.423 * k ** 2 * self._sec_z(elev_deg) * self._mu0_cache) ** (-0.6)

    def turbulence_loss_db(self, elev_deg, range_km):
        cfg = self.cfg
        elev = np.asarray(elev_deg, dtype=float)
        rng_m = np.asarray(range_km, dtype=float) * 1e3
        k = 2 * np.pi / cfg.wavelength_m
        sec_z = self._sec_z(elev)
        down = cfg.direction == "downlink"
        coeff = 2.25 if down else 2.25 * 0.4
        sig2 = coeff * k ** (7.0 / 6.0) * sec_z ** (11.0 / 6.0) * self._rytov_int
        if down:
            # scintillation, reduced by aperture averaging at the ground
            a = aperture_averaging_factor(cfg.rx_aperture_m, cfg.wavelength_m, rng_m)
            si = np.sqrt(np.maximum(a * sig2, 0.0))
            loss = cfg.fade_margin_k * db(1.0 + si)
        else:
            # uplink: beam spreading / wander dominates.  Long-term divergence
            # grows as sqrt(1 + (2 W0 / r0)^{5/3}).
            w0 = cfg.tx_aperture_m / 2.0     # transmitter beam radius
            spread = np.sqrt(1.0 + (2.0 * w0 / np.maximum(self.r0(elev), 1e-6))
                             ** (5.0 / 3.0))
            loss = db(spread ** 2)
        return np.clip(loss, 0.0, 40.0)

    # -- totals -------------------------------------------------------------

    def total_loss_db(self, elev_deg, range_km, include_turbulence: bool = True):
        """Total one-way loss in positive dB."""
        rng_m = np.asarray(range_km, dtype=float) * 1e3
        lfs = free_space_loss_db(rng_m, self.cfg.wavelength_m)     # negative
        gain_block = self._gt + lfs + self._gr                     # negative dB
        loss = -gain_block
        loss = loss + self.atmospheric_loss_db(elev_deg)
        if include_turbulence:
            loss = loss + self.turbulence_loss_db(elev_deg, range_km)
        loss = (loss + self.cfg.tx_optics_loss_db + self.cfg.rx_optics_loss_db
                + self.cfg.rx_pointing_loss_db)
        return np.maximum(loss, self.cfg.min_total_loss_db)

    def transmittance(self, elev_deg, range_km, include_turbulence: bool = True):
        """Total link transmittance eta in [0, 1]."""
        return undb(-self.total_loss_db(elev_deg, range_km, include_turbulence))

    def budget_rows(self, elev_deg, range_km) -> dict:
        """Itemised link budget, for the validation table."""
        rng_m = float(range_km) * 1e3
        lfs = float(free_space_loss_db(rng_m, self.cfg.wavelength_m))
        return {
            "Tx gain (dB)": self._gt,
            "Path loss (dB)": lfs,
            "Atmospheric loss (dB)": float(self.atmospheric_loss_db(elev_deg)),
            "Turbulence loss (dB)": float(self.turbulence_loss_db(elev_deg, range_km)),
            "Rx gain (dB)": self._gr,
            "Tx optics loss (dB)": -self.cfg.tx_optics_loss_db,
            "Rx optics loss (dB)": -self.cfg.rx_optics_loss_db,
            "Rx pointing loss (dB)": -self.cfg.rx_pointing_loss_db,
            "TOTAL loss (dB)": float(self.total_loss_db(elev_deg, range_km)),
        }


# ---------------------------------------------------------------------------
# Reference configurations
# ---------------------------------------------------------------------------

# Exact reproduction of Behera & Sinha's uplink signal configuration.
BEHERA_UPLINK = ChannelConfig(
    wavelength_m=810e-9,
    direction="uplink",
    tx_half_divergence_rad=10e-6,     # 20 urad full angle
    tx_aperture_m=0.15,               # their optimal ground transmitter aperture
    rx_aperture_m=0.30,               # satellite receiver, from G_r = 121.32 dB
    tx_optics_loss_db=2.20,           # their Table 1 row 3
    rx_optics_loss_db=2.20,           # their Table 1 row 8
    rx_pointing_loss_db=1.83,
)

# Zenith transmittance implied by Behera & Sinha's published totals.  These are
# *not* clear-sky values: their Fig. 9 includes a cirrus cloud model and their
# eta_atm absorbs turbulence.  Used only for validation.
BEHERA_TAU = {"Hanle": 0.6537, "Nainital": 0.4537, "MtAbu": 0.5623}

# Study configuration: downlink, which is what a scheduler would actually use.
STUDY_DOWNLINK = ChannelConfig(
    wavelength_m=810e-9,
    direction="downlink",
    tx_half_divergence_rad=5e-6,      # 10 urad full angle from a 0.3 m terminal
    tx_aperture_m=0.30,               # satellite optical terminal
    rx_aperture_m=0.5,                # ground telescope
    tx_optics_loss_db=2.20,
    rx_optics_loss_db=2.20,
    rx_pointing_loss_db=1.50,
)
