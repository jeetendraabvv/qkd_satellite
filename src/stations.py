"""Ground-station definitions.

Site parameters are taken from published sources where available:

* IAO Hanle, ARIES Nainital, Mt Abu seeing / site quality:
  Sagar R. et al., Astron. Astrophys. Suppl. Ser. 144, 349 (2000).
* Site selection and link-budget context:
  Behera S.R. & Sinha U., EPJ Quantum Technol. 11:66 (2024),
  correction EPJ Quantum Technol. 12:107 (2025).

`tau_zenith_810` is the one-way atmospheric transmittance at 810 nm looking
straight up.  It is the only *fitted* per-site quantity in the channel model --
see `scripts/e2_validate_channel.py` for how it is obtained and validated.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Station:
    name: str
    short: str
    lat_deg: float
    lon_deg: float
    alt_m: float
    seeing_arcsec: float          # median astronomical seeing at 500 nm
    tau_zenith_810: float         # one-way zenith atmospheric transmittance @810 nm
    rx_aperture_m: float = 0.5    # ground telescope diameter (downlink receiver)
    cluster: str = ""             # co-visibility cluster label (filled by E1)

    @property
    def lonlat(self) -> tuple:
        return (self.lon_deg, self.lat_deg)


# ---------------------------------------------------------------------------
# Indian candidate network
# ---------------------------------------------------------------------------
# Cloud statistics are NOT stored here.  They come from the hourly ERA5 series
# in data/era5/ (see src/weather.py); an earlier version carried hand-set
# monthly clear-sky probabilities in this file, which have been removed.

HANLE = Station(
    "Indian Astronomical Observatory, Hanle", "Hanle",
    32.7794, 78.9641, 4500.0,
    seeing_arcsec=0.80, tau_zenith_810=0.895, rx_aperture_m=0.5,
)

NAINITAL = Station(
    "ARIES, Nainital (Manora Peak)", "Nainital",
    29.3617, 79.4592, 1951.0,
    seeing_arcsec=1.10, tau_zenith_810=0.845, rx_aperture_m=0.5,
)

DEHRADUN = Station(
    "Dehradun", "Dehradun",
    30.3165, 78.0322, 640.0,
    seeing_arcsec=1.60, tau_zenith_810=0.795, rx_aperture_m=0.5,
)

MTABU = Station(
    "PRL Mt Abu (Gurushikhar)", "MtAbu",
    24.6528, 72.7794, 1680.0,
    seeing_arcsec=1.40, tau_zenith_810=0.855, rx_aperture_m=0.5,
)

AHMEDABAD = Station(
    "SAC/PRL Ahmedabad", "Ahmedabad",
    23.0300, 72.5400, 55.0,
    seeing_arcsec=2.00, tau_zenith_810=0.760, rx_aperture_m=0.5,
)

SHILLONG = Station(
    "Shillong", "Shillong",
    25.5788, 91.8933, 1500.0,
    seeing_arcsec=1.70, tau_zenith_810=0.820, rx_aperture_m=0.5,
)

BENGALURU = Station(
    "RRI/ISRO Bengaluru", "Bengaluru",
    13.0300, 77.5700, 900.0,
    seeing_arcsec=1.90, tau_zenith_810=0.780, rx_aperture_m=0.5,
)

KODAIKANAL = Station(
    "Kodaikanal Observatory", "Kodaikanal",
    10.2317, 77.4650, 2343.0,
    seeing_arcsec=1.30, tau_zenith_810=0.860, rx_aperture_m=0.5,
)

# Primary six-station study network (see RESEARCH_PLAN.md section 9).
INDIA_NETWORK = [HANLE, NAINITAL, DEHRADUN, MTABU, BENGALURU, SHILLONG]

# Full candidate set, used for the co-visibility census (E1).
INDIA_ALL = [HANLE, NAINITAL, DEHRADUN, MTABU, AHMEDABAD,
             SHILLONG, BENGALURU, KODAIKANAL]

# Three sites for which Behera & Sinha publish loss/QBER/key-rate numbers.
BEHERA_SITES = [HANLE, NAINITAL, MTABU]


# ---------------------------------------------------------------------------
# European control network (experiment E6)
# ---------------------------------------------------------------------------
# Used to test whether the scheduling gain is India-specific (widely spread,
# weather-anticorrelated) or generic.  Deliberately spans a comparable
# north-south extent to the Indian network.

TENERIFE = Station("ESA OGS Tenerife", "Tenerife", 28.3000, -16.5100, 2390.0,
                   0.90, 0.880, 0.5)
MATERA = Station("ASI Matera", "Matera", 40.6486, 16.7046, 536.0,
                 1.50, 0.790, 0.5)
GRAZ = Station("SLR Graz", "Graz", 47.0678, 15.4934, 500.0,
               1.70, 0.780, 0.5)
WETTZELL = Station("Wettzell", "Wettzell", 49.1450, 12.8780, 665.0,
                   1.80, 0.775, 0.5)
LAPALMA = Station("Roque de los Muchachos", "LaPalma", 28.7606, -17.8814, 2370.0,
                  0.76, 0.885, 0.5)

EUROPE_NETWORK = [LAPALMA, TENERIFE, MATERA, GRAZ, WETTZELL]


NETWORKS = {
    "india": INDIA_NETWORK,
    "india_all": INDIA_ALL,
    "behera": BEHERA_SITES,
    "europe": EUROPE_NETWORK,
    # nested sub-networks, for the exact small instances and the scaling study
    "india_n2": [HANLE, DEHRADUN],
    "india_n3": [HANLE, NAINITAL, DEHRADUN],
    "india_n4": [HANLE, NAINITAL, DEHRADUN, MTABU],
    "india_n5": [HANLE, NAINITAL, DEHRADUN, MTABU, BENGALURU],
}


def get_network(name: str):
    if name not in NETWORKS:
        raise KeyError(f"unknown network {name!r}; choose from {sorted(NETWORKS)}")
    return NETWORKS[name]
