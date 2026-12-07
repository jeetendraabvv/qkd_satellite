"""Cloud models, on a wall-clock grid.

Two sources of cloud share one interface.

* `ReanalysisCloud` drives the hidden cloud state with hourly ERA5 cloud cover
  at the grid point nearest each station (files in data/era5/, written by
  scripts/fetch_cloud.py).  Cross-site correlation, the diurnal cycle and
  synoptic persistence are therefore the observed ones.  This is the model
  behind every headline number.
* `SyntheticCloud` is a correlated latent autoregressive process whose monthly
  clear-sky probability per site is the ERA5 climatology and whose regional
  coupling is a free parameter.  It is used to train a policy that has never
  seen observed weather, and for sweeps over the coupling.

Each call to a model returns a `CloudEpisode` holding, on a 60 s grid,

    kappa     (T, N)  hidden multiplicative cloud transmittance in (0, 1]
    forecast  (T, N)  the observable clear-sky probability

The split between the two is what makes scheduling partially observed.  Time is
wall-clock time: cloud keeps evolving between passes, and the forecast lag is a
real delay.  (An earlier version indexed cloud by in-pass sample, which made
cloud freeze between passes.)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.signal import lfilter
from scipy.stats import norm

CLOUD_GRID_S = 60.0
CLOUD_LOSS_DB_MIN = 12.0      # thinnest cloud that still counts as blocked
CLOUD_LOSS_DB_MAX = 30.0      # optically thick cloud
ERA5_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "era5")


@dataclass
class CloudConfig:
    # what the scheduler is allowed to see
    forecast_lag_s: float = 3600.0        # age of the information in a forecast
    forecast_noise: float = 0.15          # std of additive error on p_clear
    noise_block_s: float = 600.0          # forecast error is constant this long
    # reanalysis-driven model
    high_cloud_weight: float = 0.5        # cirrus is only partly opaque at 810 nm
    site_decorrelation_s: float = 1800.0  # persistence of the line-of-sight state
    # synthetic model
    mean_clear_s: float = 4 * 3600.0
    mean_cloudy_s: float = 3 * 3600.0
    regional_coupling: float = 0.65       # weight of the regional latent
    inter_regional: float = 0.0           # correlation of the two regional
                                          # latents; ERA5 gives about zero
    seed: int = 0


class CloudEpisode:
    """Realised cloud for one episode; index by seconds since episode start."""

    def __init__(self, kappa: np.ndarray, forecast: np.ndarray,
                 p_clear: np.ndarray = None):
        self.kappa = kappa
        self.forecast = forecast
        self.p_clear = p_clear            # (T, N) true clear probability, if known

    def _i(self, secs):
        i = np.floor(np.asarray(secs, dtype=float) / CLOUD_GRID_S).astype(int)
        return np.clip(i, 0, len(self.kappa) - 1)

    def kappa_at(self, secs) -> np.ndarray:
        return self.kappa[self._i(secs)]

    def forecast_at(self, secs) -> np.ndarray:
        return self.forecast[self._i(secs)]


# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------

def _ar1(rng, n_steps: int, n_series: int, tau_s: float) -> np.ndarray:
    """Stationary unit-variance AR(1) Gaussian series, shape (n_steps, n_series)."""
    phi = float(np.exp(-CLOUD_GRID_S / max(tau_s, 1e-9)))
    v = rng.standard_normal((n_steps, n_series)) * np.sqrt(1.0 - phi ** 2)
    v[0] = rng.standard_normal(n_series)             # start in the stationary law
    return lfilter([1.0], [1.0, -phi], v, axis=0)


def _blocked_loss_db(depth: np.ndarray) -> np.ndarray:
    """Loss while blocked; `depth` in [0, 1] is how far inside the cloud."""
    return CLOUD_LOSS_DB_MIN + (CLOUD_LOSS_DB_MAX - CLOUD_LOSS_DB_MIN) * depth


def _forecast(rng, p_lagged: np.ndarray, cfg: CloudConfig) -> np.ndarray:
    """Add block-constant error to a lagged clear-sky probability."""
    T, n = p_lagged.shape
    blk = max(1, int(round(cfg.noise_block_s / CLOUD_GRID_S)))
    e = rng.normal(0.0, cfg.forecast_noise, size=(T // blk + 1, n))
    return np.clip(p_lagged + np.repeat(e, blk, axis=0)[:T], 0.0, 1.0)


def _grid(duration_s: float, cfg: CloudConfig):
    n_lag = int(round(cfg.forecast_lag_s / CLOUD_GRID_S))
    n = int(np.ceil(duration_s / CLOUD_GRID_S)) + 2
    return n, n_lag


# ---------------------------------------------------------------------------
# ERA5 series
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def load_series(short: str):
    """Hours since 1970 and the low, mid and high cloud cover as fractions."""
    path = os.path.join(ERA5_DIR, f"{short}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} is missing; run scripts/fetch_cloud.py")
    d = np.load(path)
    return (d["hours"].astype(np.int64), d["lcc"].astype(float) / 100.0,
            d["mcc"].astype(float) / 100.0, d["hcc"].astype(float) / 100.0)


def effective_cover(short: str, high_cloud_weight: float = 0.5):
    """Hourly probability that the line of sight is blocked.

    Low and mid-level cloud are opaque; high cloud blocks with weight
    `high_cloud_weight` because cirrus is only partly opaque at 810 nm.  The
    three layers are combined with random overlap:

        c = 1 - (1 - low)(1 - mid)(1 - w * high).

    A sky that is overcast in low or mid cloud is therefore fully blocked
    whatever lies above it.
    """
    hours, lcc, mcc, hcc = load_series(short)
    return hours, 1.0 - (1.0 - lcc) * (1.0 - mcc) * (1.0 - high_cloud_weight * hcc)


def _month_mask(hours: np.ndarray, month: int, years) -> np.ndarray:
    t = hours.astype("datetime64[h]")
    m = (t.astype("datetime64[M]").astype(int) % 12) + 1
    y = t.astype("datetime64[Y]").astype(int) + 1970
    ok = m == month
    if years is not None:
        ok &= (y >= years[0]) & (y <= years[1])
    return ok


def clear_sky_climatology(stations, month: int, years=None,
                          high_cloud_weight: float = 0.5) -> np.ndarray:
    """Mean clear-sky probability per station for one calendar month."""
    out = []
    for s in stations:
        hours, eff = effective_cover(s.short, high_cloud_weight)
        out.append(1.0 - eff[_month_mask(hours, month, years)].mean())
    return np.array(out)


def clear_sky_correlation(stations, month: int, years=None,
                          high_cloud_weight: float = 0.5) -> np.ndarray:
    """Correlation matrix of hourly clear fraction between stations."""
    series = []
    for s in stations:
        hours, eff = effective_cover(s.short, high_cloud_weight)
        series.append(1.0 - eff[_month_mask(hours, month, years)])
    return np.corrcoef(np.array(series))


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class ReanalysisCloud:
    """Hidden cloud state driven by observed hourly ERA5 cloud cover.

    At each site the probability that the line of sight is clear at time t is
    one minus the effective cover of the enclosing grid cell.  A persistent
    site-level latent turns that probability into a binary state, so a cell
    that is 30 % covered blocks the link 30 % of the time in runs lasting
    about `site_decorrelation_s`.  The forecast is the same cover field
    `forecast_lag_s` earlier, plus error.
    """

    def __init__(self, stations, month: int, years, cfg: CloudConfig = None):
        self.stations = list(stations)
        self.cfg = cfg or CloudConfig()
        self.month, self.years = month, tuple(years)
        cov = [effective_cover(s.short, self.cfg.high_cloud_weight)
               for s in self.stations]
        self.hours = cov[0][0]
        assert all(np.array_equal(c[0], self.hours) for c in cov)
        self.cover = np.stack([c[1] for c in cov], axis=1)        # (H, N)
        ok = _month_mask(self.hours, month, self.years)
        t = self.hours.astype("datetime64[h]")
        midnight = (t.astype("datetime64[D]").astype("datetime64[h]") == t)
        self.day_starts = np.flatnonzero(ok & midnight)           # row of 00 UTC
        if len(self.day_starts) == 0:
            raise ValueError(f"no ERA5 days for month {month}, years {years}")

    def n_days(self) -> int:
        return len(self.day_starts)

    def episode(self, seed: int, t_start_s: float, duration_s: float,
                day: int = None) -> CloudEpisode:
        """`t_start_s` is seconds after 00 UTC at which the episode begins."""
        cfg = self.cfg
        rng = np.random.default_rng(seed)
        if day is None:
            day = int(rng.integers(len(self.day_starts)))
        n, n_lag = _grid(duration_s, cfg)
        h0 = self.day_starts[day % len(self.day_starts)] + t_start_s / 3600.0
        grid_h = h0 + (np.arange(-n_lag, n) * CLOUD_GRID_S) / 3600.0
        rows = np.arange(len(self.cover), dtype=float)
        cover = np.stack([np.interp(grid_h, rows, self.cover[:, j])
                          for j in range(self.cover.shape[1])], axis=1)
        w = _ar1(rng, n + n_lag, cover.shape[1], cfg.site_decorrelation_s)
        u = norm.cdf(w)
        clear = u > cover
        depth = 1.0 - u / np.maximum(cover, 1e-9)
        kappa = np.where(clear, 1.0, 10.0 ** (-_blocked_loss_db(
            np.clip(depth, 0.0, 1.0)) / 10.0))
        fc = _forecast(rng, 1.0 - cover[:n], cfg)                 # lagged by n_lag
        return CloudEpisode(kappa[n_lag:], fc, 1.0 - cover[n_lag:])


class SyntheticCloud:
    """Correlated latent-AR(1) cloud with ERA5 monthly clear-sky marginals.

    One Gaussian latent per region (north or south of 20 deg N) drives every
    site in the region and a site-level latent decorrelates them.  Thresholding
    at the monthly clear-sky quantile reproduces each site's climatology, and
    `inter_regional` sets the correlation between the two regional latents.
    """

    def __init__(self, stations, month: int, years=None,
                 cfg: CloudConfig = None, p_clear: np.ndarray = None):
        self.stations = list(stations)
        self.cfg = cfg or CloudConfig()
        self.month = month
        self.p_clear = (np.asarray(p_clear, dtype=float) if p_clear is not None
                        else clear_sky_climatology(
                            self.stations, month, years,
                            self.cfg.high_cloud_weight))
        self.region = np.array([0 if s.lat_deg >= 20.0 else 1
                                for s in self.stations])

    def n_days(self) -> int:
        return 10 ** 9

    def episode(self, seed: int, t_start_s: float, duration_s: float,
                day: int = None) -> CloudEpisode:
        cfg = self.cfg
        rng = np.random.default_rng(seed)
        n, n_lag = _grid(duration_s, cfg)
        T, ns = n + n_lag, len(self.stations)
        tau = 0.5 * (cfg.mean_clear_s + cfg.mean_cloudy_s)
        z = _ar1(rng, T, 2, tau)
        r = cfg.inter_regional
        z[:, 1] = r * z[:, 0] + np.sqrt(1.0 - r ** 2) * z[:, 1]
        w = _ar1(rng, T, ns, tau)
        a = cfg.regional_coupling
        u = norm.cdf(a * z[:, self.region] + np.sqrt(1.0 - a ** 2) * w)
        p = np.clip(self.p_clear, 1e-3, 1 - 1e-3)[None, :]
        clear = u > (1.0 - p)
        depth = 1.0 - u / (1.0 - p)
        kappa = np.where(clear, 1.0, 10.0 ** (-_blocked_loss_db(
            np.clip(depth, 0.0, 1.0)) / 10.0))
        lagged = 0.85 * clear[:n].astype(float) + 0.15 * p
        fc = _forecast(rng, lagged, cfg)
        return CloudEpisode(kappa[n_lag:], fc,
                            np.broadcast_to(p, (n, ns)).copy())
