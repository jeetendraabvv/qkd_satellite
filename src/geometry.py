"""Orbit propagation and pass geometry.

Provides, on a fixed time grid:

  * per-station topocentric elevation, azimuth and slant range,
  * the *look-angle separation* Delta-theta(t) between two ground stations as
    seen from the satellite -- this is the angle the optical terminal's gimbal
    must actually slew through, and it is the quantity ignored by every
    published SatQKD scheduler,
  * pass segmentation and co-visibility windows.

Uses real TLEs (CelesTrak) via Skyfield's SGP4.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass

import numpy as np
from skyfield.api import EarthSatellite, load, wgs84

DATA_TLE = os.path.join(os.path.dirname(__file__), "..", "data", "tle")

# CelesTrak group files that contain useful reference objects.
CELESTRAK_GROUPS = {
    "science": "https://celestrak.org/NORAD/elements/gp.php?GROUP=science&FORMAT=tle",
    "stations": "https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=tle",
    "active": "https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=tle",
}

# QUESS / Micius -- the only flown dedicated QKD satellite; ~500 km SSO.
MICIUS_NAME = "QUESS"


# ---------------------------------------------------------------------------
# TLE handling
# ---------------------------------------------------------------------------

_UA = {"User-Agent": "Mozilla/5.0 (SatQKD research pipeline)"}


def _fetch(url: str, path: str) -> str:
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=60) as r, open(path, "wb") as fh:
        fh.write(r.read())
    return path


def download_tle_group(group: str = "science", force: bool = False) -> str:
    """Download a CelesTrak TLE group file, cached under data/tle/."""
    os.makedirs(DATA_TLE, exist_ok=True)
    path = os.path.join(DATA_TLE, f"{group}.tle")
    if os.path.exists(path) and not force and os.path.getsize(path) > 0:
        return path
    return _fetch(CELESTRAK_GROUPS[group], path)


def get_satellite_by_catnr(catnr: int, ts=None) -> EarthSatellite:
    """Fetch one object by NORAD catalogue number (raises if it is not on orbit)."""
    ts = ts or load.timescale()
    os.makedirs(DATA_TLE, exist_ok=True)
    path = os.path.join(DATA_TLE, f"{catnr}.tle")
    if not (os.path.exists(path) and os.path.getsize(path) > 0):
        _fetch(f"https://celestrak.org/NORAD/elements/gp.php?CATNR={catnr}"
               f"&FORMAT=tle", path)
    tles = load_tle_file(path)
    if not tles:
        raise KeyError(f"CelesTrak returned no TLE for catalogue number {catnr} "
                       f"(object may have decayed); use synthetic_sso() instead")
    name, (l1, l2) = next(iter(tles.items()))
    return EarthSatellite(l1, l2, name, ts)


def load_tle_file(path: str) -> dict:
    """Parse a 3-line-per-object TLE file into {name: (line1, line2)}."""
    out = {}
    with open(path) as fh:
        lines = [ln.rstrip() for ln in fh if ln.strip()]
    for i in range(0, len(lines) - 2, 3):
        name, l1, l2 = lines[i].strip(), lines[i + 1], lines[i + 2]
        if l1.startswith("1 ") and l2.startswith("2 "):
            out[name] = (l1, l2)
    return out


def get_satellite(name_contains: str = MICIUS_NAME, group: str = "science",
                  ts=None) -> EarthSatellite:
    """Fetch a real satellite by (partial) name from a CelesTrak group."""
    ts = ts or load.timescale()
    path = download_tle_group(group)
    tles = load_tle_file(path)
    for name, (l1, l2) in tles.items():
        if name_contains.upper() in name.upper():
            return EarthSatellite(l1, l2, name, ts)
    raise KeyError(
        f"no satellite matching {name_contains!r} in group {group!r}; "
        f"available: {sorted(tles)[:20]} ..."
    )


def synthetic_sso(alt_km: float = 600.0, raan_deg: float = 0.0,
                  mean_anomaly_deg: float = 0.0, epoch_ts=None,
                  ts=None, name: str = "SYN-QKD") -> EarthSatellite:
    """Build a circular sun-synchronous satellite as a TLE.

    Used for the constellation-scaling experiment (E10) and as an offline
    fallback when CelesTrak is unreachable.  Inclination is the exact SSO
    inclination for the requested altitude.
    """
    ts = ts or load.timescale()
    mu = 398600.4418
    re = 6378.137
    j2 = 1.08262668e-3
    a = re + alt_km
    n_rad = np.sqrt(mu / a ** 3)                      # rad/s
    n_rev_day = n_rad * 86400.0 / (2 * np.pi)
    # sun-synchronous: RAAN precession = 360 deg / 365.2422 days
    target = 2 * np.pi / (365.2422 * 86400.0)
    cos_i = -target / (1.5 * j2 * (re / a) ** 2 * n_rad)
    inc = np.degrees(np.arccos(np.clip(cos_i, -1, 1)))

    epoch = ts.utc(2026, 1, 1) if epoch_ts is None else epoch_ts
    yy = epoch.utc.year % 100
    doy = epoch.utc_datetime().timetuple().tm_yday
    frac = (epoch.utc.hour * 3600 + epoch.utc.minute * 60 + epoch.utc.second) / 86400.0

    def checksum(line: str) -> str:
        s = sum(int(c) for c in line if c.isdigit()) + line.count("-")
        return str(s % 10)

    l1 = (f"1 99999U 26001A   {yy:02d}{doy:03d}.{int(frac*1e8):08d} "
          f" .00000000  00000-0  00000-0 0  999")
    l1 = l1 + checksum(l1)
    l2 = (f"2 99999 {inc:8.4f} {raan_deg % 360:8.4f} 0001000 "
          f"  0.0000 {mean_anomaly_deg % 360:8.4f} {n_rev_day:11.8f}00000")
    l2 = l2[:68]
    l2 = l2 + checksum(l2)
    return EarthSatellite(l1, l2, name, ts)


def walker_delta(n_planes: int, sats_per_plane: int, alt_km: float = 600.0,
                 ts=None) -> list:
    """Walker-delta constellation of synthetic SSO satellites."""
    ts = ts or load.timescale()
    sats = []
    for p in range(n_planes):
        raan = 360.0 * p / n_planes
        for s in range(sats_per_plane):
            ma = 360.0 * s / sats_per_plane + 360.0 * p / (n_planes * sats_per_plane)
            sats.append(synthetic_sso(alt_km, raan, ma, ts=ts,
                                      name=f"SYN-QKD-{p+1}-{s+1}"))
    return sats


# ---------------------------------------------------------------------------
# Geometry on a time grid
# ---------------------------------------------------------------------------

@dataclass
class PassGeometry:
    """Per-second geometry for one satellite over a set of stations."""
    times_utc: np.ndarray        # (T,) seconds since t0
    t0_iso: str
    station_names: list          # (N,)
    elevation_deg: np.ndarray    # (T, N)
    azimuth_deg: np.ndarray      # (T, N)
    range_km: np.ndarray         # (T, N)
    sep_deg: np.ndarray          # (T, N, N) look-angle separation at satellite
    dt_s: float
    orig_step: np.ndarray = None  # original global step index of each row
                                  # (differs from arange only after compaction)
    sun_elev_deg: np.ndarray = None   # (T, N) solar elevation at each station
    t0_unix: float = 0.0              # UTC seconds of original step 0

    def __post_init__(self):
        if self.orig_step is None:
            self.orig_step = np.arange(len(self.times_utc))

    @property
    def n_stations(self) -> int:
        return len(self.station_names)

    @property
    def n_steps(self) -> int:
        return len(self.times_utc)


def compute_geometry(satellite, stations, t_start, duration_s: float,
                     dt_s: float = 1.0, ts=None,
                     with_separation: bool = True) -> PassGeometry:
    """Propagate `satellite` and compute per-station geometry on a time grid.

    Parameters
    ----------
    t_start : skyfield Time
    duration_s : total window length in seconds
    dt_s : grid step (1 s for scheduling, 10-30 s for year-long censuses)
    with_separation : compute the (T,N,N) look-angle separation tensor.
        Disable for long censuses to save memory.
    """
    ts = ts or load.timescale()
    n_steps = int(round(duration_s / dt_s))
    offsets = np.arange(n_steps) * dt_s
    times = ts.tt_jd(t_start.tt + offsets / 86400.0)

    sat_at = satellite.at(times)
    sat_pos_km = sat_at.position.km            # (3, T) GCRS

    n = len(stations)
    elev = np.empty((n_steps, n), dtype=np.float32)
    azim = np.empty((n_steps, n), dtype=np.float32)
    rng = np.empty((n_steps, n), dtype=np.float32)
    # unit vector from satellite to each station, in GCRS
    los = np.empty((n_steps, n, 3), dtype=np.float64)

    for j, st in enumerate(stations):
        topo = wgs84.latlon(st.lat_deg, st.lon_deg, elevation_m=st.alt_m)
        diff = (satellite - topo).at(times)
        alt, az, dist = diff.altaz()
        elev[:, j] = alt.degrees
        azim[:, j] = az.degrees
        rng[:, j] = dist.km
        gs_pos_km = topo.at(times).position.km          # (3, T)
        v = (gs_pos_km - sat_pos_km).T                  # (T, 3) sat -> station
        los[:, j, :] = v / np.linalg.norm(v, axis=1, keepdims=True)

    if with_separation:
        # cos(sep_ij) = los_i . los_j
        cos_sep = np.einsum("tid,tjd->tij", los, los)
        sep = np.degrees(np.arccos(np.clip(cos_sep, -1.0, 1.0))).astype(np.float32)
    else:
        sep = np.zeros((1, n, n), dtype=np.float32)

    return PassGeometry(
        times_utc=offsets, t0_iso=t_start.utc_iso(),
        station_names=[s.short for s in stations],
        elevation_deg=elev, azimuth_deg=azim, range_km=rng,
        sep_deg=sep, dt_s=dt_s, orig_step=np.arange(n_steps),
    )


# ---------------------------------------------------------------------------
# Pass segmentation and co-visibility
# ---------------------------------------------------------------------------

def find_passes(elev_deg: np.ndarray, min_elev: float = 10.0,
                min_len: int = 3) -> list:
    """Return [(i_start, i_end_exclusive), ...] for one station's elevation."""
    above = elev_deg >= min_elev
    passes = []
    i = 0
    n = len(above)
    while i < n:
        if above[i]:
            j = i
            while j < n and above[j]:
                j += 1
            if j - i >= min_len:
                passes.append((i, j))
            i = j
        else:
            i += 1
    return passes


def find_network_passes(geom, min_elev: float = 10.0,
                        min_len: int = 3, pad: int = 0) -> list:
    """Group time into 'network passes': maximal windows where >=1 station is up.

    Accepts either a `PassGeometry` or a raw (T, N) elevation array.
    Returns [(i_start, i_end_exclusive), ...].
    """
    elev = geom.elevation_deg if hasattr(geom, "elevation_deg") else geom
    any_up = (np.asarray(elev) >= min_elev).any(axis=1)
    segs = []
    i, n = 0, len(any_up)
    while i < n:
        if any_up[i]:
            j = i
            while j < n and any_up[j]:
                j += 1
            if j - i >= min_len:
                segs.append((max(0, i - pad), min(n, j + pad)))
            i = j
        else:
            i += 1
    return segs


def covisibility_stats(geom: PassGeometry, min_elev: float = 20.0) -> dict:
    """Co-visibility census over the whole geometry window.

    Returns per-pair simultaneous-visibility duration and the distribution of
    look-angle separation while co-visible.
    """
    up = geom.elevation_deg >= min_elev          # (T, N)
    n = geom.n_stations
    names = geom.station_names
    pair_seconds = np.zeros((n, n))
    pair_sep = {}
    for a in range(n):
        for b in range(a + 1, n):
            both = up[:, a] & up[:, b]
            pair_seconds[a, b] = pair_seconds[b, a] = both.sum() * geom.dt_s
            if both.any() and geom.sep_deg.shape[0] > 1:
                pair_sep[(names[a], names[b])] = geom.sep_deg[both, a, b]
    return {
        "names": names,
        "pair_seconds": pair_seconds,
        "pair_sep_deg": pair_sep,
        "n_up_hist": np.bincount(up.sum(axis=1), minlength=n + 1),
        "min_elev": min_elev,
        "total_seconds": geom.n_steps * geom.dt_s,
    }


# ---------------------------------------------------------------------------
# Sun position (low-precision almanac formulae, good to ~0.01 deg)
# ---------------------------------------------------------------------------

def _days_since_j2000(unix_s):
    return (np.asarray(unix_s, dtype=float) / 86400.0) + 2440587.5 - 2451545.0


def sun_ra_dec_deg(unix_s):
    """Apparent right ascension and declination of the Sun, in degrees."""
    n = _days_since_j2000(unix_s)
    L = np.radians((280.460 + 0.9856474 * n) % 360.0)
    g = np.radians((357.528 + 0.9856003 * n) % 360.0)
    lam = L + np.radians(1.915) * np.sin(g) + np.radians(0.020) * np.sin(2 * g)
    eps = np.radians(23.439 - 4e-7 * n)
    ra = np.degrees(np.arctan2(np.cos(eps) * np.sin(lam), np.cos(lam))) % 360.0
    dec = np.degrees(np.arcsin(np.sin(eps) * np.sin(lam)))
    return ra, dec


def sun_elevation_deg(unix_s, lat_deg: float, lon_deg: float):
    """Solar elevation at a ground site, in degrees (no refraction)."""
    n = _days_since_j2000(unix_s)
    ra, dec = sun_ra_dec_deg(unix_s)
    gmst = (280.46061837 + 360.98564736629 * n) % 360.0
    ha = np.radians(gmst + lon_deg - ra)
    lat, dec = np.radians(lat_deg), np.radians(dec)
    s = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(ha)
    return np.degrees(np.arcsin(np.clip(s, -1.0, 1.0)))


def study_satellite(alt_km: float = 500.0, ltan_h: float = 12.0,
                    mean_anomaly_deg: float = 0.0, epoch=(2026, 1, 1),
                    ts=None) -> EarthSatellite:
    """The orbit used throughout the paper.

    Circular and sun-synchronous, with the right ascension of the ascending
    node chosen so that the local time of the ascending node is `ltan_h`.  The
    default of 12 h puts the descending passes at local midnight, which is the
    Micius configuration.  `mean_anomaly_deg` shifts the ground track without
    changing the orbital plane, and is how the held-out geometry is made.
    """
    ts = ts or load.timescale()
    t0 = ts.utc(*epoch)
    unix = (t0.tt - 2440587.5) * 86400.0 - 69.184        # TT -> UTC, close enough
    ra_sun, _ = sun_ra_dec_deg(unix)
    raan = (float(ra_sun) + 15.0 * (ltan_h - 12.0)) % 360.0
    return synthetic_sso(alt_km, raan, mean_anomaly_deg, epoch_ts=t0, ts=ts)
