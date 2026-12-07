"""Shared setup for the experiment scripts.

One experimental condition is described by a plain dict (`Setup`), so that it
can be echoed into every result file and passed to worker processes.  The
expensive object is the `Scenario`: per-step geometry and clear-sky channel
over many days, of which only the in-pass rows are kept.
"""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from skyfield.api import load                                       # noqa: E402

from src.baselines import (HEURISTICS, reference_and_bound,          # noqa: E402
                           run_policy)
from src.channel import STUDY_DOWNLINK                              # noqa: E402
from src.env import Scenario, SchedulerConfig, SatQKDSchedulingEnv  # noqa: E402
from src.geometry import (PassGeometry, compute_geometry,           # noqa: E402
                          find_network_passes, study_satellite,
                          sun_elevation_deg)
from src.qkd import QKDParams                                       # noqa: E402
from src.stations import get_network                                # noqa: E402
from src.weather import (CloudConfig, ReanalysisCloud, SyntheticCloud,  # noqa: E402
                         clear_sky_climatology)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "data", "cache")
RESULTS = os.path.join(ROOT, "results")
TABLES = os.path.join(RESULTS, "tables")

# Detector parameters recovered from Behera & Sinha's published QBER (see E2).
CALIBRATED_QKD = QKDParams(e_detector=0.00993, dark_count_prob=3.487e-6)

EPOCH = (2026, 1, 1)
TRAIN_YEARS = (2005, 2018)        # ERA5 years a policy may train on
TEST_YEARS = (2019, 2024)         # ERA5 years used only for evaluation

# The training and the held-out geometry use the same orbital plane and
# different mean anomalies, so their ground tracks interleave.
SPLITS = {
    "train": dict(days=60, mean_anomaly=0.0, years=TRAIN_YEARS),
    "test": dict(days=30, mean_anomaly=137.0, years=TEST_YEARS),
}

# Every knob of an experimental condition, with the main-study value.
DEFAULT_SETUP = dict(
    network="india", split="test", month=1, weather="era5",
    slew=1.0, mask=20.0, night_only=True, alt_km=500.0, ltan_h=12.0,
    episode_hours=24.0, forecast_lag_s=3600.0, forecast_noise=0.15,
    inter_regional=0.0, aperture_m=None,
    observe_block_state=True, observe_forecast=True, shaping_beta=0.30,
    dt_s=5.0,
)


def setup(**kw) -> dict:
    bad = set(kw) - set(DEFAULT_SETUP)
    assert not bad, f"unknown setup keys {bad}"
    return {**DEFAULT_SETUP, **kw}


def _key(**kw) -> str:
    return hashlib.md5(repr(sorted(kw.items())).encode()).hexdigest()[:16]


def build_geometry(days: float, network: str, alt_km: float = 500.0,
                   min_elev: float = 20.0, dt_s: float = 5.0,
                   mean_anomaly: float = 0.0, ltan_h: float = 12.0,
                   chunk_days: float = 1.0, verbose: bool = False) -> PassGeometry:
    """Compacted geometry: only rows with a station above the mask are kept."""
    os.makedirs(CACHE, exist_ok=True)
    ck = os.path.join(CACHE, "geom2_" + _key(
        d=days, n=network, a=alt_km, m=min_elev, dt=dt_s, ma=mean_anomaly,
        lt=ltan_h, e=EPOCH) + ".pkl")
    if os.path.exists(ck):
        with open(ck, "rb") as fh:
            return pickle.load(fh)

    ts = load.timescale()
    t0 = ts.utc(*EPOCH)
    t0_unix = float(np.datetime64("%04d-%02d-%02dT00:00:00" % EPOCH, "s")
                    .astype("int64"))
    stations = get_network(network)
    sat = study_satellite(alt_km, ltan_h, mean_anomaly, EPOCH, ts)

    keep = {k: [] for k in ("elev", "azim", "rng", "sep", "orig")}
    done, t_start = 0.0, time.time()
    while done < days:
        span = min(chunk_days, days - done)
        g = compute_geometry(sat, stations, ts.tt_jd(t0.tt + done),
                             span * 86400.0, dt_s, ts=ts, with_separation=True)
        base = int(round(done * 86400.0 / dt_s))
        for a, b in find_network_passes(g.elevation_deg, min_elev, min_len=5):
            keep["elev"].append(g.elevation_deg[a:b])
            keep["azim"].append(g.azimuth_deg[a:b])
            keep["rng"].append(g.range_km[a:b])
            keep["sep"].append(g.sep_deg[a:b])
            keep["orig"].append(np.arange(base + a, base + b))
        done += span
    if not keep["elev"]:
        raise RuntimeError("no passes found -- check the elevation mask")
    orig = np.concatenate(keep["orig"])
    unix = t0_unix + orig * dt_s
    sun = np.stack([sun_elevation_deg(unix, s.lat_deg, s.lon_deg)
                    for s in stations], axis=1)
    geom = PassGeometry(
        times_utc=orig * dt_s, t0_iso=t0.utc_iso(),
        station_names=[s.short for s in stations],
        elevation_deg=np.concatenate(keep["elev"]),
        azimuth_deg=np.concatenate(keep["azim"]),
        range_km=np.concatenate(keep["rng"]),
        sep_deg=np.concatenate(keep["sep"]),
        dt_s=dt_s, orig_step=orig, sun_elev_deg=sun, t0_unix=t0_unix,
    )
    with open(ck, "wb") as fh:
        pickle.dump(geom, fh)
    if verbose:
        print(f"  geometry: {days:.0f} d, {geom.n_steps} in-pass rows "
              f"({time.time() - t_start:.0f} s)")
    return geom


def scheduler_config(s: dict) -> SchedulerConfig:
    return SchedulerConfig(
        min_elev_deg=s["mask"], night_only=s["night_only"],
        slew_rate_deg_s=s["slew"], episode_hours=s["episode_hours"],
        observe_block_state=s["observe_block_state"],
        observe_forecast=s["observe_forecast"],
        shaping_beta=s["shaping_beta"], dt_s=s["dt_s"])


def build_env(s: dict) -> SatQKDSchedulingEnv:
    """Environment for one experimental condition."""
    cfg = scheduler_config(s)
    split = SPLITS[s["split"]]
    stations = get_network(s["network"])
    if s["aperture_m"]:
        import dataclasses
        stations = [dataclasses.replace(st, rx_aperture_m=s["aperture_m"])
                    for st in stations]
    geom = build_geometry(split["days"], s["network"], alt_km=s["alt_km"],
                          min_elev=cfg.min_elev_deg, dt_s=cfg.dt_s,
                          mean_anomaly=split["mean_anomaly"], ltan_h=s["ltan_h"])
    sc = Scenario(geom, stations, cfg, qkd=CALIBRATED_QKD, chan_cfg=STUDY_DOWNLINK)
    ccfg = CloudConfig(forecast_lag_s=s["forecast_lag_s"],
                       forecast_noise=s["forecast_noise"],
                       inter_regional=s["inter_regional"])
    if s["weather"] == "era5":
        cloud = ReanalysisCloud(stations, s["month"], split["years"], ccfg)
    elif s["weather"] == "synthetic":
        # marginals from the TRAINING years, whichever split is being built
        cloud = SyntheticCloud(stations, s["month"], TRAIN_YEARS, ccfg)
    else:
        raise ValueError(s["weather"])
    # Climatological clear-sky probability, from the TRAINING years only.  A
    # causal planner may use it for passes it has no forecast for.
    cloud.prior_clear = clear_sky_climatology(stations, s["month"], TRAIN_YEARS)
    return SatQKDSchedulingEnv(sc, cloud)


# ---------------------------------------------------------------------------
# Running the baseline battery, in parallel over episodes
# ---------------------------------------------------------------------------

EVAL_SEED0 = 10_000
_ENV = None


def _init(s):
    global _ENV
    import torch                                      # noqa: F401
    torch.set_num_threads(1)
    _ENV = build_env(s)


def _episode(args):
    seed, with_ref, n_random = args
    out = {}
    for name, mk in HEURISTICS.items():
        out[name] = run_policy(_ENV, mk(), seed=seed)
    if with_ref:
        info, ub = reference_and_bound(_ENV, seed, n_random=n_random)
        out["B6_reference"] = info
        out["UB"] = {"distilled_bits": ub}
    return seed, _jsonable(out)


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def run_battery(s: dict, episodes: int, workers: int = 1, with_ref: bool = True,
                n_random: int = 24) -> dict:
    """Every baseline on `episodes` paired episodes -> {policy: [info, ...]}."""
    tasks = [(EVAL_SEED0 + i, with_ref, n_random) for i in range(episodes)]
    if workers > 1:
        with mp.get_context("fork").Pool(workers, initializer=_init,
                                         initargs=(s,)) as pool:
            rows = pool.map(_episode, tasks, chunksize=1)
    else:
        _init(s)
        rows = [_episode(t) for t in tasks]
    rows.sort(key=lambda r: r[0])
    return {name: [r[1][name] for r in rows] for name in rows[0][1]}


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

METRICS = ["distilled_bits", "key_per_pass_bits", "key_asymptotic_bits",
           "key_bound_bits", "distilled_bits_sampled", "raw_sifted_total",
           "block_completion_rate", "acquisitions", "handovers",
           "handover_seconds", "acq_seconds", "on_target_seconds",
           "in_pass_seconds", "dead_time_fraction", "handover_time_fraction"]


def mean_ci(v) -> dict:
    v = np.asarray(v, dtype=float)
    ci = 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
    return {"mean": float(v.mean()), "ci95": float(ci)}


def summarize(runs: list) -> dict:
    """Mean and 95% CI over episodes, plus the per-episode key."""
    out = {k: mean_ci([r[k] for r in runs]) for k in METRICS if k in runs[0]}
    out["distilled_bits"]["values"] = [float(r["distilled_bits"]) for r in runs]
    if "per_station_bits" in runs[0]:
        per = np.array([r["per_station_bits"] for r in runs], dtype=float).mean(axis=0)
        out["per_station_bits_mean"] = per.tolist()
        # Jain's index of the MEAN daily key per station.  (Averaging a per-day
        # index instead mixes in days on which no key at all is distilled.)
        out["jain_of_mean"] = float(per.sum() ** 2 / (len(per) * np.sum(per ** 2))) \
            if per.sum() > 0 else 0.0
        out["zero_key_days"] = float(np.mean([r["distilled_bits"] <= 0 for r in runs]))
    return out


def paired_test(a, b, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Paired comparison of per-episode key a against b.

    Reports the ratio of means with a bootstrap 95% interval (resampling
    episodes), and the two-sided Wilcoxon signed-rank p-value.
    """
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(a), size=(n_boot, len(a)))
    ratio = a[i].sum(axis=1) / np.maximum(b[i].sum(axis=1), 1.0)
    try:
        p = float(wilcoxon(a, b).pvalue)
    except ValueError:
        p = float("nan")
    return {"ratio": float(a.sum() / max(b.sum(), 1.0)),
            "ratio_ci95": [float(np.percentile(ratio, 2.5)),
                           float(np.percentile(ratio, 97.5))],
            "wilcoxon_p": p, "wins": int((a > b).sum()),
            "losses": int((a < b).sum()), "n": int(len(a))}


def print_table(res: dict, ref: str = "B6_reference"):
    print(f"\n{'policy':<16}{'key/day':>12}{'+/-':>10}{'%ref':>7}{'%UB':>7}"
          f"{'acq':>6}{'hand':>6}{'dead%':>7}{'jain':>7}{'zero%':>7}")
    rv = res[ref]["distilled_bits"]["mean"] if ref in res else None
    ub = res["UB"]["distilled_bits"]["mean"] if "UB" in res else None
    for name, s in res.items():
        d = s["distilled_bits"]
        if name == "UB":
            print(f"{name:<16}{d['mean']:12.4e}")
            continue
        print(f"{name:<16}{d['mean']:12.4e}{d['ci95']:10.2e}"
              f"{(d['mean']/rv*100 if rv else 0):7.1f}{(d['mean']/ub*100 if ub else 0):7.1f}"
              f"{s['acquisitions']['mean']:6.1f}{s['handovers']['mean']:6.1f}"
              f"{s['dead_time_fraction']['mean']*100:7.1f}"
              f"{s.get('jain_of_mean', 0):7.3f}{s.get('zero_key_days', 0)*100:7.1f}")
