"""Gymnasium environment: intra-pass, multi-site SatQKD scheduling as a POMDP.

State that matters for the decision:
  * the *slew timer* -- retargeting the optical terminal costs
    Delta-theta / omega_max + settle + PAT re-acquisition, during which the
    key rate is zero for every station;
  * the *open finite-key block* per station -- sifted counts below the
    distillation threshold are worth exactly zero, and a block pools the
    counts of every pass inside the accounting horizon.

Accounting.  One block per station is kept open for the whole episode (the
accounting horizon, 24 h by default).  Parameter estimation, error correction
and privacy amplification are modelled as running ONCE per block, at the end
of the horizon, on the pooled counts.  The running value `ell[j]` is the length
the block would have if it were closed now; its increments are the reward.

The environment is partially observed: the agent sees a lagged, noisy cloud
forecast and, for a station it is locked on, the realised state of that link.
It never sees the cloud state of a station it is not pointing at.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:                                     # pragma: no cover
    gym, spaces = None, None

from .channel import Channel, ChannelConfig, STUDY_DOWNLINK, make_site_optics
from .geometry import PassGeometry
from .qkd import (BlockCounts, QKDParams, asymptotic_key_rate_per_pulse,
                  gain, key_upper_bound_per_pulse, secret_key_length)

IDLE = 0            # internal target id for "not pointing anywhere"
STAY = 0            # ACTION 0 = keep the current target.

# Action semantics.  Actions are {STAY} U {retarget to station j}, NOT
# {point at station j}.  With the latter, the policy has to re-emit the same
# station index at every timestep to hold a lock, and any wobble in the network
# output causes a retarget; PPO reliably converges to a chattering policy that
# spends >60% of the pass slewing.  With STAY as a dedicated action the policy
# learns one dominant action and only has to decide *when* to hand over.


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class SchedulerConfig:
    min_elev_deg: float = 20.0          # one mask for the survey AND the simulator
    night_only: bool = True             # serve a station only while it is dark
    sun_max_elev_deg: float = -6.0      # "dark" = Sun below civil twilight
    slew_rate_deg_s: float = 1.0        # optical terminal max angular rate
    settle_s: float = 3.0               # mechanical settling
    acquire_s: float = 10.0             # PAT re-acquisition / link re-lock
    min_dwell_s: float = 20.0           # minimum time between accepted retarget
                                        # commands
    dt_s: float = 5.0                   # decision grid
    episode_hours: float = 24.0         # accounting horizon of a block
    belief_ttl_s: float = 600.0         # how long a direct link observation
                                        # overrides the forecast
    fairness_alpha: float = 0.0         # 0 = throughput; >0 = alpha-fair
    shaping_beta: float = 0.30          # potential-based shaping weight
    shaping_power: float = 2.0          # >1 makes the potential convex
    reward_scale: float = 1e-5          # bits -> O(1) reward
    observe_forecast: bool = True
    observe_block_state: bool = True
    seed: int = 0


# ---------------------------------------------------------------------------
# Scenario: everything that is expensive and does not change between episodes
# ---------------------------------------------------------------------------

class Scenario:
    """Pre-computed geometry and clear-sky channel for one satellite + network."""

    def __init__(self, geom: PassGeometry, stations, cfg: SchedulerConfig,
                 qkd: QKDParams = None, chan_cfg: ChannelConfig = None):
        self.geom = geom
        self.stations = list(stations)
        self.cfg = cfg
        self.qkd = qkd or QKDParams()
        chan_cfg = chan_cfg or STUDY_DOWNLINK
        self.n = len(self.stations)

        elev = geom.elevation_deg.astype(float)
        rng_km = geom.range_km.astype(float)
        self.visible = elev >= cfg.min_elev_deg
        if cfg.night_only:
            self.visible &= geom.sun_elev_deg < cfg.sun_max_elev_deg

        # clear-sky transmittance per (t, station)
        eta = np.zeros_like(elev)
        for j, st in enumerate(self.stations):
            ch = Channel(chan_cfg.with_(rx_aperture_m=st.rx_aperture_m),
                         make_site_optics(st, chan_cfg.wavelength_m))
            e = np.where(self.visible[:, j], elev[:, j], 90.0)
            r = np.where(self.visible[:, j], rng_km[:, j], 1e5)
            eta[:, j] = ch.transmittance(e, r)
        self.eta_clear = np.where(self.visible, eta, 0.0)

        # instantaneous asymptotic rate, used by the heuristics and observations
        self.rate_clear = np.where(
            self.visible,
            asymptotic_key_rate_per_pulse(self.eta_clear, self.qkd) * self.qkd.f_rep_hz,
            0.0)

        self.delev = np.gradient(elev, geom.dt_s, axis=0)
        self.t_s = geom.orig_step.astype(float) * geom.dt_s     # wall clock

        # rows in which at least one station can be served, split into passes
        act = np.flatnonzero(self.visible.any(axis=1))
        keep = []
        if act.size:
            cut = np.flatnonzero(np.diff(geom.orig_step[act]) > 1) + 1
            for seg in np.split(act, cut):
                if len(seg) >= 5:
                    keep.append(seg)
        self.segments = [(int(s[0]), int(s[-1]) + 1) for s in keep]
        self.active_idx = np.concatenate(keep) if keep else np.arange(0)

        # finite-key threshold, in sifted-Z detections, at a good link (the
        # 75th percentile of clear-sky transmittance).  Only used to scale the
        # shaping potential and two observation features.
        pos = self.eta_clear[self.eta_clear > 0]
        ref = float(np.percentile(pos, 75)) if pos.size else 1e-3
        self.cliff_sifted = _cliff_in_sifted(ref, self.qkd)

        self.sep = geom.sep_deg

    @property
    def n_days(self) -> int:
        steps_per_day = 86400.0 / self.geom.dt_s
        return int(np.ceil((self.geom.orig_step[-1] + 1) / steps_per_day))

    def retarget_seconds(self, t_idx: int, frm: int, to: int) -> float:
        """Dead time to move the terminal from station `frm` to station `to`.

        `frm`/`to` are 1-based station ids; 0 = idle.  From idle the cost is an
        ACQUISITION (settle and lock, no slew charged); between two stations it
        is a HANDOVER and the look-angle separation is slewed through as well.
        """
        c = self.cfg
        if to == IDLE or frm == to:
            return 0.0
        if frm == IDLE:
            return c.settle_s + c.acquire_s
        dtheta = float(self.sep[t_idx, frm - 1, to - 1])
        return dtheta / max(c.slew_rate_deg_s, 1e-6) + c.settle_s + c.acquire_s


def _cliff_in_sifted(eta: float, p: QKDParams) -> float:
    """Sifted-Z detections needed before the finite-key length becomes positive."""
    lo, hi = 1e4, 1e12

    def ok(n_sift):
        bc = BlockCounts()
        q = float(np.sum(p.probs * np.array([gain(eta, k, p) for k in p.intensities])))
        n_pulses = n_sift / max(p.p_z ** 2 * q, 1e-300)
        bc.add(eta, n_pulses, p)
        return secret_key_length(bc, p) > 0

    if not ok(hi):
        return np.inf
    for _ in range(50):
        mid = np.sqrt(lo * hi)
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

N_FEAT = 12


class SatQKDSchedulingEnv(gym.Env if gym else object):
    """Discrete-action scheduler over one satellite and N ground stations."""

    metadata = {"render_modes": []}

    def __init__(self, scenario: Scenario, cloud_model):
        self.sc = scenario
        self.cfg = scenario.cfg
        self.p = scenario.qkd
        self.n = scenario.n
        self.cloud_model = cloud_model

        self.n_actions = self.n + 1          # STAY + one retarget per station
        self.n_feat_per_station = N_FEAT
        obs_dim = self.n * N_FEAT + 3
        if spaces is not None:
            self.action_space = spaces.Discrete(self.n_actions)
            self.observation_space = spaces.Box(-5.0, 5.0, (obs_dim,), np.float32)

        self._rng = np.random.default_rng(self.cfg.seed)
        self.steps_per_day = int(round(86400.0 / scenario.geom.dt_s))
        self.episode_steps = int(round(self.cfg.episode_hours * 3600
                                       / scenario.geom.dt_s))
        self.n_dwell = int(np.ceil(self.cfg.min_dwell_s / scenario.geom.dt_s))

    # -- episode plumbing ---------------------------------------------------

    def _episode_indices(self, start_step: int):
        """Scenario rows whose wall-clock time is in [start, start + horizon)."""
        idx = self.sc.active_idx
        orig = self.sc.geom.orig_step[idx]
        lo = np.searchsorted(orig, start_step)
        hi = np.searchsorted(orig, start_step + self.episode_steps)
        return idx[lo:hi]

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        opt = options or {}
        cloud_seed = int(self._rng.integers(1 << 30))

        # Episodes start at 00 UTC of a day of the geometry window, so that the
        # time of day of every pass is the same in the orbit and in the weather.
        n_start = max(1, self.sc.n_days - int(np.ceil(self.cfg.episode_hours / 24.0)) + 1)
        day = opt.get("day")
        for _ in range(4 * n_start):
            d = int(self._rng.integers(n_start)) if day is None else int(day)
            self.idx = self._episode_indices(d * self.steps_per_day)
            if len(self.idx) >= 5 or day is not None:
                break
        self.day = d
        self.t0_s = d * 86400.0
        self.k = 0
        L = len(self.idx)

        self.cloud = self.cloud_model.episode(
            cloud_seed, 0.0, self.cfg.episode_hours * 3600.0,
            day=opt.get("weather_day"))
        secs = self.sc.t_s[self.idx] - self.t0_s
        self.kappa = self.cloud.kappa_at(secs)               # (L, N) hidden
        self.fc = self.cloud.forecast_at(secs)               # (L, N) observable
        self.eta_true = self.sc.eta_clear[self.idx] * self.kappa
        self.gap_after = np.zeros(L, dtype=bool)             # pass ends at row k
        if L > 1:
            self.gap_after[:-1] = np.diff(self.sc.geom.orig_step[self.idx]) > 1
        if L:
            self.gap_after[-1] = True

        self.blocks = [BlockCounts() for _ in range(self.n)]
        self.pass_blocks = [BlockCounts() for _ in range(self.n)]
        self.ell = np.zeros(self.n)
        self.key_per_pass = np.zeros(self.n)
        self.key_asym = np.zeros(self.n)
        self.key_bound = np.zeros(self.n)
        self.target = IDLE
        self.slew_left = 0.0
        self.slew_kind = "acq"
        self.dwell = 1e6                       # free to retarget at t=0
        self.last_seen = np.full(self.n, 1e4)  # s since the link was observed
        self.seen_state = np.full(self.n, 0.5) # last observed state, 1 = clear
        self.stats = {"acq_s": 0.0, "handover_s": 0.0, "on_target_s": 0.0,
                      "idle_s": 0.0, "acquisitions": 0, "handovers": 0}
        self.trace = []          # (row, target, slewing) for the timeline figure
        self.block_trace = []    # open-block size over time
        return self._obs(), {}

    # -- what the scheduler may know ------------------------------------------

    def belief(self) -> np.ndarray:
        """Clear-sky probability per station as far as the scheduler can tell.

        The forecast, overridden by a direct observation of the link for a
        station that was locked within the last `belief_ttl_s` seconds.
        """
        k = min(self.k, len(self.idx) - 1)
        b = np.clip(self.fc[k], 0.0, 1.0).copy()
        fresh = self.last_seen <= self.cfg.belief_ttl_s
        b[fresh] = self.seen_state[fresh]
        return b

    def _obs(self):
        k = min(self.k, len(self.idx) - 1)
        t = int(self.idx[k])
        sc, cfg = self.sc, self.cfg
        elev = sc.geom.elevation_deg[t]
        fresh = self.last_seen <= cfg.belief_ttl_s

        feats = np.zeros((self.n, N_FEAT), dtype=np.float32)
        feats[:, 0] = np.clip(elev / 90.0, 0, 1)
        feats[:, 1] = np.clip(sc.delev[t] / 1.0, -2, 2)
        feats[:, 2] = sc.visible[t].astype(np.float32)
        feats[:, 3] = np.clip(np.log10(sc.rate_clear[t] + 1.0) / 6.0, 0, 2)
        feats[:, 4] = self.fc[k] if cfg.observe_forecast else 0.5
        feats[:, 5] = np.where(fresh, self.seen_state, 0.5)
        feats[:, 6] = np.clip(self.last_seen / 3600.0, 0, 3)
        if cfg.observe_block_state:
            sift = np.array([b.sifted_z for b in self.blocks])
            feats[:, 7] = np.clip(np.log10(sift + 1.0) / 10.0, 0, 2)
            feats[:, 8] = np.clip(sift / max(sc.cliff_sifted, 1.0), 0, 2)
            feats[:, 9] = (sift >= sc.cliff_sifted).astype(np.float32)
        if self.target != IDLE:
            feats[self.target - 1, 10] = 1.0
            feats[:, 11] = np.clip(sc.sep[t, self.target - 1, :] / 180.0, 0, 1)

        glob = np.array([
            1.0 - self.k / max(len(self.idx), 1),
            np.clip(self.slew_left / 60.0, 0, 1),
            np.clip(np.sum(self.ell) / 1e8, 0, 2),
        ], dtype=np.float32)
        return np.concatenate([feats.ravel(), glob]).astype(np.float32)

    # -- dynamics -----------------------------------------------------------

    def step(self, action: int):
        action = int(action)
        sc, cfg, dt = self.sc, self.cfg, self.sc.geom.dt_s
        k = self.k
        t = int(self.idx[k])

        action = self.target if action == STAY else action

        # honour a retarget only if the minimum dwell has elapsed
        if action != self.target and self.dwell >= cfg.min_dwell_s:
            self.slew_left = sc.retarget_seconds(t, self.target, action)
            if self.target == IDLE:
                self.slew_kind = "acq"
                self.stats["acquisitions"] += 1
            else:
                self.slew_kind = "handover"
                self.stats["handovers"] += 1
            self.target = action
            self.dwell = 0.0
        self.dwell += dt

        phi_before = self._potential()

        gained_bits = 0.0
        self.last_seen += dt
        if self.slew_left > 0:
            self.slew_left = max(0.0, self.slew_left - dt)
            self.stats[f"{self.slew_kind}_s"] += dt
        elif self.target != IDLE and sc.visible[t, self.target - 1]:
            j = self.target - 1
            eta = float(self.eta_true[k, j])
            n_pulses = self.p.f_rep_hz * dt
            before = self.ell[j]
            self.blocks[j].add(eta, n_pulses, self.p)
            self.pass_blocks[j].add(eta, n_pulses, self.p)
            self.ell[j] = secret_key_length(self.blocks[j], self.p)
            gained_bits = self.ell[j] - before
            self.key_asym[j] += float(
                asymptotic_key_rate_per_pulse(eta, self.p)) * n_pulses
            self.key_bound[j] += float(
                key_upper_bound_per_pulse(eta, self.p)) * n_pulses
            self.stats["on_target_s"] += dt
            # being locked reveals the state of this one link
            self.last_seen[j] = 0.0
            self.seen_state[j] = 1.0 if self.kappa[k, j] > 0.5 else 0.0
        else:
            self.stats["idle_s"] += dt

        self.trace.append((t, self.target, self.slew_left > 0))
        if self.k % 4 == 0:
            self.block_trace.append(
                (t, [b.sifted_z for b in self.blocks], self.ell.copy()))

        # advance; at the end of a pass the link is lost and the terminal idles
        self.k += 1
        done = self.k >= len(self.idx)
        if self.gap_after[k]:
            for j in range(self.n):
                if self.pass_blocks[j].n_pulses > 0:
                    self.key_per_pass[j] += secret_key_length(
                        self.pass_blocks[j], self.p)
                    self.pass_blocks[j] = BlockCounts()
            self.slew_left = 0.0
            self.target = IDLE
            self.dwell = 1e6

        phi_after = self._potential()
        reward = (gained_bits * cfg.reward_scale
                  + cfg.shaping_beta * (phi_after - phi_before))
        if cfg.fairness_alpha > 0 and done:
            reward += self._fairness_bonus()

        info = self.summary() if done else {}
        return self._obs(), float(reward), done, False, info

    def _potential(self) -> float:
        """Progress of each open block toward the threshold, convex in occupancy."""
        sift = np.array([b.sifted_z for b in self.blocks])
        prog = np.clip(sift / max(self.sc.cliff_sifted, 1.0), 0.0, 1.0)
        return float(np.mean(prog ** self.cfg.shaping_power))

    def _fairness_bonus(self) -> float:
        x = self.ell / max(self.ell.sum(), 1.0)
        a = self.cfg.fairness_alpha
        x = np.clip(x, 1e-9, None)
        return float(np.sum(x ** (1 - a) / (1 - a))) if a != 1 else float(np.sum(np.log(x)))

    # -- reporting ----------------------------------------------------------

    def summary(self) -> dict:
        ell = self.ell.copy()
        tot = float(ell.sum())
        jain = (ell.sum() ** 2 / (self.n * np.sum(ell ** 2))) if np.any(ell > 0) else 0.0
        s = self.stats
        slew = s["acq_s"] + s["handover_s"]
        in_pass = s["on_target_s"] + slew + s["idle_s"]
        rng = np.random.default_rng(int(self._rng.integers(1 << 30)))
        sampled = sum(secret_key_length(b.sampled(rng), self.p)
                      for b in self.blocks)
        return {
            "distilled_bits": tot,                     # pooled over the horizon
            "per_station_bits": ell,
            "key_per_pass_bits": float(self.key_per_pass.sum()),
            "key_asymptotic_bits": float(self.key_asym.sum()),
            "key_bound_bits": float(self.key_bound.sum()),
            "distilled_bits_sampled": float(sampled),
            "jain_fairness": float(jain),
            "raw_sifted_total": float(sum(b.sifted_z for b in self.blocks)),
            "blocks_closed": int((ell > 0).sum()),
            "block_completion_rate": float((ell > 0).mean()),
            "acquisitions": s["acquisitions"],
            "handovers": s["handovers"],
            "acq_seconds": s["acq_s"],
            "handover_seconds": s["handover_s"],
            "on_target_seconds": s["on_target_s"],
            "idle_seconds": s["idle_s"],
            "in_pass_seconds": in_pass,
            "dead_time_fraction": float(slew / max(in_pass, 1.0)),
            "handover_time_fraction": float(s["handover_s"] / max(in_pass, 1.0)),
            "episode_steps": len(self.idx),
            "day": self.day,
        }
