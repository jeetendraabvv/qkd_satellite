"""Unit tests for the simulator, the finite-key layer and the planners.

Run:  python -m pytest -q tests        (about half a minute on one core)
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.common import CALIBRATED_QKD, build_env, setup            # noqa: E402
from src.baselines import (HEURISTICS, Planner, exact_optimum,          # noqa: E402
                           reference_and_bound, run_actions, run_policy,
                           static_single)
from src.env import IDLE, STAY                                          # noqa: E402
from src.geometry import find_passes, sun_elevation_deg                 # noqa: E402
from src.qkd import (BlockCounts, block_threshold_pulses,               # noqa: E402
                     key_upper_bound_per_pulse, secret_key_length)

SEEDS = range(10_000, 10_006)


@pytest.fixture(scope="module")
def env():
    return build_env(setup(network="india_n3"))


@pytest.fixture(scope="module")
def small():
    return build_env(setup(network="india_n2", dt_s=20.0))


# -- geometry ---------------------------------------------------------------

def test_covisibility_limit_matches_spherical_formula():
    """Largest ground separation of two stations that can both see a 500 km
    satellite above the mask: 2 R lambda, lambda = acos(R cos e / (R+h)) - e."""
    R, h = 6371.0, 500.0

    def dmax(mask_deg):
        e = np.radians(mask_deg)
        return 2 * R * (np.arccos(R * np.cos(e) / (R + h)) - e)

    assert dmax(10) == pytest.approx(3126, abs=15)
    assert dmax(20) == pytest.approx(2088, abs=15)
    assert dmax(20) < 2100 < dmax(15)           # Hanle-Bengaluru is ~2140 km


def test_find_passes_respects_mask():
    elev = np.array([0, 5, 21, 40, 22, 19, 3, 25, 30, 26, 10], dtype=float)
    assert [tuple(p) for p in find_passes(elev, min_elev=20.0, min_len=1)] \
        == [(2, 5), (7, 10)]


def test_sun_is_up_at_local_noon_and_down_at_midnight():
    noon_utc = np.datetime64("2026-03-21T06:45:00", "s").astype("int64")   # ~12:00 at 78.96 E
    assert sun_elevation_deg(float(noon_utc), 32.78, 78.96) > 40
    assert sun_elevation_deg(float(noon_utc + 12 * 3600), 32.78, 78.96) < -40


# -- finite-key layer -------------------------------------------------------

def test_key_length_is_zero_below_threshold_and_never_negative():
    p, rng = CALIBRATED_QKD, np.random.default_rng(0)
    for _ in range(300):
        bc = BlockCounts()
        bc.add(10 ** -rng.uniform(1.8, 5.0), 10 ** rng.uniform(5.0, 11.5), p)
        assert secret_key_length(bc, p) >= 0.0
    tiny = BlockCounts()
    tiny.add(1e-3, 1e6, p)
    assert secret_key_length(tiny, p) == 0.0
    big = BlockCounts()
    big.add(1e-3, 1e11, p)
    assert secret_key_length(big, p) > 0.0


def test_pooling_two_short_blocks_can_beat_their_sum():
    p, eta = CALIBRATED_QKD, 1e-3
    n = 0.7 * block_threshold_pulses(eta, p)
    a, pooled = BlockCounts(), BlockCounts()
    a.add(eta, n, p)
    pooled.add(eta, n, p)
    pooled.add(eta, n, p)
    assert secret_key_length(a, p) == 0.0
    assert secret_key_length(pooled, p) > 0.0


def test_key_length_below_asymptotic_majorant():
    p, rng = CALIBRATED_QKD, np.random.default_rng(1)
    for _ in range(300):
        bc, ub = BlockCounts(), 0.0
        for _ in range(rng.integers(1, 5)):
            eta, n = 10 ** -rng.uniform(1.8, 4.5), 10 ** rng.uniform(8, 11)
            bc.add(eta, n, p)
            ub += float(key_upper_bound_per_pulse(eta, p)) * n
        assert secret_key_length(bc, p) <= ub


# -- environment ------------------------------------------------------------

def test_static_policy_never_hands_over(env):
    for seed in SEEDS:
        info = run_policy(env, static_single(0), seed=seed)
        assert info["handovers"] == 0
        assert info["handover_seconds"] == 0.0


def test_time_accounting_adds_up(env):
    for seed in SEEDS:
        info = run_policy(env, HEURISTICS["B5_prop_fair"](), seed=seed)
        parts = (info["on_target_seconds"] + info["acq_seconds"]
                 + info["handover_seconds"] + info["idle_seconds"])
        assert parts == pytest.approx(info["in_pass_seconds"])
        assert parts == pytest.approx(info["episode_steps"] * env.sc.geom.dt_s)


def test_minimum_dwell_limits_retargeting(env):
    """Asking for a different station at every step is honoured at most once
    per dwell period."""
    env.reset(seed=10_000)
    L, dt = len(env.idx), env.sc.geom.dt_s
    actions = np.array([1 + (k % env.n) for k in range(L)])
    info = run_actions(env, actions, seed=10_000)
    n_pass = int(env.gap_after.sum())
    assert info["acquisitions"] == n_pass
    assert info["handovers"] <= L * dt / env.cfg.min_dwell_s


def test_no_key_during_dead_time_and_idle_after_pass(env):
    env.reset(seed=10_002)
    first = int(np.argmax(env.sc.visible[env.idx[0]])) + 1
    dead = int(np.ceil((env.cfg.settle_s + env.cfg.acquire_s) / env.sc.geom.dt_s))
    env.step(first)
    for _ in range(dead - 1):
        assert sum(b.n_pulses for b in env.blocks) == 0.0
        env.step(STAY)
    end = int(np.argmax(env.gap_after))
    while env.k <= end:
        env.step(STAY)
    assert env.target == IDLE


def test_jain_index_is_one_over_n_for_a_single_served_station(env):
    for seed in range(10_000, 10_040):
        info = run_policy(env, static_single(0), seed=seed)
        if info["distilled_bits"] > 0:
            assert info["jain_fairness"] == pytest.approx(1.0 / env.n)
            return
    pytest.skip("no key on the sampled days")


def test_reported_key_is_the_sum_of_block_lengths(env):
    for seed in SEEDS:
        info = run_policy(env, HEURISTICS["FK_planner"](), seed=seed)
        blocks = sum(secret_key_length(b, env.p) for b in env.blocks)
        assert info["distilled_bits"] == pytest.approx(blocks)


# -- planners ---------------------------------------------------------------

def test_planner_replay_matches_environment(env):
    for seed in SEEDS:
        info, ub = reference_and_bound(env, seed)      # asserts replay == plan
        assert ub + 1.0 >= info["distilled_bits"]


def test_additive_dp_is_optimal_against_enumeration(small):
    """The dynamic program maximises an additive objective exactly."""
    from src.baselines import _enumerate_pass
    small.reset(seed=10_002)
    plan = Planner(small)
    k0, k1 = plan.passes[0]
    S = _enumerate_pass(plan, k0, k1, 10 ** 7)
    g = plan.bound
    best = max(sum(g[k0 + i, j - 1] for i, j in enumerate(row) if j) for row in S)
    V, _ = plan._pass_dp(k0, k1, g)
    assert V[0, IDLE] == pytest.approx(best, rel=1e-9)


def test_reference_optimum_bound_are_ordered(small):
    for seed in SEEDS:
        small.reset(seed=seed)
        opt, _ = exact_optimum(small)
        info, ub = reference_and_bound(small, seed)
        assert info["distilled_bits"] <= opt + 2.0 <= ub + 4.0
        for name, mk in HEURISTICS.items():
            assert run_policy(small, mk(), seed=seed)["distilled_bits"] <= opt + 2.0


def test_finite_key_planner_does_not_read_hidden_cloud(env):
    """Two episodes with the same forecast and observations must give the same
    schedule: hiding the realised cloud from the planner changes nothing."""
    pol = HEURISTICS["FK_planner"]()
    env.reset(seed=10_002)

    class Guard(np.ndarray):
        def __getitem__(self, k):
            raise AssertionError("planner read the hidden channel state")

    done = False
    while not done:
        eta, kap = env.eta_true, env.kappa
        env.eta_true, env.kappa = eta.view(Guard), kap.view(Guard)
        try:
            a = pol(env, int(env.idx[env.k]))
        finally:
            env.eta_true, env.kappa = eta, kap
        _, _, done, _, _ = env.step(STAY if a == env.target else a)
