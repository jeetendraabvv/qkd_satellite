"""Heuristic schedulers, the perfect-information reference and a certified bound.

B1  static_single        -- serve one station only
B2  greedy_elevation     -- track the highest visible station
B3  greedy_rate          -- track the highest believed instantaneous key rate
B4  round_robin          -- fixed equal time split among visible stations
B5  proportional_fair    -- maximise rate_j / (accumulated_j + eps)
B6  reference_schedule   -- best schedule found WITH perfect knowledge of the
                            realised cloud.  A feasible schedule, hence a LOWER
                            bound on the perfect-information optimum.
UB  upper_bound          -- exact maximum of an additive majorant of the
                            finite-key objective.  A certified UPPER bound on
                            the distilled key of every schedule.

The true perfect-information optimum lies between B6 and UB.

B2, B3 and B5 use a *break-even guard*: a handover is commanded only if the key
expected from the candidate over a lookahead window, after the dead time,
exceeds what staying would produce.  All heuristics act on `env.belief()`, the
same cloud information the learned policy observes.
"""

from __future__ import annotations

import itertools

import numpy as np

from .env import IDLE, STAY, SatQKDSchedulingEnv
from .qkd import (block_from_counts, count_rates, finite_size_factor,
                  key_upper_bound_per_pulse, key_upper_bound_terms,
                  secret_key_length)


# ---------------------------------------------------------------------------
# Policy runner
# ---------------------------------------------------------------------------

def run_policy(env: SatQKDSchedulingEnv, policy, seed: int = 0,
               absolute: bool = True, options: dict = None) -> dict:
    """Run one episode under a callable policy(env, t_idx) -> action.

    Heuristics return an ABSOLUTE target ("point at station j", 0 = no
    preference), while the environment's action 0 means STAY.  With
    absolute=True, asking for the current target is translated to STAY.
    """
    env.reset(seed=seed, options=options)
    done, info = len(env.idx) == 0, {}
    if done:
        return env.summary()
    while not done:
        t = int(env.idx[env.k])
        a = policy(env, t)
        if absolute:
            a = STAY if a == env.target else a
        _, _, done, _, info = env.step(a)
    return info


def run_actions(env: SatQKDSchedulingEnv, actions: np.ndarray, seed: int = 0,
                options: dict = None) -> dict:
    """Replay a fixed sequence of environment actions (0 = STAY)."""
    env.reset(seed=seed, options=options)
    done, info, k = len(env.idx) == 0, {}, 0
    if done:
        return env.summary()
    while not done:
        _, _, done, _, info = env.step(int(actions[k]))
        k += 1
    return info


# ---------------------------------------------------------------------------
# Heuristics
# ---------------------------------------------------------------------------

def _believed_rate(env, t):
    """Key rate each station would give now, as far as the scheduler can tell."""
    return env.sc.rate_clear[t] * env.belief()


def _break_even_ok(env, t, cur, cand, lookahead_s: float = 120.0) -> bool:
    """Is switching from `cur` to `cand` worth the retarget dead time?

    Integrates the clear-sky rate, scaled by the current belief, over the rest
    of the current pass up to `lookahead_s`.
    """
    if cand == cur:
        return True
    sc = env.sc
    d = sc.retarget_seconds(t, cur, cand)
    dt = sc.geom.dt_s
    k0 = env.k
    k_end = k0 + int(np.argmax(env.gap_after[k0:])) + 1       # end of this pass
    k1 = min(k0 + int(lookahead_s / dt), k_end)
    ts = env.idx[k0:k1]
    if len(ts) == 0:
        return False
    rates = sc.rate_clear[ts] * env.belief()[None, :]
    n_dead = int(np.ceil(d / dt))
    if n_dead >= len(ts):
        return False
    gain_switch = rates[n_dead:, cand - 1].sum() * dt
    gain_stay = rates[:, cur - 1].sum() * dt if cur != IDLE else 0.0
    return gain_switch > gain_stay


def static_single(station_index: int):
    """B1: serve one station (0-based index) whenever it can be served."""
    def pol(env, t):
        return station_index + 1 if env.sc.visible[t, station_index] else env.target
    return pol


def greedy_elevation(lookahead_s: float = 120.0):
    """B2: track the highest visible station, with a break-even guard."""
    def pol(env, t):
        elev = np.where(env.sc.visible[t], env.sc.geom.elevation_deg[t], -90.0)
        cand = int(np.argmax(elev)) + 1
        if elev[cand - 1] <= -90.0 or cand == env.target:
            return env.target
        return cand if _break_even_ok(env, t, env.target, cand, lookahead_s) \
            else env.target
    return pol


def greedy_rate(lookahead_s: float = 120.0):
    """B3: track the highest believed instantaneous key rate."""
    def pol(env, t):
        r = _believed_rate(env, t)
        cand = int(np.argmax(r)) + 1
        if r.max() <= 0 or cand == env.target:
            return env.target
        return cand if _break_even_ok(env, t, env.target, cand, lookahead_s) \
            else env.target
    return pol


def round_robin(slot_s: float = 120.0):
    """B4: fixed equal-time rotation among currently visible stations."""
    def pol(env, t):
        vis = np.where(env.sc.visible[t])[0]
        if len(vis) == 0:
            return env.target
        slot = int((env.k * env.sc.geom.dt_s) // slot_s)
        return int(vis[slot % len(vis)]) + 1
    return pol


def proportional_fair(lookahead_s: float = 120.0, eps: float = 1e6):
    """B5: opportunistic proportional-fair (single-satellite reduction of the
    scheduler of arXiv:2512.12514)."""
    def pol(env, t):
        r = _believed_rate(env, t)
        acc = np.array([b.sifted_z for b in env.blocks])
        cand = int(np.argmax(r / (acc + eps))) + 1
        if r.max() <= 0 or cand == env.target:
            return env.target
        return cand if _break_even_ok(env, t, env.target, cand, lookahead_s) \
            else env.target
    return pol


# ---------------------------------------------------------------------------
# Exact dynamic program for an ADDITIVE objective
# ---------------------------------------------------------------------------

class Planner:
    """Perfect-information planning over one episode.

    The transition is the environment's, step for step:

      * a retarget commanded at step k from target a to station b gives no key
        on steps k .. k+D-1, with D = ceil(T_re(k, a, b) / dt);
      * no further retarget is accepted before step k + n_dwell;
      * at the end of a pass the terminal idles, so every pass starts from
        IDLE and an acquisition costs ceil((t_settle + t_acq) / dt) steps;
      * there is no "park" action: once locked, the terminal can only stay or
        be retargeted to another station.

    For a per-step reward g[k, j] that is additive over time, passes decouple
    and `solve` returns the exact optimum.
    """

    def __init__(self, env: SatQKDSchedulingEnv, eta: np.ndarray = None):
        """`eta` is the (L, N) transmittance the plan assumes.  The default is
        the realised one, which is perfect information; a causal planner passes
        the clear-sky transmittance instead."""
        sc, cfg = env.sc, env.cfg
        self.env = env
        eta = env.eta_true if eta is None else eta
        self.L, self.N = len(env.idx), env.n
        dt = sc.geom.dt_s
        self.n_dwell = env.n_dwell
        L, N = self.L, self.N

        base = cfg.settle_s + cfg.acquire_s
        D = np.zeros((L, N + 1, N + 1), dtype=np.int64)
        if L:
            sep = sc.sep[env.idx].astype(float)
            D[:, 1:, 1:] = np.ceil(
                (sep / max(cfg.slew_rate_deg_s, 1e-6) + base) / dt - 1e-9)
            D[:, 0, 1:] = int(np.ceil(base / dt - 1e-9))
        self.D = D
        self.M = np.maximum(D, self.n_dwell)          # steps until free again

        ends = np.flatnonzero(env.gap_after) + 1
        starts = np.concatenate([[0], ends[:-1]]) if len(ends) else np.array([], int)
        self.passes = list(zip(starts.tolist(), ends.tolist()))

        p = env.p
        pulses = p.f_rep_hz * dt
        self.counts = count_rates(eta, p) * pulses                   # (L,N,4,3)
        self.counts[~sc.visible[env.idx]] = 0.0
        self.bound = key_upper_bound_per_pulse(eta, p) * pulses
        self.bound[~sc.visible[env.idx]] = 0.0
        # Second majorant: the finite-size penalties evaluated at the largest
        # block each station could collect if it were served exclusively.
        s0, s1, leak = key_upper_bound_terms(eta, p)
        n_max = self.counts[:, :, 0, :].sum(axis=(0, 2))             # (N,)
        eta_max = np.where(sc.visible[env.idx], eta, 0.0).max(axis=0) \
            if L else np.zeros(N)
        self.rho = np.array([finite_size_factor(n_max[j], eta_max[j], p)
                             for j in range(N)])
        self.bound2 = np.maximum(s0 + self.rho[None, :] * s1 - leak, 0.0) * pulses
        self.bound2[~sc.visible[env.idx]] = 0.0

    # -- exact additive DP ----------------------------------------------------

    def _pass_dp(self, k0: int, k1: int, g: np.ndarray):
        """Backward recursion over rows k0..k1-1 of one pass.

        V[i, a] is the best additive reward from row k0+i on, when the
        terminal is free to be retargeted and points at a (0 = idle).
        A[i, a] is the maximising target (a itself means stay).
        """
        N, cols = self.N, np.arange(self.N + 1)
        n = k1 - k0
        G = np.zeros((n, N + 1))
        G[:, 1:] = g[k0:k1]
        C = np.zeros((n + 1, N + 1))
        C[1:] = np.cumsum(G, axis=0)
        V = np.zeros((n + 1, N + 1))
        A = np.zeros((n, N + 1), dtype=np.int64)
        for i in range(n - 1, -1, -1):
            lock = np.minimum(i + self.D[k0 + i], n)        # (N+1, N+1)
            free = np.minimum(i + self.M[k0 + i], n)
            sw = C[free, cols[None, :]] - C[lock, cols[None, :]] \
                + V[free, cols[None, :]]
            sw[:, IDLE] = -np.inf                           # no park action
            sw[cols, cols] = -np.inf
            best_b = np.argmax(sw, axis=1)
            best_sw = sw[cols, best_b]
            stay = G[i] + V[i + 1]
            take = stay >= best_sw
            V[i] = np.where(take, stay, best_sw)
            A[i] = np.where(take, cols, best_b)
        return V, A

    def _rollout(self, k0: int, k1: int, A: np.ndarray, a: int,
                 actions: np.ndarray, served: np.ndarray):
        """Follow the policy A from row k0 with target a; fill the two arrays."""
        n, i = k1 - k0, 0
        while i < n:
            b = int(A[i, a])
            if b == a:
                served[k0 + i] = a
                i += 1
            else:
                actions[k0 + i] = b
                lock = min(i + int(self.D[k0 + i, a, b]), n)
                free = min(i + int(self.M[k0 + i, a, b]), n)
                served[k0 + lock:k0 + free] = b
                i, a = free, b

    def solve(self, g: np.ndarray):
        """Maximise sum of g[k, j] over the steps on which station j is served.

        Returns (value, actions, served) where `actions` are environment
        actions (0 = STAY) and `served[k]` is the station receiving key at
        step k (0 = none).
        """
        actions = np.zeros(self.L, dtype=np.int64)
        served = np.zeros(self.L, dtype=np.int64)
        total = 0.0
        for k0, k1 in self.passes:
            V, A = self._pass_dp(k0, k1, g)
            total += V[0, IDLE]
            self._rollout(k0, k1, A, IDLE, actions, served)
        return float(total), actions, served

    def solve_from(self, k: int, k1: int, a: int, g: np.ndarray):
        """Exact additive plan for the rest of a pass, from row k with the
        terminal free and pointing at a.  Returns (actions, served) for rows
        k..k1-1, indexed from 0."""
        _, A = self._pass_dp(k, k1, g)
        actions = np.zeros(self.L, dtype=np.int64)
        served = np.zeros(self.L, dtype=np.int64)
        self._rollout(k, k1, A, a, actions, served)
        return actions[k:k1], served[k:k1]

    # -- the non-additive objective, evaluated on a plan ----------------------

    def distilled(self, served: np.ndarray) -> float:
        """Total composable key of a plan, pooling each station's counts."""
        tot = 0.0
        for j in range(self.N):
            m = served == j + 1
            if m.any():
                tot += secret_key_length(
                    block_from_counts(self.counts[m, j].sum(axis=0)), self.env.p)
        return tot

    def upper_bound(self) -> float:
        """Certified upper bound on the distilled key of ANY schedule.

        The smaller of two exact maxima, each of an additive majorant of the
        objective: the asymptotic one, and the one carrying the finite-size
        penalties of the largest block each station could collect.
        """
        return min(self.solve(self.bound)[0], self.solve(self.bound2)[0])

    def reference(self, n_random: int = 24, sweeps: int = 2, seed: int = 0):
        """Best perfect-information schedule found by weighted additive DPs.

        Candidates weight each station's additive majorant by w_j.  All
        on/off subsets of stations are tried first, because the threshold makes
        concentrating on a subset the natural structure of a good plan; random
        weights and a coordinate refinement follow.
        """
        rng = np.random.default_rng(seed)
        N = self.N
        best = (-1.0, None, None)

        def trial(w):
            nonlocal best
            _, acts, served = self.solve(self.bound * np.asarray(w)[None, :])
            val = self.distilled(served)
            if val > best[0]:
                best = (val, acts, np.asarray(w, dtype=float).copy())
            return val

        can = self.bound.sum(axis=0) > 0                 # stations seen at all
        ids = np.flatnonzero(can)
        if len(ids) == 0:
            return 0.0, np.zeros(self.L, dtype=np.int64)
        for r in range(1, len(ids) + 1):
            for sub in itertools.combinations(ids, r):
                w = np.zeros(N)
                w[list(sub)] = 1.0
                trial(w)
        for _ in range(n_random):
            w = np.zeros(N)
            w[ids] = rng.dirichlet(np.ones(len(ids)) * 0.5) * len(ids)
            trial(w)
        for _ in range(sweeps):
            for j in ids:
                for f in (0.0, 0.5, 0.8, 1.25, 2.0):
                    w = best[2].copy()
                    w[j] = w[j] * f if w[j] > 0 or f == 0.0 else 1.0
                    trial(w)
        return best[0], best[1]


# ---------------------------------------------------------------------------
# Exact optimum by exhaustive enumeration (small instances only)
# ---------------------------------------------------------------------------

def _enumerate_pass(plan: "Planner", k0: int, k1: int, limit: int):
    """Every feasible schedule of one pass, as an (S, n) array of the station
    served at each row (0 = none).  Returns None above `limit` schedules.

    The moves are the environment's: from idle, wait or acquire any station;
    once locked, stay or retarget to any other station.  Retargeting to a
    station that is not visible is allowed, because it is the only way to stop
    adding counts to a block.
    """
    n, N = k1 - k0, plan.N
    out, cur = [], np.zeros(n, dtype=np.int8)
    def rec(i, a):
        if len(out) > limit:
            return
        if i >= n:
            out.append(cur.copy())
            return
        # stay
        cur[i] = a
        rec(i + 1, a)
        cur[i] = 0
        for b in range(1, N + 1):
            if b == a:
                continue
            lock = min(i + int(plan.D[k0 + i, a, b]), n)
            free = min(i + int(plan.M[k0 + i, a, b]), n)
            cur[lock:free] = b
            rec(free, b)
            cur[lock:free] = 0
    import sys
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 10 * n + 1000))
    rec(0, IDLE)
    if len(out) > limit:
        return None
    return np.array(out, dtype=np.int8)


def exact_optimum(env: SatQKDSchedulingEnv, limit: int = 3_000_000):
    """Perfect-information optimum of the current episode by enumeration.

    Returns (value, n_schedules), or (None, n) when the instance has more than
    `limit` schedules.  Call after `env.reset`.
    """
    plan = Planner(env)
    if plan.L == 0:
        return 0.0, 1
    per_pass, total = [], 1
    for k0, k1 in plan.passes:
        S = _enumerate_pass(plan, k0, k1, limit)
        if S is None:
            return None, limit + 1
        total *= len(S)
        if total > limit:
            return None, total
        per_pass.append(S)
    # station counts of every schedule of every pass, flattened to 12 numbers
    cnt = []
    for (k0, k1), S in zip(plan.passes, per_pass):
        c = np.zeros((len(S), plan.N, 12))
        for j in range(plan.N):
            c[:, j] = (S == j + 1).astype(float) @ plan.counts[k0:k1, j].reshape(k1 - k0, 12)
        cnt.append(c)
    joint = cnt[0]
    for c in cnt[1:]:                                   # all combinations
        joint = (joint[:, None] + c[None, :]).reshape(-1, plan.N, 12)
    val = np.zeros(len(joint))
    for j in range(plan.N):
        u, inv = np.unique(np.round(joint[:, j], 6), axis=0, return_inverse=True)
        ell = np.array([secret_key_length(block_from_counts(r.reshape(4, 3)), env.p)
                        for r in u])
        val += ell[inv.ravel()]
    return float(val.max()), int(len(joint))


def reference_and_bound(env: SatQKDSchedulingEnv, seed: int,
                        n_random: int = 24, options: dict = None):
    """B6 and UB for the episode that `env.reset(seed=seed)` produces.

    The plan is replayed in the real environment, and the replayed key is
    checked against the planner's own evaluation of it.
    """
    env.reset(seed=seed, options=options)
    if len(env.idx) == 0:
        return env.summary(), 0.0
    plan = Planner(env)
    ub = plan.upper_bound()
    val, actions = plan.reference(n_random=n_random)
    info = run_actions(env, actions, seed=seed, options=options)
    assert abs(info["distilled_bits"] - val) <= 1e-6 * max(val, 1.0) + 2.0, \
        (info["distilled_bits"], val)
    assert ub + 1.0 >= info["distilled_bits"], (ub, info["distilled_bits"])
    return info, ub


# ---------------------------------------------------------------------------
# Finite-key receding-horizon planner (causal)
# ---------------------------------------------------------------------------

class FiniteKeyPlanner:
    """Causal scheduler that plans the rest of each pass on extractable key.

    It knows what the heuristics know: the geometry, the clear-sky link budget,
    the counts already pooled in each block, and `env.belief()`.  Whenever the
    terminal is free and the belief has moved, it

      1. builds candidate plans for the rest of the pass, one per subset of the
         stations still worth serving, each the exact optimum of the additive
         surrogate restricted to that subset (dead time and dwell included);
      2. scores every candidate by the expected finite-key length of the
         blocks it would leave, sum_j b_j l(B_j + C_j + F_j)
         + (1 - b_j) l(B_j + F_j), where B_j is the block so far, C_j the
         counts the plan adds under a clear sky, b_j the belief and F_j the
         counts expected from later passes inside the accounting horizon.
         The first station a plan locks is treated in two stages: if its sky
         turns out blocked, the value is that of the best plan from the moment
         the terminal is free again;
      3. commits to the best candidate and executes it until the belief moves.

    The score is zero for a plan that leaves a block below the threshold, so
    the planner does not start a block it does not expect to finish.
    """

    def __init__(self, replan_tol: float = 0.15, max_subset: int = 5,
                 future_share: float = 1.0, prior_clear: float = None,
                 score: str = "finite_key", recourse: bool = True,
                 replan_every_s: float = 60.0, belief_floor: float = 0.02):
        self.replan_tol = replan_tol
        self.max_subset = max_subset
        self.future_share = future_share
        self.prior_clear = prior_clear
        self.score = score              # "surrogate" is an ablation
        self.recourse = recourse
        self.replan_every_s = replan_every_s
        self.belief_floor = belief_floor
        self._key = None

    # -- per-episode tables ---------------------------------------------------

    def _prepare(self, env):
        sc = env.sc
        self.plan = Planner(env, eta=sc.eta_clear[env.idx])
        self.pass_of = np.zeros(self.plan.L, dtype=np.int64)
        P = len(self.plan.passes)
        acq = int(self.plan.D[0, 0, 1]) if self.plan.L else 0
        excl = np.zeros((P, env.n, 4, 3))
        for q, (k0, k1) in enumerate(self.plan.passes):
            self.pass_of[k0:k1] = q
            c = self.plan.counts[min(k0 + acq, k1):k1].sum(axis=0)   # (N,4,3)
            nvis = max(int((c[:, 0].sum(axis=1) > 0).sum()), 1)
            excl[q] = c / nvis
        if self.prior_clear is None:
            cm = env.cloud_model
            if hasattr(cm, "prior_clear"):
                prior = np.asarray(cm.prior_clear, dtype=float)
            else:
                prior = np.full(env.n, 0.5)
        else:
            prior = np.full(env.n, float(self.prior_clear))
        # counts expected after pass q, per station
        tail = np.zeros((P + 1, env.n, 4, 3))
        for q in range(P - 1, -1, -1):
            tail[q] = tail[q + 1] + excl[q]
        self.future = self.future_share * prior[None, :, None, None] * tail[1:]
        self.cached = None                 # (pass, k_plan, actions, belief)

    def _ell(self, c):
        return secret_key_length(block_from_counts(c), self.plan.env.p)

    def _score(self, k, k1, served, b, cur, base, sure=-1):
        """Expected finite-key length left by a plan, and its additive value.
        Station `sure` is taken to be clear with certainty."""
        pl, val, prog = self.plan, 0.0, 0.0
        for j in range(pl.N):
            m = served == j + 1
            if not m.any():
                val += base[j]
                continue
            bj = 1.0 if j == sure else b[j]
            c = pl.counts[k:k1][m, j].sum(axis=0)
            val += bj * self._ell(cur[j] + c) + (1 - bj) * base[j]
            prog += bj * pl.bound[k:k1][m, j].sum()
        return val, prog

    def _candidates(self, k, k1, a, b, ids):
        """One exact additive plan per non-empty subset of `ids`."""
        pl = self.plan
        g = np.zeros((pl.L, pl.N))
        for r in range(1, len(ids) + 1):
            for sub in itertools.combinations(ids, r):
                g[k:k1] = 0.0
                for j in sub:
                    g[k:k1, j] = pl.bound[k:k1, j] * b[j]
                yield pl.solve_from(k, k1, a, g)

    def _belief(self, env):
        """Belief used for planning.  A station known only from the forecast
        keeps a small floor, so that a pass is never left unused because every
        forecast is zero; a station seen blocked on a lock stays at zero."""
        b = env.belief()
        seen = env.last_seen <= env.cfg.belief_ttl_s
        return np.where(seen, b, np.maximum(b, self.belief_floor))

    def _replan(self, env, k, k1, q):
        pl, b = self.plan, self._belief(env)
        worth = pl.bound[k:k1].sum(axis=0) * b
        ids = [int(j) for j in np.argsort(-worth) if worth[j] > 0][:self.max_subset]
        cur = [bl.as_array() + self.future[q, j] for j, bl in enumerate(env.blocks)]
        base = [self._ell(c) for c in cur]
        nothing = float(sum(base))
        fallback = {}

        def recourse(f, kf):
            """Best plan from row kf once station f has been seen blocked."""
            if kf >= k1:
                return nothing
            if (f, kf) not in fallback:
                b2 = b.copy()
                b2[f] = 0.0
                rest = [j for j in ids if j != f]
                fallback[(f, kf)] = max(
                    [self._score(kf, k1, sv, b2, cur, base)[0]
                     for _, sv in self._candidates(kf, k1, f + 1, b2, rest)],
                    default=nothing)
            return fallback[(f, kf)]

        best = (-1.0, -1.0, None)
        for acts, served in self._candidates(k, k1, env.target, b, ids):
            on = np.flatnonzero(served)
            if len(on) == 0:
                continue
            f = int(served[on[0]]) - 1                 # first station locked
            val, prog = self._score(k, k1, served, b, cur, base)
            if self.score == "surrogate":
                val = prog
            elif self.recourse and b[f] < 1.0:
                # The lock reveals the sky over f.  If it is blocked the
                # terminal re-plans as soon as it is free again.
                cmd = np.flatnonzero(acts)
                free = on[0] + 1
                if len(cmd) and cmd[0] <= on[0]:
                    free = max(free, cmd[0] + int(pl.M[k + cmd[0], env.target, f + 1]))
                clear, _ = self._score(k, k1, served, b, cur, base, sure=f)
                val = b[f] * clear + (1 - b[f]) * recourse(f, k + int(free))
            if (val, prog) > best[:2]:
                best = (val, prog, acts)
        acts = best[2] if best[2] is not None else np.zeros(k1 - k, dtype=np.int64)
        self.cached = (q, k, acts, b.copy(),
                       (env.last_seen <= env.cfg.belief_ttl_s).copy())

    def __call__(self, env, t):
        if env.k == 0 or self._key is not env:
            self._key = env
            self._prepare(env)
        k = env.k
        free = env.slew_left <= 0 and env.dwell >= env.cfg.min_dwell_s
        if not free:
            return env.target
        q = int(self.pass_of[k])
        k1 = self.plan.passes[q][1]
        c = self.cached
        # Re-plan on a new pass, when a lock has revealed (or stopped
        # vouching for) a station, when the belief has moved, or when the
        # plan is older than `replan_every_s`.
        stale = c is None or c[0] != q
        if not stale and np.isfinite(self.replan_tol):
            seen = env.last_seen <= env.cfg.belief_ttl_s
            stale = (np.any(seen != c[4])
                     or np.max(np.abs(self._belief(env) - c[3])) > self.replan_tol
                     or (k - c[1]) * env.sc.geom.dt_s >= self.replan_every_s)
        if stale:
            self._replan(env, k, k1, q)
            c = self.cached
        a = int(c[2][k - c[1]])
        return env.target if a == STAY else a


def fk_planner(**kw):
    return FiniteKeyPlanner(**kw)


HEURISTICS = {
    "B1_static": lambda: static_single(0),
    "B2_greedy_elev": greedy_elevation,
    "B3_greedy_rate": greedy_rate,
    "B4_round_robin": round_robin,
    "B5_prop_fair": proportional_fair,
    "FK_planner": fk_planner,
}
