"""Decoy-state BB84: asymptotic key rate and composable finite-key length.

Asymptotic analysis follows
    Ma X., Qi B., Zhao Y., Lo H.-K., Phys. Rev. A 72, 012326 (2005).

Finite-key analysis follows
    Lim C.C.W., Curty M., Walenta N., Xu F., Zbinden H.,
    "Concise security bounds for practical decoy-state QKD",
    Phys. Rev. A 89, 022307 (2014).

The finite-key part is the mechanism that makes multi-site scheduling a
*non-additive* optimisation problem: `secret_key_length` returns exactly 0 for
blocks below roughly 1e4-1e5 sifted detections, so raw bits collected in a block
that never closes are worth nothing.  A scheduler that maximises raw bits will
therefore systematically misallocate.  This is the core claim the experiments
in `scripts/e5_finite_key.py` test.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LOG2 = np.log(2.0)


def h2(x):
    """Binary entropy, safe at the endpoints."""
    x = np.clip(np.asarray(x, dtype=float), 1e-15, 1 - 1e-15)
    return -x * np.log2(x) - (1 - x) * np.log2(1 - x)


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass
class QKDParams:
    """Source, detector and protocol parameters."""
    # source
    f_rep_hz: float = 100e6           # pulse repetition rate
    mu: float = 0.50                  # signal intensity
    nu1: float = 0.10                 # decoy 1
    nu2: float = 0.0                  # vacuum decoy
    # Intensity and basis probabilities strongly control where the finite-key
    # cliff sits (see scripts/e5_finite_key.py, Fig. "cliff vs p_z").  These are
    # a standard optimised decoy-BB84 operating point.
    p_mu: float = 0.60
    p_nu1: float = 0.25
    p_nu2: float = 0.15
    p_z: float = 0.70                 # key-basis (Z) probability, efficient BB84
    # detector
    dark_count_prob: float = 1e-6     # Y0, per gate, per detector pair
    e_detector: float = 0.02          # optical misalignment error
    det_efficiency: float = 1.0       # set <1 if not already folded into eta
    # post-processing
    f_ec: float = 1.16                # error-correction inefficiency
    eps_sec: float = 1e-9
    eps_cor: float = 1e-15

    @property
    def intensities(self):
        return np.array([self.mu, self.nu1, self.nu2])

    @property
    def probs(self):
        return np.array([self.p_mu, self.p_nu1, self.p_nu2])

    def __post_init__(self):
        assert self.mu > self.nu1 > self.nu2 >= 0.0, "need mu > nu1 > nu2 >= 0"
        s = self.p_mu + self.p_nu1 + self.p_nu2
        assert abs(s - 1.0) < 1e-9, f"intensity probabilities must sum to 1 (got {s})"


# ---------------------------------------------------------------------------
# Yields and gains
# ---------------------------------------------------------------------------

def gain(eta, k: float, p: QKDParams):
    """Q_k = Y0 + 1 - exp(-eta k)."""
    eta = np.asarray(eta, dtype=float) * p.det_efficiency
    return p.dark_count_prob + 1.0 - np.exp(-eta * k)


def error_gain(eta, k: float, p: QKDParams):
    """E_k Q_k = e0 Y0 + e_d (1 - exp(-eta k)), with e0 = 1/2."""
    eta = np.asarray(eta, dtype=float) * p.det_efficiency
    return 0.5 * p.dark_count_prob + p.e_detector * (1.0 - np.exp(-eta * k))


def qber(eta, p: QKDParams, k: float = None):
    """Quantum bit error rate at the signal intensity."""
    k = p.mu if k is None else k
    q = gain(eta, k, p)
    return np.where(q > 0, error_gain(eta, k, p) / np.maximum(q, 1e-300), 0.5)


# ---------------------------------------------------------------------------
# Asymptotic key rate (Ma et al. 2005)
# ---------------------------------------------------------------------------

def asymptotic_key_rate_per_pulse(eta, p: QKDParams):
    """Secret bits per emitted pulse, infinite-key limit, infinite decoy."""
    eta = np.asarray(eta, dtype=float) * p.det_efficiency
    q_mu = gain(eta, p.mu, p)
    e_mu = qber(eta, p)
    y0 = p.dark_count_prob
    y1 = y0 + eta - y0 * eta
    q1 = y1 * p.mu * np.exp(-p.mu)
    e1 = np.where(y1 > 0, (0.5 * y0 + p.e_detector * eta) / np.maximum(y1, 1e-300), 0.5)
    sift = p.p_z ** 2                     # efficient BB84 sifting factor
    rate = sift * (q1 * (1.0 - h2(np.clip(e1, 0, 0.5)))
                   - q_mu * p.f_ec * h2(np.clip(e_mu, 0, 0.5)))
    return np.maximum(rate, 0.0)


def asymptotic_key_rate_bps(eta, p: QKDParams):
    return asymptotic_key_rate_per_pulse(eta, p) * p.f_rep_hz


def key_upper_bound_per_pulse(eta, p: QKDParams):
    """Additive majorant of the finite-key length, in bits per emitted pulse.

    For ANY set of contact intervals pooled into one block, the composable
    length returned by `secret_key_length` satisfies

        ell(block)  <=  sum over intervals of  n_pulses * u(eta_interval),

    with u the value returned here.  Three facts give the inequality: the decoy
    estimates s_Z0 and s_Z1 are lower bounds on the true vacuum and
    single-photon counts and the phase-error estimate is an upper bound on the
    true single-photon error rate; binary entropy is concave, so the entropy of
    a pooled error rate is at least the count-weighted mean of the per-interval
    entropies (this covers both the phase-error term and the error-correction
    leakage); and the finite-size terms that remain are all subtracted.  Taking
    the positive part only loosens the bound.

    Because u is additive over time it can be maximised exactly by dynamic
    programming, which yields a certified upper bound on the distilled key of
    every schedule.  `scripts/check_bound.py` tests the inequality numerically.
    """
    eta = np.asarray(eta, dtype=float) * p.det_efficiency
    y0 = p.dark_count_prob
    y1 = y0 + eta                                   # exact for Q_k above
    e1 = (0.5 * y0 + p.e_detector * eta) / np.maximum(y1, 1e-300)
    q_tot = sum(pk * (y0 + 1.0 - np.exp(-eta * k))
                for k, pk in zip(p.intensities, p.probs))
    eq_tot = sum(pk * (0.5 * y0 + p.e_detector * (1.0 - np.exp(-eta * k)))
                 for k, pk in zip(p.intensities, p.probs))
    e_obs = eq_tot / np.maximum(q_tot, 1e-300)
    u = p.p_z ** 2 * (_tau(0, p) * y0
                      + _tau(1, p) * y1 * (1.0 - h2(np.clip(e1, 0, 0.5)))
                      - p.f_ec * q_tot * h2(np.clip(e_obs, 0, 0.5)))
    return np.maximum(u, 0.0)


def key_upper_bound_terms(eta, p: QKDParams):
    """The three per-pulse pieces of the majorant: (vacuum, single-photon, leak).

    vacuum         tau_0 Y_0                      (bits, enters with +)
    single-photon  tau_1 Y_1                      (counts; multiply by 1 - h)
    leak           f_EC * Q * h(E)                (bits, enters with -)
    all already multiplied by the sifting factor p_Z^2.
    """
    eta = np.asarray(eta, dtype=float) * p.det_efficiency
    y0 = p.dark_count_prob
    q_tot = sum(pk * (y0 + 1.0 - np.exp(-eta * k))
                for k, pk in zip(p.intensities, p.probs))
    eq_tot = sum(pk * (0.5 * y0 + p.e_detector * (1.0 - np.exp(-eta * k)))
                 for k, pk in zip(p.intensities, p.probs))
    e_obs = eq_tot / np.maximum(q_tot, 1e-300)
    pz2 = p.p_z ** 2
    return (pz2 * _tau(0, p) * y0 + 0.0 * eta,
            pz2 * _tau(1, p) * (y0 + eta),
            pz2 * p.f_ec * q_tot * h2(np.clip(e_obs, 0, 0.5)))


def finite_size_factor(n_z_max: float, eta_max: float, p: QKDParams) -> float:
    """Largest fraction of the true single-photon counts a block can convert.

    For any block with at most `n_z_max` sifted key-basis detections and no
    interval better than `eta_max`, the single-photon term of the composable
    length satisfies

        s_Z1 * (1 - h(phi_Z))  <=  rho * (true single-photon Z counts),

    with rho the value returned.  Two Hoeffding terms give it.  The deviation
    subtracted from the single-photon estimate is K_s * sqrt(n_Z), and the
    deviation added to the single-photon error count forces
    phi_Z >= K_v / (r * sqrt(n_X)), where r bounds the single-photon share of
    the sifted counts.  Both penalties shrink as the block grows, so
    evaluating them at the LARGEST block a station could collect in the
    horizon bounds every block it can actually collect.  Valid for a vacuum
    second decoy (nu2 = 0); otherwise 1 is returned and nothing is claimed.
    """
    if p.nu2 != 0.0 or n_z_max <= 0:
        return 1.0 if n_z_max > 0 else 0.0
    mu, nu1 = p.mu, p.nu1
    p_mu, p_1, p_2 = p.probs
    tau1 = _tau(1, p)
    root = np.sqrt(0.5 * np.log(21.0 / p.eps_sec))
    k_s = (tau1 * mu / (mu * nu1 - nu1 ** 2)) * root * (
        np.exp(nu1) / p_1 + 1.0 / p_2 + (nu1 ** 2 / mu ** 2) * np.exp(mu) / p_mu)
    # The error deviation is taken at the number of errors m_X, and every
    # detection errs with probability at least e_detector, so m_X >=
    # e_detector * n_X.
    k_v = (tau1 / nu1) * (np.exp(nu1) / p_1) * root \
        * np.sqrt(min(p.e_detector, 0.5))
    grid = np.geomspace(1e-9, max(eta_max, 1e-8), 400)
    _, s1, _ = key_upper_bound_terms(grid, p)
    n = p.p_z ** 2 * sum(pk * (p.dark_count_prob + 1.0 - np.exp(-grid * k))
                         for k, pk in zip(p.intensities, p.probs))
    r = float(np.max(s1 / n)) * (1.0 + 1e-9)
    a = (k_s / r) / np.sqrt(n_z_max)
    n_x_max = n_z_max * (1.0 - p.p_z) ** 2 / p.p_z ** 2
    # v_X1 is capped at the number of errors, m_X >= e_detector * n_X, and
    # s_X1 <= r * n_X, so the cap cannot push phi below e_detector / r.
    phi = min(0.5, (k_v / r) / np.sqrt(n_x_max), min(p.e_detector, 0.5) / r)
    return float(max(0.0, 1.0 - a) * (1.0 - h2(phi)))


def count_rates(eta, p: QKDParams):
    """Expected detection counts per emitted pulse, shape eta.shape + (4, 3).

    Axis -2 is (n_Z, m_Z, n_X, m_X) and axis -1 is the intensity (mu, nu1, nu2).
    Summing these over the pulses of a set of intervals gives exactly the
    `BlockCounts` that `BlockCounts.add` would have accumulated.
    """
    eta = np.asarray(eta, dtype=float)
    out = np.zeros(eta.shape + (4, 3))
    pz2, px2 = p.p_z ** 2, (1.0 - p.p_z) ** 2
    for i, (k, pk) in enumerate(zip(p.intensities, p.probs)):
        q = gain(eta, k, p)
        eq = error_gain(eta, k, p)
        out[..., 0, i] = pk * pz2 * q
        out[..., 1, i] = pk * pz2 * eq
        out[..., 2, i] = pk * px2 * q
        out[..., 3, i] = pk * px2 * eq
    return out


def block_from_counts(c: np.ndarray, n_pulses: float = 0.0) -> "BlockCounts":
    """Build a `BlockCounts` from a (4, 3) array laid out as in `count_rates`."""
    return BlockCounts(c[0].copy(), c[1].copy(), c[2].copy(), c[3].copy(),
                       float(n_pulses))


# ---------------------------------------------------------------------------
# Finite-key analysis (Lim et al. 2014)
# ---------------------------------------------------------------------------

@dataclass
class BlockCounts:
    """Accumulated detection counts for one finite-key block, one station.

    Index order for the per-intensity arrays is [mu, nu1, nu2].
    """
    n_z: np.ndarray = field(default_factory=lambda: np.zeros(3))
    m_z: np.ndarray = field(default_factory=lambda: np.zeros(3))
    n_x: np.ndarray = field(default_factory=lambda: np.zeros(3))
    m_x: np.ndarray = field(default_factory=lambda: np.zeros(3))
    n_pulses: float = 0.0

    def as_array(self) -> np.ndarray:
        return np.stack([self.n_z, self.m_z, self.n_x, self.m_x])

    def sampled(self, rng) -> "BlockCounts":
        """Poisson-sampled copy, for checking the expected-count approximation."""
        nz = rng.poisson(self.n_z).astype(float)
        nx = rng.poisson(self.n_x).astype(float)
        mz = np.minimum(rng.poisson(self.m_z), nz).astype(float)
        mx = np.minimum(rng.poisson(self.m_x), nx).astype(float)
        return BlockCounts(nz, mz, nx, mx, self.n_pulses)

    def copy(self) -> "BlockCounts":
        return BlockCounts(self.n_z.copy(), self.m_z.copy(),
                           self.n_x.copy(), self.m_x.copy(), self.n_pulses)

    def reset(self):
        self.n_z[:] = 0.0
        self.m_z[:] = 0.0
        self.n_x[:] = 0.0
        self.m_x[:] = 0.0
        self.n_pulses = 0.0

    @property
    def sifted_z(self) -> float:
        return float(self.n_z.sum())

    def add(self, eta: float, n_pulses: float, p: QKDParams, rng=None):
        """Accumulate expected (or Poisson-sampled) counts for n_pulses at eta."""
        if n_pulses <= 0:
            return
        ks = p.intensities
        pk = p.probs
        pz2, px2 = p.p_z ** 2, (1.0 - p.p_z) ** 2
        for i, (k, pkk) in enumerate(zip(ks, pk)):
            q = float(gain(eta, k, p))
            eq = float(error_gain(eta, k, p))
            base = n_pulses * pkk
            nz, mz = base * pz2 * q, base * pz2 * eq
            nx, mx = base * px2 * q, base * px2 * eq
            if rng is not None:
                nz = rng.poisson(nz); mz = min(rng.poisson(mz), nz)
                nx = rng.poisson(nx); mx = min(rng.poisson(mx), nx)
            self.n_z[i] += nz
            self.m_z[i] += mz
            self.n_x[i] += nx
            self.m_x[i] += mx
        self.n_pulses += n_pulses


def _hoeffding(n_tot: float, eps: float) -> float:
    """Hoeffding deviation term sqrt(n/2 ln(21/eps))."""
    return np.sqrt(0.5 * max(n_tot, 0.0) * np.log(21.0 / eps))


def _tau(n: int, p: QKDParams) -> float:
    """tau_n = sum_k p_k e^{-k} k^n / n!"""
    from math import factorial
    return float(np.sum(p.probs * np.exp(-p.intensities)
                        * p.intensities ** n / factorial(n)))


def _bounds(counts: np.ndarray, n_total: float, p: QKDParams):
    """Upper/lower statistical bounds on per-intensity counts."""
    d = _hoeffding(n_total, p.eps_sec)
    ks, pk = p.intensities, p.probs
    scale = np.exp(ks) / pk
    up = scale * (counts + d)
    lo = scale * (counts - d)
    return up, np.maximum(lo, 0.0)


def _gamma(a: float, b: float, c: float, d: float) -> float:
    """Lim et al. Eq. (6) statistical-fluctuation term for the phase error."""
    if c <= 0 or d <= 0:
        return 0.5
    b = float(np.clip(b, 1e-12, 1 - 1e-12))
    inner = ((c + d) / (c * d * (1 - b) * b)) * (21.0 ** 2 / a ** 2)
    if inner <= 1.0:
        return 0.0
    return float(np.sqrt(((c + d) * (1 - b) * b / (c * d * LOG2)) * np.log2(inner)))


def secret_key_length(bc: BlockCounts, p: QKDParams) -> float:
    """Composable finite-key secret length in bits (0 if the block is too small).

    Implements Lim et al. (2014) Eqs. (1)-(8) with two decoys plus vacuum.
    """
    n_z_tot, n_x_tot = float(bc.n_z.sum()), float(bc.n_x.sum())
    if n_z_tot < 1.0 or n_x_tot < 1.0:
        return 0.0

    mu, nu1, nu2 = p.mu, p.nu1, p.nu2
    tau0, tau1 = _tau(0, p), _tau(1, p)

    def basis_s0_s1_v1(n, m, n_tot):
        n_up, n_lo = _bounds(n, n_tot, p)
        # Lim et al. take the deviation of the error counts at the total
        # number of ERRORS in the basis, delta(m, eps), not at the number of
        # detections.
        m_up, m_lo = _bounds(m, float(np.sum(m)), p)
        # vacuum events, Eq. (2)
        s0 = tau0 * (nu1 * n_lo[2] - nu2 * n_up[1]) / (nu1 - nu2)
        s0 = max(s0, 0.0)
        # single-photon events, Eq. (3)
        num = (n_lo[1] - n_up[2]
               - ((nu1 ** 2 - nu2 ** 2) / mu ** 2)
               * (n_up[0] - s0 / max(tau0, 1e-300)))
        den = mu * (nu1 - nu2) - (nu1 ** 2 - nu2 ** 2)
        s1 = tau1 * mu * num / den if den > 0 else 0.0
        s1 = max(s1, 0.0)
        # bit errors among single-photon events, Eq. (4)
        v1 = tau1 * (m_up[1] - m_lo[2]) / (nu1 - nu2)
        # single-photon errors are a subset of all errors in the basis
        v1 = min(max(v1, 0.0), float(np.sum(m)))
        return s0, s1, v1

    s_z0, s_z1, _ = basis_s0_s1_v1(bc.n_z, bc.m_z, n_z_tot)
    _, s_x1, v_x1 = basis_s0_s1_v1(bc.n_x, bc.m_x, n_x_tot)

    if s_z1 <= 0 or s_x1 <= 0:
        return 0.0

    # phase error rate, Eq. (5)-(6)
    ratio = min(v_x1 / s_x1, 0.5)
    phi_z = ratio + _gamma(p.eps_sec, ratio, s_z1, s_x1)
    if phi_z >= 0.5:
        return 0.0

    # error correction leakage
    e_obs = float(bc.m_z.sum()) / n_z_tot
    lambda_ec = n_z_tot * p.f_ec * h2(min(e_obs, 0.5))

    ell = (s_z0 + s_z1 * (1.0 - h2(phi_z))
           - lambda_ec
           - 6.0 * np.log2(21.0 / p.eps_sec)
           - np.log2(2.0 / p.eps_cor))
    return float(max(np.floor(ell), 0.0))


def block_threshold_pulses(eta: float, p: QKDParams,
                           lo: float = 1e6, hi: float = 1e13) -> float:
    """Smallest number of pulses at constant `eta` that yields a non-zero key.

    This is the 'finite-key cliff' -- the quantity that makes the scheduling
    objective non-additive.
    """
    def yields_key(n):
        bc = BlockCounts()
        bc.add(eta, n, p)
        return secret_key_length(bc, p) > 0

    if not yields_key(hi):
        return np.inf
    if yields_key(lo):
        return lo
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        if yields_key(mid):
            hi = mid
        else:
            lo = mid
    return hi
