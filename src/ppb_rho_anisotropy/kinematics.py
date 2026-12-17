"""
Relativistic 4-vector decay, fiducial acceptance, and spin-density propagation
for cos(2*DeltaPhi) modulations in exclusive rho0 -> pi+ pi- photoproduction
in pPb collisions at sqrt(s_NN) = 8.16 TeV.

Implements:
  1. Exact boost-included relativistic transverse envelope d_max(q, |cos(DeltaPhi)|, M)
     and upper bound |cos(DeltaPhi)|_max(q, M; pT_min) for single-track pT thresholds.
  2. ZEUS / CMS Soding + relativistic P-wave Breit-Wigner dipion line shape with
     consistent GeV^-1/2 amplitude dimensions and constructive low-mass / destructive
     high-mass interference for B/A < 0:
       - ZEUS Collaboration, Eur. Phys. J. C 2 (1998) 247 [hep-ex/9712020], Eq. (15)
       - CMS Collaboration, Eur. Phys. J. C 79 (2019) 702 [arXiv:1902.01339], Eq. (1)
         (|B/A| = 0.50 +- 0.06 (stat) GeV^-1/2 for |t| < 0.5 GeV^2).
  3. Propagation of intrinsic rho0 linear-polarization spin-density coefficients
     A_intr(q, y_lab) through two-body boosted decay into the laboratory-frame
     two-pion observable A2_lab = 2*<cos(2*DeltaPhi)> before and after fiducial cuts.
  4. Consistent unbinned and discrete-Fourier binned harmonic estimators with exact
     multinomial / sample covariance uncertainties under both unit-mean and
     N_bins-bin sum-shifted histogram conventions.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import k0, k1

M_PI = 0.13957018   # GeV (PDG charged pion mass)
M_RHO = 0.7685      # GeV (ZEUS 1998 / STARlight nominal rho0 pole mass)
GAMMA_RHO = 0.151   # GeV (nominal rho0 full width)
M_P = 0.938272      # GeV (proton mass)
HBARC = 0.1973269804  # GeV * fm

# Published CMS 5.02 TeV pPb Soding ratio: |B/A| = 0.50 +- 0.06 (stat) GeV^-1/2
# (Eur. Phys. J. C 79 (2019) 702 [arXiv:1902.01339], p. 11; negative sign wrt ZEUS BW)
DEFAULT_SODING_B_OVER_A = -0.50
# Published ZEUS 1998 elastic gamma p -> rho0 p diffractive slope:
# b_rho = 10.9 +- 0.3 (stat) +1.0/-0.5 (syst) GeV^-2 (Eur. Phys. J. C 2 (1998) 247, p. 23)
DEFAULT_B_RHO_P = 10.9


def compat_trapezoid(y: np.ndarray, x: np.ndarray | None = None, axis: int = -1) -> Any:
    """NumPy >=1.24 / >=2.0 compatible trapezoidal integration helper."""
    fn = getattr(np, "trapezoid", None)
    if fn is not None:
        return fn(y, x=x, axis=axis)
    return getattr(np, "trapz")(y, x=x, axis=axis)


def form_factor_nucleus_helm(Q2: np.ndarray, A_num: int = 208) -> np.ndarray:
    """STARlight nuclear electromagnetic form factor (Klein et al., CPC 212 (2017) 258, Eq. 10)."""
    R_fm = 6.62 if A_num == 208 else (6.38 if A_num == 197 else 1.12 * (A_num ** (1.0 / 3.0)))
    R_A = R_fm / HBARC
    a0 = 0.70 / HBARC
    Q = np.sqrt(np.maximum(Q2, 1e-20))
    x = Q * R_A
    sphere = np.where(
        x > 1e-3,
        3.0 * (np.sin(x) - x * np.cos(x)) / np.maximum(x**3, 1e-30),
        1.0 - 0.1 * x**2 + x**4 / 280.0,
    )
    return sphere / (1.0 + (a0**2) * Q2)


def relativistic_d_max(
    pt_plus: np.ndarray | float,
    cos_dphi_abs: np.ndarray | float,
    m_pipi: np.ndarray | float = M_RHO,
) -> np.ndarray:
    """
    Exact upper bound on the transverse-momentum difference d = |vec(pT1) - vec(pT2)|
    for equal-mass daughters (m_pi) at pair transverse momentum q = pt_plus, invariant
    mass M = m_pipi, and c = |cos(DeltaPhi)|, including transverse Lorentz stretching:

        d_max(q, c, M) = sqrt(M^2 - 4*m_pi^2) / sqrt(1 - q^2 * c^2 / (M^2 + q^2)).

    In the pair longitudinal rest frame (y_pair = 0), P = (sqrt(M^2 + q^2), vec(q), 0)
    and D = p1 - p2 satisfy P . D = 0 and D^2 = 4*m_pi^2 - M^2, yielding the identity
    above with equality at Delta_p_z = 0 (cos(theta*) = 0). Since transverse vectors
    are invariant under longitudinal boosts along the beam axis, this bound holds at
    every pair rapidity y_pair.
    """
    q = np.asarray(pt_plus, dtype=np.float64)
    c = np.clip(np.asarray(cos_dphi_abs, dtype=np.float64), 0.0, 1.0)
    m = np.asarray(m_pipi, dtype=np.float64)
    two_p_star = np.sqrt(np.maximum(m**2 - 4.0 * M_PI**2, 0.0))
    denom_sq = np.maximum(1.0 - (q**2) * (c**2) / np.maximum(m**2 + q**2, 1e-30), 1e-30)
    return two_p_star / np.sqrt(denom_sq)


def collinear_pt_threshold(m_pipi: np.ndarray | float = M_RHO, pt_min: float = 0.20) -> np.ndarray | float:
    """
    Exact pair transverse momentum q_col(M, pt_min) above which strictly collinear
    decays (|cos(DeltaPhi)| = 1, opening angle pi) are excluded by min(pT1, pT2) > pt_min
    and d >= q:

        sqrt(M^2 + q_col^2) * sqrt(1 - 4*m_pi^2 / M^2) = q_col + 2 * pt_min.

    At pt_min = 0.20 GeV:
      - M = 0.6000 GeV -> q_col = 0.14677 GeV
      - M = 0.7685 GeV -> q_col = 0.41275 GeV
      - M = 0.9500 GeV -> q_col = 0.76720 GeV.
    """
    scalar = np.ndim(m_pipi) == 0
    m = np.atleast_1d(np.asarray(m_pipi, dtype=np.float64))
    beta_sq = np.maximum(1.0 - 4.0 * M_PI**2 / np.maximum(m**2, 1e-30), 0.0)
    # Solve (1 - beta_sq) * q^2 + 4*pt_min*q + (4*pt_min^2 - beta_sq*M^2) = 0
    a_coef = np.maximum(1.0 - beta_sq, 1e-30)
    b_coef = 4.0 * pt_min
    c_coef = 4.0 * (pt_min**2) - beta_sq * (m**2)
    disc = np.maximum(b_coef**2 - 4.0 * a_coef * c_coef, 0.0)
    q_col = np.where(c_coef >= 0.0, 0.0, (-b_coef + np.sqrt(disc)) / (2.0 * a_coef))
    return float(q_col[0]) if scalar else q_col


def analytical_cos_dphi_bounds(
    pt_plus: np.ndarray | float,
    m_pipi: np.ndarray | float = M_RHO,
    pt_min: float = 0.20,
    require_opening_pi2: bool = True,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """
    Exact boost-included two-sided interval [c_min(q, M), c_max(q, M)] for
    c = |cos(DeltaPhi)| allowed by min(pT1, pT2) > pt_min and (when
    require_opening_pi2=True) opening angle Delta_phi(pi+, pi-) >= pi/2 (d >= q).

    - Lower bound c_min(q, M): for q <= 2*p*, c_min = 0; for q > 2*p*, d_max(q, c, M) >= q
      requires transverse Lorentz stretching c >= sqrt((M^2 + q^2)*(q^2 - (2*p*)^2)) / q^2.
    - Upper bound c_max(q, M): solved in closed form from the quadratic equation in
      w = d_max^2 given by (q^2 + w - 4*pt_min^2)^2 = 4*(M^2 + q^2)*(w - (2*p*)^2).
    - When no c in [0, 1] can satisfy the transverse cuts, returns (1.0, -1.0).
    """
    scalar = np.ndim(pt_plus) == 0 and np.ndim(m_pipi) == 0
    q, m = np.broadcast_arrays(
        np.atleast_1d(np.asarray(pt_plus, dtype=np.float64)),
        np.atleast_1d(np.asarray(m_pipi, dtype=np.float64)),
    )
    two_p_star2 = np.maximum(m**2 - 4.0 * M_PI**2, 0.0)
    et2 = m**2 + q**2

    if require_opening_pi2:
        num_cmin = et2 * np.maximum(q**2 - two_p_star2, 0.0)
        c_min_sq = np.where(q**2 > two_p_star2, num_cmin / np.maximum(q**4, 1e-30), 0.0)
        feasible_open = (m > 2.0 * M_PI) & (c_min_sq <= 1.0)
        c_min = np.sqrt(np.clip(c_min_sq, 0.0, 1.0))
        min_w = np.maximum(q**2, two_p_star2)
    else:
        feasible_open = m > 2.0 * M_PI
        c_min = np.zeros_like(q)
        min_w = two_p_star2

    b_half = q**2 - 4.0 * (pt_min**2) - 2.0 * et2
    c_quad = (q**2 - 4.0 * (pt_min**2)) ** 2 + 4.0 * et2 * two_p_star2
    disc = b_half**2 - c_quad
    sqrt_d = np.sqrt(np.maximum(disc, 0.0))
    w1 = -b_half - sqrt_d
    w2 = -b_half + sqrt_d

    def w_to_c(w: np.ndarray) -> np.ndarray:
        valid_w = (
            (disc >= 0.0)
            & (w >= min_w - 1e-12)
            & ((q**2 + w - 4.0 * (pt_min**2)) >= -1e-12)
            & (q > 1e-12)
        )
        ws = np.maximum(w, np.maximum(two_p_star2, 1e-30))
        csq = et2 * np.maximum(1.0 - two_p_star2 / ws, 0.0) / np.maximum(q**2, 1e-30)
        c_cand = np.sqrt(np.clip(csq, 0.0, 1.0))
        return np.where(
            valid_w & (c_cand >= c_min - 1e-12) & (c_cand <= 1.0 + 1e-12),
            np.clip(c_cand, c_min, 1.0),
            np.nan,
        )

    c_r1 = w_to_c(w1)
    c_r2 = w_to_c(w2)

    def can_pass(cv: np.ndarray) -> np.ndarray:
        dm = relativistic_d_max(q, cv, m)
        if require_opening_pi2:
            return feasible_open & (dm >= q - 1e-12) & ((q**2 + dm**2 - 2.0 * q * dm * cv) > 4.0 * (pt_min**2))
        best_4pt2 = np.maximum(q**2, q**2 + dm**2 - 2.0 * q * dm * cv)
        return feasible_open & (best_4pt2 > 4.0 * (pt_min**2))

    ok_1 = can_pass(np.ones_like(q))
    ok_cmin = can_pass(c_min)
    c_mid = np.where(np.isfinite(c_r1) & np.isfinite(c_r2), 0.5 * (c_r1 + c_r2), c_min)
    ok_mid = can_pass(c_mid)

    rmax = np.fmax(c_r1, c_r2)
    rmin = np.fmin(c_r1, c_r2)

    c_max = np.full_like(q, -1.0)
    c_max = np.where(ok_1, 1.0, c_max)
    c_max = np.where((~ok_1) & ok_mid & np.isfinite(rmax), rmax, c_max)
    c_max = np.where((~ok_1) & (~ok_mid) & ok_cmin & np.isfinite(rmin), rmin, c_max)
    c_min_out = np.where(c_max >= c_min, c_min, 1.0)

    if scalar:
        return float(c_min_out[0]), float(c_max[0])
    return c_min_out, c_max


def analytical_cos_dphi_max(
    pt_plus: np.ndarray | float,
    m_pipi: np.ndarray | float = M_RHO,
    pt_min: float = 0.20,
    require_opening_pi2: bool = True,
) -> np.ndarray | float:
    """Return the exact boost-included upper bound c_max(q, M; pt_min) on |cos(DeltaPhi)|."""
    _, c_max = analytical_cos_dphi_bounds(
        pt_plus=pt_plus,
        m_pipi=m_pipi,
        pt_min=pt_min,
        require_opening_pi2=require_opening_pi2,
    )
    return c_max


def soding_breit_wigner_amplitude(
    m_pipi: np.ndarray | float,
    soding_b_over_a: float = DEFAULT_SODING_B_OVER_A,
    m_rho: float = M_RHO,
    gamma_rho: float = GAMMA_RHO,
) -> np.ndarray:
    """
    ZEUS / CMS relativistic P-wave Breit-Wigner + Soding continuum amplitude [GeV^-1/2]:

        BW_ZEUS(m) = sqrt(m * M_rho * Gamma(m)) / (m^2 - M_rho^2 + i * M_rho * Gamma(m)),
        Gamma(m)   = Gamma_rho * (M_rho / m) * (p*(m) / p*(M_rho))^3,
        A_pipi(m)  = BW_ZEUS(m) + (B / A).

    Both BW_ZEUS(m) and B/A carry units of GeV^-1/2 (so |A_pipi(m)|^2 has units GeV^-1).
    With B/A < 0, Re[BW_ZEUS(m)] < 0 for m < M_rho yields constructive interference below
    M_rho and destructive interference above M_rho (ZEUS EPJC 2 (1998) 247, Eq. 15;
    CMS EPJC 79 (2019) 702, Eq. 1).
    """
    m = np.asarray(m_pipi, dtype=np.float64)
    q0 = np.sqrt(max(0.25 * m_rho**2 - M_PI**2, 1e-12))
    q = np.sqrt(np.maximum(0.25 * m**2 - M_PI**2, 0.0))
    gamma_m = gamma_rho * (m_rho / np.maximum(m, 1e-12)) * (q / q0) ** 3
    bw = np.sqrt(np.maximum(m * m_rho * gamma_m, 0.0)) / (m**2 - m_rho**2 + 1j * m_rho * gamma_m)
    return bw + soding_b_over_a


def sample_soding_masses(
    rng: np.random.Generator,
    n_events: int,
    m_min: float = 0.60,
    m_max: float = 0.95,
    soding_b_over_a: float = DEFAULT_SODING_B_OVER_A,
) -> np.ndarray:
    """Sample dipion mass from |soding_breit_wigner_amplitude(m, B/A)|^2 on [m_min, m_max]."""
    if m_min <= 2.0 * M_PI or m_max <= m_min:
        raise ValueError(f"Invalid dipion mass window [{m_min}, {m_max}] GeV.")
    m_grid = np.linspace(m_min, m_max, 4000)
    intensity = np.abs(soding_breit_wigner_amplitude(m_grid, soding_b_over_a=soding_b_over_a)) ** 2
    max_int = 1.05 * float(np.max(intensity))

    masses = np.empty(n_events, dtype=np.float64)
    filled = 0
    while filled < n_events:
        batch = int((n_events - filled) * 1.8) + 10000
        m_try = rng.uniform(m_min, m_max, size=batch)
        w_try = np.abs(soding_breit_wigner_amplitude(m_try, soding_b_over_a=soding_b_over_a)) ** 2
        keep = m_try[rng.uniform(0.0, max_int, size=batch) < w_try]
        n_take = min(len(keep), n_events - filled)
        masses[filled : filled + n_take] = keep[:n_take]
        filled += n_take
    return masses


def sample_ww_rapidity_ppb(
    rng: np.random.Generator,
    n_events: int,
    sqrt_snn: float = 8160.0,
    y_max: float = 3.2,
    photon_emitter: str = "Pb",
) -> np.ndarray:
    """
    Sample lab-frame rho0 rapidity y_lab in [-y_max, y_max] in pPb (proton at +y, Pb at -y,
    Delta_y_cm = +0.465):
      - photon_emitter == "Pb": gamma_Pb + p -> rho0 + p, x_gamma = (M_rho/sqrt_snn)*exp(-y_cm)
      - photon_emitter == "p" : gamma_p + Pb -> rho0 + Pb, x_gamma = (M_rho/sqrt_snn)*exp(+y_cm).
    """
    b_min_gev = (6.62 + 0.80) / HBARC

    def dsigma_dy(y_lab: np.ndarray) -> np.ndarray:
        y_cm = y_lab - 0.465
        if photon_emitter == "Pb":
            x_gam = (M_RHO / sqrt_snn) * np.exp(-y_cm)
            w_gp2 = M_RHO * sqrt_snn * np.exp(-y_cm)
        elif photon_emitter == "p":
            x_gam = (M_RHO / sqrt_snn) * np.exp(+y_cm)
            w_gp2 = M_RHO * sqrt_snn * np.exp(+y_cm)
        else:
            raise ValueError(f"Unknown photon_emitter: {photon_emitter}")
        xi = np.maximum(x_gam * M_P * b_min_gev, 1e-12)
        ww = xi * k0(xi) * k1(xi) - 0.5 * (xi**2) * (k1(xi) ** 2 - k0(xi) ** 2)
        ww = np.maximum(ww, 0.0)
        return np.where(x_gam < 0.5, ww * (np.maximum(w_gp2, 1.0) ** 0.11), 0.0)

    y_grid = np.linspace(-y_max, y_max, 1200)
    w_max = 1.05 * float(np.max(dsigma_dy(y_grid)))

    y_out = np.empty(n_events, dtype=np.float64)
    filled = 0
    while filled < n_events:
        batch = int((n_events - filled) * 1.7) + 10000
        yt = rng.uniform(-y_max, y_max, size=batch)
        keep = yt[rng.uniform(0.0, w_max, size=batch) < dsigma_dy(yt)]
        nt = min(len(keep), n_events - filled)
        y_out[filled : filled + nt] = keep[:nt]
        filled += nt
    return y_out


def sample_energy_dependent_photon_kt(
    rng: np.random.Generator,
    y_lab: np.ndarray,
    sqrt_snn: float = 8160.0,
    emitter: str = "Pb",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sample quasi-real photon transverse momentum k_T conditioned on event rapidity y_lab
    following STARlight Eq. (16) / Sec. 4.4 (Klein et al., CPC 212 (2017) 258 [arXiv:1607.03838]):

        dP / dk_T(k_T; w_min) ~ k_T^3 * F_em^2(k_T^2 + w_min^2) / (k_T^2 + w_min^2)^2,
        w_min(y_lab) = x_gamma(y_lab) * M_p.
    """
    n_events = len(y_lab)
    y_cm = y_lab - 0.465
    if emitter == "Pb":
        x_gam = (M_RHO / sqrt_snn) * np.exp(-y_cm)
        k_max = 0.16
    else:
        x_gam = (M_RHO / sqrt_snn) * np.exp(+y_cm)
        k_max = 0.80

    w_min = np.maximum(x_gam * M_P, 1e-8)

    # Vectorized inverse-CDF interpolation on a 2D (log_w_min, k_T) table for speed & exactness
    lw_min, lw_max = float(np.min(np.log(w_min))) - 0.1, float(np.max(np.log(w_min))) + 0.1
    w_nodes = np.exp(np.linspace(lw_min, lw_max, 48))
    k_nodes = np.geomspace(1e-6, k_max, 400)
    Q2 = k_nodes[None, :] ** 2 + w_nodes[:, None] ** 2
    if emitter == "Pb":
        F_em = form_factor_nucleus_helm(Q2, A_num=208)
    else:
        F_em = 1.0 / (1.0 + Q2 / 0.71) ** 2
    pdf = (k_nodes[None, :] ** 3) * (F_em**2) / (Q2**2)
    dk = np.gradient(k_nodes)
    cdf = np.cumsum(pdf * dk[None, :], axis=1)
    cdf = cdf / np.maximum(cdf[:, -1:], 1e-30)

    u = rng.uniform(0.0, 1.0, size=n_events)
    idx_w = np.clip(np.searchsorted(w_nodes, w_min), 0, len(w_nodes) - 1)
    kt = np.empty(n_events, dtype=np.float64)
    for iw in range(len(w_nodes)):
        sel = idx_w == iw
        if np.any(sel):
            kt[sel] = np.interp(u[sel], cdf[iw], k_nodes)

    phi = rng.uniform(0.0, 2.0 * np.pi, size=n_events)
    return kt * np.cos(phi), kt * np.sin(phi)


def sample_pair_pt_starlight_like(
    rng: np.random.Generator,
    y_lab: np.ndarray,
    delta_b: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    STARlight-like parametric gamma_Pb + p pair pT sampler:
      - Proton Pomeron recoil pt2 from dipole form factor squared (1 + t/t0)^-4,
        t0 = 1/2.23 GeV^2, pt2 < 2.0 GeV
      - Energy-dependent Pb Weizsacker-Williams photon k_T(y_lab)
      - Optional exponential slope variation exp(-delta_b * q^2).
    """
    n_events = len(y_lab)
    t0 = 1.0 / 2.23
    k_px, k_py = sample_energy_dependent_photon_kt(rng, y_lab, emitter="Pb")

    out_px = np.empty(n_events, dtype=np.float64)
    out_py = np.empty(n_events, dtype=np.float64)
    rem = np.arange(n_events)
    while len(rem) > 0:
        nb = len(rem)
        u = rng.uniform(1e-12, 1.0, size=nb)
        pt2 = np.sqrt(t0 * (u ** (-1.0 / 3.0) - 1.0))
        phi2 = rng.uniform(0.0, 2.0 * np.pi, size=nb)
        px = pt2 * np.cos(phi2) + k_px[rem]
        py = pt2 * np.sin(phi2) + k_py[rem]
        ok = pt2 < 2.0
        if delta_b > 0.0:
            ok = ok & (rng.uniform(0.0, 1.0, size=nb) < np.exp(-delta_b * (px**2 + py**2)))
        acc_idx = rem[ok]
        out_px[acc_idx] = px[ok]
        out_py[acc_idx] = py[ok]
        rem = rem[~ok]
    return out_px, out_py


def sample_pair_pt_exponential_pomeron(
    rng: np.random.Generator,
    y_lab: np.ndarray,
    b_slope: float = DEFAULT_B_RHO_P,
    emitter: str = "Pb",
    include_photon_kt: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample pair pT from exponential target slope exp(-b_slope * |t|) plus energy-dependent photon k_T."""
    n_events = len(y_lab)
    pt2 = np.sqrt(-np.log(rng.uniform(1e-12, 1.0, size=n_events)) / b_slope)
    phi2 = rng.uniform(0.0, 2.0 * np.pi, size=n_events)
    px = pt2 * np.cos(phi2)
    py = pt2 * np.sin(phi2)
    if include_photon_kt:
        kpx, kpy = sample_energy_dependent_photon_kt(rng, y_lab, emitter=emitter)
        px = px + kpx
        py = py + kpy
    return px, py


def generate_events(
    rng: np.random.Generator,
    n_events: int,
    model: str = "starlight_like_dipole",
    y_max: float = 3.2,
    delta_b: float = 0.0,
    soding_b_over_a: float = DEFAULT_SODING_B_OVER_A,
    b_rho_p: float = DEFAULT_B_RHO_P,
    intrinsic_a2: float | Callable[[np.ndarray, np.ndarray], np.ndarray] = 0.0,
) -> dict[str, np.ndarray]:
    """
    Generate exclusive rho0 -> pi+ pi- events in the pPb lab frame.

    Decay axes & Lorentz boost convention:
      - In the rho0 rest frame (y_pair = 0, q_T = 0), let z_hat* = z_hat_beam and
        orient x_hat* parallel to the lab transverse momentum unit vector q_hat_T
        (arbitrary random azimuth when q_T = 0).
      - Sample polar angle theta* from 3/4 sin^2(theta*) (SCHC) or uniform cos(theta*),
        and rest-frame azimuth phi* relative to q_hat_T from
            dP / dphi* = (1 / 2*pi) * [1 + A_intr(q, y_lab) * cos(2 * phi*)],
        with A_intr clipped strictly to [-1, +1].
      - Apply exact transverse boost along q_hat_T by beta_T = q / sqrt(m^2 + q^2),
        followed by exact longitudinal boost along z_hat_beam by rapidity y_pair.
    """
    if n_events <= 0:
        raise ValueError(f"n_events must be positive, got {n_events}")

    # Backward-compatible aliases
    alias_map = {
        "starlight_mode4": "starlight_like_dipole",
        "pomeron_slope_b11_sin2": "pomeron_slope_sin2",
        "pomeron_slope_b11_isotropic": "pomeron_slope_isotropic",
    }
    canonical = alias_map.get(model, model)

    m = sample_soding_masses(rng, n_events, soding_b_over_a=soding_b_over_a)
    emitter = "p" if canonical == "coherent_pb_b400" else "Pb"
    y_pair = sample_ww_rapidity_ppb(rng, n_events, y_max=y_max, photon_emitter=emitter)

    if canonical == "starlight_like_dipole":
        px0, py0 = sample_pair_pt_starlight_like(rng, y_pair, delta_b=delta_b)
        polar = "sin2_beam"
    elif canonical == "pomeron_slope_sin2":
        px0, py0 = sample_pair_pt_exponential_pomeron(rng, y_pair, b_slope=b_rho_p, emitter="Pb", include_photon_kt=True)
        polar = "sin2_beam"
    elif canonical == "pomeron_slope_isotropic":
        px0, py0 = sample_pair_pt_exponential_pomeron(rng, y_pair, b_slope=b_rho_p, emitter="Pb", include_photon_kt=True)
        polar = "isotropic"
    elif canonical == "coherent_pb_b400":
        px0, py0 = sample_pair_pt_exponential_pomeron(rng, y_pair, b_slope=400.0, emitter="p", include_photon_kt=True)
        polar = "sin2_beam"
    else:
        raise ValueError(f"Unknown generator model: {model}")

    pt_pair = np.hypot(px0, py0)
    phi_q = np.where(pt_pair > 1e-15, np.arctan2(py0, px0), rng.uniform(0.0, 2.0 * np.pi, size=n_events))
    cq = np.cos(phi_q)
    sq = np.sin(phi_q)

    # Evaluate event-by-event intrinsic spin-density coefficient A_intr(q, y_lab)
    if callable(intrinsic_a2):
        a_intr_ev = np.clip(np.asarray(intrinsic_a2(pt_pair, y_pair), dtype=np.float64), -1.0, 1.0)
    else:
        a_intr_ev = np.full(n_events, float(np.clip(intrinsic_a2, -1.0, 1.0)), dtype=np.float64)

    # Sample rest-frame phi* relative to q_hat_T from 1 + A_intr * cos(2*phi*)
    phi_star = np.empty(n_events, dtype=np.float64)
    rem = np.arange(n_events)
    while len(rem) > 0:
        nb = len(rem)
        p_try = rng.uniform(-np.pi, np.pi, size=nb)
        w_try = 1.0 + a_intr_ev[rem] * np.cos(2.0 * p_try)
        w_cap = 1.0 + np.abs(a_intr_ev[rem])
        ok = rng.uniform(0.0, 1.0, size=nb) * w_cap <= w_try
        phi_star[rem[ok]] = p_try[ok]
        rem = rem[~ok]

    if polar == "sin2_beam":
        cos_th = np.empty(n_events, dtype=np.float64)
        fl = 0
        while fl < n_events:
            batch = int((n_events - fl) * 1.6) + 10000
            ct = rng.uniform(-1.0, 1.0, size=batch)
            keep = ct[rng.uniform(0.0, 1.0, size=batch) < (1.0 - ct**2)]
            nt = min(len(keep), n_events - fl)
            cos_th[fl : fl + nt] = keep[:nt]
            fl += nt
    else:
        cos_th = rng.uniform(-1.0, 1.0, size=n_events)

    sin_th = np.sqrt(np.maximum(1.0 - cos_th**2, 0.0))
    p_star = np.sqrt(np.maximum(0.25 * m**2 - M_PI**2, 0.0))
    e_star = 0.5 * m

    # Rest-frame daughter components along (q_hat_T, n_hat_T, z_hat_beam)
    p_par_star = p_star * sin_th * np.cos(phi_star)
    p_perp_star = p_star * sin_th * np.sin(phi_star)
    pz_star = p_star * cos_th

    # Step 1: Exact transverse boost along q_hat_T (gamma_T = mt / m, gamma_T * beta_T = q / m)
    mt = np.sqrt(m**2 + pt_pair**2)
    gamma_t = mt / m
    gb_t = pt_pair / m

    e1_t = gamma_t * e_star + gb_t * p_par_star
    p1_par = gamma_t * p_par_star + gb_t * e_star
    p1_perp = p_perp_star

    e2_t = gamma_t * e_star - gb_t * p_par_star
    p2_par = -gamma_t * p_par_star + gb_t * e_star
    p2_perp = -p_perp_star

    # Rotate transverse axes from (q_hat_T, n_hat_T) to lab (x, y)
    px1 = p1_par * cq - p1_perp * sq
    py1 = p1_par * sq + p1_perp * cq
    px2 = p2_par * cq - p2_perp * sq
    py2 = p2_par * sq + p2_perp * cq

    # Step 2: Exact longitudinal boost along z_hat_beam by y_pair (leaves px, py invariant!)
    ch_y = np.cosh(y_pair)
    sh_y = np.sinh(y_pair)
    pz1 = ch_y * pz_star + sh_y * e1_t
    pz2 = -ch_y * pz_star + sh_y * e2_t

    pt1 = np.hypot(px1, py1)
    pt2 = np.hypot(px2, py2)
    p1 = np.sqrt(pt1**2 + pz1**2)
    p2 = np.sqrt(pt2**2 + pz2**2)
    eta1 = 0.5 * np.log(np.maximum(p1 + pz1, 1e-15) / np.maximum(p1 - pz1, 1e-15))
    eta2 = 0.5 * np.log(np.maximum(p2 + pz2, 1e-15) / np.maximum(p2 - pz2, 1e-15))

    phi1 = np.arctan2(py1, px1)
    phi2 = np.arctan2(py2, px2)
    dphi_raw = np.abs(phi1 - phi2)
    dphi_wrap = np.minimum(dphi_raw, 2.0 * np.pi - dphi_raw)

    px_plus, py_plus = px1 + px2, py1 + py2
    px_minus, py_minus = px1 - px2, py1 - py2
    pt_plus = np.hypot(px_plus, py_plus)
    pt_minus = np.hypot(px_minus, py_minus)
    denom = np.maximum(pt_plus * pt_minus, 1e-15)
    cos_dphi = np.clip((px_plus * px_minus + py_plus * py_minus) / denom, -1.0, 1.0)
    sin_dphi = (px_plus * py_minus - py_plus * px_minus) / denom
    cos_2dphi = 2.0 * cos_dphi**2 - 1.0
    swap = rng.choice([-1.0, 1.0], size=n_events)
    delta_phi = np.arctan2(swap * sin_dphi, swap * cos_dphi)

    return {
        "m": m,
        "y_pair": y_pair,
        "pt_pair": pt_plus,
        "pt_minus": pt_minus,
        "pt1": pt1,
        "pt2": pt2,
        "eta1": eta1,
        "eta2": eta2,
        "dphi_wrap": dphi_wrap,
        "delta_phi": delta_phi,
        "cos_dphi_abs": np.abs(cos_dphi),
        "cos_2dphi": cos_2dphi,
        "phi_star": phi_star,
        "a_intr": a_intr_ev,
    }


def extract_metrics(
    delta_phi: np.ndarray,
    cos_2dphi: np.ndarray,
    mask: np.ndarray,
    n_total: int,
    n_bins: int = 14,
    min_events: int = 50,
) -> dict[str, Any]:
    """
    Compute consistent unbinned and discrete-Fourier binned harmonic estimators
    with exact uncertainties under both unit-mean and N_bins sum-shifted conventions.

    Requires n_bins >= 8 so {1, cos(2*phi_k), cos(4*phi_k)} are mutually orthogonal on
    uniform bin centers without Nyquist aliasing.
    """
    if n_bins < 8:
        raise ValueError(f"n_bins must be >= 8 to resolve 2nd and 4th harmonics without aliasing, got {n_bins}")

    arr_phi = delta_phi[mask]
    arr_c2 = cos_2dphi[mask]
    n = len(arr_c2)
    acc = float(n / max(n_total, 1))
    if n < min_events:
        return {
            "n_accepted": int(n),
            "acc": acc,
            "A2_unbinned": None,
            "err_A2_unbinned": None,
            "A2_unbinned_sum_nbins": None,
            "err_A2_unbinned_sum_nbins": None,
            "A4_unbinned": None,
            "err_A4_unbinned": None,
            "A2_binned": None,
            "err_A2_binned": None,
            "A2_sum_nbins": None,
            "err_A2_sum_nbins": None,
            "A4_binned": None,
            "err_A4_binned": None,
            "hist_unit_mean": None,
            "hist_unit_mean_err": None,
            "hist_sum_shifted": None,
            "hist_sum_shifted_err": None,
        }

    arr_c4 = np.cos(4.0 * arr_phi)
    a2_unbin = float(2.0 * np.mean(arr_c2))
    err_a2_unbin = float(2.0 * np.std(arr_c2, ddof=1) / np.sqrt(n))
    a4_unbin = float(2.0 * np.mean(arr_c4))
    err_a4_unbin = float(2.0 * np.std(arr_c4, ddof=1) / np.sqrt(n))

    counts, edges = np.histogram(arr_phi, bins=n_bins, range=(-np.pi, np.pi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    sum_cnt = float(np.sum(counts))
    mean_cnt = sum_cnt / n_bins

    p_k = counts / sum_cnt
    y_std = counts / mean_cnt  # = n_bins * p_k
    y_std_err = np.sqrt(np.maximum(counts, 0.0)) / mean_cnt

    y_sum = 1.0 + (counts - mean_cnt) / sum_cnt  # = 1 + (y_std - 1) / n_bins
    y_sum_err = np.sqrt(np.maximum(counts, 0.0)) / sum_cnt

    c2_k = np.cos(2.0 * centers)
    c4_k = np.cos(4.0 * centers)

    # Exact linear discrete-Fourier projection on bin centers:
    # A2_binned = (2 / N_bins) * sum_k (y_std_k - 1) * cos(2*phi_k) = 2 * sum_k p_k * cos(2*phi_k)
    # By exact linearity, A2_sum_nbins === A2_binned / N_bins for EVERY histogram!
    a2_bin = float((2.0 / n_bins) * np.sum((y_std - 1.0) * c2_k))
    mu_c2 = float(np.sum(p_k * c2_k))
    var_c2_multinom = max(float(np.sum(p_k * (c2_k - mu_c2) ** 2)), 0.0) / sum_cnt
    err_a2_bin = float(2.0 * np.sqrt(var_c2_multinom))

    a2_sum = float((2.0 / n_bins) * np.sum((y_sum - 1.0) * c2_k))
    err_a2_sum = float(err_a2_bin / n_bins)

    a4_bin = float((2.0 / n_bins) * np.sum((y_std - 1.0) * c4_k))
    mu_c4 = float(np.sum(p_k * c4_k))
    var_c4_multinom = max(float(np.sum(p_k * (c4_k - mu_c4) ** 2)), 0.0) / sum_cnt
    err_a4_bin = float(2.0 * np.sqrt(var_c4_multinom))

    return {
        "n_accepted": int(n),
        "acc": acc,
        "A2_unbinned": a2_unbin,
        "err_A2_unbinned": err_a2_unbin,
        "A2_unbinned_sum_nbins": float(a2_unbin / n_bins),
        "err_A2_unbinned_sum_nbins": float(err_a2_unbin / n_bins),
        "A4_unbinned": a4_unbin,
        "err_A4_unbinned": err_a4_unbin,
        "A2_binned": a2_bin,
        "err_A2_binned": err_a2_bin,
        "A2_sum_nbins": a2_sum,
        "err_A2_sum_nbins": err_a2_sum,
        "A4_binned": a4_bin,
        "err_A4_binned": err_a4_bin,
        "hist_unit_mean": [float(v) for v in y_std],
        "hist_unit_mean_err": [float(v) for v in y_std_err],
        "hist_sum_shifted": [float(v) for v in y_sum],
        "hist_sum_shifted_err": [float(v) for v in y_sum_err],
    }


def _fmt_opt(val: float | None, fmt: str = "+.5f") -> str:
    return format(val, fmt) if val is not None else "N/A"


def build_theory_polarization_interpolator(
    theory_results: dict[str, Any],
    tier_key: str = "A_intr_2source_eikonal",
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """
    Build a smooth 2D (q, y_lab) bilinear interpolator from theory.py output
    for propagating intrinsic rho0 linear polarization through 4-vector decay.
    """
    by_y = theory_results["pPb_8.16TeV_by_rapidity"]
    y_entries = sorted((float(k.replace("ylab_", "")), rows) for k, rows in by_y.items())
    y_nodes = np.array([ye[0] for ye in y_entries], dtype=np.float64)
    q_nodes = np.array([r["q_GeV"] for r in y_entries[0][1]], dtype=np.float64)
    grid = np.array([[r[tier_key] for r in ye[1]] for ye in y_entries], dtype=np.float64)  # (Ny, Nq)

    def interp_fn(q_arr: np.ndarray, y_arr: np.ndarray) -> np.ndarray:
        qc = np.clip(q_arr, q_nodes[0], q_nodes[-1])
        yc = np.clip(y_arr, y_nodes[0], y_nodes[-1])
        iy_hi = np.clip(np.searchsorted(y_nodes, yc), 1, len(y_nodes) - 1)
        iy_lo = iy_hi - 1
        wy = (yc - y_nodes[iy_lo]) / np.maximum(y_nodes[iy_hi] - y_nodes[iy_lo], 1e-12)

        iq_hi = np.clip(np.searchsorted(q_nodes, qc), 1, len(q_nodes) - 1)
        iq_lo = iq_hi - 1
        wq = (qc - q_nodes[iq_lo]) / np.maximum(q_nodes[iq_hi] - q_nodes[iq_lo], 1e-12)

        v00 = grid[iy_lo, iq_lo]
        v01 = grid[iy_lo, iq_hi]
        v10 = grid[iy_hi, iq_lo]
        v11 = grid[iy_hi, iq_hi]
        v0 = (1.0 - wq) * v00 + wq * v01
        v1 = (1.0 - wq) * v10 + wq * v11
        return (1.0 - wy) * v0 + wy * v1

    return interp_fn


def run_kinematic_study(
    n_events: int = 3_000_000,
    n_bins: int = 14,
    seed: int = 20261215,
    theory_results: dict[str, Any] | None = None,
    output_path: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Run relativistic daughter-pT threshold, pair-pT, Soding-ratio, and polarized
    spin-density propagation studies.
    """
    if n_events < 1000:
        raise ValueError(f"n_events must be >= 1000 for reliable acceptance histograms, got {n_events}")
    if n_bins < 8:
        raise ValueError(f"n_bins must be >= 8 to resolve 2nd and 4th harmonics without aliasing, got {n_bins}")

    rng = np.random.default_rng(seed)

    models = [
        "starlight_like_dipole",
        "pomeron_slope_sin2",
        "pomeron_slope_isotropic",
        "coherent_pb_b400",
    ]
    pt_thresholds = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
    pt_pair_edges = np.array([0.00, 0.06, 0.14, 0.20, 0.26, 0.32, 0.38, 0.45, 0.55, 0.68, 0.85])
    min_2d_denom = 25

    results: dict[str, Any] = {
        "meta": {
            "n_events": int(n_events),
            "n_bins": int(n_bins),
            "seed": int(seed),
            "m_min_GeV": 0.60,
            "m_max_GeV": 0.95,
            "m_rho_GeV": M_RHO,
            "gamma_rho_GeV": GAMMA_RHO,
            "soding_b_over_a_GeV_inv_half": DEFAULT_SODING_B_OVER_A,
            "b_rho_p_GeV_inv2": DEFAULT_B_RHO_P,
            "collinear_thresholds_pTmin_0.20_GeV": {
                "M_0.6000_GeV": collinear_pt_threshold(0.60, 0.20),
                "M_0.7685_GeV": collinear_pt_threshold(M_RHO, 0.20),
                "M_0.9500_GeV": collinear_pt_threshold(0.95, 0.20),
            },
            "deadzone_free_control_domain": {
                "mass_window_GeV": [0.60, 0.95],
                "track_eta_window": [-2.4, 2.4],
                "track_pt_min_GeV": 0.20,
                "pair_pt_max_GeV": 0.14,
                "exact_transverse_onset_at_Mmin_GeV": collinear_pt_threshold(0.60, 0.20),
            },
        },
        "models": {},
        "soding_line_shape_sensitivity": {},
        "polarized_decay_propagation": {},
    }

    for mname in models:
        ev = generate_events(rng, n_events, model=mname, y_max=3.2)
        eta_m = (np.abs(ev["eta1"]) < 2.4) & (np.abs(ev["eta2"]) < 2.4)
        open_m = ev["dphi_wrap"] >= (0.5 * np.pi)
        pt02_m = (ev["pt1"] > 0.20) & (ev["pt2"] > 0.20)
        fid_m = eta_m & open_m & pt02_m

        # Verify event-by-event exact two-sided relativistic envelope on accepted events
        c_lo_ev, c_hi_ev = analytical_cos_dphi_bounds(ev["pt_pair"][fid_m], m_pipi=ev["m"][fid_m], pt_min=0.20)
        n_outside_envelope = int(
            np.sum((ev["cos_dphi_abs"][fid_m] > c_hi_ev + 1e-11) | (ev["cos_dphi_abs"][fid_m] < c_lo_ev - 1e-11))
        )

        c2_star = np.cos(2.0 * ev["phi_star"])
        breakdown = {
            "rest_frame_phi_star": {
                "A2_rest": float(2.0 * np.mean(c2_star)),
                "err_A2_rest": float(2.0 * np.std(c2_star, ddof=1) / np.sqrt(n_events)),
            },
            "envelope_violations_in_fiducial": n_outside_envelope,
            "no_cuts_lab": extract_metrics(ev["delta_phi"], ev["cos_2dphi"], np.ones(n_events, dtype=bool), n_events, n_bins),
            "only_eta_lt_2.4": extract_metrics(ev["delta_phi"], ev["cos_2dphi"], eta_m, n_events, n_bins),
            "eta_and_opening_no_pT_cut": extract_metrics(ev["delta_phi"], ev["cos_2dphi"], eta_m & open_m, n_events, n_bins),
            "eta_and_pT_gt_0.20_no_opening": extract_metrics(ev["delta_phi"], ev["cos_2dphi"], eta_m & pt02_m, n_events, n_bins),
            "fiducial_eta2.4_dphi_pi2_pT0.20": extract_metrics(ev["delta_phi"], ev["cos_2dphi"], fid_m, n_events, n_bins),
        }

        scan_fid = []
        scan_noop = []
        for pt_min in pt_thresholds:
            pt_m = (ev["pt1"] > pt_min) & (ev["pt2"] > pt_min)
            r_fid = extract_metrics(ev["delta_phi"], ev["cos_2dphi"], eta_m & open_m & pt_m, n_events, n_bins)
            r_fid["pt_min"] = float(pt_min)
            scan_fid.append(r_fid)

            r_noop = extract_metrics(ev["delta_phi"], ev["cos_2dphi"], eta_m & pt_m, n_events, n_bins)
            r_noop["pt_min"] = float(pt_min)
            scan_noop.append(r_noop)

        vs_pair_pt: dict[str, list[dict[str, Any]]] = {}
        if mname != "coherent_pb_b400":
            for pt_min in [0.00, 0.10, 0.15, 0.20, 0.25, 0.30]:
                pt_m = (ev["pt1"] > pt_min) & (ev["pt2"] > pt_min)
                rows = []
                for lo, hi in zip(pt_pair_edges[:-1], pt_pair_edges[1:]):
                    in_bin = (ev["pt_pair"] >= lo) & (ev["pt_pair"] < hi)
                    n_denom = int(np.sum(eta_m & in_bin))
                    met = extract_metrics(
                        ev["delta_phi"],
                        ev["cos_2dphi"],
                        eta_m & open_m & pt_m & in_bin,
                        max(n_denom, 1),
                        n_bins,
                    )
                    rows.append({
                        "pt_lo": float(lo),
                        "pt_hi": float(hi),
                        "pt_mid": float(0.5 * (lo + hi)),
                        "n_eta_denom": n_denom,
                        "A2_unbinned": met["A2_unbinned"],
                        "err_A2_unbinned": met["err_A2_unbinned"],
                        "A2_unbinned_sum_nbins": met["A2_unbinned_sum_nbins"],
                        "err_A2_unbinned_sum_nbins": met["err_A2_unbinned_sum_nbins"],
                        "acc_in_eta": met["acc"] if n_denom >= min_2d_denom else None,
                    })
                vs_pair_pt[f"pTmin_{pt_min:.2f}"] = rows

        acc_2d = None
        if mname == "pomeron_slope_sin2":
            pt_2d_edges = np.linspace(0.0, 0.84, 36)
            phi_2d_edges = np.linspace(-np.pi, np.pi, 57)
            h_all, _, _ = np.histogram2d(
                ev["pt_pair"][eta_m],
                ev["delta_phi"][eta_m],
                bins=[pt_2d_edges, phi_2d_edges],
            )
            h_pass, _, _ = np.histogram2d(
                ev["pt_pair"][fid_m],
                ev["delta_phi"][fid_m],
                bins=[pt_2d_edges, phi_2d_edges],
            )
            valid_2d = h_all >= min_2d_denom
            acc_list: list[list[float | None]] = []
            for i_pt in range(h_all.shape[0]):
                row_acc: list[float | None] = []
                for j_ph in range(h_all.shape[1]):
                    if valid_2d[i_pt, j_ph]:
                        row_acc.append(float(h_pass[i_pt, j_ph] / h_all[i_pt, j_ph]))
                    else:
                        row_acc.append(None)
                acc_list.append(row_acc)
            acc_2d = {
                "min_denom_entries": min_2d_denom,
                "pt_edges": [float(x) for x in pt_2d_edges],
                "phi_edges": [float(x) for x in phi_2d_edges],
                "denom_counts": h_all.astype(int).tolist(),
                "acc_grid": acc_list,
            }

        results["models"][mname] = {
            "breakdown": breakdown,
            "scan_fiducial": scan_fid,
            "scan_no_opening": scan_noop,
            "vs_pair_pt": vs_pair_pt,
            "acc_2d": acc_2d,
        }

    # Soding line-shape sensitivity scan on pomeron_slope_sin2 (B/A in {-0.73, -0.50, 0.00} GeV^-1/2)
    n_sub = min(n_events, 1_000_000)
    for label, ba_val in [
        ("zeus_1998_BoverA_minus0.73", -0.73),
        ("cms_2019_BoverA_minus0.50", -0.50),
        ("pure_breit_wigner_BoverA_0.00", 0.00),
    ]:
        ev_s = generate_events(rng, n_sub, model="pomeron_slope_sin2", soding_b_over_a=ba_val)
        fid_s = (np.abs(ev_s["eta1"]) < 2.4) & (np.abs(ev_s["eta2"]) < 2.4) & (ev_s["dphi_wrap"] >= 0.5 * np.pi) & (ev_s["pt1"] > 0.20) & (ev_s["pt2"] > 0.20)
        met_s = extract_metrics(ev_s["delta_phi"], ev_s["cos_2dphi"], fid_s, n_sub, n_bins)
        results["soding_line_shape_sensitivity"][label] = {
            "soding_b_over_a_GeV_inv_half": ba_val,
            "mean_mass_generated_GeV": float(np.mean(ev_s["m"])),
            "fiducial_acc": met_s["acc"],
            "fiducial_A2_unbinned": met_s["A2_unbinned"],
            "fiducial_err_A2_unbinned": met_s["err_A2_unbinned"],
        }

    # Propagate intrinsic rho0 polarization tiers from theory_results into the SAME lab two-pion observable!
    if theory_results is not None:
        n_pol = min(n_events, 1_500_000)
        tiers = [
            ("unpolarized_baseline", None),
            ("two_source_eikonal", "A_intr_2source_eikonal"),
            ("eikonal_plus_nonforward_dipole", "A_intr_with_nonforward"),
            ("eikonal_plus_nonforward_and_exploratory_gtmd", "A_intr_with_exploratory_gtmd"),
        ]
        unpol_fid_a2 = None
        unpol_ctrl_a2 = None
        for t_label, t_key in tiers:
            rng_tier = np.random.default_rng(seed + 777)  # Common random kinematics seed for paired comparison
            intr_arg: float | Callable[[np.ndarray, np.ndarray], np.ndarray] = (
                0.0 if t_key is None else build_theory_polarization_interpolator(theory_results, tier_key=t_key)
            )
            ev_p = generate_events(rng_tier, n_pol, model="pomeron_slope_sin2", intrinsic_a2=intr_arg)
            eta_p = (np.abs(ev_p["eta1"]) < 2.4) & (np.abs(ev_p["eta2"]) < 2.4)
            open_p = ev_p["dphi_wrap"] >= (0.5 * np.pi)
            pt02_p = (ev_p["pt1"] > 0.20) & (ev_p["pt2"] > 0.20)
            fid_p = eta_p & open_p & pt02_p
            ctrl_p = fid_p & (ev_p["pt_pair"] < 0.14)
            bulk_uncut_p = (ev_p["pt_pair"] >= 0.15) & (ev_p["pt_pair"] <= 0.55) & (np.abs(ev_p["y_pair"]) < 2.4)

            c2_rest = np.cos(2.0 * ev_p["phi_star"])
            met_uncut = extract_metrics(ev_p["delta_phi"], ev_p["cos_2dphi"], np.ones(n_pol, dtype=bool), n_pol, n_bins)
            met_bulk_uncut = extract_metrics(ev_p["delta_phi"], ev_p["cos_2dphi"], bulk_uncut_p, int(np.sum(bulk_uncut_p)), n_bins)
            met_fid = extract_metrics(ev_p["delta_phi"], ev_p["cos_2dphi"], fid_p, n_pol, n_bins)
            met_ctrl = extract_metrics(ev_p["delta_phi"], ev_p["cos_2dphi"], ctrl_p, int(np.sum(eta_p & (ev_p["pt_pair"] < 0.14))), n_bins)

            if t_key is None:
                unpol_fid_a2 = met_fid["A2_unbinned"]
                unpol_ctrl_a2 = met_ctrl["A2_unbinned"]

            delta_fid = (
                float(met_fid["A2_unbinned"] - unpol_fid_a2)
                if (met_fid["A2_unbinned"] is not None and unpol_fid_a2 is not None)
                else None
            )
            delta_ctrl = (
                float(met_ctrl["A2_unbinned"] - unpol_ctrl_a2)
                if (met_ctrl["A2_unbinned"] is not None and unpol_ctrl_a2 is not None)
                else None
            )

            results["polarized_decay_propagation"][t_label] = {
                "rest_frame_A2_phi_star": float(2.0 * np.mean(c2_rest)),
                "rest_frame_bulk_A2_phi_star": float(2.0 * np.mean(c2_rest[bulk_uncut_p])),
                "lab_uncut_A2_unbinned": met_uncut["A2_unbinned"],
                "lab_uncut_err_A2_unbinned": met_uncut["err_A2_unbinned"],
                "lab_bulk_uncut_A2_unbinned": met_bulk_uncut["A2_unbinned"],
                "lab_fiducial_A2_unbinned": met_fid["A2_unbinned"],
                "lab_fiducial_err_A2_unbinned": met_fid["err_A2_unbinned"],
                "lab_fiducial_A2_binned": met_fid["A2_binned"],
                "lab_fiducial_err_A2_binned": met_fid["err_A2_binned"],
                "lab_fiducial_A2_sum_nbins": met_fid["A2_sum_nbins"],
                "lab_fiducial_err_A2_sum_nbins": met_fid["err_A2_sum_nbins"],
                "lab_fiducial_shift_vs_unpolarized": delta_fid,
                "lab_control_pT_lt_0.14_A2_unbinned": met_ctrl["A2_unbinned"],
                "lab_control_pT_lt_0.14_err_A2_unbinned": met_ctrl["err_A2_unbinned"],
                "lab_control_shift_vs_unpolarized": delta_ctrl,
                "fiducial_hist_unit_mean": met_fid["hist_unit_mean"],
                "fiducial_hist_unit_mean_err": met_fid["hist_unit_mean_err"],
            }

    payload = json.dumps(results, indent=2, allow_nan=False)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload, encoding="utf-8")

    if verbose:
        print("=== KINEMATIC ACCEPTANCE BIAS IN UNPOLARIZED GENERATORS ===")
        for mname in models:
            bd = results["models"][mname]["breakdown"]
            f02 = bd["fiducial_eta2.4_dphi_pi2_pT0.20"]
            nop = bd["eta_and_opening_no_pT_cut"]
            print(f"\n[{mname}] (envelope violations: {bd['envelope_violations_in_fiducial']})")
            print(
                f"  No track pT cut (|eta|<2.4, dphi>=pi/2): "
                f"A2_unbin = {_fmt_opt(nop['A2_unbinned'])} +- {_fmt_opt(nop['err_A2_unbinned'], '.5f')}"
            )
            print(
                f"  Fiducial (pT > 0.20 GeV): "
                f"A2_unbin = {_fmt_opt(f02['A2_unbinned'])} +- {_fmt_opt(f02['err_A2_unbinned'], '.5f')}, "
                f"A2_bin = {_fmt_opt(f02['A2_binned'])}, "
                f"A2_sum({n_bins}) = {_fmt_opt(f02['A2_sum_nbins'])}, "
                f"A4_unbin = {_fmt_opt(f02['A4_unbinned'])}"
            )

    return results


if __name__ == "__main__":
    run_kinematic_study()
