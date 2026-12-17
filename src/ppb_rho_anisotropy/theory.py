"""
Coordinate-space joint (vec(B), vec(q_T)) theoretical calculation of intrinsic
rho0 transverse linear-polarization asymmetries A_intr(q_T, y_lab) in exclusive
vector-meson photoproduction:

  1. Exact two-pole regulated Weizsacker-Williams quasi-real electric fields
     E_S(x_gamma, r):
       - Closed-form exact modified-Bessel expression for the proton dipole form
         factor F_p(Q^2) = (1 + Q^2 / 0.71 GeV^2)^-2.
       - Analytical two-pole subtraction + O(1/k^6) convergent Hankel remainder
         for heavy nuclei (Pb-208, Au-197), accurate in both the near field
         (r ~ R_A) and the asymptotic Coulomb tail (r -> infinity).
  2. Analytical Fourier-Bessel integration of the fast double-slit phase
     exp(-i * vec(q_T) . vec(B)) over impact-parameter azimuth phi_B, eliminating
     large-qB oscillatory quadrature aliasing and grid-origin dependence.
  3. Consistent diffractive proton cross-section slope b_rho_p = -d ln|A_0|^2 / d|t|
     (nominal 10.9 GeV^-2 from ZEUS Eur. Phys. J. C 2 (1998) 247 [hep-ex/9712020],
     varied across [9.2, 11.9] GeV^-2 to span CMS 5.02 TeV pPb Eur. Phys. J. C 79
     (2019) 702 [arXiv:1902.01339] linear slope b = 9.2 GeV^-2 through ZEUS +1sigma)
     and exact opposite-sign longitudinal momentum fractions
         x_gamma * x_g = (M_rho^2 + q_T^2) / s_NN.
  4. Coordinate-space J_2(Delta * u) tensor convolution for exploratory non-forward
     quark-dipole helicity-flip and exploratory elliptic-gluon GTMD extensions,
     evaluating target momentum transfer vec(Delta) = vec(q_T) - vec(k_T) directly
     without ad-hoc low-q damping factors.
  5. Separate numerator and denominator cross-section integrations over exact
     [q_lo, q_hi] x [y_lo, y_hi] kinematic windows.
"""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import j0, j1, jv, k0, k1

from .kinematics import DEFAULT_B_RHO_P, compat_trapezoid

HBARC = 0.1973269804  # GeV * fm
ALPHA_EM = 1.0 / 137.035999
M_RHO = 0.770         # GeV (light-cone dipole model vector-meson mass scale)
M_P = 0.938272        # GeV
M_PI = 0.139570       # GeV


def compute_kinematic_x(
    q_gev: float | np.ndarray,
    y_cm: float | np.ndarray,
    sqrt_snn: float,
    use_transverse_mass: bool = True,
) -> tuple[Any, Any, Any, Any]:
    """
    Compute photon and target longitudinal momentum fractions for ion 1 moving
    along -z_cm (e.g. Pb in LHC pPb) and ion 2 moving along +z_cm (e.g. p in LHC pPb):

      Channel 1 (photon from ion 1, Pomeron from ion 2):
          x_gam_1 = (m_scale / sqrt_snn) * exp(-Y_cm),
          x_g_2   = (m_scale / sqrt_snn) * exp(+Y_cm).
      Channel 2 (photon from ion 2, Pomeron from ion 1):
          x_gam_2 = (m_scale / sqrt_snn) * exp(+Y_cm),
          x_g_1   = (m_scale / sqrt_snn) * exp(-Y_cm).

    In both channels, x_gamma * x_g = m_scale^2 / s_NN identically, where
    m_scale = sqrt(M_rho^2 + q^2) when use_transverse_mass=True (default).
    """
    q_arr = np.asarray(q_gev, dtype=np.float64)
    m_scale = np.sqrt(M_RHO**2 + q_arr**2) if use_transverse_mass else np.full_like(q_arr, M_RHO)
    ratio = m_scale / sqrt_snn
    exp_minus = np.exp(-np.asarray(y_cm, dtype=np.float64))
    exp_plus = np.exp(+np.asarray(y_cm, dtype=np.float64))
    x_gam_1 = ratio * exp_minus
    x_g_2 = ratio * exp_plus
    x_gam_2 = ratio * exp_plus
    x_g_1 = ratio * exp_minus
    if np.ndim(q_gev) == 0 and np.ndim(y_cm) == 0:
        return float(x_gam_1), float(x_g_2), float(x_gam_2), float(x_g_1)
    return x_gam_1, x_g_2, x_gam_2, x_g_1


def form_factor_nucleus(Q2: np.ndarray, A_num: int) -> np.ndarray:
    """STARlight-type nuclear electromagnetic charge form factor (Klein et al., CPC 212 (2017) 258, Eq. 10)."""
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


def form_factor_proton(Q2: np.ndarray) -> np.ndarray:
    """Proton electromagnetic dipole form factor G_E(Q^2) = (1 + Q^2 / 0.71 GeV^2)^-2."""
    return 1.0 / (1.0 + Q2 / 0.71) ** 2


def build_electric_field_interpolator(
    Z_ion: int,
    A_ion: int,
    x_gamma: float,
    k_max: float = 10.0,
    n_k: int = 5000,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build radial quasi-real electric-field profile E(r) [GeV] vs. r [GeV^-1].

    Uses the exact analytical Hankel transform of a two-pole dipole regulator
    F_reg(Q^2) = (1 + Q^2 / Lambda^2)^-2:

      int_0^inf dk k^2 * F_reg(k^2 + w^2) / (k^2 + w^2) * J_1(k*r)
        = w * K_1(w*r) - mu * K_1(mu*r) - (Lambda^2 * r / 2) * K_0(mu*r),
      with mu = sqrt(w^2 + Lambda^2).

    - For A_ion == 1 (proton): F_em == F_reg with Lambda^2 = 0.71 GeV^2, so the
      closed-form analytical solution is exact for all r > 0 with zero quadrature error.
    - For A_ion > 1 (heavy nucleus): Lambda^2 = 0.04 GeV^2 leaves an O(1/k^6)
      smooth remainder [F_A(Q^2) - F_reg(Q^2)] integrated up to k_max without clipping.
    """
    w = max(float(x_gamma) * M_P, 1e-11)
    pref = Z_ion * np.sqrt(ALPHA_EM) / (2.0 * np.pi**2)

    r_max_fm = max(25000.0, 18.0 * HBARC / w)
    r_fm_grid = np.concatenate([
        np.linspace(0.01, 25.0, 600),
        np.geomspace(25.1, r_max_fm, 500),
    ])
    r_gev_grid = r_fm_grid / HBARC

    if A_ion == 1:
        lam2 = 0.71
        mu = np.sqrt(w**2 + lam2)
        e_vals = pref * (
            w * k1(w * r_gev_grid)
            - mu * k1(mu * r_gev_grid)
            - 0.5 * lam2 * r_gev_grid * k0(mu * r_gev_grid)
        )
    else:
        lam2 = 0.04
        mu = np.sqrt(w**2 + lam2)
        e_ana = pref * (
            w * k1(w * r_gev_grid)
            - mu * k1(mu * r_gev_grid)
            - 0.5 * lam2 * r_gev_grid * k0(mu * r_gev_grid)
        )
        k_grid = np.linspace(1e-6, k_max, n_k)
        q2 = k_grid**2 + w**2
        f_em = form_factor_nucleus(q2, A_ion)
        f_reg = 1.0 / (1.0 + q2 / lam2) ** 2
        integrand_k = (k_grid**2) * (f_em - f_reg) / q2

        e_rem = np.zeros_like(r_gev_grid)
        short_mask = r_fm_grid <= 120.0
        r_short = r_gev_grid[short_mask]
        j1_mat = j1(r_short[:, None] * k_grid[None, :])
        e_rem[short_mask] = pref * compat_trapezoid(j1_mat * integrand_k[None, :], k_grid, axis=1)
        e_vals = e_ana + e_rem

    r_all = np.concatenate([[0.0], r_gev_grid])
    e_all = np.concatenate([[0.0], e_vals])
    return r_all, e_all


def woods_saxon_thickness(b_fm: np.ndarray, A_num: int = 208) -> np.ndarray:
    """Normalized nuclear optical thickness T_A(b) [fm^-2], satisfying int d^2b T_A(b) = 1."""
    R_ws = 6.68 if A_num == 208 else 6.45
    d_ws = 0.546 if A_num == 208 else 0.535
    z_grid = np.linspace(-18.0, 18.0, 500)
    r = np.sqrt(b_fm[:, None] ** 2 + z_grid[None, :] ** 2)
    arg = np.clip((r - R_ws) / d_ws, -50.0, 80.0)
    T_un = compat_trapezoid(1.0 / (1.0 + np.exp(arg)), z_grid, axis=1)

    b_n = np.linspace(0.0, 18.0, 700)
    r_n = np.sqrt(b_n[:, None] ** 2 + z_grid[None, :] ** 2)
    arg_n = np.clip((r_n - R_ws) / d_ws, -50.0, 80.0)
    T_n = compat_trapezoid(1.0 / (1.0 + np.exp(arg_n)), z_grid, axis=1)
    norm = 2.0 * np.pi * compat_trapezoid(b_n * T_n, b_n)
    return T_un / norm


def build_target_dipole_profile(
    xg: float,
    A_target: int = 1,
    b_rho_p: float = DEFAULT_B_RHO_P,
    kappa_elliptic: float = 1.0 / 9.0,
) -> dict[str, Any]:
    """
    Build coordinate-space scalar and quadrupole dipole scattering profiles:
      - A0_tilde(u) such that A_0(Delta) = int d^2u exp(-i*Delta.u) A0_tilde(u)
      - For proton target (A_target == 1):
          * A_0(Delta) = amp_forward * exp(-0.5 * b_rho_p * Delta^2), satisfying
            -d ln|A_0(Delta)|^2 / d(Delta^2) === b_rho_p [GeV^-2].
          * A2_off_tilde(u) and A2_ell_tilde(u) obtained via 1D J_2 Hankel transforms
            of A2_off(Delta) and A2_ell(Delta), enabling exact coordinate-space tensor
            convolution -(2 u_hat^j u_hat^i - delta^ji) A2_tilde(u) with vec(Delta) = vec(q) - vec(k).
    """
    m_q = 0.14
    e_eff = 1.0 / np.sqrt(2.0)
    e_em = np.sqrt(4.0 * np.pi * ALPHA_EM)
    n_c = 3.0
    beta_wf = 4.47
    r_perp2 = 21.9

    x0 = 3.0e-4
    lam = 0.29
    qs2_0 = (x0 / max(float(xg), 1e-8)) ** lam

    r_grid = np.linspace(0.03, 16.0, 120)
    z_grid = np.linspace(0.01, 0.99, 60)
    R, Z = np.meshgrid(r_grid, z_grid, indexing="ij")

    phi_wf = beta_wf * Z * (1.0 - Z) * np.exp(-(R**2) / (2.0 * r_perp2))
    dphi_dr = -(R / r_perp2) * phi_wf
    k0_val = k0(m_q * R)
    dk0_dr = -m_q * k1(m_q * R)

    pref = (e_em * e_eff * n_c) / np.pi
    overlap_0 = pref * ((Z**2 + (1.0 - Z) ** 2) * dphi_dr * dk0_dr + (m_q**2) * phi_wf * k0_val)
    overlap_2_kernel = pref * (2.0 * Z * (1.0 - Z) * dphi_dr * dk0_dr)

    # Cross-section slope: |A_0(Delta)|^2 ~ exp(-b_rho_p * Delta^2) => A_0(Delta) ~ exp(-0.5 * b_rho_p * Delta^2)
    b_sigma = float(b_rho_p)

    if A_target == 1:
        u_fm = np.linspace(0.005, 4.5, 140)
        u_gev = u_fm / HBARC
        b_ipsat = 4.0  # GeV^-2 (forward GBW/IPsat normalization matched to HERA sigma_tot ~ 11.2 ub)
        n_nuc = 1.0 - np.exp(-0.25 * (r_grid**2) * qs2_0)
        wf_0_r = compat_trapezoid(overlap_0, z_grid, axis=1)
        amp_forward = float(2.0 * np.pi * b_ipsat * compat_trapezoid(0.5 * r_grid * n_nuc * wf_0_r, r_grid))
        # Inverse 2D Fourier transform of amp_forward * exp(-0.5 * b_sigma * Delta^2) is
        # (amp_forward / (2*pi*b_sigma)) * exp(-u^2 / (2*b_sigma))
        a0_tilde_u = (amp_forward / (2.0 * np.pi * b_sigma)) * np.exp(-(u_gev**2) / (2.0 * b_sigma))

        delta_tab = np.linspace(0.0, 2.25, 91)
        a0_tab = amp_forward * np.exp(-0.5 * b_sigma * (delta_tab**2))
        a2_off_tab = np.zeros_like(delta_tab)
        a2_ell_tab = np.zeros_like(delta_tab)

        # Exploratory impact-parameter-correlated elliptic dipole model parameterized by kappa_elliptic
        phi_rb = np.linspace(0.0, np.pi, 36)
        B_r = r_grid[:, None, None]
        B_b = u_gev[None, :, None]
        C_phi = np.cos(phi_rb)[None, None, :]
        C_2phi = np.cos(2.0 * phi_rb)[None, None, :]
        bp2 = B_b**2 + 0.25 * B_r**2 + B_b * B_r * C_phi
        bm2 = B_b**2 + 0.25 * B_r**2 - B_b * B_r * C_phi
        prof_end = 0.5 * (np.exp(-bp2 / (2.0 * b_sigma)) + np.exp(-bm2 / (2.0 * b_sigma)))
        n_full = 1.0 - np.exp(-0.25 * (B_r**2) * qs2_0 * prof_end)
        n_2_rb = (
            float(kappa_elliptic)
            * (b_ipsat / b_sigma)
            * compat_trapezoid(n_full * C_2phi, phi_rb, axis=2)
            / np.pi
        )

        for idx, dv in enumerate(delta_tab):
            u_arg = np.abs(Z - 0.5) * dv * R
            j2_ur = jv(2, u_arg)
            j0_ur = j0(u_arg)
            int_off = (
                0.5
                * R
                * (2.0 * np.pi * b_ipsat * n_nuc[:, None] * np.exp(-0.5 * b_sigma * dv**2))
                * j2_ur
                * overlap_2_kernel
            )
            a2_off_tab[idx] = float(compat_trapezoid(compat_trapezoid(int_off, z_grid, axis=1), r_grid))

            n2_r = -2.0 * np.pi * compat_trapezoid(u_gev[None, :] * n_2_rb * jv(2, dv * u_gev)[None, :], u_gev, axis=1)
            int_ell = 0.5 * R * (-n2_r[:, None]) * j0_ur * overlap_2_kernel
            a2_ell_tab[idx] = float(compat_trapezoid(compat_trapezoid(int_ell, z_grid, axis=1), r_grid))

        # Coordinate-space J_2 Hankel transforms A2_tilde(u) = int (Delta dDelta / 2pi) J_2(Delta * u) A2(Delta)
        j2_du = jv(2, u_gev[:, None] * delta_tab[None, :])
        a2_off_tilde_u = compat_trapezoid((delta_tab[None, :] * a2_off_tab[None, :]) * j2_du, delta_tab, axis=1) / (2.0 * np.pi)
        a2_ell_tilde_u = compat_trapezoid((delta_tab[None, :] * a2_ell_tab[None, :]) * j2_du, delta_tab, axis=1) / (2.0 * np.pi)

        return {
            "u_gev": u_gev,
            "A0_tilde_u": a0_tilde_u,
            "A2_off_tilde_u": a2_off_tilde_u,
            "A2_ell_tilde_u": a2_ell_tilde_u,
            "delta_tab": delta_tab,
            "A0_tab": a0_tab,
            "A2_off_tab": a2_off_tab,
            "A2_ell_tab": a2_ell_tab,
            "b_sigma": b_sigma,
        }

    u_fm = np.linspace(0.02, 14.5, 180)
    u_gev = u_fm / HBARC
    t_a_fm2 = woods_saxon_thickness(u_fm, A_num=A_target)
    t_a_gev2 = t_a_fm2 * (HBARC**2)
    b_ipsat = 4.0
    n_nuc = 1.0 - np.exp(-0.25 * (r_grid**2) * qs2_0)
    wf_0_r = compat_trapezoid(overlap_0, z_grid, axis=1)
    n_a_ur = 1.0 - np.exp(-2.0 * np.pi * b_ipsat * A_target * t_a_gev2[:, None] * n_nuc[None, :])
    a0_tilde_u = compat_trapezoid(0.5 * r_grid[None, :] * n_a_ur * wf_0_r[None, :], r_grid, axis=1)
    return {
        "u_gev": u_gev,
        "A0_tilde_u": a0_tilde_u,
        "A2_off_tilde_u": None,
        "A2_ell_tilde_u": None,
        "delta_tab": None,
        "A0_tab": None,
        "A2_off_tab": None,
        "A2_ell_tab": None,
        "b_sigma": None,
    }


def evaluate_zeus_hera_sdme_benchmark(
    w_gp_gev: float = 71.7,
    t_max_gev2: float = 0.50,
    b_rho_p: float = DEFAULT_B_RHO_P,
) -> dict[str, float]:
    """
    Dedicated HERA gamma + p -> rho0 + p benchmark at <W_gp> = 71.7 GeV, |t| < 0.50 GeV^2
    (ZEUS Collaboration, Eur. Phys. J. C 2 (1998) 247 [hep-ex/9712020], Eq. 19 & p. 24:
    r^{04}_{1-1} = -0.01 +- 0.01 (stat) +- 0.01 (syst) => -2 * r^{04}_{1-1} = +0.020 +- 0.020 +- 0.020).
    """
    xg = (M_RHO**2) / (w_gp_gev**2)
    prof = build_target_dipole_profile(xg, A_target=1, b_rho_p=b_rho_p)
    d_tab = prof["delta_tab"]
    a0 = prof["A0_tab"]
    a2_off = prof["A2_off_tab"]

    d_grid = np.linspace(0.0, np.sqrt(t_max_gev2), 300)
    a0_g = np.interp(d_grid, d_tab, a0)
    a2_g = np.interp(d_grid, d_tab, a2_off)
    dsigma_dt_num = 2.0 * a0_g * a2_g
    dsigma_dt_den = a0_g**2 + a2_g**2
    # Since |t| = Delta^2, dt = 2 * Delta * dDelta
    num = float(compat_trapezoid(d_grid * dsigma_dt_num, d_grid))
    den = float(compat_trapezoid(d_grid * dsigma_dt_den, d_grid))
    return {
        "W_gp_GeV": float(w_gp_gev),
        "t_max_GeV2": float(t_max_gev2),
        "b_rho_p_GeV_inv2": float(b_rho_p),
        "minus_2_r04_1m1_nonforward_dipole": float(num / max(den, 1e-30)),
        "zeus_1998_published_val": 0.020,
        "zeus_1998_published_stat": 0.020,
        "zeus_1998_published_syst": 0.020,
    }


@lru_cache(maxsize=256)
def _cached_jv_grid(n_orders: int, q: float, grid_bytes: bytes) -> np.ndarray:
    """Evaluate J_0..J_{n_orders-1}(q * grid) once per unique (n_orders, q, grid)."""
    grid = np.frombuffer(grid_bytes, dtype=np.float64)
    orders = np.arange(n_orders, dtype=int)
    res = jv(orders[:, None], float(q) * grid[None, :])  # (n_orders, len(grid))
    res.setflags(write=False)
    return res


def evaluate_collision_system(
    system_name: str,
    Z1: int,
    A1: int,
    Z2: int,
    A2: int,
    sqrt_snn: float,
    Y_cm: float,
    q_grid: np.ndarray,
    b_tag_mode: str = "0n0n_untagged",
    b_rho_p: float = DEFAULT_B_RHO_P,
    kappa_elliptic: float = 1.0 / 9.0,
    use_transverse_mass: bool = True,
    n_b_short: int = 180,
    n_b_long: int = 260,
    b_max_fm: float | None = None,
    nu_sub: int = 112,
    nphi_u: int = 144,
    nphi_b: int = 128,
    phi_b_offset: float = 0.0,
) -> list[dict[str, float]]:
    """
    Coordinate-space evaluation of vector-meson production rates and intrinsic
    transverse spin-density asymmetries A_intr = (I_x - I_y) / (I_x + I_y) with
    analytical Fourier-Bessel integration over the double-slit phase exp(-i*q*B*cos(phi_B)).
    """
    del system_name

    # Uniform 160,000 fm upper cutoff covers >10 adiabatic lengths across |y_lab| <= 2.4
    b_upper_fm = float(b_max_fm) if b_max_fm is not None else 160000.0

    b_fm = np.concatenate([
        np.linspace(4.0, 65.0, n_b_short),
        np.geomspace(65.5, b_upper_fm, n_b_long),
    ])
    b_gev = np.ascontiguousarray(b_fm / HBARC, dtype=np.float64)
    b_gev_bytes = b_gev.tobytes()
    # Exact trapezoidal integration weights in B [GeV^-1]
    db_gev = np.zeros_like(b_gev)
    db_gev[0] = 0.5 * (b_gev[1] - b_gev[0])
    db_gev[1:-1] = 0.5 * (b_gev[2:] - b_gev[:-2])
    db_gev[-1] = 0.5 * (b_gev[-1] - b_gev[-2])

    sigma_nn_fm2 = 7.2 if sqrt_snn > 1000.0 else 4.2
    if A1 > 1 and A2 == 1:
        t_ov = A1 * woods_saxon_thickness(b_fm, A1)
        p_nohad = np.exp(-sigma_nn_fm2 * t_ov)
    elif A1 == 1 and A2 > 1:
        t_ov = A2 * woods_saxon_thickness(b_fm, A2)
        p_nohad = np.exp(-sigma_nn_fm2 * t_ov)
    elif A1 > 1 and A2 > 1:
        r_min = 2.0 * (6.68 if A1 == 208 else 6.45)
        p_nohad = 1.0 / (1.0 + np.exp(-(b_fm - r_min) / 0.55))
    else:
        p_nohad = np.ones_like(b_fm)

    if b_tag_mode == "XnXn" and A1 > 1 and A2 > 1:
        p1n = 5.45e-5 * (Z1**3) * (A1 - Z1) / ((A1 ** (2.0 / 3.0)) * (b_fm**2))
        p_weight = p_nohad * ((1.0 - np.exp(-p1n)) ** 2)
    elif b_tag_mode == "0n0n" and A1 > 1 and A2 > 1:
        p1n = 5.45e-5 * (Z1**3) * (A1 - Z1) / ((A1 ** (2.0 / 3.0)) * (b_fm**2))
        p_weight = p_nohad * (np.exp(-p1n) ** 2)
    else:
        p_weight = p_nohad

    radial_b_weight = b_gev * db_gev * p_weight  # shape (NB,)

    phi_b = float(phi_b_offset) + np.linspace(0.0, 2.0 * np.pi, nphi_b, endpoint=False)
    dphi_b = 2.0 * np.pi / nphi_b
    c_phib = np.cos(phi_b)
    s_phib = np.sin(phi_b)
    fft_freqs = np.fft.fftfreq(nphi_b, d=1.0 / nphi_b).astype(int)
    abs_freqs = np.abs(fft_freqs)
    offset_phase_corr = np.exp(-1j * fft_freqs * float(phi_b_offset))
    minus_i_pow = (-1j) ** abs_freqs

    phi_u = np.linspace(0.0, 2.0 * np.pi, nphi_u, endpoint=False)
    dphi_u = 2.0 * np.pi / nphi_u
    c_phiu = np.cos(phi_u)
    s_phiu = np.sin(phi_u)
    c_2phiu = np.cos(2.0 * phi_u)
    s_2phiu = np.sin(2.0 * phi_u)

    n_m_u = nphi_u // 2 + 1
    m_u_arr = np.arange(n_m_u, dtype=int)
    c_m_u = np.full(n_m_u, 2.0, dtype=np.float64)
    c_m_u[0] = 1.0
    if nphi_u % 2 == 0:
        c_m_u[-1] = 1.0
    minus_i_m_u = ((-1j) ** m_u_arr) * c_m_u
    cos_m_phib = np.cos(m_u_arr[:, None] * phi_b[None, :])
    sin_m_phib = np.sin(m_u_arr[:, None] * phi_b[None, :])

    def to_rfft_view(w_bpu: np.ndarray) -> np.ndarray:
        # w_bpu has shape (NB, Nphi_u, Nu); rfft along axis 1 gives (NB, Nm, Nu) with Nu contiguous
        w_rhat = np.fft.rfft(w_bpu, axis=1)
        return np.swapaxes(w_rhat, 0, 1)  # zero-copy view of shape (Nm, NB, Nu)

    def build_local_weights(
        prof: dict[str, Any],
        r_e_tab: np.ndarray,
        e_tab: np.ndarray,
        sign_b: float,
    ) -> dict[str, Any]:
        u_grid = prof["u_gev"]
        u_sub = np.ascontiguousarray(np.linspace(u_grid[0], u_grid[-1], nu_sub), dtype=np.float64)
        du_sub = np.zeros_like(u_sub)
        du_sub[0] = 0.5 * (u_sub[1] - u_sub[0])
        du_sub[1:-1] = 0.5 * (u_sub[2:] - u_sub[:-2])
        du_sub[-1] = 0.5 * (u_sub[-1] - u_sub[-2])

        a0_sub = np.interp(u_sub, u_grid, prof["A0_tilde_u"])
        uc = c_phiu[:, None] * u_sub[None, :]  # (Nphi_u, Nu)
        us = s_phiu[:, None] * u_sub[None, :]  # (Nphi_u, Nu)

        rx = sign_b * b_gev[:, None, None] + uc[None, :, :]
        ry = np.broadcast_to(us[None, :, :], rx.shape)
        r_mag = np.hypot(rx, ry)
        r_safe = np.maximum(r_mag, 1e-15)
        e_mag = np.interp(r_mag, r_e_tab, e_tab)
        ex_loc = e_mag * (rx / r_safe)
        ey_loc = e_mag * (ry / r_safe)

        u_du = (u_sub * du_sub)[None, None, :]
        ex_rhat = to_rfft_view(ex_loc * dphi_u)  # (Nm, NB, Nu)
        ey_rhat = to_rfft_view(ey_loc * dphi_u)  # (Nm, NB, Nu)
        w0_scale = (u_sub * du_sub * a0_sub)[None, None, :]
        out_w: dict[str, Any] = {
            "u_bytes": u_sub.tobytes(),
            "w0_par": ex_rhat * w0_scale,
            "w0_perp": ey_rhat * w0_scale,
        }

        # Coordinate-space tensor -(2 u_hat^j u_hat^i - delta^ji) A2_tilde(u)
        if prof["A2_off_tilde_u"] is not None:
            tx_rhat = to_rfft_view((c_2phiu[None, :, None] * ex_loc + s_2phiu[None, :, None] * ey_loc) * dphi_u)
            ty_rhat = to_rfft_view((s_2phiu[None, :, None] * ex_loc - c_2phiu[None, :, None] * ey_loc) * dphi_u)
            for key_src, key_dst in [("A2_off_tilde_u", "woff"), ("A2_ell_tilde_u", "well")]:
                arr_t = prof[key_src]
                if arr_t is not None:
                    a2_scale = -(u_du * np.interp(u_sub, u_grid, arr_t)[None, None, :])
                    out_w[f"{key_dst}_par"] = tx_rhat * a2_scale
                    out_w[f"{key_dst}_perp"] = ty_rhat * a2_scale
        return out_w

    n_b_orders = nphi_b // 2 + 1

    def build_weights_at_q(q_anchor: float) -> tuple[dict[str, Any], dict[str, Any]]:
        xg1, xg_t2, xg2, xg_t1 = compute_kinematic_x(
            q_anchor, Y_cm, sqrt_snn, use_transverse_mass=use_transverse_mass
        )
        r1_t, e1_t = build_electric_field_interpolator(Z1, A1, xg1)
        r2_t, e2_t = build_electric_field_interpolator(Z2, A2, xg2)
        p2 = build_target_dipole_profile(xg_t2, A_target=A2, b_rho_p=b_rho_p, kappa_elliptic=kappa_elliptic)
        p1 = build_target_dipole_profile(xg_t1, A_target=A1, b_rho_p=b_rho_p, kappa_elliptic=kappa_elliptic)
        return (
            build_local_weights(p2, r1_t, e1_t, sign_b=+1.0),
            build_local_weights(p1, r2_t, e2_t, sign_b=-1.0),
        )

    q_arr_in = np.asarray(q_grid, dtype=np.float64)
    if (not use_transverse_mass) or len(q_arr_in) == 1 or np.allclose(q_arr_in, q_arr_in[0]):
        w1_lo, w2_lo = build_weights_at_q(float(q_arr_in[0]))
        w1_hi, w2_hi = w1_lo, w2_lo
        mt_lo = np.sqrt(M_RHO**2 + float(q_arr_in[0]) ** 2)
        mt_hi = mt_lo
    else:
        q_min_a, q_max_a = float(np.min(q_arr_in)), float(np.max(q_arr_in))
        w1_lo, w2_lo = build_weights_at_q(q_min_a)
        w1_hi, w2_hi = build_weights_at_q(q_max_a)
        mt_lo = float(np.sqrt(M_RHO**2 + q_min_a**2))
        mt_hi = float(np.sqrt(M_RHO**2 + q_max_a**2))

    q_list = [float(qv) for qv in q_arr_in]
    mt_arr = np.sqrt(M_RHO**2 + q_arr_in**2)
    if mt_hi <= mt_lo + 1e-15:
        alpha_arr = np.zeros_like(q_arr_in)
    else:
        alpha_arr = (mt_arr - mt_lo) / (mt_hi - mt_lo)

    jv_u2_all = np.stack([_cached_jv_grid(n_m_u, q, w1_lo["u_bytes"]) for q in q_list], axis=-1).astype(np.complex128)
    jv_u1_all = np.stack([_cached_jv_grid(n_m_u, q, w2_lo["u_bytes"]) for q in q_list], axis=-1).astype(np.complex128)

    def precontract_all_q(d_lo: dict[str, Any], d_hi: dict[str, Any], key: str, jv_all: np.ndarray) -> np.ndarray:
        # (Nm, NB, Nu) @ (Nm, Nu, Nq) -> (Nm, NB, Nq) -> transpose to (Nq, NB, Nm)
        c_lo_qbm = np.transpose(d_lo[key] @ jv_all, (2, 1, 0))
        if d_lo is d_hi:
            c_qbm = c_lo_qbm
        else:
            c_hi_qbm = np.transpose(d_hi[key] @ jv_all, (2, 1, 0))
            a_col = alpha_arr[:, None, None]
            c_qbm = (1.0 - a_col) * c_lo_qbm + a_col * c_hi_qbm
        return ((c_qbm.real * minus_i_m_u[None, None, :]) @ cos_m_phib) + (
            (c_qbm.imag * minus_i_m_u[None, None, :]) @ sin_m_phib
        )

    g1_0_par_all = precontract_all_q(w1_lo, w1_hi, "w0_par", jv_u2_all)
    g1_0_perp_all = precontract_all_q(w1_lo, w1_hi, "w0_perp", jv_u2_all)
    has_woff = "woff_par" in w1_lo
    if has_woff:
        g1_off_par_all = precontract_all_q(w1_lo, w1_hi, "woff_par", jv_u2_all)
        g1_off_perp_all = precontract_all_q(w1_lo, w1_hi, "woff_perp", jv_u2_all)
    has_well = "well_par" in w1_lo
    if has_well:
        g1_ell_par_all = precontract_all_q(w1_lo, w1_hi, "well_par", jv_u2_all)
        g1_ell_perp_all = precontract_all_q(w1_lo, w1_hi, "well_perp", jv_u2_all)

    m2_par_all = precontract_all_q(w2_lo, w2_hi, "w0_par", jv_u1_all)
    m2_perp_all = precontract_all_q(w2_lo, w2_hi, "w0_perp", jv_u1_all)

    rows: list[dict[str, float]] = []
    for iq, q in enumerate(q_list):
        g1_0_par = g1_0_par_all[iq]
        g1_0_perp = g1_0_perp_all[iq]
        g1_0_x = g1_0_par * c_phib[None, :] - g1_0_perp * s_phib[None, :]
        g1_0_y = g1_0_par * s_phib[None, :] + g1_0_perp * c_phib[None, :]

        if has_woff:
            g1_off_par = g1_off_par_all[iq]
            g1_off_perp = g1_off_perp_all[iq]
            dg1_off_x = g1_off_par * c_phib[None, :] - g1_off_perp * s_phib[None, :]
            dg1_off_y = g1_off_par * s_phib[None, :] + g1_off_perp * c_phib[None, :]
        else:
            dg1_off_x = np.zeros_like(g1_0_x)
            dg1_off_y = np.zeros_like(g1_0_y)

        if has_well:
            g1_ell_par = g1_ell_par_all[iq]
            g1_ell_perp = g1_ell_perp_all[iq]
            dg1_ell_x = g1_ell_par * c_phib[None, :] - g1_ell_perp * s_phib[None, :]
            dg1_ell_y = g1_ell_par * s_phib[None, :] + g1_ell_perp * c_phib[None, :]
        else:
            dg1_ell_x = np.zeros_like(g1_0_x)
            dg1_ell_y = np.zeros_like(g1_0_y)

        m2_par = m2_par_all[iq]
        m2_perp = m2_perp_all[iq]
        m2_x = m2_par * c_phib[None, :] - m2_perp * s_phib[None, :]
        m2_y = m2_par * s_phib[None, :] + m2_perp * c_phib[None, :]

        # Cached unique Bessel orders J_0..J_{N/2}(q * B) indexed by abs_freqs
        jv_unique_T = _cached_jv_grid(n_b_orders, q, b_gev_bytes)  # (n_b_orders, NB)
        bess_mat = minus_i_pow[None, :] * jv_unique_T[abs_freqs, :].T

        def integrate_single(gx: np.ndarray, gy: np.ndarray) -> tuple[float, float, float]:
            ix = float(np.sum(radial_b_weight * (dphi_b * np.sum(np.abs(gx) ** 2, axis=1))))
            iy = float(np.sum(radial_b_weight * (dphi_b * np.sum(np.abs(gy) ** 2, axis=1))))
            tot = ix + iy
            dsig = ix - iy
            return tot, dsig, float(dsig / max(tot, 1e-30))

        def integrate_coherent(g1x: np.ndarray, g1y: np.ndarray, m2x_in: np.ndarray, m2y_in: np.ndarray) -> tuple[float, float, float]:
            # Diagonal terms (independent of fast phase exp(-i*q*B*cos(phi_B)))
            diag_x = dphi_b * np.sum(np.abs(g1x) ** 2 + np.abs(m2x_in) ** 2, axis=1)
            diag_y = dphi_b * np.sum(np.abs(g1y) ** 2 + np.abs(m2y_in) ** 2, axis=1)

            # Interference cross-term integrated analytically via Fourier-Bessel series in phi_B:
            # int_0^2pi dphi_B exp(-i*q*B*cos(phi_B)) * (G1 * M2^*) = 2*pi * sum_m H_m(B) * (-i)^|m| * J_|m|(q*B)
            hx_m = (np.fft.fft(g1x * np.conj(m2x_in), axis=1) / nphi_b) * offset_phase_corr[None, :]
            hy_m = (np.fft.fft(g1y * np.conj(m2y_in), axis=1) / nphi_b) * offset_phase_corr[None, :]
            cross_x = 2.0 * np.real(2.0 * np.pi * np.sum(hx_m * bess_mat, axis=1))
            cross_y = 2.0 * np.real(2.0 * np.pi * np.sum(hy_m * bess_mat, axis=1))

            ix = float(np.sum(radial_b_weight * (diag_x + cross_x)))
            iy = float(np.sum(radial_b_weight * (diag_y + cross_y)))
            tot = max(ix + iy, 0.0)
            dsig = ix - iy
            return tot, dsig, float(dsig / max(tot, 1e-30))

        sig1, dsig1, a_ch1 = integrate_single(g1_0_x, g1_0_y)
        sig2, dsig2, a_ch2 = integrate_single(m2_x, m2_y)
        sig_incoh = sig1 + sig2
        dsig_incoh = dsig1 + dsig2
        a_incoh = float(dsig_incoh / max(sig_incoh, 1e-30))

        sig_eik, dsig_eik, a_eik = integrate_coherent(g1_0_x, g1_0_y, m2_x, m2_y)
        sig_nf, dsig_nf, a_nf = integrate_coherent(g1_0_x + dg1_off_x, g1_0_y + dg1_off_y, m2_x, m2_y)
        sig_gtmd, dsig_gtmd, a_gtmd = integrate_coherent(
            g1_0_x + dg1_off_x + dg1_ell_x,
            g1_0_y + dg1_off_y + dg1_ell_y,
            m2_x,
            m2_y,
        )

        # Isolated single-channel proton components for diagnostic decomposition
        sig1_nf_only, dsig1_nf_only, a1_nf_only = integrate_single(g1_0_x + dg1_off_x, g1_0_y + dg1_off_y)
        sig1_ell_only, dsig1_ell_only, a1_ell_only = integrate_single(g1_0_x + dg1_ell_x, g1_0_y + dg1_ell_y)

        # Separate order-of-magnitude soft-photon QED final-state recoil estimate on q_T
        # for rho0 -> pi+ pi- gamma_soft (omega < omega_max = 0.10 GeV; NOT added to spin-density A_intr)
        beta_pi = np.sqrt(1.0 - 4.0 * M_PI**2 / M_RHO**2)
        b_eff = float(b_rho_p) if A2 == 1 else 350.0
        log_col = np.log((1.0 + beta_pi) / (1.0 - beta_pi)) / beta_pi - 2.0
        omega_max = 0.10
        quad_kt2 = (ALPHA_EM / (4.0 * np.pi)) * (0.5 * omega_max**2) * log_col
        a_qed_recoil = float((b_eff**2) * (q**2) * quad_kt2 / (1.0 + b_eff * (q**2)))

        rows.append({
            "q_GeV": q,
            "sig1": sig1,
            "dsig1": dsig1,
            "sig2": sig2,
            "dsig2": dsig2,
            "frac_ch2_incoh": float(sig2 / max(sig_incoh, 1e-30)),
            "sig_2source_eikonal": sig_eik,
            "dsig_2source_eikonal": dsig_eik,
            "sig_with_nonforward": sig_nf,
            "dsig_with_nonforward": dsig_nf,
            "sig_with_exploratory_gtmd": sig_gtmd,
            "dsig_with_exploratory_gtmd": dsig_gtmd,
            "sig1_nonforward_only": sig1_nf_only,
            "dsig1_nonforward_only": dsig1_nf_only,
            "sig1_elliptic_only": sig1_ell_only,
            "dsig1_elliptic_only": dsig1_ell_only,
            "A_intr_ch1_linpol": a_ch1,
            "A_intr_ch2_linpol": a_ch2,
            "A_intr_incoh_sum": a_incoh,
            "A_intr_2source_eikonal": a_eik,
            "A_intr_ch1_nonforward_only": a1_nf_only,
            "A_intr_ch1_elliptic_only": a1_ell_only,
            "A_intr_with_nonforward": a_nf,
            "A_intr_with_exploratory_gtmd": a_gtmd,
            "A_recoil_soft_qed_est": a_qed_recoil,
        })

    return rows


def _interp_q_slice(rows: list[dict[str, float]], q_lo: float, q_hi: float) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Build an exact subgrid on [q_lo, q_hi] including both endpoints via linear interpolation."""
    q_all = np.array([r["q_GeV"] for r in rows], dtype=np.float64)
    if q_hi <= q_lo:
        raise ValueError(f"Expected q_hi > q_lo, got [{q_lo}, {q_hi}]")
    if q_lo < q_all[0] - 1e-12 or q_hi > q_all[-1] + 1e-12:
        raise ValueError(f"Window [{q_lo}, {q_hi}] lies outside tabulated q grid [{q_all[0]}, {q_all[-1]}]")

    interior = q_all[(q_all > q_lo + 1e-12) & (q_all < q_hi - 1e-12)]
    q_sub = np.concatenate([[float(q_lo)], interior, [float(q_hi)]])
    if len(q_sub) < 2:
        raise ValueError(f"Fewer than 2 integration nodes in [{q_lo}, {q_hi}]")

    keys = [k for k in rows[0] if k != "q_GeV"]
    interp_cols = {k: np.interp(q_sub, q_all, np.array([r[k] for r in rows], dtype=np.float64)) for k in keys}
    return q_sub, interp_cols


def integrate_q_range(rows: list[dict[str, float]], q_lo: float, q_hi: float) -> dict[str, float]:
    """
    Integrate each numerator and its matching cross-section denominator separately
    over q in [q_lo, q_hi] with exact endpoint inclusion.
    """
    q_sub, cols = _interp_q_slice(rows, q_lo, q_hi)

    def int_q(arr: np.ndarray) -> float:
        return float(compat_trapezoid(q_sub * arr, q_sub))

    i_sig1 = int_q(cols["sig1"])
    i_dsig1 = int_q(cols["dsig1"])
    i_sig2 = int_q(cols["sig2"])
    i_dsig2 = int_q(cols["dsig2"])
    i_sig_eik = int_q(cols["sig_2source_eikonal"])
    i_dsig_eik = int_q(cols["dsig_2source_eikonal"])
    i_sig_nf = int_q(cols["sig_with_nonforward"])
    i_dsig_nf = int_q(cols["dsig_with_nonforward"])
    i_sig_gtmd = int_q(cols["sig_with_exploratory_gtmd"])
    i_dsig_gtmd = int_q(cols["dsig_with_exploratory_gtmd"])
    i_sig1_nf = int_q(cols["sig1_nonforward_only"])
    i_dsig1_nf = int_q(cols["dsig1_nonforward_only"])
    i_sig1_ell = int_q(cols["sig1_elliptic_only"])
    i_dsig1_ell = int_q(cols["dsig1_elliptic_only"])
    i_qed = int_q(cols["sig_2source_eikonal"] * cols["A_recoil_soft_qed_est"])

    return {
        "q_lo_GeV": float(q_lo),
        "q_hi_GeV": float(q_hi),
        "frac_ch2_incoh": float(i_sig2 / max(i_sig1 + i_sig2, 1e-30)),
        "A_intr_ch1_linpol": float(i_dsig1 / max(i_sig1, 1e-30)),
        "A_intr_ch2_linpol": float(i_dsig2 / max(i_sig2, 1e-30)),
        "A_intr_incoh_sum": float((i_dsig1 + i_dsig2) / max(i_sig1 + i_sig2, 1e-30)),
        "A_intr_2source_eikonal": float(i_dsig_eik / max(i_sig_eik, 1e-30)),
        "A_intr_ch1_nonforward_only": float(i_dsig1_nf / max(i_sig1_nf, 1e-30)),
        "A_intr_ch1_elliptic_only": float(i_dsig1_ell / max(i_sig1_ell, 1e-30)),
        "A_intr_with_nonforward": float(i_dsig_nf / max(i_sig_nf, 1e-30)),
        "A_intr_with_exploratory_gtmd": float(i_dsig_gtmd / max(i_sig_gtmd, 1e-30)),
        "A_recoil_soft_qed_est": float(i_qed / max(i_sig_eik, 1e-30)),
    }


def average_over_rapidity(
    by_y: dict[str, list[dict[str, float]]],
    y_nodes: np.ndarray,
) -> list[dict[str, float]]:
    """
    Integrate numerator and denominator cross sections over rapidity y_nodes via
    trapezoidal rule at each q node, returning properly ratioed rapidity-integrated rows.
    """
    ordered_keys = [f"ylab_{yv:+.1f}" for yv in y_nodes]
    n_q = len(by_y[ordered_keys[0]])
    rate_keys = [
        "sig1",
        "dsig1",
        "sig2",
        "dsig2",
        "sig_2source_eikonal",
        "dsig_2source_eikonal",
        "sig_with_nonforward",
        "dsig_with_nonforward",
        "sig_with_exploratory_gtmd",
        "dsig_with_exploratory_gtmd",
        "sig1_nonforward_only",
        "dsig1_nonforward_only",
        "sig1_elliptic_only",
        "dsig1_elliptic_only",
    ]
    dy_span = max(float(y_nodes[-1] - y_nodes[0]), 1e-30)
    avg_rows: list[dict[str, float]] = []
    for iq in range(n_q):
        q = by_y[ordered_keys[0]][iq]["q_GeV"]
        row: dict[str, float] = {"q_GeV": q}
        for rk in rate_keys:
            y_vals = np.array([by_y[yk][iq][rk] for yk in ordered_keys], dtype=np.float64)
            row[rk] = float(compat_trapezoid(y_vals, y_nodes) / dy_span)

        qed_vals = np.array(
            [by_y[yk][iq]["sig_2source_eikonal"] * by_y[yk][iq]["A_recoil_soft_qed_est"] for yk in ordered_keys],
            dtype=np.float64,
        )
        qed_num = float(compat_trapezoid(qed_vals, y_nodes) / dy_span)

        row["frac_ch2_incoh"] = float(row["sig2"] / max(row["sig1"] + row["sig2"], 1e-30))
        row["A_intr_ch1_linpol"] = float(row["dsig1"] / max(row["sig1"], 1e-30))
        row["A_intr_ch2_linpol"] = float(row["dsig2"] / max(row["sig2"], 1e-30))
        row["A_intr_incoh_sum"] = float((row["dsig1"] + row["dsig2"]) / max(row["sig1"] + row["sig2"], 1e-30))
        row["A_intr_2source_eikonal"] = float(row["dsig_2source_eikonal"] / max(row["sig_2source_eikonal"], 1e-30))
        row["A_intr_ch1_nonforward_only"] = float(row["dsig1_nonforward_only"] / max(row["sig1_nonforward_only"], 1e-30))
        row["A_intr_ch1_elliptic_only"] = float(row["dsig1_elliptic_only"] / max(row["sig1_elliptic_only"], 1e-30))
        row["A_intr_with_nonforward"] = float(row["dsig_with_nonforward"] / max(row["sig_with_nonforward"], 1e-30))
        row["A_intr_with_exploratory_gtmd"] = float(
            row["dsig_with_exploratory_gtmd"] / max(row["sig_with_exploratory_gtmd"], 1e-30)
        )
        row["A_recoil_soft_qed_est"] = float(qed_num / max(row["sig_2source_eikonal"], 1e-30))
        avg_rows.append(row)
    return avg_rows


def run_theory_predictions(output_path: Path | None = None, verbose: bool = True) -> dict[str, Any]:
    """
    Run ALICE Pb+Pb (5.02 TeV, |y|<0.8) and ZEUS HERA gamma+p benchmarks, plus
    converged p+Pb (8.16 TeV, |y_lab|<=2.4) predictions and genuine slope/model
    variation scans.
    """
    # 1. ALICE Pb+Pb 5.02 TeV qualitative benchmark over |y| <= 0.8, 0.001 <= q <= 0.100 GeV
    q_aa = np.array([0.001, 0.005, 0.012, 0.020, 0.030, 0.040, 0.050, 0.060, 0.070, 0.080, 0.090, 0.100])
    y_alice = np.array([0.0, 0.4, 0.8])  # symmetric in +-y for Pb+Pb
    pbpb_0n0n_by_y: dict[str, list[dict[str, float]]] = {}
    pbpb_xnxn_by_y: dict[str, list[dict[str, float]]] = {}
    for yv in y_alice:
        r0 = evaluate_collision_system("PbPb_0n0n", 82, 208, 82, 208, 5020.0, float(yv), q_aa, "0n0n")
        rx = evaluate_collision_system("PbPb_XnXn", 82, 208, 82, 208, 5020.0, float(yv), q_aa, "XnXn")
        pbpb_0n0n_by_y[f"ylab_{yv:+.1f}"] = r0
        pbpb_xnxn_by_y[f"ylab_{yv:+.1f}"] = rx
        if yv > 0.0:
            pbpb_0n0n_by_y[f"ylab_{-yv:+.1f}"] = r0
            pbpb_xnxn_by_y[f"ylab_{-yv:+.1f}"] = rx

    y_alice_full = np.array([-0.8, -0.4, 0.0, 0.4, 0.8])
    pbpb_0n0n_avg = average_over_rapidity(pbpb_0n0n_by_y, y_alice_full)
    pbpb_xnxn_avg = average_over_rapidity(pbpb_xnxn_by_y, y_alice_full)
    int_pbpb_0n0n = integrate_q_range(pbpb_0n0n_avg, 0.001, 0.100)
    int_pbpb_xnxn = integrate_q_range(pbpb_xnxn_avg, 0.001, 0.100)

    # 2. Dedicated ZEUS HERA gamma + p -> rho0 + p SDME benchmark (<W>=71.7 GeV, |t|<0.50 GeV^2)
    zeus_bench = evaluate_zeus_hera_sdme_benchmark(w_gp_gev=71.7, t_max_gev2=0.50, b_rho_p=DEFAULT_B_RHO_P)

    # 3. Main p+Pb 8.16 TeV calculation across 9 rapidity nodes in [-2.4, +2.4] with exact window endpoints
    q_ppb = np.array([
        0.001, 0.005, 0.015, 0.025, 0.035, 0.045, 0.060, 0.080, 0.100, 0.120,
        0.140, 0.150, 0.180, 0.220, 0.260, 0.300, 0.350, 0.400, 0.450, 0.500,
        0.550, 0.620, 0.700, 0.800,
    ])
    y_ppb_nodes = np.array([-2.4, -1.8, -1.2, -0.6, 0.0, 0.6, 1.2, 1.8, 2.4])
    ppb_by_y: dict[str, list[dict[str, float]]] = {}
    for y_lab in y_ppb_nodes:
        y_cm = float(y_lab) - 0.465
        ppb_by_y[f"ylab_{y_lab:+.1f}"] = evaluate_collision_system(
            "LHC_pPb", 82, 208, 1, 1, 8160.0, y_cm, q_ppb, b_rho_p=DEFAULT_B_RHO_P
        )

    avg_rows = average_over_rapidity(ppb_by_y, y_ppb_nodes)
    int_ppb_full = integrate_q_range(avg_rows, 0.001, 0.800)
    int_ppb_bulk = integrate_q_range(avg_rows, 0.150, 0.550)
    int_ppb_ctrl14 = integrate_q_range(avg_rows, 0.001, 0.140)
    int_ppb_low60 = integrate_q_range(avg_rows, 0.001, 0.060)

    # 4. Genuine proton-slope parameter scan (b_rho_p = 9.2 GeV^-2 CMS-2019 linear vs 11.9 GeV^-2 ZEUS +1sigma)
    # evaluated across [-1.8, 0.0, +1.8] to build reproducible model envelopes without ad-hoc multipliers
    y_scan_nodes = np.array([-1.8, 0.0, 1.8])
    slope_variations: dict[str, Any] = {}
    for b_label, b_val in [("b_9.2_CMS2019_linear", 9.2), ("b_11.9_ZEUS_plus1sigma", 11.9)]:
        by_y_var: dict[str, list[dict[str, float]]] = {}
        for y_lab in y_scan_nodes:
            by_y_var[f"ylab_{y_lab:+.1f}"] = evaluate_collision_system(
                "LHC_pPb_var", 82, 208, 1, 1, 8160.0, float(y_lab) - 0.465, q_ppb, b_rho_p=b_val
            )
        avg_var = average_over_rapidity(by_y_var, y_scan_nodes)
        slope_variations[b_label] = {
            "b_rho_p_GeV_inv2": b_val,
            "bulk_0.15_to_0.55GeV": integrate_q_range(avg_var, 0.150, 0.550),
            "low_pT_lt_60MeV": integrate_q_range(avg_var, 0.001, 0.060),
            "differential_rap_avg": [
                {
                    "q_GeV": r["q_GeV"],
                    "A_intr_2source_eikonal": r["A_intr_2source_eikonal"],
                    "A_intr_with_nonforward": r["A_intr_with_nonforward"],
                    "A_intr_with_exploratory_gtmd": r["A_intr_with_exploratory_gtmd"],
                }
                for r in avg_var
            ],
        }

    res: dict[str, Any] = {
        "meta": {
            "observable": "A_intr = (sigma_parallel - sigma_perp) / (sigma_parallel + sigma_perp) in rho0 rest frame",
            "nominal_b_rho_p_GeV_inv2": DEFAULT_B_RHO_P,
            "exploratory_kappa_elliptic": 1.0 / 9.0,
            "rapidity_nodes_pPb": [float(y) for y in y_ppb_nodes],
            "use_transverse_mass_in_x": True,
        },
        "published_benchmarks": {
            "ALICE_PbPb_5.02TeV_0n0n_y_lt_0.8_pT_lt_100MeV": {
                "calc_A_intr_2source_eikonal": int_pbpb_0n0n["A_intr_2source_eikonal"],
                "published_val": 0.028,
                "published_stat": 0.011,
                "published_syst": 0.003,
            },
            "ALICE_PbPb_5.02TeV_XnXn_y_lt_0.8_pT_lt_100MeV": {
                "calc_A_intr_2source_eikonal": int_pbpb_xnxn["A_intr_2source_eikonal"],
                "published_val": 0.250,
                "published_stat": 0.060,
                "published_syst": 0.030,
            },
            "ZEUS_HERA_gammap_W71.7_t_lt_0.5GeV2": zeus_bench,
        },
        "pPb_8.16TeV_integrated_0.001_to_0.80GeV": int_ppb_full,
        "pPb_8.16TeV_bulk_0.15_to_0.55GeV": int_ppb_bulk,
        "pPb_8.16TeV_control_0.001_to_0.14GeV": int_ppb_ctrl14,
        "pPb_8.16TeV_low_pT_0.001_to_0.06GeV": int_ppb_low60,
        "pPb_8.16TeV_differential_rap_avg": avg_rows,
        "pPb_8.16TeV_by_rapidity": ppb_by_y,
        "pPb_8.16TeV_slope_variations": slope_variations,
    }

    payload = json.dumps(res, indent=2, allow_nan=False)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload, encoding="utf-8")

    if verbose:
        print("=== QUALITATIVE & DEDICATED EXTERNAL BENCHMARKS (INTRINSIC POLARIZATION) ===")
        print(
            f"  ALICE Pb+Pb 5.02 TeV 0n0n (|y|<0.8, q<0.10 GeV): A_intr = {int_pbpb_0n0n['A_intr_2source_eikonal']:+.4f}"
            "  [ALICE PLB 858 (2024) 139017: +0.028 +- 0.011 (stat) +- 0.003 (syst)]"
        )
        print(
            f"  ALICE Pb+Pb 5.02 TeV XnXn (|y|<0.8, q<0.10 GeV): A_intr = {int_pbpb_xnxn['A_intr_2source_eikonal']:+.4f}"
            "  [ALICE PLB 858 (2024) 139017: +0.250 +- 0.060 (stat) +- 0.030 (syst)]"
        )
        print(
            f"  ZEUS  HERA  gamma+p  71.7 GeV (|t|<0.50 GeV^2): -2*r04_1-1 = {zeus_bench['minus_2_r04_1m1_nonforward_dipole']:+.4f}"
            "  [ZEUS EPJC 2 (1998) 247: +0.020 +- 0.020 (stat) +- 0.020 (syst)]"
        )
        print("\n=== p+Pb 8.16 TeV INTRINSIC SPIN-DENSITY PREDICTIONS (|y_lab| <= 2.4) ===")
        for label, block in [
            ("Low-q [0.001, 0.060] GeV", int_ppb_low60),
            ("Control [0.001, 0.140] GeV", int_ppb_ctrl14),
            ("Bulk [0.150, 0.550] GeV", int_ppb_bulk),
            ("Full [0.001, 0.800] GeV", int_ppb_full),
        ]:
            print(
                f"  {label:28s}: f(gpPb)={100*block['frac_ch2_incoh']:5.2f}% | "
                f"eikonal={block['A_intr_2source_eikonal']:+.4f} | "
                f"+nonfwd={block['A_intr_with_nonforward']:+.4f} | "
                f"+expl_GTMD={block['A_intr_with_exploratory_gtmd']:+.4f}"
            )

    return res


if __name__ == "__main__":
    run_theory_predictions()
