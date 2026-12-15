"""
Coordinate-space joint (vec(B), vec(q_T)) theoretical calculation of physical
cos(2*DeltaPhi) modulations in exclusive vector-meson photoproduction:
  - Published benchmarks:
      * ALICE Pb+Pb at sqrt(s_NN) = 5.02 TeV (0n0n & XnXn),
        Phys. Lett. B 858 (2024) 139017 [arXiv:2405.14525]
      * STAR p+Au at sqrt(s_NN) = 200 GeV,
        Sci. Adv. 9 (2023) eabq3903 [arXiv:2204.01625]
      * ZEUS HERA gamma + p -> rho0 + p spin-density matrix element r^{04}_{1-1},
        Eur. Phys. J. C 14 (2000) 213 [hep-ex/9910038]
  - Predictions for LHC p+Pb -> p + rho0(-> pi+ pi-) + Pb at sqrt(s_NN) = 8.16 TeV.

Uses exact analytical + 1D Hankel Weizsacker-Williams quasi-real electric fields
E_S(x_gamma, r) (splitting F_em(Q^2) = 1 + [F_em(Q^2) - 1] so the long-range
point-charge tail omega_min * K_1(omega_min * r) is exact as r -> infinity with
zero Fourier aliasing) and compact coordinate-space integration over the target
nucleon/nuclear thickness profiles.

Evaluates five distinct physical mechanisms in pPb (full phase space, prior to
single-track fiducial cuts):
  1. Single-source linearly polarized quasi-real photon (vec(E) || vec(k_T))
     coupled with optical-Glauber hadronic non-interaction survival P_nohad(B):
       (1a) Dominant channel: gamma_Pb + p -> rho0 + p
       (1b) Subdominant channel: gamma_p + Pb -> rho0 + Pb
  2. Residual asymmetric two-source quantum interference 2*Re(M_1 * M_2^*)
     including the double-slit propagator phase exp(-i * vec(q_T) . vec(B))
  3. Non-forward quark-dipole double-helicity-flip amplitude (SCHC violation,
     r^{04}_{1-1}(t), retaining exp[i*(z - 1/2)*vec(Delta_T).vec(r_T)] as in
     Xing, Zhang, Zhou, Zha, JHEP 10 (2020) 064 [arXiv:2006.05490])
  4. Elliptic gluon Wigner / GTMD distribution in the proton target
     (1/N_c^2 color-domain CGC model, Hagiwara, Hatta, Pasechnik, Tasevsky,
     Teryaev, Phys. Rev. D 96 (2017) 034009 [arXiv:1706.01765];
     Hatta, Xiao, Yuan, Phys. Rev. D 95 (2017) 114026 [arXiv:1703.02085])
  5. Final-state soft QED photon radiation recoil in rho0 -> pi+ pi- gamma_soft
     (Hatta, Xiao, Yuan, Zhou, Phys. Rev. Lett. 126 (2021) 142001 [arXiv:2010.10774])
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import j0, j1, jv, k0, k1

HBARC = 0.1973269804  # GeV * fm
ALPHA_EM = 1.0 / 137.035999
M_RHO = 0.770         # GeV
M_P = 0.938272        # GeV
M_PI = 0.139570       # GeV


def form_factor_nucleus(Q2: np.ndarray, A_num: int) -> np.ndarray:
    """STARlight-type Woods-Saxon / Helm nuclear charge form factor for mass number A."""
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
    """Standard proton electromagnetic dipole form factor G_E(Q^2) = (1 + Q^2 / 0.71 GeV^2)^-2."""
    return 1.0 / (1.0 + Q2 / 0.71) ** 2


def build_electric_field_interpolator(Z_ion: int, A_ion: int, x_gamma: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Build exact radial quasi-real electric-field profile E(r) [GeV] vs. r [GeV^-1].

    In momentum space, F(k) = (Z*sqrt(alpha_em)/pi) * k * F_em(k^2 + w^2) / (k^2 + w^2),
    so in coordinate space vec(E)(vec(r)) = r_hat * E(r) with:
      E(r) = (Z*sqrt(alpha_em)/(2*pi^2)) * [
          w * K_1(w * r)
          + int_0^inf dk k^2 * (F_em(k^2 + w^2) - 1) / (k^2 + w^2) * J_1(k * r)
      ].
    """
    w = max(x_gamma * M_P, 1e-9)  # GeV
    pref = Z_ion * np.sqrt(ALPHA_EM) / (2.0 * np.pi**2)

    r_fm_grid = np.concatenate([
        np.linspace(0.02, 25.0, 500),
        np.geomspace(25.2, 20000.0, 400),
    ])
    r_gev_grid = r_fm_grid / HBARC

    wr = w * r_gev_grid
    E_pt = pref * w * k1(wr)

    k_max = 1.5 if A_ion > 1 else 6.0
    k_grid = np.linspace(1e-5, k_max, 1200)
    Q2 = k_grid**2 + w**2
    F_em = form_factor_nucleus(Q2, A_ion) if A_ion > 1 else form_factor_proton(Q2)
    integrand_k = (k_grid**2) * (F_em - 1.0) / Q2

    E_corr = np.zeros_like(r_gev_grid)
    short_mask = r_fm_grid < 60.0
    r_short = r_gev_grid[short_mask]
    j1_mat = j1(r_short[:, None] * k_grid[None, :])
    E_corr[short_mask] = pref * np.trapezoid(j1_mat * integrand_k[None, :], k_grid, axis=1)

    E_tot = np.maximum(E_pt + E_corr, 0.0)
    r_all = np.concatenate([[0.0], r_gev_grid])
    E_all = np.concatenate([[0.0], E_tot])
    return r_all, E_all


def woods_saxon_thickness(b_fm: np.ndarray, A_num: int = 208) -> np.ndarray:
    """Normalized nuclear optical thickness T_A(b) [fm^-2], satisfying int d^2b T_A(b) = 1."""
    R_ws = 6.68 if A_num == 208 else 6.45
    d_ws = 0.546 if A_num == 208 else 0.535
    z_grid = np.linspace(-18.0, 18.0, 500)
    r = np.sqrt(b_fm[:, None] ** 2 + z_grid[None, :] ** 2)
    arg = np.clip((r - R_ws) / d_ws, -50.0, 80.0)
    T_un = np.trapezoid(1.0 / (1.0 + np.exp(arg)), z_grid, axis=1)

    b_n = np.linspace(0.0, 18.0, 700)
    r_n = np.sqrt(b_n[:, None] ** 2 + z_grid[None, :] ** 2)
    arg_n = np.clip((r_n - R_ws) / d_ws, -50.0, 80.0)
    T_n = np.trapezoid(1.0 / (1.0 + np.exp(arg_n)), z_grid, axis=1)
    norm = 2.0 * np.pi * np.trapezoid(b_n * T_n, b_n)
    return T_un / norm


def build_target_dipole_profile(
    xg: float,
    A_target: int = 1,
    b_rho_p: float = 11.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """
    Build coordinate-space dipole scattering amplitude profile A0_tilde(u)
    (such that A_0(Delta) = int d^2u exp(-i*Delta.u) A0_tilde(u)), plus for a proton
    target (A_target == 1) the momentum-space off-forward double-helicity-flip
    amplitude A2_off(Delta) and CGC elliptic-gluon GTMD amplitude A2_ell(Delta).

    Default b_rho_p = 11.0 GeV^-2 reproduces dsigma/dt(gamma p -> rho0 p) ~ exp(-11.0 |t|),
    calibrated to published ZEUS HERA measurements (10.9 +- 0.3 GeV^-2, Eur. Phys. J. C 14
    (2000) 213) and published CMS 5.02 TeV pPb data (11.0 +- 0.5 GeV^-2, Eur. Phys. J. C 79
    (2019) 702 [arXiv:1902.01339]).
    """
    m_q = 0.14
    e_eff = 1.0 / np.sqrt(2.0)
    e_em = np.sqrt(4.0 * np.pi * ALPHA_EM)
    N_c = 3.0
    beta_wf = 4.47
    R_perp2 = 21.9

    x0 = 3.0e-4
    lam = 0.29
    Qs2_0 = (x0 / max(xg, 1e-7)) ** lam

    r_grid = np.linspace(0.03, 16.0, 200)
    z_grid = np.linspace(0.01, 0.99, 100)
    R, Z = np.meshgrid(r_grid, z_grid, indexing="ij")

    Phi = beta_wf * Z * (1.0 - Z) * np.exp(-(R**2) / (2.0 * R_perp2))
    dPhi_dr = -(R / R_perp2) * Phi
    K0_val = k0(m_q * R)
    dK0_dr = -m_q * k1(m_q * R)

    pref = (e_em * e_eff * N_c) / np.pi
    overlap_0 = pref * ((Z**2 + (1.0 - Z) ** 2) * dPhi_dr * dK0_dr + (m_q**2) * Phi * K0_val)
    overlap_2_kernel = pref * (2.0 * Z * (1.0 - Z) * dPhi_dr * dK0_dr)

    B_amp = 0.5 * b_rho_p  # Amplitude slope B_amp = b_rho_p / 2 so |A_0(Delta)|^2 ~ exp(-b_rho_p * Delta^2)

    if A_target == 1:
        u_fm = np.linspace(0.005, 3.5, 140)
        u_gev = u_fm / HBARC
        B_ipsat = 4.0  # GeV^-2 (standard IPsat forward normalization fitted to HERA sigma_tot = 11.2 ub)
        N_nuc = 1.0 - np.exp(-0.25 * (r_grid**2) * Qs2_0)
        wf_0_r = np.trapezoid(overlap_0, z_grid, axis=1)
        amp_forward = 2.0 * np.pi * B_ipsat * np.trapezoid(0.5 * r_grid * N_nuc * wf_0_r, r_grid)
        A0_tilde_u = (amp_forward / (2.0 * np.pi * B_amp)) * np.exp(-(u_gev**2) / (2.0 * B_amp))

        delta_tab = np.linspace(0.0, 1.5, 151)
        A0_tab = amp_forward * np.exp(-0.5 * B_amp * (delta_tab**2))
        A2_off_tab = np.zeros_like(delta_tab)
        A2_ell_tab = np.zeros_like(delta_tab)

        phi_rb = np.linspace(0.0, np.pi, 36)
        B_r = r_grid[:, None, None]
        B_b = u_gev[None, :, None]
        C_phi = np.cos(phi_rb)[None, None, :]
        C_2phi = np.cos(2.0 * phi_rb)[None, None, :]
        bp2 = B_b**2 + 0.25 * B_r**2 + B_b * B_r * C_phi
        bm2 = B_b**2 + 0.25 * B_r**2 - B_b * B_r * C_phi
        prof_end = 0.5 * (np.exp(-bp2 / (2.0 * B_amp)) + np.exp(-bm2 / (2.0 * B_amp)))
        N_full = 1.0 - np.exp(-0.25 * (B_r**2) * Qs2_0 * prof_end)
        # Color-singlet 1/N_c^2 = 1/9 suppression of elliptic gluon Wigner distribution
        # (Hagiwara et al., Phys. Rev. D 96 (2017) 034009, Eq. 24)
        N_2_rb = (1.0 / (N_c**2)) * (B_ipsat / B_amp) * np.trapezoid(N_full * C_2phi, phi_rb, axis=2) / np.pi

        for idx, dv in enumerate(delta_tab):
            u_arg = np.abs(Z - 0.5) * dv * R
            j2_ur = jv(2, u_arg)
            j0_ur = j0(u_arg)
            int_off = (
                0.5
                * R
                * (2.0 * np.pi * B_ipsat * N_nuc[:, None] * np.exp(-0.5 * B_amp * dv**2))
                * j2_ur
                * overlap_2_kernel
            )
            A2_off_tab[idx] = np.trapezoid(np.trapezoid(int_off, z_grid, axis=1), r_grid)

            N2_r = -2.0 * np.pi * np.trapezoid(u_gev[None, :] * N_2_rb * jv(2, dv * u_gev)[None, :], u_gev, axis=1)
            int_ell = 0.5 * R * (-N2_r[:, None]) * j0_ur * overlap_2_kernel
            A2_ell_tab[idx] = np.trapezoid(np.trapezoid(int_ell, z_grid, axis=1), r_grid)

        return u_gev, A0_tilde_u, delta_tab, A0_tab, A2_off_tab, A2_ell_tab

    u_fm = np.linspace(0.02, 14.0, 160)
    u_gev = u_fm / HBARC
    T_A_fm2 = woods_saxon_thickness(u_fm, A_num=A_target)
    T_A_gev2 = T_A_fm2 * (HBARC**2)
    B_ipsat = 4.0
    N_nuc = 1.0 - np.exp(-0.25 * (r_grid**2) * Qs2_0)
    wf_0_r = np.trapezoid(overlap_0, z_grid, axis=1)
    N_A_ur = 1.0 - np.exp(-2.0 * np.pi * B_ipsat * A_target * T_A_gev2[:, None] * N_nuc[None, :])
    A0_tilde_u = np.trapezoid(0.5 * r_grid[None, :] * N_A_ur * wf_0_r[None, :], r_grid, axis=1)
    return u_gev, A0_tilde_u, None, None, None, None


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
) -> list[dict[str, float]]:
    """
    Coordinate-space evaluation of vector-meson production amplitudes M_1(vec(B), vec(q))
    [ion 1 = photon emitter, ion 2 = Pomeron target] and M_2(vec(B), vec(q))
    [ion 2 = photon emitter, ion 1 = Pomeron target], with ion 1 at vec(0) and ion 2 at vec(B).
    """
    del system_name  # retained for descriptive call signature
    x_gam_1 = (M_RHO / sqrt_snn) * np.exp(-Y_cm)
    x_g_2 = (M_RHO / sqrt_snn) * np.exp(-Y_cm)

    x_gam_2 = (M_RHO / sqrt_snn) * np.exp(+Y_cm)
    x_g_1 = (M_RHO / sqrt_snn) * np.exp(+Y_cm)

    r1_tab, E1_tab = build_electric_field_interpolator(Z1, A1, x_gam_1)
    r2_tab, E2_tab = build_electric_field_interpolator(Z2, A2, x_gam_2)

    u2_gev, A2_tilde, d_tab, Ap0_tab, Ap2_off_tab, Ap2_ell_tab = build_target_dipole_profile(x_g_2, A_target=A2)
    u1_gev, A1_tilde, _, _, _, _ = build_target_dipole_profile(x_g_1, A_target=A1)

    B_fm = np.concatenate([
        np.linspace(4.0, 60.0, 180),
        np.geomspace(60.5, 4000.0, 220),
    ])
    B_gev = B_fm / HBARC
    dB_gev = np.gradient(B_gev)

    sigma_nn_fm2 = 7.2 if sqrt_snn > 1000.0 else 4.2
    if A1 > 1 and A2 == 1:
        T_ov = A1 * woods_saxon_thickness(B_fm, A_num=A1)
        P_nohad = np.exp(-sigma_nn_fm2 * T_ov)
    elif A1 > 1 and A2 > 1:
        R_min = 2.0 * (6.68 if A1 == 208 else 6.45)
        P_nohad = 1.0 / (1.0 + np.exp(-(B_fm - R_min) / 0.55))
    else:
        P_nohad = np.ones_like(B_fm)

    if b_tag_mode == "XnXn" and A1 > 1 and A2 > 1:
        P1n = 5.45e-5 * (Z1**3) * (A1 - Z1) / ((A1 ** (2.0 / 3.0)) * (B_fm**2))
        P_xn = 1.0 - np.exp(-P1n)
        P_weight = P_nohad * (P_xn**2)
    elif b_tag_mode == "0n0n" and A1 > 1 and A2 > 1:
        P1n = 5.45e-5 * (Z1**3) * (A1 - Z1) / ((A1 ** (2.0 / 3.0)) * (B_fm**2))
        P_0n = np.exp(-P1n)
        P_weight = P_nohad * (P_0n**2)
    else:
        P_weight = P_nohad

    nphi_B = 72
    phi_B = np.linspace(0.0, 2.0 * np.pi, nphi_B, endpoint=False)
    dphi_B = 2.0 * np.pi / nphi_B
    Bx = B_gev[:, None] * np.cos(phi_B)[None, :]
    B_measure = (B_gev * dB_gev * P_weight)[:, None] * np.full((1, nphi_B), dphi_B)

    def precompute_local_integrand(
        u_grid: np.ndarray,
        A_tilde_grid: np.ndarray,
        r_E_tab: np.ndarray,
        E_tab: np.ndarray,
        sign_B: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        nu_sub = 56
        nphi_u = 36
        u_sub = np.linspace(u_grid[0], u_grid[-1], nu_sub)
        du_sub = u_sub[1] - u_sub[0]
        A_sub = np.interp(u_sub, u_grid, A_tilde_grid)
        phi_u = np.linspace(0.0, 2.0 * np.pi, nphi_u, endpoint=False)
        dphi_u = 2.0 * np.pi / nphi_u

        uc = u_sub[:, None] * np.cos(phi_u)[None, :]
        us = u_sub[:, None] * np.sin(phi_u)[None, :]

        Rx = sign_B * B_gev[:, None, None] + uc[None, :, :]
        Ry = np.broadcast_to(us[None, :, :], Rx.shape)
        R_mag = np.hypot(Rx, Ry)
        R_safe = np.maximum(R_mag, 1e-15)
        E_mag = np.interp(R_mag, r_E_tab, E_tab)

        meas = (u_sub * du_sub * A_sub)[None, :, None] * dphi_u
        W_par = meas * E_mag * (Rx / R_safe)
        W_perp = meas * E_mag * (Ry / R_safe)
        return u_sub, phi_u, W_par, W_perp

    u2_sub, phi_u2, W1_par, W1_perp = precompute_local_integrand(u2_gev, A2_tilde, r1_tab, E1_tab, sign_B=+1.0)
    u1_sub, phi_u1, W2_par, W2_perp = precompute_local_integrand(u1_gev, A1_tilde, r2_tab, E2_tab, sign_B=-1.0)

    c_phiB = np.cos(phi_B)
    s_phiB = np.sin(phi_B)

    rows: list[dict[str, float]] = []
    for q in q_grid:
        ang_2 = phi_u2[None, :] + phi_B[:, None]
        phase_u2 = np.exp(-1j * q * u2_sub[None, :, None] * np.cos(ang_2)[:, None, :])
        M1_par = np.einsum("bup,fup->bf", W1_par, phase_u2)
        M1_perp = np.einsum("bup,fup->bf", W1_perp, phase_u2)
        phase_qB = np.exp(-1j * q * Bx)
        M1x = phase_qB * (M1_par * c_phiB[None, :] - M1_perp * s_phiB[None, :])
        M1y = phase_qB * (M1_par * s_phiB[None, :] + M1_perp * c_phiB[None, :])

        ang_1 = phi_u1[None, :] + phi_B[:, None]
        phase_u1 = np.exp(-1j * q * u1_sub[None, :, None] * np.cos(ang_1)[:, None, :])
        M2_par = np.einsum("bup,fup->bf", W2_par, phase_u1)
        M2_perp = np.einsum("bup,fup->bf", W2_perp, phase_u1)
        M2x = M2_par * c_phiB[None, :] - M2_perp * s_phiB[None, :]
        M2y = M2_par * s_phiB[None, :] + M2_perp * c_phiB[None, :]

        def obs(Mx: np.ndarray, My: np.ndarray) -> tuple[float, float]:
            ix = np.sum(B_measure * (np.abs(Mx) ** 2))
            iy = np.sum(B_measure * (np.abs(My) ** 2))
            tot = ix + iy
            return float(tot), float((ix - iy) / max(tot, 1e-30))

        sig1, A1_val = obs(M1x, M1y)
        sig2, A2_val = obs(M2x, M2y)
        sig_incoh = sig1 + sig2
        A_incoh = (sig1 * A1_val + sig2 * A2_val) / max(sig_incoh, 1e-30)
        sig_coh, A_coh = obs(M1x + M2x, M1y + M2y)

        if A2 == 1 and d_tab is not None and Ap0_tab is not None and Ap2_off_tab is not None and Ap2_ell_tab is not None:
            a0_q = float(np.interp(q, d_tab, Ap0_tab))
            a2_off_q = float(np.interp(q, d_tab, Ap2_off_tab))
            a2_ell_q = float(np.interp(q, d_tab, Ap2_ell_tab))
            ratio_off = a2_off_q / max(a0_q, 1e-30)
            ratio_ell = a2_ell_q / max(a0_q, 1e-30)
            damp = (q**2) / (q**2 + 0.030**2)
            dM_off_x = +damp * ratio_off * M1x
            dM_off_y = -damp * ratio_off * M1y
            dM_ell_x = +damp * ratio_ell * M1x
            dM_ell_y = -damp * ratio_ell * M1y

            A_pure_off = 2.0 * a0_q * a2_off_q / max(a0_q**2 + a2_off_q**2, 1e-30)
            A_pure_ell = 2.0 * a0_q * a2_ell_q / max(a0_q**2 + a2_ell_q**2, 1e-30)
            sig_full, A_full_qcd = obs(
                M1x + M2x + dM_off_x + dM_ell_x,
                M1y + M2y + dM_off_y + dM_ell_y,
            )
        else:
            A_pure_off = 0.0
            A_pure_ell = 0.0
            sig_full, A_full_qcd = sig_coh, A_coh
        del sig_full

        beta_pi = np.sqrt(1.0 - 4.0 * M_PI**2 / M_RHO**2)
        b_eff = 11.0 if A2 == 1 else 350.0
        log_col = np.log((1.0 + beta_pi) / (1.0 - beta_pi)) / beta_pi - 2.0
        omega_max = 0.12
        quad_kt2 = (ALPHA_EM / (4.0 * np.pi)) * (0.5 * omega_max**2) * log_col
        A_qed = float((b_eff**2) * (q**2) * quad_kt2 / (1.0 + b_eff * (q**2)))

        rows.append({
            "q_GeV": float(q),
            "sig1": sig1,
            "sig2": sig2,
            "frac_ch2": float(sig2 / max(sig1 + sig2, 1e-30)),
            "sig_coh": sig_coh,
            "A_ch1_linpol": A1_val,
            "A_ch2_linpol": A2_val,
            "A_incoh_1plus2": float(A_incoh),
            "A_2source_coh": A_coh,
            "A_off_fwd_flip": float(A_pure_off),
            "A_elliptic_gluon": float(A_pure_ell),
            "A_QED_FSR": A_qed,
            "A_total_phys": float(A_full_qcd + A_qed),
        })

    return rows


def integrate_q_range(rows: list[dict[str, float]], q_lo: float, q_hi: float) -> dict[str, float]:
    """Cross-section-weighted average over q_T in [q_lo, q_hi]."""
    q = np.array([r["q_GeV"] for r in rows])
    sig = np.array([r["sig_coh"] for r in rows])
    m = (q >= q_lo) & (q <= q_hi)
    w = q[m] * sig[m]
    den = np.trapezoid(w, q[m])
    out: dict[str, float] = {}
    for k in [
        "frac_ch2",
        "A_ch1_linpol",
        "A_incoh_1plus2",
        "A_2source_coh",
        "A_off_fwd_flip",
        "A_elliptic_gluon",
        "A_QED_FSR",
        "A_total_phys",
    ]:
        vals = np.array([r[k] for r in rows])[m]
        out[k] = float(np.trapezoid(w * vals, q[m]) / max(den, 1e-30))
    return out


def run_theory_predictions(output_path: Path | None = None, verbose: bool = True) -> dict[str, Any]:
    """
    Run published Pb+Pb (5.02 TeV) and p+Au (200 GeV) benchmarks and compute
    first-principles p+Pb (8.16 TeV) full-phase-space cos(2*DeltaPhi) predictions.
    """
    q_aa = np.linspace(0.005, 0.10, 20)
    pbpb_0n0n = evaluate_collision_system("PbPb_0n0n", 82, 208, 82, 208, 5020.0, 0.0, q_aa, "0n0n")
    pbpb_xnxn = evaluate_collision_system("PbPb_XnXn", 82, 208, 82, 208, 5020.0, 0.0, q_aa, "XnXn")
    int_pbpb_0n0n = integrate_q_range(pbpb_0n0n, 0.005, 0.10)
    int_pbpb_xnxn = integrate_q_range(pbpb_xnxn, 0.005, 0.10)

    q_pau = np.linspace(0.005, 0.10, 20)
    pau_rows = evaluate_collision_system("STAR_pAu", 79, 197, 1, 1, 200.0, 0.0, q_pau, "0n0n_untagged")
    int_pau_60 = integrate_q_range(pau_rows, 0.005, 0.06)

    q_ppb = np.array([
        0.005, 0.015, 0.025, 0.035, 0.045, 0.055, 0.070, 0.090, 0.120, 0.150,
        0.180, 0.210, 0.250, 0.300, 0.350, 0.400, 0.450, 0.500, 0.600, 0.700, 0.800,
    ])
    ppb_by_y: dict[str, list[dict[str, float]]] = {}
    for y_lab in [-1.6, 0.0, +1.6]:
        y_cm = y_lab - 0.465  # LHC pPb nucleon-nucleon CM rapidity shift
        ppb_by_y[f"ylab_{y_lab:+.1f}"] = evaluate_collision_system(
            "LHC_pPb", 82, 208, 1, 1, 8160.0, y_cm, q_ppb
        )

    avg_rows: list[dict[str, float]] = []
    for iq in range(len(q_ppb)):
        w_tot = sum(ppb_by_y[yl][iq]["sig_coh"] for yl in ppb_by_y)
        merged: dict[str, float] = {"q_GeV": float(q_ppb[iq]), "sig_coh": w_tot / len(ppb_by_y)}
        for k in [
            "frac_ch2",
            "A_ch1_linpol",
            "A_ch2_linpol",
            "A_incoh_1plus2",
            "A_2source_coh",
            "A_off_fwd_flip",
            "A_elliptic_gluon",
            "A_QED_FSR",
            "A_total_phys",
        ]:
            merged[k] = sum(ppb_by_y[yl][iq]["sig_coh"] * ppb_by_y[yl][iq][k] for yl in ppb_by_y) / max(w_tot, 1e-30)
        avg_rows.append(merged)

    int_ppb_full = integrate_q_range(avg_rows, 0.005, 0.80)
    int_ppb_bulk = integrate_q_range(avg_rows, 0.150, 0.55)
    int_ppb_low60 = integrate_q_range(avg_rows, 0.005, 0.06)

    res: dict[str, Any] = {
        "published_benchmarks": {
            "ALICE_PbPb_5.02TeV_0n0n_pT_lt_100MeV": int_pbpb_0n0n["A_2source_coh"],
            "ALICE_PbPb_5.02TeV_XnXn_pT_lt_100MeV": int_pbpb_xnxn["A_2source_coh"],
            "STAR_pAu_200GeV_untagged_pT_lt_60MeV": int_pau_60["A_total_phys"],
            "STAR_pAu_200GeV_untagged_ch2_frac_lt_60MeV": int_pau_60["frac_ch2"],
        },
        "pPb_8.16TeV_integrated_0_to_0.8GeV": int_ppb_full,
        "pPb_8.16TeV_bulk_0.15_to_0.55GeV": int_ppb_bulk,
        "pPb_8.16TeV_low_pT_lt_60MeV": int_ppb_low60,
        "pPb_8.16TeV_differential_rap_avg": avg_rows,
        "pPb_8.16TeV_by_rapidity": ppb_by_y,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)

    if verbose:
        print("=== PUBLISHED BENCHMARK VALIDATION ===")
        print(
            f"  ALICE Pb+Pb 5.02 TeV 0n0n (pT<0.10 GeV): calc A = {int_pbpb_0n0n['A_2source_coh']:+.4f}"
            "  [ALICE PLB 858 (2024) 139017: +0.028 +- 0.011]"
        )
        print(
            f"  ALICE Pb+Pb 5.02 TeV XnXn (pT<0.10 GeV): calc A = {int_pbpb_xnxn['A_2source_coh']:+.4f}"
            "  [ALICE PLB 858 (2024) 139017: +0.250 +- 0.060]"
        )
        print(
            f"  STAR  p+Au  200  GeV untag (pT<0.06 GeV): calc A = {int_pau_60['A_total_phys']:+.4f}"
            f"  (f_gpAu = {100*int_pau_60['frac_ch2']:.1f}%)"
        )
        print("\n=== p+Pb 8.16 TeV FULL-PHASE-SPACE PHYSICAL PREDICTIONS (0 < pT < 0.80 GeV) ===")
        for k, v in int_ppb_full.items():
            print(f"  {k:22s}: {v:+.6f}")

    return res


if __name__ == "__main__":
    run_theory_predictions()
