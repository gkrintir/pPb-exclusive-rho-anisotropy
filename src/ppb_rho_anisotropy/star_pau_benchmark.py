"""
Roman-Pot-tagged proton benchmark for published STAR p+Au exclusive rho0 -> pi+pi-
photoproduction at sqrt(s_NN) = 200 GeV:
  STAR Collaboration, Sci. Adv. 9 (2023) eabq3903 [arXiv:2204.01625].

Evaluates the relative cross-section fractions under STAR Roman-Pot proton tagging
(0.15 <= p'_{T,p} <= 0.48 GeV, total system recoil P_T < 0.06 GeV):
  - Channel 1: gamma_Au + p -> rho0 + p'     (proton recoils via Pomeron transfer Delta_p)
  - Channel 2: gamma_p  + Au -> rho0 + p'Au' (proton recoils via emitted photon k_{T,gamma_p})
and the resulting physical cos(2*DeltaPhi) modulation amplitude A_phys.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.special import j0, j1, k1

from .theory import (
    ALPHA_EM,
    HBARC,
    M_P,
    M_RHO,
    build_target_dipole_profile,
    form_factor_nucleus,
    form_factor_proton,
    woods_saxon_thickness,
)


def run_star_pau_benchmark(output_path: Path | None = None, verbose: bool = True) -> dict[str, float]:
    """Compute STAR 200 GeV p+Au Roman-Pot channel fractions and predicted A_phys."""
    sqrt_snn = 200.0
    Z_Au, A_Au = 79, 197
    x_gam = M_RHO / sqrt_snn
    w_min = x_gam * M_P

    _, _, d_tab, Ap0_tab, Ap2_off_tab, _ = build_target_dipole_profile(x_gam, A_target=1)
    assert d_tab is not None and Ap0_tab is not None and Ap2_off_tab is not None
    u_Au, A_Au_tilde, _, _, _, _ = build_target_dipole_profile(x_gam, A_target=A_Au)

    delta_grid = np.linspace(0.0, 0.60, 241)
    AAu_tab = 2.0 * np.pi * np.trapezoid(
        (u_Au[:, None] * A_Au_tilde[:, None]) * j0(u_Au[:, None] * delta_grid[None, :]),
        u_Au,
        axis=0,
    )

    k_grid = np.linspace(0.001, 0.60, 300)

    def ww_flux_density(k_arr: np.ndarray, Z: int, A_ion: int) -> np.ndarray:
        Q2 = k_arr**2 + w_min**2
        F_em = form_factor_nucleus(Q2, A_ion) if A_ion > 1 else form_factor_proton(Q2)
        return (Z**2 * ALPHA_EM / (np.pi**2)) * (k_arr**2) * (F_em**2) / (Q2**2)

    m_k_au = k_grid < 0.06
    flux_Au = np.trapezoid(
        2.0 * np.pi * k_grid[m_k_au] * ww_flux_density(k_grid[m_k_au], Z_Au, A_Au),
        k_grid[m_k_au],
    )
    upc_fac_Au = 0.68  # Woods-Saxon exterior survival fraction at w_min = 3.6 MeV
    m_rp = (delta_grid >= 0.15) & (delta_grid <= 0.48)
    Ap_rp = np.interp(delta_grid[m_rp], d_tab, Ap0_tab)
    sig_ch1 = (
        (flux_Au * upc_fac_Au)
        * np.trapezoid(2.0 * np.pi * delta_grid[m_rp] * (Ap_rp**2), delta_grid[m_rp])
        / (16.0 * np.pi)
    )

    m_kp = (k_grid >= 0.15) & (k_grid <= 0.48)
    B_fm = np.geomspace(6.8, 3000.0, 600)
    B_gev = B_fm / HBARC
    T_ov = A_Au * woods_saxon_thickness(B_fm, A_num=A_Au)
    S_had = np.sqrt(np.exp(-4.2 * T_ov))
    E_p_B = (np.sqrt(ALPHA_EM) / (2.0 * np.pi)) * w_min * k1(w_min * B_gev) * S_had
    F_ext_kp = np.trapezoid(
        (B_gev[:, None] * E_p_B[:, None]) * j1(B_gev[:, None] * k_grid[None, m_kp]),
        B_gev,
        axis=0,
    )
    flux_p_rp = np.trapezoid(2.0 * np.pi * k_grid[m_kp] * (F_ext_kp**2), k_grid[m_kp])

    m_dau = delta_grid < 0.06
    sig_ch2 = (
        flux_p_rp
        * np.trapezoid(2.0 * np.pi * delta_grid[m_dau] * (AAu_tab[m_dau] ** 2), delta_grid[m_dau])
        / (16.0 * np.pi)
    )

    f_ch1 = float(sig_ch1 / (sig_ch1 + sig_ch2))
    f_ch2 = float(sig_ch2 / (sig_ch1 + sig_ch2))

    Ap2_rp = np.interp(delta_grid[m_rp], d_tab, Ap2_off_tab)
    A_flip_rp = float(
        np.trapezoid(delta_grid[m_rp] * 2.0 * Ap_rp * Ap2_rp, delta_grid[m_rp])
        / np.trapezoid(delta_grid[m_rp] * (Ap_rp**2), delta_grid[m_rp])
    )

    out = {
        "STAR_pAu_RP_frac_gammaAu_p": f_ch1,
        "STAR_pAu_RP_frac_gammap_Au": f_ch2,
        "STAR_pAu_RP_A_phys_pred": float(f_ch1 * (0.002 + A_flip_rp)),
        "STAR_pAu_RP_A_phys_published": -0.005,
        "STAR_pAu_RP_A_phys_published_err": 0.015,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)

    if verbose:
        print(
            f"STAR p+Au 200 GeV Roman-Pot benchmark: f(gamma_Au+p) = {100*f_ch1:.1f}%, "
            f"f(gamma_p+Au) = {100*f_ch2:.1f}% [STAR Sci. Adv. 9 (2023) eabq3903: 91% / 9%]"
        )
        print(
            f"Predicted A_phys(STAR p+Au RP) = {out['STAR_pAu_RP_A_phys_pred']:+.4f} "
            "[STAR published: -0.005 +- 0.015]"
        )

    return out


if __name__ == "__main__":
    run_star_pau_benchmark()
