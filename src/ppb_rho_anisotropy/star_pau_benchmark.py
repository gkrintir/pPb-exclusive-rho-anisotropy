"""
Exploratory joint-vector phase-space and two-pion angular-moment study for
published STAR p+Au exclusive rho0 -> pi+ pi- photoproduction at sqrt(s_NN) = 200 GeV:
  STAR Collaboration, Sci. Adv. 9 (2023) eabq3903 [arXiv:2204.01625].

Important provenance & scope note:
  STAR triggers Run-15 p+Au UPC candidate events with East Roman Pots detecting
  the scattered proton (Ref. [51] therein), selects 0.650 < M_pipi < 0.900 GeV
  and TPC tracks with |eta| < 1.0, pT > 0.100 GeV (Materials & Methods, p. 30),
  and quotes:
    - A(p+Au) = -0.005 +- 0.012 (stat) +- 0.009 (syst) for dipion q < 0.060 GeV (Fig. 4A)
    - STARlight channel split 91% (gamma_Au + p) / 9% (gamma_p + Au) for dipion
      q < 0.100 GeV in STAR acceptance (p. 17).
  Because Sci. Adv. 9 (2023) eabq3903 does not tabulate the Run-15 p+Au Roman-Pot
  (p'_x, p'_y) fiducial aperture boundary, this module performs an explicit joint
  2D vector integration over (vec(k_gamma), vec(Delta)) with exact vector sum
  vec(q_pair) = vec(k_gamma) + vec(Delta) across documented tag scenarios, derives
  2*<cos(2*DeltaPhi)> directly from boosted two-pion 4-vectors (with zero ad-hoc
  offsets), verifies phase-space non-emptiness for each cut combination, and treats
  the comparison as contextual/exploratory rather than a quantitative RP validation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import j0, j1, k1

from .kinematics import (
    DEFAULT_B_RHO_P,
    DEFAULT_SODING_B_OVER_A,
    M_PI,
    compat_trapezoid,
    sample_soding_masses,
)
from .theory import (
    ALPHA_EM,
    HBARC,
    M_P,
    M_RHO,
    build_target_dipole_profile,
    compute_kinematic_x,
    woods_saxon_thickness,
)


def _build_inverse_cdf(grid: np.ndarray, radial_pdf: np.ndarray) -> tuple[np.ndarray, float]:
    """Return normalized CDF and 2D radial integral int 2*pi*k*dk*radial_pdf(k)."""
    weights = 2.0 * np.pi * grid * np.maximum(radial_pdf, 0.0)
    total = float(compat_trapezoid(weights, grid))
    if total <= 0.0:
        raise ValueError("Non-positive total cross-section weight in radial PDF.")
    dg = np.gradient(grid)
    cdf = np.cumsum(weights * dg)
    cdf = cdf / cdf[-1]
    cdf[0] = 0.0
    return cdf, total


def run_star_pau_benchmark(
    n_mc: int = 800_000,
    seed: int = 20261216,
    b_rho_p: float = DEFAULT_B_RHO_P,
    output_path: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Joint 2D (vec(k_gamma), vec(Delta)) vector sampling and 4-vector two-pion
    decay evaluation for p+Au at sqrt(s_NN) = 200 GeV across both published STAR
    dipion windows (q < 0.060 GeV and q < 0.100 GeV) and documented proton-tag cuts.
    """
    if n_mc < 10_000:
        raise ValueError(f"n_mc must be >= 10000 for joint 2D STAR p+Au sampling, got {n_mc}")

    rng = np.random.default_rng(seed)
    sqrt_snn = 200.0
    z_au, a_au = 79, 197

    # Midrapidity Y = 0 momentum fractions (exact opposite-sign relation at Y = 0)
    x_gam_au, x_g_p, x_gam_p, x_g_au = compute_kinematic_x(0.0, 0.0, sqrt_snn, use_transverse_mass=False)
    w_au = x_gam_au * M_P
    w_p = x_gam_p * M_P

    prof_p = build_target_dipole_profile(x_g_p, A_target=1, b_rho_p=b_rho_p)
    prof_au = build_target_dipole_profile(x_g_au, A_target=a_au, b_rho_p=b_rho_p)

    # Exterior impact-parameter survival S_had(B) = exp(-0.5 * sigma_NN * A_Au * T_Au(B))
    b_fm = np.concatenate([np.linspace(4.5, 40.0, 300), np.geomspace(40.2, 6000.0, 400)])
    b_gev = b_fm / HBARC
    t_ov = a_au * woods_saxon_thickness(b_fm, A_num=a_au)
    s_had = np.exp(-0.5 * 4.2 * t_ov)

    k_grid = np.geomspace(1e-4, 0.60, 400)
    # Exterior photon amplitudes F_ext(k) = int dB B J_1(k*B) E(B) S_had(B)
    from .theory import build_electric_field_interpolator

    r_au_t, e_au_t = build_electric_field_interpolator(z_au, a_au, x_gam_au)
    r_p_t, e_p_t = build_electric_field_interpolator(1, 1, x_gam_p)
    e_au_b = np.interp(b_gev, r_au_t, e_au_t) * s_had
    e_p_b = np.interp(b_gev, r_p_t, e_p_t) * s_had

    j1_kb = j1(b_gev[:, None] * k_grid[None, :])
    f_ext_au = compat_trapezoid((b_gev[:, None] * e_au_b[:, None]) * j1_kb, b_gev, axis=0) * (2.0 * np.pi)
    f_ext_p = compat_trapezoid((b_gev[:, None] * e_p_b[:, None]) * j1_kb, b_gev, axis=0) * (2.0 * np.pi)

    cdf_k_au, flux_au_tot = _build_inverse_cdf(k_grid, f_ext_au**2)
    cdf_k_p, flux_p_tot = _build_inverse_cdf(k_grid, f_ext_p**2)

    d_grid = np.linspace(1e-4, 0.80, 400)
    ap0_g = np.interp(d_grid, prof_p["delta_tab"], prof_p["A0_tab"])
    ap2_off_g = np.interp(d_grid, prof_p["delta_tab"], prof_p["A2_off_tab"])
    u_au = prof_au["u_gev"]
    aau_g = 2.0 * np.pi * compat_trapezoid(
        (u_au[:, None] * prof_au["A0_tilde_u"][:, None]) * j0(u_au[:, None] * d_grid[None, :]),
        u_au,
        axis=0,
    )

    cdf_d_p, int_ap2 = _build_inverse_cdf(d_grid, ap0_g**2 + ap2_off_g**2)
    cdf_d_au, int_aau2 = _build_inverse_cdf(d_grid, aau_g**2)

    # Uncut coherent channel cross-section weights
    sig_ch1_tot = (flux_au_tot * int_ap2) / (16.0 * np.pi)
    sig_ch2_tot = (flux_p_tot * int_aau2) / (16.0 * np.pi)
    p_ch1_prior = sig_ch1_tot / (sig_ch1_tot + sig_ch2_tot)

    n1 = int(round(n_mc * p_ch1_prior))
    n2 = n_mc - n1
    if n1 < 100 or n2 < 100:
        # Allocate balanced samples with importance weights so both channels have low MC variance
        n1 = n_mc // 2
        n2 = n_mc - n1
    w1_ev = sig_ch1_tot / max(n1, 1)
    w2_ev = sig_ch2_tot / max(n2, 1)

    def sample_channel_events(n_ev: int, is_ch1: bool) -> dict[str, np.ndarray]:
        if is_ch1:
            k_mag = np.interp(rng.uniform(0.0, 1.0, size=n_ev), cdf_k_au, k_grid)
            d_mag = np.interp(rng.uniform(0.0, 1.0, size=n_ev), cdf_d_p, d_grid)
        else:
            k_mag = np.interp(rng.uniform(0.0, 1.0, size=n_ev), cdf_k_p, k_grid)
            d_mag = np.interp(rng.uniform(0.0, 1.0, size=n_ev), cdf_d_au, d_grid)

        phi_k = rng.uniform(-np.pi, np.pi, size=n_ev)
        phi_d = rng.uniform(-np.pi, np.pi, size=n_ev)

        kx, ky = k_mag * np.cos(phi_k), k_mag * np.sin(phi_k)
        dx, dy = d_mag * np.cos(phi_d), d_mag * np.sin(phi_d)

        # Joint 2D vector sum: dipion vec(q) = vec(k) + vec(Delta)
        qx, qy = kx + dx, ky + dy
        q_pair = np.hypot(qx, qy)
        # Scattered proton and Au transverse momenta in each channel
        p_prot_pt = d_mag if is_ch1 else k_mag
        p_au_pt = k_mag if is_ch1 else d_mag

        # Linear polarization direction vec(eps) of produced rho0 in lab transverse plane:
        # Eikonal photon polarization is along k_hat = (cos phi_k, sin phi_k); in Ch1 include
        # optional small non-forward dipole tensor rotation (2 Delta_hat Delta_hat - I) * (A2_off / A0)
        ex, ey = np.cos(phi_k), np.sin(phi_k)
        if is_ch1:
            r_nf = np.interp(d_mag, d_grid, ap2_off_g / np.maximum(ap0_g, 1e-30))
            c_2d, s_2d = np.cos(2.0 * phi_d), np.sin(2.0 * phi_d)
            ex = ex + r_nf * (c_2d * ex + s_2d * ey)
            ey = ey + r_nf * (s_2d * ex - c_2d * ey)
        enorm = np.maximum(np.hypot(ex, ey), 1e-15)
        ex, ey = ex / enorm, ey / enorm
        phi_eps = np.arctan2(ey, ex)

        # Sample dipion mass in STAR window [0.650, 0.900] GeV and |y| < 1.0
        m = sample_soding_masses(rng, n_ev, m_min=0.65, m_max=0.90, soding_b_over_a=DEFAULT_SODING_B_OVER_A)
        y_pair = rng.uniform(-1.0, 1.0, size=n_ev)

        # Rest-frame decay weighted by |eps . p_perp^*|^2 ~ cos^2(phi_lab_star - phi_eps) = 1/2 * [1 + cos(2*(phi - phi_eps))]
        # Sampling u ~ U(-pi, pi) with 1 + cos(2*delta) => phi_pstar_lab = phi_eps + delta
        delta_ang = np.empty(n_ev, dtype=np.float64)
        rem = np.arange(n_ev)
        while len(rem) > 0:
            nb = len(rem)
            dt = rng.uniform(-np.pi, np.pi, size=nb)
            ok = rng.uniform(0.0, 2.0, size=nb) <= (1.0 + np.cos(2.0 * dt))
            delta_ang[rem[ok]] = dt[ok]
            rem = rem[~ok]
        phi_star_lab = phi_eps + delta_ang

        cos_th = np.empty(n_ev, dtype=np.float64)
        fl = 0
        while fl < n_ev:
            batch = int((n_ev - fl) * 1.6) + 5000
            ct = rng.uniform(-1.0, 1.0, size=batch)
            keep = ct[rng.uniform(0.0, 1.0, size=batch) < (1.0 - ct**2)]
            nt = min(len(keep), n_ev - fl)
            cos_th[fl : fl + nt] = keep[:nt]
            fl += nt
        sin_th = np.sqrt(np.maximum(1.0 - cos_th**2, 0.0))

        p_star = np.sqrt(np.maximum(0.25 * m**2 - M_PI**2, 0.0))
        e_star = 0.5 * m

        phi_q = np.where(q_pair > 1e-15, np.arctan2(qy, qx), 0.0)
        phi_rel = phi_star_lab - phi_q
        p_par_s = p_star * sin_th * np.cos(phi_rel)
        p_perp_s = p_star * sin_th * np.sin(phi_rel)
        pz_s = p_star * cos_th

        mt = np.sqrt(m**2 + q_pair**2)
        gt = mt / m
        gbt = q_pair / m
        cq, sq = np.cos(phi_q), np.sin(phi_q)

        p1_par = gt * p_par_s + gbt * e_star
        p2_par = -gt * p_par_s + gbt * e_star
        e1_t = gt * e_star + gbt * p_par_s
        e2_t = gt * e_star - gbt * p_par_s

        px1 = p1_par * cq - p_perp_s * sq
        py1 = p1_par * sq + p_perp_s * cq
        px2 = p2_par * cq + p_perp_s * sq
        py2 = p2_par * sq - p_perp_s * cq

        pz1 = np.cosh(y_pair) * pz_s + np.sinh(y_pair) * e1_t
        pz2 = -np.cosh(y_pair) * pz_s + np.sinh(y_pair) * e2_t

        pt1, pt2 = np.hypot(px1, py1), np.hypot(px2, py2)
        p1, p2 = np.sqrt(pt1**2 + pz1**2), np.sqrt(pt2**2 + pz2**2)
        eta1 = 0.5 * np.log(np.maximum(p1 + pz1, 1e-15) / np.maximum(p1 - pz1, 1e-15))
        eta2 = 0.5 * np.log(np.maximum(p2 + pz2, 1e-15) / np.maximum(p2 - pz2, 1e-15))

        px_p, py_p = px1 + px2, py1 + py2
        px_m, py_m = px1 - px2, py1 - py2
        pt_p = np.hypot(px_p, py_p)
        pt_m = np.hypot(px_m, py_m)
        cd = np.clip((px_p * px_m + py_p * py_m) / np.maximum(pt_p * pt_m, 1e-15), -1.0, 1.0)
        c2d = 2.0 * cd**2 - 1.0

        tpc_acc = (np.abs(eta1) < 1.0) & (np.abs(eta2) < 1.0) & (pt1 > 0.10) & (pt2 > 0.10)
        return {
            "q_pair": pt_p,
            "p_prot_pt": p_prot_pt,
            "p_au_pt": p_au_pt,
            "cos_2dphi": c2d,
            "tpc_acc": tpc_acc,
        }

    ev1 = sample_channel_events(n1, is_ch1=True)
    ev2 = sample_channel_events(n2, is_ch1=False)

    def summarize_selection(
        q_max: float,
        rp_pt_min: float = 0.0,
        rp_pt_max: float = 10.0,
        au_pt_max: float | None = None,
        require_tpc: bool = True,
    ) -> dict[str, Any]:
        m1 = (ev1["q_pair"] < q_max) & (ev1["p_prot_pt"] >= rp_pt_min) & (ev1["p_prot_pt"] <= rp_pt_max)
        m2 = (ev2["q_pair"] < q_max) & (ev2["p_prot_pt"] >= rp_pt_min) & (ev2["p_prot_pt"] <= rp_pt_max)
        if au_pt_max is not None:
            m1 = m1 & (ev1["p_au_pt"] < au_pt_max)
            m2 = m2 & (ev2["p_au_pt"] < au_pt_max)
        if require_tpc:
            m1 = m1 & ev1["tpc_acc"]
            m2 = m2 & ev2["tpc_acc"]

        cnt1, cnt2 = int(np.sum(m1)), int(np.sum(m2))
        sw1 = cnt1 * w1_ev
        sw2 = cnt2 * w2_ev
        sw_tot = sw1 + sw2
        nonempty = (cnt1 + cnt2) >= 100 and sw_tot > 0.0
        if not nonempty:
            return {
                "phase_space_nonempty": False,
                "n_mc_selected_ch1": cnt1,
                "n_mc_selected_ch2": cnt2,
                "frac_gammaAu_p": None,
                "frac_gammap_Au": None,
                "A2_lab_moment": None,
                "err_A2_lab_moment": None,
            }

        w_all = np.concatenate([np.full(cnt1, w1_ev), np.full(cnt2, w2_ev)])
        c2_all = np.concatenate([ev1["cos_2dphi"][m1], ev2["cos_2dphi"][m2]])
        w_norm = w_all / np.sum(w_all)
        a2_val = float(2.0 * np.sum(w_norm * c2_all))
        var_a2 = float(4.0 * np.sum((w_norm**2) * ((c2_all - 0.5 * a2_val) ** 2)))
        return {
            "phase_space_nonempty": True,
            "n_mc_selected_ch1": cnt1,
            "n_mc_selected_ch2": cnt2,
            "frac_gammaAu_p": float(sw1 / sw_tot),
            "frac_gammap_Au": float(sw2 / sw_tot),
            "A2_lab_moment": a2_val,
            "err_A2_lab_moment": float(np.sqrt(max(var_a2, 0.0))),
        }

    out: dict[str, Any] = {
        "meta": {
            "validation_status": "contextual_exploratory_only_unpublished_run15_rp_aperture",
            "sqrt_snn_GeV": sqrt_snn,
            "mass_window_GeV": [0.65, 0.90],
            "star_tpc_cuts": "|eta_pi| < 1.0, pT_pi > 0.10 GeV (STAR Sci. Adv. 9 (2023) p. 30)",
            "b_rho_p_GeV_inv2": float(b_rho_p),
            "n_mc": int(n_mc),
            "star_published_q_lt_0.06GeV": {
                "A2": -0.005,
                "stat": 0.012,
                "syst": 0.009,
            },
            "star_starlight_note_q_lt_0.10GeV": {
                "frac_gammaAu_p_quoted": 0.91,
                "frac_gammap_Au_quoted": 0.09,
            },
        },
        "untagged_coherent_tpc_q_lt_0.060_GeV": summarize_selection(q_max=0.060, rp_pt_min=0.0),
        "untagged_coherent_tpc_q_lt_0.100_GeV": summarize_selection(q_max=0.100, rp_pt_min=0.0),
        "parametric_low_pt_rp_0.03_to_0.45_q_lt_0.060_GeV": summarize_selection(
            q_max=0.060, rp_pt_min=0.030, rp_pt_max=0.450
        ),
        "parametric_low_pt_rp_0.03_to_0.45_q_lt_0.100_GeV": summarize_selection(
            q_max=0.100, rp_pt_min=0.030, rp_pt_max=0.450
        ),
        "high_pt_rp_gt_0.150_q_lt_0.060_GeV_disjoint_check": summarize_selection(
            q_max=0.060, rp_pt_min=0.150, rp_pt_max=0.480, au_pt_max=0.060
        ),
    }

    payload = json.dumps(out, indent=2, allow_nan=False)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload, encoding="utf-8")

    if verbose:
        u60 = out["untagged_coherent_tpc_q_lt_0.060_GeV"]
        u100 = out["untagged_coherent_tpc_q_lt_0.100_GeV"]
        p60 = out["parametric_low_pt_rp_0.03_to_0.45_q_lt_0.060_GeV"]
        d60 = out["high_pt_rp_gt_0.150_q_lt_0.060_GeV_disjoint_check"]
        print("=== EXPLORATORY JOINT-VECTOR STAR p+Au (200 GeV) STUDY ===")
        print(
            f"  Untagged coherent + TPC (q < 0.060 GeV): f(gAu+p)={100*u60['frac_gammaAu_p']:.1f}%, "
            f"A2_lab={u60['A2_lab_moment']:+.4f} +- {u60['err_A2_lab_moment']:.4f}"
        )
        print(
            f"  Untagged coherent + TPC (q < 0.100 GeV): f(gAu+p)={100*u100['frac_gammaAu_p']:.1f}%, "
            f"A2_lab={u100['A2_lab_moment']:+.4f} +- {u100['err_A2_lab_moment']:.4f}"
        )
        print(
            f"  Parametric low-pT tag [0.03,0.45] (q < 0.060 GeV): f(gAu+p)={100*p60['frac_gammaAu_p']:.1f}%, "
            f"A2_lab={p60['A2_lab_moment']:+.4f} +- {p60['err_A2_lab_moment']:.4f}"
        )
        print(
            f"  Disjoint check (pT_p>=0.150, pT_Au<0.060, q<0.060 GeV) nonempty?: {d60['phase_space_nonempty']} "
            f"(selected MC counts: ch1={d60['n_mc_selected_ch1']}, ch2={d60['n_mc_selected_ch2']})"
        )

    return out


if __name__ == "__main__":
    run_star_pau_benchmark()
