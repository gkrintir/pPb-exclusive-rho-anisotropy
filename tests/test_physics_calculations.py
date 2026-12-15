"""Unit and physics-benchmark tests for ppb_rho_anisotropy."""

from __future__ import annotations

import numpy as np
import pytest

from ppb_rho_anisotropy.kinematics import (
    M_RHO,
    analytical_cos_dphi_max,
    extract_metrics,
    generate_events,
)
from ppb_rho_anisotropy.star_pau_benchmark import run_star_pau_benchmark
from ppb_rho_anisotropy.theory import (
    ALPHA_EM,
    HBARC,
    M_P,
    build_electric_field_interpolator,
    evaluate_collision_system,
    integrate_q_range,
)


def test_weizsacker_williams_long_range_tail() -> None:
    """Verify exact point-charge modified-Bessel K_1 asymptotics at large impact parameter."""
    from scipy.special import k1

    z_ion, a_ion = 82, 208
    x_gamma = 1.0e-4
    r_gev, e_gev = build_electric_field_interpolator(z_ion, a_ion, x_gamma)

    r_test_fm = 200.0
    r_test_gev = r_test_fm / HBARC
    e_num = float(np.interp(r_test_gev, r_gev, e_gev))
    w = x_gamma * M_P
    e_exact = (z_ion * np.sqrt(ALPHA_EM) / (2.0 * np.pi**2)) * w * float(k1(w * r_test_gev))
    assert e_num == pytest.approx(e_exact, rel=1e-3)


def test_published_alice_and_star_benchmarks() -> None:
    """Verify coordinate-space theory reproduces published ALICE PbPb and STAR pAu hierarchy."""
    q_aa = np.linspace(0.005, 0.10, 12)
    pbpb_0n0n = integrate_q_range(
        evaluate_collision_system("PbPb_0n0n", 82, 208, 82, 208, 5020.0, 0.0, q_aa, "0n0n"),
        0.005,
        0.10,
    )
    pbpb_xnxn = integrate_q_range(
        evaluate_collision_system("PbPb_XnXn", 82, 208, 82, 208, 5020.0, 0.0, q_aa, "XnXn"),
        0.005,
        0.10,
    )
    # ALICE PLB 858 (2024) 139017: 0n0n (+0.028 +- 0.011) << XnXn (+0.25 +- 0.06)
    assert 0.015 < pbpb_0n0n["A_2source_coh"] < 0.070
    assert 0.150 < pbpb_xnxn["A_2source_coh"] < 0.350
    assert pbpb_xnxn["A_2source_coh"] > 4.0 * pbpb_0n0n["A_2source_coh"]

    star_rp = run_star_pau_benchmark(output_path=None, verbose=False)
    # Under Roman-Pot proton tagging (0.15 <= p'_{T,p} <= 0.48 GeV), gamma_Au + p dominates (>90%) and A_phys ~ 0
    assert star_rp["STAR_pAu_RP_frac_gammaAu_p"] > 0.90
    assert abs(star_rp["STAR_pAu_RP_A_phys_pred"] - (-0.005)) < 0.025


def test_ppb_physical_mechanisms_sign_in_bulk() -> None:
    """All five physical mechanisms in pPb at 8.16 TeV give A_phys >= 0 in the bulk pT region."""
    q_bulk = np.array([0.20, 0.35, 0.50])
    rows = evaluate_collision_system("LHC_pPb", 82, 208, 1, 1, 8160.0, -0.465, q_bulk)
    for r in rows:
        assert r["A_ch1_linpol"] >= -1e-4
        assert r["A_off_fwd_flip"] > 0.0
        assert r["A_elliptic_gluon"] > 0.0
        assert r["A_QED_FSR"] > 0.0
        assert r["A_total_phys"] > 0.01


def test_analytical_deadzone_and_unpolarized_kinematics() -> None:
    """Verify exact dead-zone onset, rest-frame unpolarized closure, and negative pT-cut sculpting."""
    # At M = M_rho (2*p* = 0.717 GeV) and pT_min = 0.20 GeV:
    # Below pT^+ = 0.15 GeV there is no dead zone (|cos(DeltaPhi)|_max == 1)
    assert float(analytical_cos_dphi_max(0.12, m_pipi=M_RHO, pt_min=0.20)) == pytest.approx(1.0)
    # At pT^+ = 0.50 GeV there is a strict zero-acceptance dead zone (|cos(DeltaPhi)|_max < 1)
    assert float(analytical_cos_dphi_max(0.50, m_pipi=M_RHO, pt_min=0.20)) < 0.90

    rng = np.random.default_rng(42)
    n_ev = 250_000
    ev = generate_events(rng, n_ev, model="pomeron_slope_b11_sin2")

    # 1. Exact zero intrinsic cos(2*phi*) polarization in the rho0 rest frame
    a_rest = float(2.0 * np.mean(np.cos(2.0 * ev["phi_star"])))
    assert abs(a_rest) < 0.015

    # 2. In the lab frame without single-track pT cuts, Lorentz stretching gives small positive A >= 0
    nocut = extract_metrics(ev["delta_phi"], ev["cos_2dphi"], np.ones(n_ev, dtype=bool), n_ev, n_bins=14)
    assert nocut["A_phys_unbinned"] > -0.01

    # 3. Applying pT_track > 0.20 GeV reverses sign and induces a strong negative A_phys < -0.12
    fid_mask = (
        (np.abs(ev["eta1"]) < 2.4)
        & (np.abs(ev["eta2"]) < 2.4)
        & (ev["dphi_wrap"] >= 0.5 * np.pi)
        & (ev["pt1"] > 0.20)
        & (ev["pt2"] > 0.20)
    )
    fid = extract_metrics(ev["delta_phi"], ev["cos_2dphi"], fid_mask, n_ev, n_bins=14)
    assert fid["A_phys_unbinned"] < -0.12

    # 4. Exact estimator scaling A_sum^(N_bins) = A_phys / N_bins (to O(A^2 / N_bins))
    assert fid["A_sum_nbins_fit"] == pytest.approx(fid["A_phys_binned_fit"] / 14.0, rel=0.03)
