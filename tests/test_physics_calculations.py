"""
Comprehensive physics, numerical-convergence, and CLI regression tests
for ppb_rho_anisotropy.
"""

from __future__ import annotations

import json
import numpy as np
import pytest
from scipy.special import j1, k1

from ppb_rho_anisotropy.cli import main as cli_main
from ppb_rho_anisotropy.kinematics import (
    DEFAULT_B_RHO_P,
    M_RHO,
    analytical_cos_dphi_max,
    collinear_pt_threshold,
    compat_trapezoid,
    extract_metrics,
    generate_events,
    soding_breit_wigner_amplitude,
)
from ppb_rho_anisotropy.star_pau_benchmark import run_star_pau_benchmark
from ppb_rho_anisotropy.theory import (
    ALPHA_EM,
    HBARC,
    M_P,
    M_RHO as M_RHO_TH,
    build_electric_field_interpolator,
    build_target_dipole_profile,
    compute_kinematic_x,
    evaluate_collision_system,
    evaluate_zeus_hera_sdme_benchmark,
    form_factor_nucleus,
    integrate_q_range,
)


def test_relativistic_deadzone_envelope_and_counterexamples() -> None:
    """Finding 1: boost-included dead-zone envelope, collinear thresholds, and 0 event violations."""
    # Exact collinear thresholds at pT_min = 0.20 GeV
    assert collinear_pt_threshold(0.60, 0.20) == pytest.approx(0.14677, abs=2e-5)
    assert collinear_pt_threshold(0.7685, 0.20) == pytest.approx(0.41275, abs=2e-5)
    assert collinear_pt_threshold(0.95, 0.20) == pytest.approx(0.76720, abs=2e-5)

    # Reviewer counterexamples: q = 0.380 GeV allows collinear c = 1; q = 0.500 GeV -> 0.94255
    assert analytical_cos_dphi_max(0.380, m_pipi=0.7685, pt_min=0.20) == pytest.approx(1.0)
    assert analytical_cos_dphi_max(0.500, m_pipi=0.7685, pt_min=0.20) == pytest.approx(0.9425485, abs=1e-5)

    # Every accepted event must respect its event-specific (q_i, M_i) boost envelope
    rng = np.random.default_rng(101)
    for model in ("starlight_like_dipole", "pomeron_slope_sin2"):
        ev = generate_events(rng, 200_000, model=model)
        fid = (
            (np.abs(ev["eta1"]) < 2.4)
            & (np.abs(ev["eta2"]) < 2.4)
            & (ev["dphi_wrap"] >= 0.5 * np.pi)
            & (ev["pt1"] > 0.20)
            & (ev["pt2"] > 0.20)
        )
        from ppb_rho_anisotropy.kinematics import analytical_cos_dphi_bounds

        c_lo, c_hi = analytical_cos_dphi_bounds(ev["pt_pair"][fid], m_pipi=ev["m"][fid], pt_min=0.20)
        assert int(np.sum(ev["cos_dphi_abs"][fid] > c_hi + 1e-11)) == 0
        assert int(np.sum(ev["cos_dphi_abs"][fid] < c_lo - 1e-11)) == 0


def test_zeus_cms_soding_line_shape_sign_and_asymmetry() -> None:
    """Finding 2: ZEUS/CMS Soding sign enhances low-mass tail and suppresses high-mass tail for B/A < 0."""
    delta = 0.14
    m_lo = np.linspace(M_RHO - delta, M_RHO, 1000)
    m_hi = np.linspace(M_RHO, M_RHO + delta, 1000)

    i_bw_lo = float(compat_trapezoid(np.abs(soding_breit_wigner_amplitude(m_lo, soding_b_over_a=0.0)) ** 2, m_lo))
    i_bw_hi = float(compat_trapezoid(np.abs(soding_breit_wigner_amplitude(m_hi, soding_b_over_a=0.0)) ** 2, m_hi))

    i_sod_lo = float(compat_trapezoid(np.abs(soding_breit_wigner_amplitude(m_lo, soding_b_over_a=-0.50)) ** 2, m_lo))
    i_sod_hi = float(compat_trapezoid(np.abs(soding_breit_wigner_amplitude(m_hi, soding_b_over_a=-0.50)) ** 2, m_hi))

    # Constructive interference below M_rho and destructive interference above M_rho
    assert (i_sod_lo / (i_sod_lo + i_sod_hi)) > (i_bw_lo / (i_bw_lo + i_bw_hi)) + 0.08
    assert i_sod_lo > i_bw_lo
    assert i_sod_hi < i_bw_hi


def test_lorentz_boost_moment_and_polarized_decay_injection() -> None:
    """Finding 3: analytical Lorentz boost shift 2*(gamma_T-1)/(gamma_T+1) and injected A_intr propagation."""
    rng = np.random.default_rng(202)
    n_ev = 200_000

    # 1. Exact transverse-boost formula at fixed q = 0.35 GeV, M = 0.7685 GeV, uniform phi*
    q_fix = 0.35
    m_fix = 0.7685
    phi_s = rng.uniform(-np.pi, np.pi, size=n_ev)
    gamma_t = np.sqrt(1.0 + (q_fix / m_fix) ** 2)
    # Transverse difference along (q_hat, n_hat) is proportional to (gamma_T * cos(phi*), sin(phi*))
    dx = gamma_t * np.cos(phi_s)
    dy = np.sin(phi_s)
    c2_lab = (dx**2 - dy**2) / (dx**2 + dy**2)
    expected = 2.0 * (gamma_t - 1.0) / (gamma_t + 1.0)
    assert expected == pytest.approx(0.09417, abs=5e-5)
    assert float(2.0 * np.mean(c2_lab)) == pytest.approx(expected, abs=0.005)

    # 2. Monotonic response before and after fiducial cuts for injected A_intr in {-0.25, 0.0, +0.25}
    uncut_vals = []
    fid_vals = []
    for a_inj in (-0.25, 0.0, +0.25):
        ev = generate_events(np.random.default_rng(303), 150_000, model="pomeron_slope_sin2", intrinsic_a2=a_inj)
        assert float(2.0 * np.mean(np.cos(2.0 * ev["phi_star"]))) == pytest.approx(a_inj, abs=0.01)
        m_uncut = extract_metrics(ev["delta_phi"], ev["cos_2dphi"], np.ones(150_000, dtype=bool), 150_000)
        fid_m = (
            (np.abs(ev["eta1"]) < 2.4)
            & (np.abs(ev["eta2"]) < 2.4)
            & (ev["dphi_wrap"] >= 0.5 * np.pi)
            & (ev["pt1"] > 0.20)
            & (ev["pt2"] > 0.20)
        )
        m_fid = extract_metrics(ev["delta_phi"], ev["cos_2dphi"], fid_m, 150_000)
        uncut_vals.append(m_uncut["A2_unbinned"])
        fid_vals.append(m_fid["A2_unbinned"])

    assert uncut_vals[0] < uncut_vals[1] < uncut_vals[2]
    assert fid_vals[0] < fid_vals[1] < fid_vals[2]


def test_proton_slope_and_kinematic_x_identities() -> None:
    """Finding 4: -d ln|A_0|^2 / d|t| == b_rho_p and x_gamma * x_g == m_T^2 / s_NN in both channels."""
    prof = build_target_dipole_profile(1.0e-4, A_target=1, b_rho_p=DEFAULT_B_RHO_P)
    d_tab = prof["delta_tab"]
    t_vals = d_tab[1:60] ** 2
    ln_sig = np.log(prof["A0_tab"][1:60] ** 2)
    slope_fit = -float(np.polyfit(t_vals, ln_sig, 1)[0])
    assert slope_fit == pytest.approx(DEFAULT_B_RHO_P, rel=1e-10)

    for y_lab in (-1.6, 0.0, +1.6):
        y_cm = y_lab - 0.465
        for q_v in (0.0, 0.35, 0.80):
            xg1, xgt2, xg2, xgt1 = compute_kinematic_x(q_v, y_cm, 8160.0, use_transverse_mass=True)
            mt2_over_s = (M_RHO_TH**2 + q_v**2) / (8160.0**2)
            assert xg1 * xgt2 == pytest.approx(mt2_over_s, rel=1e-13)
            assert xg2 * xgt1 == pytest.approx(mt2_over_s, rel=1e-13)
            if abs(y_cm) > 0.1:
                assert (xg1 - xgt2) * (-y_cm) > 0.0


def test_electric_field_near_and_far_and_fourier_bessel_convergence() -> None:
    """Finding 6: near/far Weizsacker-Williams field accuracy and phi_B origin/density convergence."""
    z_pb, a_pb = 82, 208
    x_gam = 1.0e-4
    r_gev, e_gev = build_electric_field_interpolator(z_pb, a_pb, x_gam)

    # Near-field direct quadrature check at reviewer test point r = 7.97956 fm
    w = x_gam * M_P
    r_near_gev = 7.97956 / HBARC
    e_near_interp = float(np.interp(r_near_gev, r_gev, e_gev))
    k_dense = np.linspace(1e-6, 12.0, 20000)
    q2 = k_dense**2 + w**2
    pref = z_pb * np.sqrt(ALPHA_EM) / (2.0 * np.pi**2)
    e_near_direct = pref * float(
        compat_trapezoid((k_dense**2) * form_factor_nucleus(q2, a_pb) / q2 * j1(k_dense * r_near_gev), k_dense)
    )
    assert e_near_interp == pytest.approx(e_near_direct, rel=5e-4)

    # Far-field point-charge K_1 tail check at r = 200 fm
    r_far_gev = 200.0 / HBARC
    e_far_interp = float(np.interp(r_far_gev, r_gev, e_gev))
    e_far_exact = pref * w * float(k1(w * r_far_gev))
    assert e_far_interp == pytest.approx(e_far_exact, rel=1e-3)

    # Analytical Fourier-Bessel phi_B origin-shift & grid-density invariance on PbPb 0n0n (q = 0.055 GeV)
    q_test = np.array([0.055])
    r_base = evaluate_collision_system(
        "PbPb_0n0n", 82, 208, 82, 208, 5020.0, 0.0, q_test, "0n0n", nphi_b=96, phi_b_offset=0.0
    )[0]["A_intr_2source_eikonal"]
    r_shifted = evaluate_collision_system(
        "PbPb_0n0n", 82, 208, 82, 208, 5020.0, 0.0, q_test, "0n0n", nphi_b=96, phi_b_offset=np.pi / 96.0
    )[0]["A_intr_2source_eikonal"]
    r_dense = evaluate_collision_system(
        "PbPb_0n0n", 82, 208, 82, 208, 5020.0, 0.0, q_test, "0n0n", nphi_b=192, phi_b_offset=0.0
    )[0]["A_intr_2source_eikonal"]
    assert abs(r_base - r_shifted) < 1e-6
    assert abs(r_base - r_dense) < 1e-5

    # Adaptive B_max convergence for gamma_p + Pb at y_lab = -1.6, q = 0.005 GeV
    q_low = np.array([0.005])
    s2_nom = evaluate_collision_system("pPb", 82, 208, 1, 1, 8160.0, -1.6 - 0.465, q_low)[0]["sig2"]
    s2_ext = evaluate_collision_system("pPb", 82, 208, 1, 1, 8160.0, -1.6 - 0.465, q_low, b_max_fm=160000.0)[0]["sig2"]
    assert s2_nom == pytest.approx(s2_ext, rel=5e-3)


def test_window_endpoints_separate_denominators_and_benchmarks() -> None:
    """Findings 5, 7, 10: matched denominators, endpoint validation, ZEUS benchmark, and STAR phase space."""
    zeus = evaluate_zeus_hera_sdme_benchmark(w_gp_gev=71.7, t_max_gev2=0.50)
    assert 0.005 < zeus["minus_2_r04_1m1_nonforward_dipole"] < 0.045

    q_grid = np.array([0.001, 0.050, 0.100, 0.200, 0.400, 0.600])
    rows = evaluate_collision_system("pPb", 82, 208, 1, 1, 8160.0, -0.465, q_grid)
    res_sub = integrate_q_range(rows, 0.050, 0.550)
    assert res_sub["q_lo_GeV"] == pytest.approx(0.050)
    assert res_sub["q_hi_GeV"] == pytest.approx(0.550)

    # Separate numerator/denominator check for frac_ch2_incoh
    num2 = compat_trapezoid(
        np.array([0.050, 0.100, 0.200]) * np.array([rows[1]["sig2"], rows[2]["sig2"], rows[3]["sig2"]]),
        np.array([0.050, 0.100, 0.200]),
    )
    den12 = compat_trapezoid(
        np.array([0.050, 0.100, 0.200])
        * np.array([rows[1]["sig1"] + rows[1]["sig2"], rows[2]["sig1"] + rows[2]["sig2"], rows[3]["sig1"] + rows[3]["sig2"]]),
        np.array([0.050, 0.100, 0.200]),
    )
    assert integrate_q_range(rows, 0.050, 0.200)["frac_ch2_incoh"] == pytest.approx(float(num2 / den12), rel=1e-12)

    with pytest.raises(ValueError):
        integrate_q_range(rows, 0.300, 0.100)
    with pytest.raises(ValueError):
        integrate_q_range(rows, 0.001, 1.500)

    # STAR p+Au joint-vector study checks nonempty untagged phase space and disjoint coherent high-pT tag
    star_res = run_star_pau_benchmark(n_mc=60_000, verbose=False)
    assert star_res["meta"]["validation_status"].startswith("contextual_exploratory_only")
    assert star_res["untagged_coherent_tpc_q_lt_0.060_GeV"]["phase_space_nonempty"] is True
    assert star_res["untagged_coherent_tpc_q_lt_0.100_GeV"]["phase_space_nonempty"] is True
    assert star_res["high_pt_rp_gt_0.150_q_lt_0.060_GeV_disjoint_check"]["phase_space_nonempty"] is False


def test_harmonic_estimators_and_cli_validation(tmp_path) -> None:
    """Findings 9 & 11: exact linear binned/sum-shifted scaling with A4, and CLI boundary guards."""
    rng = np.random.default_rng(404)
    n_syn = 300_000
    a2_true = -0.35
    a4_true = -0.18
    # Rejection sample from f(phi) ~ 1 + a2_true * cos(2*phi) + a4_true * cos(4*phi) >= 0.47 > 0
    phis = np.empty(n_syn, dtype=np.float64)
    filled = 0
    while filled < n_syn:
        ptry = rng.uniform(-np.pi, np.pi, size=200_000)
        w = 1.0 + a2_true * np.cos(2.0 * ptry) + a4_true * np.cos(4.0 * ptry)
        keep = ptry[rng.uniform(0.0, 1.55, size=200_000) < w]
        nt = min(len(keep), n_syn - filled)
        phis[filled : filled + nt] = keep[:nt]
        filled += nt

    met = extract_metrics(phis, np.cos(2.0 * phis), np.ones(n_syn, dtype=bool), n_syn, n_bins=14)
    assert met["A2_unbinned"] == pytest.approx(a2_true, abs=0.01)
    assert met["A4_unbinned"] == pytest.approx(a4_true, abs=0.01)
    # Exact affine identity A2_sum_nbins === A2_binned / 14 to machine precision
    assert met["A2_sum_nbins"] == pytest.approx(met["A2_binned"] / 14.0, rel=1e-14)
    assert met["err_A2_sum_nbins"] == pytest.approx(met["err_A2_binned"] / 14.0, rel=1e-14)

    # Low-count mask returns None safely without NaN
    sparse = extract_metrics(phis[:10], np.cos(2.0 * phis[:10]), np.ones(10, dtype=bool), 100, n_bins=14)
    assert sparse["A2_unbinned"] is None
    json.dumps(sparse, allow_nan=False)

    # Invalid bin counts and CLI event counts are cleanly rejected
    with pytest.raises(ValueError):
        extract_metrics(phis, np.cos(2.0 * phis), np.ones(n_syn, dtype=bool), n_syn, n_bins=4)
    with pytest.raises(SystemExit):
        cli_main(["--output-dir", str(tmp_path), "kinematics", "--n-events", "100", "--n-bins", "14"])
    with pytest.raises(SystemExit):
        cli_main(["--output-dir", str(tmp_path), "kinematics", "--n-events", "10000", "--n-bins", "4"])
    with pytest.raises(SystemExit):
        cli_main(["--output-dir", str(tmp_path), "kinematics", "--n-events", "10000", "--n-bins", "2"])

    # Verify all three Matplotlib diagnostic plots render cleanly without mathtext or layout errors
    from pathlib import Path
    from ppb_rho_anisotropy.plotting import make_fig1_theory, make_fig2_kinematic, make_fig3_generator_summary

    res_dir = Path(__file__).resolve().parents[1] / "results"
    f1 = make_fig1_theory(res_dir / "ppb_theory_predictions.json", tmp_path)
    f2 = make_fig2_kinematic(res_dir / "kinematic_acceptance_scan.json", tmp_path)
    f3 = make_fig3_generator_summary(
        res_dir / "ppb_theory_predictions.json",
        res_dir / "kinematic_acceptance_scan.json",
        tmp_path,
    )
    for fp in (f1, f2, f3):
        assert fp.is_file() and fp.stat().st_size > 20_000

