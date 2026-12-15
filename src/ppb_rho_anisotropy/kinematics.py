"""
Relativistic 4-vector study of single-track fiducial acceptance effects and
zero-acceptance dead zones on the cos(2*DeltaPhi) modulation amplitude in
exclusive rho0 -> pi+ pi- photoproduction in pPb collisions at sqrt(s_NN) = 8.16 TeV.

Implements unpolarized two-body decay kinematics across four public baseline models:
  1. starlight_mode4:
       Public STARlight Mode 4 kinematics (Klein et al., Comput. Phys. Commun. 212
       (2017) 258 [arXiv:1607.03838]): proton electromagnetic dipole form factor
       (1 + |t|/t0)^-4 with t0 = 1/2.23 GeV^2 convolved with Pb Weizsacker-Williams
       photon k_T, relativistic P-wave Breit-Wigner + Soding continuum interference
       (|B/A| = 0.58 GeV^-1/2 from ZEUS Eur. Phys. J. C 2 (1998) 247 and CMS 5.02 TeV
       pPb Eur. Phys. J. C 79 (2019) 702 [arXiv:1902.01339]), first-principles WW x
       Pomeron rapidity distribution, and SCHC sin^2(theta) polar decay with zero
       intrinsic azimuthal cos(2*phi*) polarization.
  2. pomeron_slope_b11_sin2:
       Exponential proton Pomeron diffractive slope b = 11.0 GeV^-2 (calibrated to
       published ZEUS HERA and CMS 5.02 TeV pPb measurements) convolved with Pb WW
       photon k_T, with SCHC sin^2(theta) rest-frame polar decay.
  3. pomeron_slope_b11_isotropic:
       Exponential proton diffractive slope b = 11.0 GeV^-2 with isotropic rest-frame
       decay (cos(theta*) ~ U[-1, 1]), representing spin-correlation-disabled gamma-p
       Monte Carlo generators.
  4. coherent_pb_b400:
       Coherent nuclear photoproduction (gamma + Pb -> rho0 + Pb, b = 400 GeV^-2)
       with SCHC sin^2(theta) polar decay.

Reports both azimuthal modulation estimators:
  - A_phys: standard unit-mean modulation amplitude in
        y_i = N_i / <N> = 1 + A_phys * cos(2*DeltaPhi_i)
  - A_sum_nbins: unit-integral-shifted N_bins-bin estimator in
        y_i = 1 + (N_i - <N>) / Sum_{j=1}^{N_bins} N_j = 1 + (A_phys / N_bins) * cos(2*DeltaPhi_i).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import k0, k1

M_PI = 0.13957018  # GeV
M_RHO = 0.7685     # GeV
GAMMA_RHO = 0.151  # GeV
M_P = 0.938272     # GeV
HBARC = 0.1973269804


def analytical_cos_dphi_max(
    pt_plus: np.ndarray | float,
    m_pipi: float = M_RHO,
    pt_min: float = 0.20,
) -> np.ndarray:
    """
    Exact upper bound on |cos(DeltaPhi)| imposed by min(pT(pi+), pT(pi-)) > pt_min
    at dipion mass m_pipi when pT^- <= 2 * p*, where p* = sqrt(m_pipi^2 / 4 - m_pi^2):

        (pT_sub)^2 = 1/4 * [ (pT^+)^2 + (pT^-)^2 - 2 * pT^+ * pT^- * |cos(DeltaPhi)| ] > pt_min^2
        => |cos(DeltaPhi)| < [ (pT^+)^2 + (2*p*)^2 - 4 * pt_min^2 ] / (2 * pT^+ * (2*p*)).

    Whenever the right-hand side is strictly less than 1, configurations around
    DeltaPhi = 0 and +-pi have exact zero acceptance (epsilon_acc = 0).
    """
    pt_arr = np.asarray(pt_plus, dtype=np.float64)
    two_p_star = np.sqrt(max(m_pipi**2 - 4.0 * M_PI**2, 1e-12))
    num = pt_arr**2 + two_p_star**2 - 4.0 * (pt_min**2)
    den = np.maximum(2.0 * pt_arr * two_p_star, 1e-15)
    return np.clip(num / den, 0.0, 1.0)


def sample_soding_masses(
    rng: np.random.Generator,
    n_events: int,
    m_min: float = 0.60,
    m_max: float = 0.95,
    soding_b_over_a: float = -0.58,
) -> np.ndarray:
    """
    Sample dipion invariant mass from a relativistic P-wave Breit-Wigner resonance
    interfering with a Soding non-resonant pi+pi- continuum amplitude B/A
    (default |B/A| = 0.58 GeV^-1/2 from published ZEUS / CMS 5.02 TeV pPb fits).
    """
    m_grid = np.linspace(m_min, m_max, 2000)
    q0 = np.sqrt(max(0.25 * M_RHO**2 - M_PI**2, 1e-9))
    q = np.sqrt(np.maximum(0.25 * m_grid**2 - M_PI**2, 1e-9))
    gamma_m = GAMMA_RHO * (M_RHO / m_grid) * (q / q0) ** 3
    bw = (M_RHO * np.sqrt(M_RHO * gamma_m)) / (M_RHO**2 - m_grid**2 - 1j * M_RHO * gamma_m)
    b_amp = soding_b_over_a
    intensity = np.abs(bw + b_amp) ** 2
    max_int = 1.05 * float(np.max(intensity))

    masses = np.empty(n_events, dtype=np.float64)
    filled = 0
    while filled < n_events:
        batch = int((n_events - filled) * 1.7) + 10000
        m_try = rng.uniform(m_min, m_max, size=batch)
        q_try = np.sqrt(np.maximum(0.25 * m_try**2 - M_PI**2, 1e-9))
        gm_try = GAMMA_RHO * (M_RHO / m_try) * (q_try / q0) ** 3
        bw_try = (M_RHO * np.sqrt(M_RHO * gm_try)) / (M_RHO**2 - m_try**2 - 1j * M_RHO * gm_try)
        w_try = np.abs(bw_try + b_amp) ** 2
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
) -> np.ndarray:
    """
    Sample lab-frame rho0 rapidity y_lab in [-y_max, y_max] from the first-principles
    Weizsacker-Williams Pb photon spectrum n_Pb(omega) times the HERA Pomeron
    photoproduction cross section sigma(gamma p -> rho0 p) ~ W_{gamma p}^{0.22}.
    """
    b_min_gev = (6.62 + 0.80) / HBARC

    def dsigma_dy(y_lab: np.ndarray) -> np.ndarray:
        y_cm = y_lab - 0.465
        x_gam = (M_RHO / sqrt_snn) * np.exp(-y_cm)
        xi = np.maximum(x_gam * M_P * b_min_gev, 1e-9)
        ww = xi * k0(xi) * k1(xi) - 0.5 * (xi**2) * (k1(xi) ** 2 - k0(xi) ** 2)
        ww = np.maximum(ww, 0.0)
        w_gp2 = M_RHO * sqrt_snn * np.exp(-y_cm)
        return ww * (np.maximum(w_gp2, 1.0) ** 0.11)

    y_grid = np.linspace(-y_max, y_max, 1000)
    w_max = 1.05 * float(np.max(dsigma_dy(y_grid)))

    y_out = np.empty(n_events, dtype=np.float64)
    filled = 0
    while filled < n_events:
        batch = int((n_events - filled) * 1.6) + 10000
        yt = rng.uniform(-y_max, y_max, size=batch)
        keep = yt[rng.uniform(0.0, w_max, size=batch) < dsigma_dy(yt)]
        nt = min(len(keep), n_events - filled)
        y_out[filled : filled + nt] = keep[:nt]
        filled += nt
    return y_out


def sample_pair_pt_starlight_mode4(
    rng: np.random.Generator,
    n_events: int,
    delta_b: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sample pair transverse momentum from STARlight Mode 4 (gammaavm.cpp):
      - Proton Pomeron transfer pt2 from dipole form factor squared (1 + t/t0)^-4,
        t0 = 1/2.23 GeV^2, pt2 < 2.0 GeV
      - Lead Weizsacker-Williams photon pt1 ~ k_T (nuclear form-factor scale ~ 0.03 GeV)
      - Optional slope variation exp(-delta_b * pT_pair^2).
    """
    t0 = 1.0 / 2.23
    out_px = np.empty(n_events, dtype=np.float64)
    out_py = np.empty(n_events, dtype=np.float64)
    filled = 0
    while filled < n_events:
        batch = int((n_events - filled) * (1.8 if delta_b > 0 else 1.05)) + 20000
        u = rng.uniform(1e-12, 1.0, size=batch)
        t2 = t0 * (u ** (-1.0 / 3.0) - 1.0)
        pt2 = np.sqrt(t2)
        pt2 = pt2[pt2 < 2.0]
        nb = len(pt2)
        phi2 = rng.uniform(0.0, 2.0 * np.pi, size=nb)
        pt1 = np.abs(rng.normal(0.0, 0.016, size=nb))
        phi1 = rng.uniform(0.0, 2.0 * np.pi, size=nb)
        px = pt2 * np.cos(phi2) + pt1 * np.cos(phi1)
        py = pt2 * np.sin(phi2) + pt1 * np.sin(phi1)
        if delta_b > 0.0:
            pt_sq = px**2 + py**2
            keep = rng.uniform(0.0, 1.0, size=nb) < np.exp(-delta_b * pt_sq)
            px, py = px[keep], py[keep]
        n_take = min(len(px), n_events - filled)
        out_px[filled : filled + n_take] = px[:n_take]
        out_py[filled : filled + n_take] = py[:n_take]
        filled += n_take
    return out_px, out_py


def sample_pair_pt_exponential_pomeron(
    rng: np.random.Generator,
    n_events: int,
    b_slope: float = 11.0,
    include_pb_photon_kt: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample pair pT from exponential Pomeron slope exp(-b_slope * |t|) plus optional Pb photon k_T."""
    pt2 = np.sqrt(-np.log(rng.uniform(1e-12, 1.0, size=n_events)) / b_slope)
    phi2 = rng.uniform(0.0, 2.0 * np.pi, size=n_events)
    px = pt2 * np.cos(phi2)
    py = pt2 * np.sin(phi2)
    if include_pb_photon_kt:
        pt1 = np.abs(rng.normal(0.0, 0.016, size=n_events))
        phi1 = rng.uniform(0.0, 2.0 * np.pi, size=n_events)
        px = px + pt1 * np.cos(phi1)
        py = py + pt1 * np.sin(phi1)
    return px, py


def generate_events(
    rng: np.random.Generator,
    n_events: int,
    model: str = "starlight_mode4",
    y_max: float = 3.2,
    delta_b: float = 0.0,
) -> dict[str, np.ndarray]:
    """Generate unpolarized exclusive rho0 -> pi+ pi- events in the pPb lab frame."""
    m = sample_soding_masses(rng, n_events)
    y_pair = sample_ww_rapidity_ppb(rng, n_events, y_max=y_max)

    if model == "starlight_mode4":
        px0, py0 = sample_pair_pt_starlight_mode4(rng, n_events, delta_b=delta_b)
        polar = "sin2_beam"
    elif model == "pomeron_slope_b11_sin2":
        px0, py0 = sample_pair_pt_exponential_pomeron(rng, n_events, b_slope=11.0, include_pb_photon_kt=True)
        polar = "sin2_beam"
    elif model == "pomeron_slope_b11_isotropic":
        px0, py0 = sample_pair_pt_exponential_pomeron(rng, n_events, b_slope=11.0, include_pb_photon_kt=True)
        polar = "isotropic"
    elif model == "coherent_pb_b400":
        px0, py0 = sample_pair_pt_exponential_pomeron(rng, n_events, b_slope=400.0, include_pb_photon_kt=False)
        polar = "sin2_beam"
    else:
        raise ValueError(f"Unknown generator model: {model}")

    pt_pair = np.hypot(px0, py0)
    mt = np.sqrt(m**2 + pt_pair**2)
    pz0 = mt * np.sinh(y_pair)
    e0 = mt * np.cosh(y_pair)

    p_star = np.sqrt(np.maximum(0.25 * m**2 - M_PI**2, 0.0))
    e_star = 0.5 * m
    phi_star = rng.uniform(0.0, 2.0 * np.pi, size=n_events)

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
    px1_u = p_star * sin_th * np.cos(phi_star)
    py1_u = p_star * sin_th * np.sin(phi_star)
    pz1_u = p_star * cos_th

    bx = px0 / e0
    by = py0 / e0
    bz = pz0 / e0
    b2 = bx**2 + by**2 + bz**2
    gamma = 1.0 / np.sqrt(np.maximum(1.0 - b2, 1e-15))
    gf = np.where(b2 > 1e-15, (gamma - 1.0) / np.where(b2 > 1e-15, b2, 1.0), 0.5)
    bp = bx * px1_u + by * py1_u + bz * pz1_u

    px1 = px1_u + (gf * bp + gamma * e_star) * bx
    py1 = py1_u + (gf * bp + gamma * e_star) * by
    pz1 = pz1_u + (gf * bp + gamma * e_star) * bz

    px2 = -px1_u + (-gf * bp + gamma * e_star) * bx
    py2 = -py1_u + (-gf * bp + gamma * e_star) * by
    pz2 = -pz1_u + (-gf * bp + gamma * e_star) * bz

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
        "cos_2dphi": cos_2dphi,
        "phi_star": phi_star,
    }


def extract_metrics(
    delta_phi: np.ndarray,
    cos_2dphi: np.ndarray,
    mask: np.ndarray,
    n_total: int,
    n_bins: int = 14,
) -> dict[str, Any]:
    """Compute unbinned and binned cos(2*DeltaPhi) modulation estimators."""
    arr_phi = delta_phi[mask]
    arr_c2 = cos_2dphi[mask]
    n = len(arr_c2)
    if n < 50:
        return {
            "A_phys_unbinned": None,
            "err_phys_unbinned": None,
            "A_phys_binned_fit": None,
            "A_sum_nbins_fit": None,
            "A4_phys_binned": None,
            "A4_sum_nbins": None,
            "acc": float(n / max(n_total, 1)),
            "hist_unit_mean": None,
            "hist_sum_shifted": None,
        }
    mean_c2 = float(np.mean(arr_c2))
    err_c2 = float(np.std(arr_c2, ddof=1) / np.sqrt(n))
    A_unbin = 2.0 * mean_c2
    err_unbin = 2.0 * err_c2

    counts, edges = np.histogram(arr_phi, bins=n_bins, range=(-np.pi, np.pi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    mean_cnt = np.mean(counts)
    sum_cnt = np.sum(counts)

    y_std = counts / mean_cnt
    y_std_err = np.sqrt(np.maximum(counts, 1.0)) / mean_cnt

    y_sum = 1.0 + (counts - mean_cnt) / sum_cnt
    y_sum_err = np.sqrt(np.maximum(counts, 1.0)) / sum_cnt

    def wls_fit(y: np.ndarray, yerr: np.ndarray) -> float:
        w = 1.0 / (yerr**2)
        c2 = np.cos(2.0 * centers)
        sw = np.sum(w)
        sc = np.sum(w * c2)
        scc = np.sum(w * c2**2)
        sy = np.sum(w * y)
        scy = np.sum(w * c2 * y)
        det = sw * scc - sc**2
        c0 = (scc * sy - sc * scy) / det
        c1 = (sw * scy - sc * sy) / det
        return float(c1 / c0)

    A_phys_fit = wls_fit(y_std, y_std_err)
    A_sum_fit = wls_fit(y_sum, y_sum_err)
    A4_phys = float(2.0 * np.mean((y_std - 1.0) * np.cos(4.0 * centers)))
    A4_sum = float(2.0 * np.mean((y_sum - 1.0) * np.cos(4.0 * centers)))

    return {
        "A_phys_unbinned": A_unbin,
        "err_phys_unbinned": err_unbin,
        "A_phys_binned_fit": A_phys_fit,
        "A_sum_nbins_fit": A_sum_fit,
        "A4_phys_binned": A4_phys,
        "A4_sum_nbins": A4_sum,
        "acc": float(n / max(n_total, 1)),
        "hist_unit_mean": [float(v) for v in y_std],
        "hist_sum_shifted": [float(v) for v in y_sum],
    }


def run_kinematic_study(
    n_events: int = 3_000_000,
    n_bins: int = 14,
    seed: int = 20261215,
    output_path: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run full relativistic daughter-pT threshold and pair-pT acceptance scan."""
    rng = np.random.default_rng(seed)

    models = [
        "starlight_mode4",
        "pomeron_slope_b11_sin2",
        "pomeron_slope_b11_isotropic",
        "coherent_pb_b400",
    ]
    pt_thresholds = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
    pt_pair_edges = np.array([0.00, 0.06, 0.12, 0.18, 0.24, 0.30, 0.36, 0.42, 0.50, 0.60, 0.72, 0.85])

    results: dict[str, Any] = {"meta": {"n_events": n_events, "n_bins": n_bins, "seed": seed}, "models": {}}
    for mname in models:
        ev = generate_events(rng, n_events, model=mname, y_max=3.2)
        eta_m = (np.abs(ev["eta1"]) < 2.4) & (np.abs(ev["eta2"]) < 2.4)
        open_m = ev["dphi_wrap"] >= (0.5 * np.pi)
        pt02_m = (ev["pt1"] > 0.20) & (ev["pt2"] > 0.20)

        breakdown = {
            "rest_frame_phi_star": {
                "A_phys": float(2.0 * np.mean(np.cos(2.0 * ev["phi_star"]))),
            },
            "no_cuts_lab": extract_metrics(ev["delta_phi"], ev["cos_2dphi"], np.ones(n_events, dtype=bool), n_events, n_bins),
            "only_eta_lt_2.4": extract_metrics(ev["delta_phi"], ev["cos_2dphi"], eta_m, n_events, n_bins),
            "eta_and_opening_no_pT_cut": extract_metrics(ev["delta_phi"], ev["cos_2dphi"], eta_m & open_m, n_events, n_bins),
            "eta_and_pT_gt_0.20_no_opening": extract_metrics(ev["delta_phi"], ev["cos_2dphi"], eta_m & pt02_m, n_events, n_bins),
            "fiducial_eta2.4_dphi_pi2_pT0.20": extract_metrics(ev["delta_phi"], ev["cos_2dphi"], eta_m & open_m & pt02_m, n_events, n_bins),
        }

        scan_fid = []
        scan_noop = []
        for pt_min in pt_thresholds:
            pt_m = (ev["pt1"] > pt_min) & (ev["pt2"] > pt_min)
            r_fid = extract_metrics(ev["delta_phi"], ev["cos_2dphi"], eta_m & open_m & pt_m, n_events, n_bins)
            r_fid["pt_min"] = pt_min
            scan_fid.append(r_fid)

            r_noop = extract_metrics(ev["delta_phi"], ev["cos_2dphi"], eta_m & pt_m, n_events, n_bins)
            r_noop["pt_min"] = pt_min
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
                        "A_phys": met["A_phys_unbinned"],
                        "err_phys": met["err_phys_unbinned"],
                        "A_sum_nbins": (met["A_phys_unbinned"] / n_bins) if met["A_phys_unbinned"] is not None else None,
                        "acc_in_eta": met["acc"],
                    })
                vs_pair_pt[f"pTmin_{pt_min:.2f}"] = rows

        acc_2d = None
        if mname == "pomeron_slope_b11_sin2":
            pt_2d_edges = np.linspace(0.0, 0.80, 33)
            phi_2d_edges = np.linspace(-np.pi, np.pi, 57)
            h_all, _, _ = np.histogram2d(
                ev["pt_pair"][eta_m],
                ev["delta_phi"][eta_m],
                bins=[pt_2d_edges, phi_2d_edges],
            )
            m_pass = eta_m & open_m & pt02_m
            h_pass, _, _ = np.histogram2d(
                ev["pt_pair"][m_pass],
                ev["delta_phi"][m_pass],
                bins=[pt_2d_edges, phi_2d_edges],
            )
            ratio_2d = np.where(h_all > 10, h_pass / np.maximum(h_all, 1), 0.0)
            acc_2d = {
                "pt_edges": [float(x) for x in pt_2d_edges],
                "phi_edges": [float(x) for x in phi_2d_edges],
                "acc_grid": ratio_2d.tolist(),
            }

        results["models"][mname] = {
            "breakdown": breakdown,
            "scan_fiducial": scan_fid,
            "scan_no_opening": scan_noop,
            "vs_pair_pt": vs_pair_pt,
            "acc_2d": acc_2d,
        }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    if verbose:
        print("=== KINEMATIC ACCEPTANCE BIAS IN UNPOLARIZED GENERATORS ===")
        for mname in models:
            bd = results["models"][mname]["breakdown"]
            f02 = bd["fiducial_eta2.4_dphi_pi2_pT0.20"]
            nop = bd["eta_and_opening_no_pT_cut"]
            print(f"\n[{mname}]")
            print(
                f"  No track pT cut (|eta|<2.4, dphi>=pi/2): "
                f"A_phys = {nop['A_phys_unbinned']:+.5f}, A_sum({n_bins}) = {nop['A_sum_nbins_fit']:+.5f}"
            )
            print(
                f"  Fiducial (pT > 0.20 GeV): "
                f"A_phys = {f02['A_phys_unbinned']:+.5f} (binned fit: {f02['A_phys_binned_fit']:+.5f}), "
                f"A_sum({n_bins}) = {f02['A_sum_nbins_fit']:+.5f}, A4_phys = {f02['A4_phys_binned']:+.5f}"
            )

    return results


if __name__ == "__main__":
    run_kinematic_study()
