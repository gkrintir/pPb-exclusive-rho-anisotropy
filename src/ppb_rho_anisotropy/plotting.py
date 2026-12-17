"""
Generate three publication-quality diagnostic figures from saved JSON outputs:
  1. fig1_ppb_physical_mechanisms.png:
       Intrinsic rho0 rest-frame spin-density asymmetries A_intr(q_T, y_lab) in
       pPb at 8.16 TeV across cumulative model tiers, with bands computed directly
       from the proton-slope scan b_rho_p in [9.2, 11.9] GeV^-2 (zero ad-hoc multipliers).
  2. fig2_kinematic_threshold_deadzones.png:
       Unpolarized laboratory two-pion moments A2_lab = 2*<cos(2*DeltaPhi)> (unclipped),
       differential pair-q dependence with the mass-wide dead-zone-free control window
       (q < 0.14 GeV for 0.60 <= M_pipi <= 0.95 GeV), and the 2D acceptance map with
       masked undersampled bins and boost-included relativistic contours for
       M_pipi in {0.60, 0.7685, 0.95} GeV.
  3. fig3_unpolarized_generator_comparison.png:
       Direct comparison in the SAME laboratory two-pion observable A2_lab before and
       after propagating theory spin-density polarization A_intr(q, y) through 4-vector
       decay and fiducial selections, alongside contextual published external references.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .kinematics import M_RHO, analytical_cos_dphi_max, collinear_pt_threshold

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.2,
    "axes.labelsize": 11.2,
    "axes.titlesize": 11.8,
    "legend.fontsize": 8.6,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "axes.linewidth": 1.1,
})


def make_fig1_theory(theory_json: Path, output_dir: Path) -> Path:
    """Plot converged intrinsic spin-density tiers A_intr(q_T) and computed slope-variation bands."""
    th = json.loads(theory_json.read_text(encoding="utf-8"))

    rows = th["pPb_8.16TeV_differential_rap_avg"]
    q = np.array([r["q_GeV"] for r in rows], dtype=np.float64)
    a_eik = np.array([r["A_intr_2source_eikonal"] for r in rows], dtype=np.float64)
    a_nf = np.array([r["A_intr_with_nonforward"] for r in rows], dtype=np.float64)
    a_gtmd = np.array([r["A_intr_with_exploratory_gtmd"] for r in rows], dtype=np.float64)
    a_ch1 = np.array([r["A_intr_ch1_linpol"] for r in rows], dtype=np.float64)
    a_qed = np.array([r["A_recoil_soft_qed_est"] for r in rows], dtype=np.float64)

    # Build genuine computed parameter-variation envelopes from b_rho_p in {9.2, 10.9, 11.9} GeV^-2
    vars_dict = th["pPb_8.16TeV_slope_variations"]
    eik_stack = [a_eik]
    nf_stack = [a_nf]
    gtmd_stack = [a_gtmd]
    for vdata in vars_dict.values():
        vrows = vdata["differential_rap_avg"]
        eik_stack.append(np.array([r["A_intr_2source_eikonal"] for r in vrows], dtype=np.float64))
        nf_stack.append(np.array([r["A_intr_with_nonforward"] for r in vrows], dtype=np.float64))
        gtmd_stack.append(np.array([r["A_intr_with_exploratory_gtmd"] for r in vrows], dtype=np.float64))

    eik_min, eik_max = np.min(eik_stack, axis=0), np.max(eik_stack, axis=0)
    nf_min, nf_max = np.min(nf_stack, axis=0), np.max(nf_stack, axis=0)
    gtmd_min, gtmd_max = np.min(gtmd_stack, axis=0), np.max(gtmd_stack, axis=0)

    by_y = th["pPb_8.16TeV_by_rapidity"]

    fig = plt.figure(figsize=(14.2, 5.9), dpi=220)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.18, 1.0], height_ratios=[1.35, 1.0], wspace=0.25, hspace=0.30)

    ax1 = fig.add_subplot(gs[:, 0])
    ax1.axhline(0.0, color="black", lw=0.9, ls="-", alpha=0.6)

    ax1.fill_between(q, eik_min, eik_max, color="#008080", alpha=0.18)
    ax1.plot(
        q,
        a_eik,
        color="#008080",
        lw=2.2,
        ls="-.",
        label=r"Baseline 2-source eikonal ($b_{\rho p}\in[9.2,11.9]\,\mathrm{GeV}^{-2}$)",
    )

    ax1.fill_between(q, nf_min, nf_max, color="#1f77b4", alpha=0.18)
    ax1.plot(
        q,
        a_nf,
        color="#1f77b4",
        lw=2.2,
        ls="--",
        label=r"+ Exploratory non-forward dipole phase ($e^{i(z-1/2)\vec{\Delta}\cdot\vec{r}}$)",
    )

    ax1.fill_between(q, gtmd_min, gtmd_max, color="#b2182b", alpha=0.15)
    ax1.plot(
        q,
        a_gtmd,
        color="#b2182b",
        lw=2.4,
        ls="-",
        label=r"+ Exploratory elliptic GTMD ($\kappa_{\mathrm{ell}}=1/9$ model upper tier)",
    )

    ax1.plot(
        q,
        10.0 * a_ch1,
        color="#d95f02",
        lw=1.5,
        ls=":",
        label=r"$10 \times$ Single-source $\gamma_{\mathrm{Pb}}p$ eikonal $A_{\mathrm{intr}}$",
    )
    ax1.plot(
        q,
        10.0 * a_qed,
        color="#666666",
        lw=1.3,
        ls="-",
        alpha=0.85,
        label=r"$10 \times$ Separate soft-$\gamma$ recoil estimate $A_{\mathrm{recoil}}$",
    )

    ax1.axvspan(0.15, 0.55, color="#f0f4f8", zorder=0)
    ax1.text(
        0.33,
        0.082,
        "Proton-diffractive bulk\n" + r"($0.15 \leq q_{\mathrm{T}} \leq 0.55$ GeV)",
        ha="center",
        va="center",
        fontsize=8.6,
        color="#334e68",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bcccdc", alpha=0.92),
    )

    ax1.set_xlim(0.0, 0.80)
    ax1.set_ylim(-0.020, 0.145)
    ax1.set_xlabel(r"Vector-meson transverse momentum $q_{\mathrm{T}}(\rho^0)$ [GeV]")
    ax1.set_ylabel(r"Intrinsic rest-frame polarization $A_{\mathrm{intr}} = (\sigma_\parallel - \sigma_\perp)/\sigma$")
    ax1.set_title(r"(a) Intrinsic $\rho^0$ spin-density tiers in pPb at $\sqrt{s_{\mathrm{NN}}}=8.16$ TeV", fontweight="bold")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.1)
    ax1.grid(True, alpha=0.25)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axhline(0.0, color="black", lw=0.8, alpha=0.5)
    colors_y = {"ylab_-1.8": "#d95f02", "ylab_+0.0": "#1f77b4", "ylab_+1.8": "#1b9e77"}
    labels_y = {
        "ylab_-1.8": r"pPb $y_{\mathrm{lab}} = -1.8$ (Pb-going)",
        "ylab_+0.0": r"pPb $y_{\mathrm{lab}} = 0.0$ (midrapidity)",
        "ylab_+1.8": r"pPb $y_{\mathrm{lab}} = +1.8$ ($p$-going)",
    }
    for yk in ["ylab_-1.8", "ylab_+0.0", "ylab_+1.8"]:
        ry = by_y[yk]
        ax2.plot(q, [r["A_intr_with_nonforward"] for r in ry], lw=2.0, color=colors_y[yk], label=labels_y[yk])
        ax2.plot(q, [r["A_intr_2source_eikonal"] for r in ry], lw=1.3, ls=":", color=colors_y[yk], alpha=0.8)

    alice_0n0n = th["published_benchmarks"]["ALICE_PbPb_5.02TeV_0n0n_y_lt_0.8_pT_lt_100MeV"]
    alice_err = float(np.hypot(alice_0n0n["published_stat"], alice_0n0n["published_syst"]))
    ax2.axhspan(0.028 - alice_err, 0.028 + alice_err, xmin=0.0, xmax=0.125, color="#ff7f0e", alpha=0.22)
    ax2.plot(
        [0.001, 0.10],
        [alice_0n0n["calc_A_intr_2source_eikonal"], alice_0n0n["calc_A_intr_2source_eikonal"]],
        color="#ff7f0e",
        lw=2.0,
        ls="--",
        label=f"PbPb 0n0n eikonal ({alice_0n0n['calc_A_intr_2source_eikonal']:+.3f}; ALICE +0.028±0.011)",
    )
    ax2.set_xlim(0.0, 0.80)
    ax2.set_ylim(-0.01, 0.19)
    ax2.set_ylabel(r"$A_{\mathrm{intr}}(q_{\mathrm{T}}, y_{\mathrm{lab}})$")
    ax2.set_title("(b) Rapidity dependence (solid: +non-fwd; dotted: eikonal)", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=7.9, frameon=True)
    ax2.grid(True, alpha=0.25)

    ax3 = fig.add_subplot(gs[1, 1], sharex=ax2)
    for yk in ["ylab_-1.8", "ylab_+0.0", "ylab_+1.8"]:
        ry = by_y[yk]
        ax3.plot(q, [100.0 * r["frac_ch2_incoh"] for r in ry], lw=2.0, color=colors_y[yk], label=labels_y[yk])
    ax3.set_xlim(0.0, 0.80)
    ax3.set_yscale("log")
    ax3.set_ylim(0.003, 100.0)
    ax3.set_xlabel(r"Vector-meson transverse momentum $q_{\mathrm{T}}(\rho^0)$ [GeV]")
    ax3.set_ylabel(r"$f(\gamma_p\mathrm{Pb}) = \sigma_2/(\sigma_1+\sigma_2)$ [%]")
    ax3.text(
        0.22,
        12.0,
        r"Coherent $\gamma_p+\mathrm{Pb}$ dominates only for $q_{\mathrm{T}}<0.07$ GeV"
        + "\n"
        + r"($0.35\%$ integrated across $0.15\leq q_{\mathrm{T}}\leq 0.55$ GeV)",
        fontsize=8.4,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f8f9fa", ec="#ced4da"),
    )
    ax3.grid(True, which="both", alpha=0.25)

    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "fig1_ppb_physical_mechanisms.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2_kinematic(kinematic_json: Path, output_dir: Path) -> Path:
    """Plot unpolarized lab moments A2_lab (unclipped) and boost-included mass-dependent dead-zone contours."""
    kr = json.loads(kinematic_json.read_text(encoding="utf-8"))

    n_bins = kr["meta"]["n_bins"]
    models = kr["models"]

    fig, axes = plt.subplots(1, 3, figsize=(18.6, 5.6), dpi=220)
    plt.subplots_adjust(wspace=0.48)

    ax = axes[0]
    ax.axhline(0.0, color="black", lw=0.9, alpha=0.6)
    ax.axvline(0.20, color="#555555", lw=1.3, ls="--", label=r"Reference cut ($p_{\mathrm{T}}^{\mathrm{trk}} > 0.20$ GeV)")

    styles = [
        ("starlight_like_dipole", "#008000", "o-", r"STARlight-like parametric (dipole $F_p$, $\sin^2\theta^*$)"),
        ("pomeron_slope_sin2", "#1f77b4", "s-", r"Pomeron $b=10.9\,\mathrm{GeV}^{-2}$ ($\sin^2\theta^*$)"),
        ("pomeron_slope_isotropic", "#d95f02", "^--", r"Pomeron $b=10.9\,\mathrm{GeV}^{-2}$ (isotropic)"),
        ("coherent_pb_b400", "#7b3294", "d:", r"Coherent nuclear target ($b=400\,\mathrm{GeV}^{-2}$)"),
    ]
    all_y_vals: list[float] = []
    for key, col, fmt, lbl in styles:
        sc = models[key]["scan_fiducial"]
        xs = [r["pt_min"] for r in sc if r["A2_unbinned"] is not None]
        ys = [r["A2_unbinned"] for r in sc if r["A2_unbinned"] is not None]
        es = [r["err_A2_unbinned"] for r in sc if r["A2_unbinned"] is not None]
        all_y_vals.extend(ys)
        ax.errorbar(xs, ys, yerr=es, fmt=fmt, color=col, lw=1.9, ms=5.0, capsize=2.5, label=lbl)

    y_min_plot = min(-1.15, min(all_y_vals) - 0.08)
    y_max_plot = max(0.16, max(all_y_vals) + 0.06)
    ax.set_xlim(-0.01, 0.365)
    ax.set_ylim(y_min_plot, y_max_plot)
    ax.set_xlabel(r"Daughter track threshold $p_{\mathrm{T},\min}^{\mathrm{track}}$ [GeV]")
    ax.set_ylabel(r"Lab moment $A_2^{\mathrm{lab}} = 2\langle\cos 2\Delta\Phi\rangle$")
    ax.set_title(r"(a) Unpolarized $A_2^{\mathrm{lab}}$ vs. track $p_{\mathrm{T}}$ cut", fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, framealpha=0.93)

    ax_r1 = ax.twinx()
    ax_r1.set_ylim(y_min_plot / n_bins, y_max_plot / n_bins)
    ax_r1.set_ylabel(rf"Scaled $A_2^{{\mathrm{{lab}}}}/{n_bins}$ (sum-shifted scale)", color="#444444", fontsize=9.6)

    axb = axes[1]
    axb.axhline(0.0, color="black", lw=0.9, alpha=0.6)
    q_col_min = collinear_pt_threshold(0.60, 0.20)
    axb.axvspan(
        0.0,
        0.14,
        color="#e6f5d0",
        alpha=0.65,
        label=rf"Mass-wide hole-free ($q<0.14$ GeV $< q_{{\mathrm{{col}}}}(0.60)={q_col_min:.3f}$)",
    )

    vpt = models["pomeron_slope_sin2"]["vs_pair_pt"]
    pmin_styles = [
        ("pTmin_0.00", "#666666", "o:", r"$p_{\mathrm{T}}^{\mathrm{trk}} > 0.00$ GeV (no $p_{\mathrm{T}}$ cut)"),
        ("pTmin_0.10", "#1b9e77", "^-", r"$p_{\mathrm{T}}^{\mathrm{trk}} > 0.10$ GeV"),
        ("pTmin_0.15", "#2b83ba", "v-", r"$p_{\mathrm{T}}^{\mathrm{trk}} > 0.15$ GeV"),
        ("pTmin_0.20", "#d62728", "s-", r"$p_{\mathrm{T}}^{\mathrm{trk}} > 0.20$ GeV"),
        ("pTmin_0.25", "#984ea3", "D--", r"$p_{\mathrm{T}}^{\mathrm{trk}} > 0.25$ GeV"),
        ("pTmin_0.30", "#8c510a", "P--", r"$p_{\mathrm{T}}^{\mathrm{trk}} > 0.30$ GeV"),
    ]
    all_b_vals: list[float] = []
    for kpt, col, fmt, lbl in pmin_styles:
        rows = [r for r in vpt[kpt] if r["A2_unbinned"] is not None]
        xm = [r["pt_mid"] for r in rows]
        ym = [r["A2_unbinned"] for r in rows]
        em = [r["err_A2_unbinned"] for r in rows]
        all_b_vals.extend(ym)
        axb.errorbar(xm, ym, yerr=em, fmt=fmt, color=col, lw=1.8, ms=4.8, capsize=2.0, label=lbl)

    yb_min = min(-1.15, min(all_b_vals) - 0.08)
    yb_max = max(0.96, max(all_b_vals) + 0.12)
    axb.set_xlim(0.0, 0.85)
    axb.set_ylim(yb_min, yb_max)
    axb.set_xlabel(r"Pair transverse momentum $q = p_{\mathrm{T}}(\pi^+\pi^-)$ [GeV]")
    axb.set_ylabel(r"Lab moment $A_2^{\mathrm{lab}}(q)$ ($0.60\leq M_{\pi\pi}\leq 0.95$ GeV)")
    axb.set_title(r"(b) Unpolarized moment vs. pair $q$ ($b=10.9\,\mathrm{GeV}^{-2}$)", fontweight="bold")
    axb.grid(True, alpha=0.25)
    axb.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.93)

    ax_r2 = axb.twinx()
    ax_r2.set_ylim(yb_min / n_bins, yb_max / n_bins)
    ax_r2.set_ylabel(rf"Scaled $A_2^{{\mathrm{{lab}}}}(q)/{n_bins}$", color="#444444", fontsize=9.6)

    axc = axes[2]
    acc2d = models["pomeron_slope_sin2"]["acc_2d"]
    pt_edges = np.array(acc2d["pt_edges"], dtype=np.float64)
    phi_edges = np.array(acc2d["phi_edges"], dtype=np.float64)
    raw_grid = np.array(
        [[np.nan if v is None else 100.0 * float(v) for v in row] for row in acc2d["acc_grid"]],
        dtype=np.float64,
    ).T

    cmap = plt.get_cmap("viridis").with_extremes(bad="#dcdcdc")
    masked_grid = np.ma.masked_invalid(raw_grid)
    im = axc.pcolormesh(pt_edges, phi_edges, masked_grid, cmap=cmap, vmin=0.0, vmax=100.0, shading="auto")
    cb = fig.colorbar(im, ax=axc, pad=0.02)
    cb.set_label(r"Mass-integrated acceptance in $|\eta|<2.4$ [%] (gray: $N<25$)")

    # Overlay boost-included relativistic contours for M_min = 0.60, M_rho = 0.7685, M_max = 0.95 GeV
    contour_specs = [
        (0.60, "#ffdd57", ":", r"Envelope $M=0.60$ GeV ($q_{\mathrm{col}}=0.147$)"),
        (M_RHO, "#ff4d4d", "--", r"Envelope $M_\rho=0.7685$ GeV ($q_{\mathrm{col}}=0.413$)"),
        (0.95, "#ffffff", "-", r"Strict $\varepsilon=0$ bound $M_{\max}=0.95$ GeV ($q_{\mathrm{col}}=0.767$)"),
    ]
    for m_val, col_c, ls_c, lbl_c in contour_specs:
        q_start = collinear_pt_threshold(m_val, 0.20)
        if q_start < pt_edges[-1]:
            pt_c = np.linspace(q_start + 1e-4, pt_edges[-1], 200)
            c_max = analytical_cos_dphi_max(pt_c, m_pipi=m_val, pt_min=0.20, require_opening_pi2=True)
            valid_c = (c_max >= 0.0) & (c_max <= 1.0)
            if np.any(valid_c):
                dphi_min = np.arccos(np.clip(c_max[valid_c], 0.0, 1.0))
                qv = pt_c[valid_c]
                axc.plot(qv, dphi_min, color=col_c, ls=ls_c, lw=1.9, label=lbl_c)
                axc.plot(qv, -dphi_min, color=col_c, ls=ls_c, lw=1.9)
                axc.plot(qv, np.pi - dphi_min, color=col_c, ls=ls_c, lw=1.9)
                axc.plot(qv, -np.pi + dphi_min, color=col_c, ls=ls_c, lw=1.9)

    axc.text(
        0.60,
        0.0,
        "Partial mass\ndepletion\n" + r"($M < M_{\mathrm{crit}}(q)$)",
        color="white",
        fontweight="bold",
        ha="center",
        va="center",
        fontsize=8.0,
    )

    axc.set_xlim(0.0, pt_edges[-1])
    axc.set_ylim(-np.pi, np.pi)
    axc.set_yticks([-np.pi, -0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi])
    axc.set_yticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
    axc.set_xlabel(r"Pair transverse momentum $q = p_{\mathrm{T}}(\pi^+\pi^-)$ [GeV]")
    axc.set_ylabel(r"Azimuthal angle $\Delta\Phi$ [rad]")
    axc.set_title(r"(c) Mass-dependent boost envelopes ($p_{\mathrm{T}}^{\mathrm{trk}}>0.20$ GeV)", fontweight="bold")
    axc.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="#222222", labelcolor="white", framealpha=0.82)

    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "fig2_kinematic_threshold_deadzones.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3_generator_summary(theory_json: Path, kinematic_json: Path, output_dir: Path) -> Path:
    """
    Compare unpolarized and theory-polarized decay simulations in the SAME laboratory
    two-pion observable A2_lab = 2*<cos(2*DeltaPhi)> with derived statistical / variation
    uncertainties only.
    """
    th = json.loads(theory_json.read_text(encoding="utf-8"))
    kr = json.loads(kinematic_json.read_text(encoding="utf-8"))

    n_bins = kr["meta"]["n_bins"]
    models = kr["models"]
    pol = kr.get("polarized_decay_propagation", {})
    sod = kr.get("soding_line_shape_sensitivity", {})
    centers = np.linspace(-np.pi + np.pi / n_bins, np.pi - np.pi / n_bins, n_bins)

    h_nocut = np.array(models["pomeron_slope_sin2"]["breakdown"]["no_cuts_lab"]["hist_unit_mean"])
    h_sl = np.array(models["starlight_like_dipole"]["breakdown"]["fiducial_eta2.4_dphi_pi2_pT0.20"]["hist_unit_mean"])
    h_b11 = np.array(models["pomeron_slope_sin2"]["breakdown"]["fiducial_eta2.4_dphi_pi2_pT0.20"]["hist_unit_mean"])
    h_iso = np.array(models["pomeron_slope_isotropic"]["breakdown"]["fiducial_eta2.4_dphi_pi2_pT0.20"]["hist_unit_mean"])
    h_coh = np.array(models["coherent_pb_b400"]["breakdown"]["fiducial_eta2.4_dphi_pi2_pT0.20"]["hist_unit_mean"])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.0, 5.8), dpi=220, gridspec_kw={"width_ratios": [1.05, 1.05]}
    )
    plt.subplots_adjust(wspace=0.56)

    ax1.axhline(1.0, color="black", lw=0.8, ls=":", alpha=0.7)
    ax1.plot(
        centers,
        h_nocut,
        "k--",
        lw=1.5,
        label=r"Uncut lab $\Delta\Phi$ ($b=10.9\,\mathrm{GeV}^{-2}$, $A_{\mathrm{intr}}=0$)",
    )
    ax1.plot(
        centers,
        h_coh,
        "d:",
        color="#7b3294",
        lw=1.6,
        ms=4.5,
        label=r"Coherent nuclear target ($b=400\,\mathrm{GeV}^{-2}$, fiducial)",
    )
    ax1.plot(
        centers,
        h_sl,
        "o-",
        color="#008000",
        lw=1.9,
        ms=4.8,
        label=r"STARlight-like dipole ($A_{\mathrm{intr}}=0$, fiducial)",
    )
    ax1.plot(
        centers,
        h_b11,
        "s-",
        color="#1f77b4",
        lw=1.9,
        ms=4.8,
        label=r"Pomeron $b=10.9\,\mathrm{GeV}^{-2}$ ($A_{\mathrm{intr}}=0$, fiducial)",
    )
    if "eikonal_plus_nonforward_and_exploratory_gtmd" in pol:
        h_pol = np.array(pol["eikonal_plus_nonforward_and_exploratory_gtmd"]["fiducial_hist_unit_mean"])
        ax1.plot(
            centers,
            h_pol,
            "*-",
            color="#b2182b",
            lw=1.8,
            ms=6.5,
            label=r"Pomeron $b=10.9$ + upper-tier $A_{\mathrm{intr}}(q,y)$ (fiducial)",
        )
    ax1.plot(
        centers,
        h_iso,
        "^--",
        color="#d95f02",
        lw=1.6,
        ms=4.6,
        label=r"Pomeron $b=10.9\,\mathrm{GeV}^{-2}$ (isotropic, fiducial)",
    )

    all_h = np.concatenate([h_nocut, h_sl, h_b11, h_iso, h_coh])
    ax1.set_xlim(-np.pi, np.pi)
    ax1.set_ylim(max(0.40, float(np.min(all_h)) - 0.08), float(np.max(all_h)) + 0.14)
    ax1.set_xticks([-np.pi, -0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi])
    ax1.set_xticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
    ax1.set_xlabel(r"Laboratory two-pion angle $\Delta\Phi$ [rad]")
    ax1.set_ylabel(r"Unit-mean normalized yield $N_i / \langle N \rangle$")
    ax1.set_title("(a) Unpolarized & polarized 4-vector decay under fiducial cuts", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=7.7, frameon=True, framealpha=0.95)
    ax1.grid(True, alpha=0.25)

    # Panel (b): Matched laboratory observable A2_lab = 2*<cos(2*DeltaPhi)> with real MC stat & Soding range
    f_sl = models["starlight_like_dipole"]["breakdown"]["fiducial_eta2.4_dphi_pi2_pT0.20"]
    f_b11 = models["pomeron_slope_sin2"]["breakdown"]["fiducial_eta2.4_dphi_pi2_pT0.20"]
    f_iso = models["pomeron_slope_isotropic"]["breakdown"]["fiducial_eta2.4_dphi_pi2_pT0.20"]

    # Soding B/A variation half-range from computed scan {-0.73, -0.50, 0.00}
    sod_vals = [v["fiducial_A2_unbinned"] for v in sod.values() if v["fiducial_A2_unbinned"] is not None]
    sod_lo = min(sod_vals) if sod_vals else f_b11["A2_unbinned"]
    sod_hi = max(sod_vals) if sod_vals else f_b11["A2_unbinned"]

    items: list[tuple[str, float, float, tuple[float, float] | None, str]] = [
        (
            "STARlight-like dipole ($A_{\\mathrm{intr}}=0$)\n(fiducial $A_2^{\\mathrm{lab}}$, MC stat.)",
            f_sl["A2_unbinned"],
            f_sl["err_A2_unbinned"],
            None,
            "#008000",
        ),
        (
            "Pomeron $b=10.9$ ($A_{\\mathrm{intr}}=0$, $\\sin^2\\theta^*$)\n(fiducial $A_2^{\\mathrm{lab}}$; box: $B/A\\in[-0.73,0]$)",
            f_b11["A2_unbinned"],
            f_b11["err_A2_unbinned"],
            (sod_lo, sod_hi),
            "#1f77b4",
        ),
        (
            "Pomeron $b=10.9$ ($A_{\\mathrm{intr}}=0$, isotropic)\n(fiducial $A_2^{\\mathrm{lab}}$, MC stat.)",
            f_iso["A2_unbinned"],
            f_iso["err_A2_unbinned"],
            None,
            "#d95f02",
        ),
    ]

    if "eikonal_plus_nonforward_dipole" in pol and "eikonal_plus_nonforward_and_exploratory_gtmd" in pol:
        p_eik = pol["two_source_eikonal"]
        p_nf = pol["eikonal_plus_nonforward_dipole"]
        p_gt = pol["eikonal_plus_nonforward_and_exploratory_gtmd"]
        p_un = pol["unpolarized_baseline"]
        items.append((
            "Propagated pPb theory + fiducial cuts\n(box: eikonal to +GTMD tier $A_2^{\\mathrm{lab}}$)",
            p_nf["lab_fiducial_A2_unbinned"],
            p_nf["lab_fiducial_err_A2_unbinned"],
            (min(p_eik["lab_fiducial_A2_unbinned"], p_gt["lab_fiducial_A2_unbinned"]),
             max(p_eik["lab_fiducial_A2_unbinned"], p_gt["lab_fiducial_A2_unbinned"])),
            "#b2182b",
        ))
        items.append((
            "Hole-free control $q<0.14$ GeV (fiducial)\n(unpolarized $\\to$ propagated theory $A_2^{\\mathrm{lab}}$)",
            p_nf["lab_control_pT_lt_0.14_A2_unbinned"],
            p_nf["lab_control_pT_lt_0.14_err_A2_unbinned"],
            (min(p_un["lab_control_pT_lt_0.14_A2_unbinned"], p_gt["lab_control_pT_lt_0.14_A2_unbinned"]),
             max(p_un["lab_control_pT_lt_0.14_A2_unbinned"], p_gt["lab_control_pT_lt_0.14_A2_unbinned"])),
            "#1b9e77",
        ))

    # Contextual published external measurements with exact published stat & stat+syst bars
    zeus_b = th["published_benchmarks"]["ZEUS_HERA_gammap_W71.7_t_lt_0.5GeV2"]
    zeus_tot = float(np.hypot(zeus_b["zeus_1998_published_stat"], zeus_b["zeus_1998_published_syst"]))
    star_tot = float(np.hypot(0.012, 0.009))
    items.append((
        "STAR p+Au 200 GeV ($q<0.06$ GeV, data)\n(Sci. Adv. 9 (2023): stat. & total err.)",
        -0.005,
        0.012,
        (-0.005 - star_tot, -0.005 + star_tot),
        "#222222",
    ))
    items.append((
        f"ZEUS HERA $\\gamma p\\to\\rho^0 p$ ($-2r^{{04}}_{{1-1}}$, $|t|<0.5$)\n(EPJC 2 (1998); model: {zeus_b['minus_2_r04_1m1_nonforward_dipole']:+.3f})",
        0.020,
        0.020,
        (0.020 - zeus_tot, 0.020 + zeus_tot),
        "#2ca02c",
    ))

    y_pos = np.arange(len(items))[::-1]
    ax2.axvline(0.0, color="black", lw=1.0, ls="--", alpha=0.7)

    for yp, (_, val, estat, band, col) in zip(y_pos, items):
        if band is not None:
            ax2.barh(yp, band[1] - band[0], left=band[0], height=0.34, color=col, alpha=0.22, edgecolor=col, lw=1.0)
        ax2.errorbar([val], [yp], xerr=[estat], fmt="o", color=col, ms=5.8, capsize=3.2, lw=1.6)
        if band is not None:
            txt = f"{val:+.3f} [{band[0]:+.3f}, {band[1]:+.3f}]"
        else:
            txt = f"{val:+.3f} ± {estat:.3f}"
        ax2.text(
            val,
            yp + 0.24,
            txt,
            va="bottom",
            ha="center",
            fontsize=8.0,
            fontweight="bold",
            color=col,
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([it[0] for it in items], fontsize=8.1)
    ax2.set_xlim(-0.36, 0.14)
    ax2.set_ylim(-0.55, len(items) - 0.15)
    ax2.set_xlabel(r"Laboratory moment $A_2^{\mathrm{lab}} = 2\langle\cos 2\Delta\Phi\rangle$ (or HERA $-2r^{04}_{1-1}$)")
    ax2.set_title("(b) Matched lab observable & contextual benchmarks", fontweight="bold")
    ax2.grid(True, axis="x", alpha=0.25)

    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "fig3_unpolarized_generator_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def run_all_plots(results_dir: Path) -> list[Path]:
    """Generate all three diagnostic plots from precomputed JSON files in results_dir."""
    theory_json = results_dir / "ppb_theory_predictions.json"
    kinematic_json = results_dir / "kinematic_acceptance_scan.json"
    out1 = make_fig1_theory(theory_json, results_dir)
    out2 = make_fig2_kinematic(kinematic_json, results_dir)
    out3 = make_fig3_generator_summary(theory_json, kinematic_json, results_dir)
    return [out1, out2, out3]
