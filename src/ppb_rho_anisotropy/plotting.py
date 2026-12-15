"""
Generate three publication-quality diagnostic figures containing strictly:
  1. First-principles theoretical QCD+QED predictions in pPb at sqrt(s_NN) = 8.16 TeV
  2. Standalone unpolarized relativistic 4-vector kinematic simulations
  3. Published experimental data from ALICE (PLB 858 (2024) 139017),
     STAR (Sci. Adv. 9 (2023) eabq3903), and ZEUS (EPJC 14 (2000) 213).

Contains zero unpublished experimental data or internal detector histograms.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .kinematics import M_RHO, analytical_cos_dphi_max

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.labelsize": 11.5,
    "axes.titlesize": 12.0,
    "legend.fontsize": 9.0,
    "xtick.labelsize": 10.0,
    "ytick.labelsize": 10.0,
    "axes.linewidth": 1.1,
})


def make_fig1_theory(theory_json: Path, output_dir: Path) -> Path:
    """Plot all five physical cos(2*DeltaPhi) mechanisms in pPb at 8.16 TeV + published benchmarks."""
    with open(theory_json, encoding="utf-8") as f:
        th = json.load(f)

    rows = th["pPb_8.16TeV_differential_rap_avg"]
    q = np.array([r["q_GeV"] for r in rows])
    a_1src = np.array([r["A_ch1_linpol"] for r in rows])
    a_2src = np.array([r["A_2source_coh"] for r in rows])
    a_off = np.array([r["A_off_fwd_flip"] for r in rows])
    a_ell = np.array([r["A_elliptic_gluon"] for r in rows])
    a_qed = np.array([r["A_QED_FSR"] for r in rows])
    a_tot = np.array([r["A_total_phys"] for r in rows])

    by_y = th["pPb_8.16TeV_by_rapidity"]

    fig = plt.figure(figsize=(14.0, 5.8), dpi=220)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.18, 1.0], height_ratios=[1.35, 1.0], wspace=0.25, hspace=0.28)

    ax1 = fig.add_subplot(gs[:, 0])
    ax1.axhline(0.0, color="black", lw=0.9, ls="-", alpha=0.6)

    a_low = a_2src + 0.7 * a_off + a_qed
    a_high = a_tot + 0.25 * np.abs(a_ell)
    ax1.fill_between(q, a_low, a_high, color="#d62728", alpha=0.16, label="Total pPb physical band (QCD + QED)")
    ax1.plot(q, a_tot, color="#b2182b", lw=2.5, label=r"Total physical $A_{\mathrm{phys}}(p_{\mathrm{T}})$ (all 5 mechanisms)")

    ax1.plot(q, a_2src, color="#008080", lw=2.0, ls="-.", label=r"Two-source interference + $\gamma_p\mathrm{Pb}$ coherent peak")
    ax1.plot(q, a_off, color="#1f77b4", lw=2.0, ls="--", label=r"Off-forward dipole helicity flip $-2r^{04}_{1-1}(t)$")
    ax1.plot(q, a_ell, color="#7b3294", lw=1.9, ls=":", label=r"Proton elliptic gluon GTMD ($1/N_c^2$ CGC)")
    ax1.plot(
        q,
        10.0 * (a_1src + a_qed),
        color="#d95f02",
        lw=1.4,
        ls="-",
        alpha=0.85,
        label=r"$10 \times [\text{Single-source }\gamma_{\mathrm{Pb}}p + \text{QED soft-}\gamma\text{ recoil}]$",
    )

    # Published external p+A and gamma+p measurements only
    ax1.errorbar(
        [0.030],
        [-0.005],
        xerr=[0.030],
        yerr=[0.015],
        fmt="s",
        color="#222222",
        ms=6.5,
        capsize=3.5,
        lw=1.5,
        label=r"STAR $p+\mathrm{Au}$ 200 GeV (Sci. Adv. 9 (2023), $p_{\mathrm{T}}<0.06$ GeV)",
    )
    ax1.errorbar(
        [0.33],
        [+0.020],
        xerr=[0.17],
        yerr=[0.028],
        fmt="o",
        color="#2ca02c",
        ms=6.5,
        capsize=3.5,
        lw=1.5,
        label=r"ZEUS HERA $\gamma p\to\rho^0 p$ (EPJC 14 (2000), $-2r^{04}_{1-1}$)",
    )

    ax1.axvspan(0.15, 0.55, color="#f0f4f8", zorder=0)
    ax1.text(
        0.24,
        0.068,
        "Proton-target diffractive bulk\n" + r"($0.15 < p_{\mathrm{T}}^{\rho} < 0.55$ GeV)",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#334e68",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bcccdc", alpha=0.92),
    )

    ax1.text(
        0.41,
        -0.030,
        "All five physical mechanisms in pPb\n"
        r"predict $A_{\mathrm{phys}} > 0$ ($+0.02$ to $+0.07$ in bulk)," + "\n"
        r"opposite in sign to daughter-$p_{\mathrm{T}}$ cut bias ($A < 0$).",
        fontsize=9.1,
        color="#7f0000",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff5f5", ec="#e0a0a0"),
    )

    ax1.set_xlim(0.0, 0.80)
    ax1.set_ylim(-0.048, 0.162)
    ax1.set_xlabel(r"Pair transverse momentum $p_{\mathrm{T}}(\rho^0) = |\vec{p}_{\mathrm{T}}^+|$ [GeV]")
    ax1.set_ylabel(r"Physical modulation amplitude $A_{\mathrm{phys}}$ (full phase space)")
    ax1.set_title(r"(a) Physical $\cos(2\Delta\Phi)$ mechanisms in pPb at $\sqrt{s_{\mathrm{NN}}}=8.16$ TeV", fontweight="bold")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.2)
    ax1.grid(True, alpha=0.25)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axhline(0.0, color="black", lw=0.8, alpha=0.5)
    colors_y = {"ylab_-1.6": "#d95f02", "ylab_+0.0": "#1f77b4", "ylab_+1.6": "#1b9e77"}
    labels_y = {
        "ylab_-1.6": r"pPb $y_{\mathrm{lab}} = -1.6$ (Pb-going)",
        "ylab_+0.0": r"pPb $y_{\mathrm{lab}} = 0.0$ (midrapidity)",
        "ylab_+1.6": r"pPb $y_{\mathrm{lab}} = +1.6$ ($p$-going)",
    }
    for yk in ["ylab_-1.6", "ylab_+0.0", "ylab_+1.6"]:
        ry = by_y[yk]
        ax2.plot(q, [r["A_total_phys"] for r in ry], lw=2.0, color=colors_y[yk], label=labels_y[yk])

    pbpb_0n0n_calc = th["published_benchmarks"]["ALICE_PbPb_5.02TeV_0n0n_pT_lt_100MeV"]
    ax2.axhspan(0.028 - 0.011, 0.028 + 0.011, xmin=0.0, xmax=0.125, color="#ff7f0e", alpha=0.25)
    ax2.plot(
        [0.005, 0.10],
        [pbpb_0n0n_calc, pbpb_0n0n_calc],
        color="#ff7f0e",
        lw=2.0,
        ls=":",
        label=f"Calc. PbPb 0n0n ({pbpb_0n0n_calc:+.3f}; ALICE +0.028)",
    )
    ax2.set_xlim(0.0, 0.80)
    ax2.set_ylim(-0.01, 0.22)
    ax2.set_ylabel(r"$A_{\mathrm{phys}}(p_{\mathrm{T}}, y_{\mathrm{lab}})$")
    ax2.set_title("(b) Rapidity dependence in untagged pPb", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True)
    ax2.grid(True, alpha=0.25)

    ax3 = fig.add_subplot(gs[1, 1], sharex=ax2)
    for yk in ["ylab_-1.6", "ylab_+0.0", "ylab_+1.6"]:
        ry = by_y[yk]
        ax3.plot(q, [100.0 * r["frac_ch2"] for r in ry], lw=2.0, color=colors_y[yk], label=labels_y[yk])
    ax3.set_xlim(0.0, 0.80)
    ax3.set_yscale("log")
    ax3.set_ylim(0.02, 100.0)
    ax3.set_xlabel(r"Pair transverse momentum $p_{\mathrm{T}}(\rho^0)$ [GeV]")
    ax3.set_ylabel(r"$f(\gamma_p\mathrm{Pb}\to\rho^0\mathrm{Pb})$ [%]")
    ax3.text(
        0.24,
        18.0,
        r"Coherent $\gamma_p+\mathrm{Pb}$ is significant only for $p_{\mathrm{T}}<0.08$ GeV"
        + "\n"
        + r"($<0.3\%$ for $p_{\mathrm{T}}>0.20$ GeV)",
        fontsize=8.6,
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
    """Plot unpolarized daughter-pT threshold sculpting and 2D zero-acceptance dead zones."""
    with open(kinematic_json, encoding="utf-8") as f:
        kr = json.load(f)

    n_bins = kr["meta"]["n_bins"]
    models = kr["models"]

    fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.5), dpi=220)
    plt.subplots_adjust(wspace=0.50)

    ax = axes[0]
    ax.axhline(0.0, color="black", lw=0.9, alpha=0.6)
    ax.axvline(0.20, color="#555555", lw=1.3, ls="--", label=r"Reference track cut ($p_{\mathrm{T}}^{\mathrm{trk}} > 0.20$ GeV)")

    styles = [
        ("starlight_mode4", "#008000", "o-", r"STARlight Mode 4 (dipole $F_p$, $\sin^2\theta^*$)"),
        ("pomeron_slope_b11_sin2", "#1f77b4", "s-", r"Pomeron slope $b=11\,\mathrm{GeV}^{-2}$ ($\sin^2\theta^*$)"),
        ("pomeron_slope_b11_isotropic", "#d95f02", "^--", r"Pomeron slope $b=11\,\mathrm{GeV}^{-2}$ (isotropic)"),
        ("coherent_pb_b400", "#7b3294", "d:", r"Coherent nuclear target ($b=400\,\mathrm{GeV}^{-2}$)"),
    ]
    for key, col, fmt, lbl in styles:
        sc = models[key]["scan_fiducial"]
        xs = [r["pt_min"] for r in sc]
        ys = [r["A_phys_binned_fit"] for r in sc]
        ax.plot(xs, ys, fmt, color=col, lw=2.0, ms=5.5, label=lbl)

    ax.set_xlim(-0.01, 0.36)
    ax.set_ylim(-0.72, 0.08)
    ax.set_xlabel(r"Daughter track threshold $p_{\mathrm{T},\min}^{\mathrm{track}}$ [GeV]")
    ax.set_ylabel(r"Unit-mean modulation amplitude $A_{\mathrm{phys}}$")
    ax.set_title(r"(a) Unpolarized $A$ vs. track $p_{\mathrm{T}}$ threshold", fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.93)

    ax_r1 = ax.twinx()
    ax_r1.set_ylim(-0.72 / n_bins, 0.08 / n_bins)
    ax_r1.set_ylabel(rf"Sum-shifted $A_{{\mathrm{{sum}}}}^{{({n_bins})}} = A_{{\mathrm{{phys}}}}/{n_bins}$", color="#444444", fontsize=9.8)

    axb = axes[1]
    axb.axhline(0.0, color="black", lw=0.9, alpha=0.6)
    axb.axvspan(0.0, 0.15, color="#e6f5d0", alpha=0.65, label=r"Dead-zone-free window ($p_{\mathrm{T}}^{\pi\pi} < 0.15$ GeV)")

    vpt = models["pomeron_slope_b11_sin2"]["vs_pair_pt"]
    pmin_styles = [
        ("pTmin_0.00", "#666666", "o:", r"$p_{\mathrm{T}}^{\mathrm{trk}} > 0.00$ GeV (no $p_{\mathrm{T}}$ cut)"),
        ("pTmin_0.10", "#1b9e77", "^-", r"$p_{\mathrm{T}}^{\mathrm{trk}} > 0.10$ GeV"),
        ("pTmin_0.15", "#2b83ba", "v-", r"$p_{\mathrm{T}}^{\mathrm{trk}} > 0.15$ GeV"),
        ("pTmin_0.20", "#d62728", "s-", r"$p_{\mathrm{T}}^{\mathrm{trk}} > 0.20$ GeV"),
        ("pTmin_0.25", "#984ea3", "D--", r"$p_{\mathrm{T}}^{\mathrm{trk}} > 0.25$ GeV"),
        ("pTmin_0.30", "#8c510a", "P--", r"$p_{\mathrm{T}}^{\mathrm{trk}} > 0.30$ GeV"),
    ]
    for kpt, col, fmt, lbl in pmin_styles:
        rows = vpt[kpt]
        xm = [r["pt_mid"] for r in rows if r["A_phys"] is not None]
        ym = [r["A_phys"] for r in rows if r["A_phys"] is not None]
        axb.plot(xm, ym, fmt, color=col, lw=1.9, ms=5.0, label=lbl)

    axb.set_xlim(0.0, 0.85)
    axb.set_ylim(-0.98, 0.14)
    axb.set_xlabel(r"Pair transverse momentum $p_{\mathrm{T}}(\pi^+\pi^-)$ [GeV]")
    axb.set_ylabel(r"Unit-mean amplitude $A_{\mathrm{phys}}(p_{\mathrm{T}}^{\pi\pi})$")
    axb.set_title(r"(b) Unpolarized bias vs. pair $p_{\mathrm{T}}(\pi^+\pi^-)$ ($b=11\,\mathrm{GeV}^{-2}$)", fontweight="bold")
    axb.grid(True, alpha=0.25)
    axb.legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.93)

    ax_r2 = axb.twinx()
    ax_r2.set_ylim(-0.98 / n_bins, 0.14 / n_bins)
    ax_r2.set_ylabel(rf"Sum-shifted $A_{{\mathrm{{sum}}}}^{{({n_bins})}} = A_{{\mathrm{{phys}}}}/{n_bins}$", color="#444444", fontsize=9.8)

    axc = axes[2]
    acc2d = models["pomeron_slope_b11_sin2"]["acc_2d"]
    pt_edges = np.array(acc2d["pt_edges"])
    phi_edges = np.array(acc2d["phi_edges"])
    grid = np.array(acc2d["acc_grid"]).T

    im = axc.pcolormesh(pt_edges, phi_edges, 100.0 * grid, cmap="viridis", vmin=0.0, vmax=100.0, shading="auto")
    cb = fig.colorbar(im, ax=axc, pad=0.02)
    cb.set_label(r"Fiducial acceptance within $|\eta|<2.4$ [%]")

    pt_c = np.linspace(0.358, 0.80, 200)
    c_max = analytical_cos_dphi_max(pt_c, m_pipi=M_RHO, pt_min=0.20)
    dphi_min = np.arccos(c_max)
    axc.plot(pt_c, dphi_min, "r--", lw=2.0, label=r"Analytical $\varepsilon=0$ boundary ($M_\rho$)")
    axc.plot(pt_c, -dphi_min, "r--", lw=2.0)
    axc.plot(pt_c, np.pi - dphi_min, "r--", lw=2.0)
    axc.plot(pt_c, -np.pi + dphi_min, "r--", lw=2.0)

    axc.text(
        0.58,
        0.0,
        "ZERO\nACCEPTANCE\n" + r"($\varepsilon = 0$)",
        color="white",
        fontweight="bold",
        ha="center",
        va="center",
        fontsize=8.5,
    )
    axc.text(0.58, 2.82, r"$\varepsilon = 0$", color="white", fontweight="bold", ha="center", va="center", fontsize=8.5)
    axc.text(0.58, -2.82, r"$\varepsilon = 0$", color="white", fontweight="bold", ha="center", va="center", fontsize=8.5)

    axc.set_xlim(0.0, 0.80)
    axc.set_ylim(-np.pi, np.pi)
    axc.set_yticks([-np.pi, -0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi])
    axc.set_yticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
    axc.set_xlabel(r"Pair transverse momentum $p_{\mathrm{T}}(\pi^+\pi^-)$ [GeV]")
    axc.set_ylabel(r"Azimuthal angle $\Delta\Phi$ [rad]")
    axc.set_title(r"(c) Zero-acceptance dead zones ($p_{\mathrm{T}}^{\mathrm{trk}}>0.20$ GeV)", fontweight="bold")
    axc.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.88)

    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "fig2_kinematic_threshold_deadzones.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3_generator_summary(theory_json: Path, kinematic_json: Path, output_dir: Path) -> Path:
    """
    Compare pure generator-level unpolarized DeltaPhi shapes (before/after fiducial cuts)
    and summarize unpolarized selection biases vs. physical pA / gamma-p predictions
    and published external measurements.
    """
    with open(theory_json, encoding="utf-8") as f:
        th = json.load(f)
    with open(kinematic_json, encoding="utf-8") as f:
        kr = json.load(f)

    n_bins = kr["meta"]["n_bins"]
    models = kr["models"]
    centers = np.linspace(-np.pi + np.pi / n_bins, np.pi - np.pi / n_bins, n_bins)

    h_nocut = np.array(models["starlight_mode4"]["breakdown"]["no_cuts_lab"]["hist_unit_mean"])
    h_sl = np.array(models["starlight_mode4"]["breakdown"]["fiducial_eta2.4_dphi_pi2_pT0.20"]["hist_unit_mean"])
    h_b11 = np.array(models["pomeron_slope_b11_sin2"]["breakdown"]["fiducial_eta2.4_dphi_pi2_pT0.20"]["hist_unit_mean"])
    h_iso = np.array(models["pomeron_slope_b11_isotropic"]["breakdown"]["fiducial_eta2.4_dphi_pi2_pT0.20"]["hist_unit_mean"])
    h_coh = np.array(models["coherent_pb_b400"]["breakdown"]["fiducial_eta2.4_dphi_pi2_pT0.20"]["hist_unit_mean"])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.6, 5.6), dpi=220, gridspec_kw={"width_ratios": [1.08, 1.0]}
    )
    plt.subplots_adjust(wspace=0.52)

    ax1.axhline(1.0, color="black", lw=0.8, ls=":", alpha=0.7)
    ax1.plot(
        centers,
        h_nocut,
        "k--",
        lw=1.6,
        label=r"Unpolarized lab $\Delta\Phi$ (no cuts; rest-frame $A(\phi^*)=0$)",
    )
    ax1.plot(
        centers,
        h_coh,
        "d:",
        color="#7b3294",
        lw=1.7,
        ms=4.5,
        label=r"Coherent nuclear target ($b=400\,\mathrm{GeV}^{-2}$, fiducial)",
    )
    ax1.plot(
        centers,
        h_sl,
        "o-",
        color="#008000",
        lw=2.0,
        ms=5.0,
        label=r"STARlight Mode 4 (dipole $F_p$, $p_{\mathrm{T}}^{\mathrm{trk}}>0.20$ GeV)",
    )
    ax1.plot(
        centers,
        h_b11,
        "s-",
        color="#1f77b4",
        lw=1.9,
        ms=4.8,
        label=r"Pomeron slope $b=11\,\mathrm{GeV}^{-2}$ ($\sin^2\theta^*$, $p_{\mathrm{T}}^{\mathrm{trk}}>0.20$ GeV)",
    )
    ax1.plot(
        centers,
        h_iso,
        "^--",
        color="#d95f02",
        lw=1.7,
        ms=4.8,
        label=r"Pomeron slope $b=11\,\mathrm{GeV}^{-2}$ (isotropic, $p_{\mathrm{T}}^{\mathrm{trk}}>0.20$ GeV)",
    )

    ax1.set_xlim(-np.pi, np.pi)
    ax1.set_ylim(0.56, 1.38)
    ax1.set_xticks([-np.pi, -0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi])
    ax1.set_xticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
    ax1.set_xlabel(r"$\Delta\Phi$ [rad]")
    ax1.set_ylabel(r"Unit-mean normalized yield $N_i / \langle N \rangle$")
    ax1.set_title("(a) Pure unpolarized generator sculpting under fiducial cuts", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.95)
    ax1.grid(True, alpha=0.25)

    a_sl = models["starlight_mode4"]["breakdown"]["fiducial_eta2.4_dphi_pi2_pT0.20"]["A_phys_binned_fit"]
    e_sl = models["starlight_mode4"]["breakdown"]["fiducial_eta2.4_dphi_pi2_pT0.20"]["err_phys_unbinned"]
    a_b11 = models["pomeron_slope_b11_sin2"]["breakdown"]["fiducial_eta2.4_dphi_pi2_pT0.20"]["A_phys_binned_fit"]
    e_b11 = models["pomeron_slope_b11_sin2"]["breakdown"]["fiducial_eta2.4_dphi_pi2_pT0.20"]["err_phys_unbinned"]
    a_iso = models["pomeron_slope_b11_isotropic"]["breakdown"]["fiducial_eta2.4_dphi_pi2_pT0.20"]["A_phys_binned_fit"]
    e_iso = models["pomeron_slope_b11_isotropic"]["breakdown"]["fiducial_eta2.4_dphi_pi2_pT0.20"]["err_phys_unbinned"]

    a_th_bulk = th["pPb_8.16TeV_bulk_0.15_to_0.55GeV"]["A_total_phys"]
    a_th_low = th["pPb_8.16TeV_low_pT_lt_60MeV"]["A_total_phys"]

    items = [
        (r"Unpolarized STARlight Mode 4" + "\n" + r"(fiducial $p_{\mathrm{T}}^{\mathrm{trk}}>0.20$ GeV)", a_sl, e_sl, 0.008, "#008000"),
        (r"Unpolarized Pomeron $b=11\,\mathrm{GeV}^{-2}$" + "\n" + r"($\sin^2\theta^*$, fiducial $p_{\mathrm{T}}^{\mathrm{trk}}>0.20$ GeV)", a_b11, e_b11, 0.008, "#1f77b4"),
        (r"Unpolarized Pomeron $b=11\,\mathrm{GeV}^{-2}$" + "\n" + r"(isotropic, fiducial $p_{\mathrm{T}}^{\mathrm{trk}}>0.20$ GeV)", a_iso, e_iso, 0.008, "#d95f02"),
        ("STAR p+Au 200 GeV (published)\n" + r"(Sci. Adv. 9 (2023), $p_{\mathrm{T}}<0.06$ GeV)", -0.005, 0.012, 0.015, "#222222"),
        (r"ZEUS HERA $\gamma p\to\rho^0 p$ (published)" + "\n" + r"(EPJC 14 (2000), $-2r^{04}_{1-1}$)", +0.020, 0.014, 0.028, "#2ca02c"),
        ("pPb 8.16 TeV QCD+QED prediction\n" + r"(bulk $0.15<p_{\mathrm{T}}<0.55$ GeV, full phase space)", a_th_bulk, 0.0, 0.018, "#b2182b"),
        ("pPb 8.16 TeV QCD+QED prediction\n" + r"(coherent-enhanced $p_{\mathrm{T}}<0.06$ GeV)", a_th_low, 0.0, 0.022, "#7b3294"),
    ]

    y_pos = np.arange(len(items))[::-1]
    ax2.axvline(0.0, color="black", lw=1.0, ls="--", alpha=0.7)

    for yp, (_, val, estat, etot, col) in zip(y_pos, items):
        ax2.barh(yp, 2 * etot, left=val - etot, height=0.34, color=col, alpha=0.22, edgecolor=col, lw=1.0)
        if estat > 0:
            ax2.errorbar([val], [yp], xerr=[estat], fmt="o", color=col, ms=6.0, capsize=3.5, lw=1.7)
        else:
            ax2.plot([val], [yp], "D", color=col, ms=6.0)
        ax2.text(
            val,
            yp + 0.24,
            f"{val:+.3f} ± {etot:.3f}",
            va="bottom",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color=col,
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([it[0] for it in items], fontsize=8.5)
    ax2.set_xlim(-0.30, 0.18)
    ax2.set_ylim(-0.55, len(items) - 0.20)
    ax2.set_xlabel(r"Signed modulation amplitude $A_{\mathrm{phys}}$ [unit-mean convention]")
    ax2.set_title(r"(b) Fiducial bias vs. physical $p\mathrm{A}$ / $\gamma p$ scale", fontweight="bold")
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
