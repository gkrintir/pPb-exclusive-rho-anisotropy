# Exclusive ρ⁰ → π⁺π⁻ Azimuthal Anisotropy Predictions in pPb Collisions at 8.16 TeV

First-principles coordinate-space QCD+QED predictions and relativistic fiducial-acceptance calculations for $\cos(2\Delta\Phi)$ azimuthal modulations in ultra-peripheral $p\mathrm{Pb} \to p + \rho^0(\to \pi^+\pi^-) + \mathrm{Pb}$ collisions at $\sqrt{s_{\mathrm{NN}}} = 8.16\ \mathrm{TeV}$.

> **Data Policy Note:** This repository contains strictly theoretical predictions, standalone Monte Carlo / relativistic 4-vector kinematic acceptance calculations, and comparisons against **published** peer-reviewed measurements (ALICE 2024, STAR 2023, ZEUS 2000, CMS 2019 5.02 TeV diffractive slope). It contains **zero unpublished experimental data**.

---

## 1. Physics Overview

For exclusive dipion photoproduction $\rho^0 \to \pi^+\pi^-$, define transverse-momentum sum and difference vectors

$$\vec{p}_{\mathrm{T}}^{\,+} = \vec{p}_{\mathrm{T}}(\pi^+) + \vec{p}_{\mathrm{T}}(\pi^-), \qquad \vec{p}_{\mathrm{T}}^{\,-} = \vec{p}_{\mathrm{T}}(\pi^+) - \vec{p}_{\mathrm{T}}(\pi^-), \qquad \cos\Delta\Phi = \frac{\vec{p}_{\mathrm{T}}^{\,+} \cdot \vec{p}_{\mathrm{T}}^{\,-}}{|\vec{p}_{\mathrm{T}}^{\,+}|\,|\vec{p}_{\mathrm{T}}^{\,-}|}$$

(evaluating $\Delta\Phi$ with random charge-assignment symmetrization $\pi^+ \leftrightarrow \pi^-$ to cancel odd P-wave interference harmonics), and parameterize the azimuthal yield as

$$\frac{1}{\sigma}\frac{\mathrm{d}\sigma}{\mathrm{d}\Delta\Phi} = \frac{1}{2\pi}\left[1 + A_{\mathrm{phys}}\cos(2\Delta\Phi)\right].$$

### A. Coordinate-Space QCD + QED Mechanisms (`src/ppb_rho_anisotropy/theory.py`)

In asymmetric $p\mathrm{Pb}$ collisions, the production amplitude at impact parameter $\vec{B}$ (with the $\mathrm{Pb}$ ion at $\vec{0}$ and the proton at $\vec{B}$) combines two coherent channels:

$$\mathcal{M}^i(\vec{B}, \vec{q}_\perp) = e^{-i\vec{q}_\perp\cdot\vec{B}}\int \frac{\mathrm{d}^2 k_\perp}{(2\pi)^2}\, e^{i\vec{k}_\perp\cdot\vec{B}}\, E_{\mathrm{Pb}}^j(x_\gamma^{\mathrm{Pb}}, \vec{k}_\perp)\,\mathcal{A}_p^{ji}(\vec{q}_\perp - \vec{k}_\perp) + \int \frac{\mathrm{d}^2 k_\perp}{(2\pi)^2}\, e^{-i\vec{k}_\perp\cdot\vec{B}}\, E_p^j(x_\gamma^p, \vec{k}_\perp)\,\mathcal{A}_{\mathrm{Pb}}^{ji}(\vec{q}_\perp - \vec{k}_\perp).$$

To eliminate 2D FFT periodic-box aliasing from the long-range electromagnetic tail, the quasi-real Weizsäcker–Williams electric field is evaluated analytically via the modified Bessel function $\omega_{\min} K_1(\omega_{\min} r_\perp)$ plus a short-range 1D Hankel nuclear/proton form-factor subtraction $[F_{\mathrm{em}}(k_\perp^2 + \omega_{\min}^2) - 1]$. Five physical mechanisms are evaluated in full phase space:

1. **Single-source linearly polarized quasi-real photon ($\vec{E}_\perp \parallel \vec{k}_\perp$) + hadronic survival $P_{\mathrm{no\text{-}had}}(B) = \exp[-\sigma_{NN} A_{\mathrm{Pb}} T_{\mathrm{Pb}}(B)]$** in both $\gamma_{\mathrm{Pb}} + p \to \rho^0 + p$ and $\gamma_p + \mathrm{Pb} \to \rho^0 + \mathrm{Pb}$.
2. **Residual asymmetric two-source quantum interference** $2\,\mathrm{Re}(\mathcal{M}_{\gamma_{\mathrm{Pb}} p}\,\mathcal{M}_{\gamma_p \mathrm{Pb}}^*)$ including the double-slit phase $e^{-i\vec{q}_\perp\cdot\vec{B}}$.
3. **Off-forward quark-dipole double-helicity-flip amplitude** ($s$-channel helicity non-conservation $-2 r^{04}_{1-1}(t)$, retaining the finite dipole-size off-forward phase $e^{i(z - 1/2)\vec{\Delta}_\perp\cdot\vec{r}_\perp}$).
4. **Proton elliptic gluon Wigner / GTMD distribution** ($1/N_c^2$ color-domain CGC model).
5. **Final-state soft QED photon radiation recoil** ($\rho^0 \to \pi^+\pi^- \gamma_{\mathrm{soft}}$).

**Key theoretical result:** Every genuine physical mechanism in $p\mathrm{Pb}$ at $\sqrt{s_{\mathrm{NN}}} = 8.16\ \mathrm{TeV}$ predicts a **positive** physical modulation ($A_{\mathrm{phys}} \in [+0.02, +0.07]$ in the proton-diffractive bulk $0.15 < p_{\mathrm{T}}(\rho^0) < 0.55\ \mathrm{GeV}$, and $+0.08\text{ to }+0.12$ for $p_{\mathrm{T}}(\rho^0) < 0.06\ \mathrm{GeV}$ in untagged $p\mathrm{Pb}$).

### B. Single-Track $p_{\mathrm{T}}$ Threshold Sculpting & Zero-Acceptance Dead Zones (`src/ppb_rho_anisotropy/kinematics.py`)

From exact 2D transverse kinematics $\vec{p}_{\mathrm{T}}(\pi^\pm) = \tfrac{1}{2}(\vec{p}_{\mathrm{T}}^{\,+} \pm \vec{p}_{\mathrm{T}}^{\,-})$, the softer daughter pion satisfies

$$\left(p_{\mathrm{T},\mathrm{sub}}\right)^2 = \frac{1}{4}\left[(p_{\mathrm{T}}^+)^2 + (p_{\mathrm{T}}^-)^2 - 2\,p_{\mathrm{T}}^+\,p_{\mathrm{T}}^-\,|\cos\Delta\Phi|\right].$$

Imposing a single-track threshold $\min(p_{\mathrm{T}}(\pi^+), p_{\mathrm{T}}(\pi^-)) > p_{\mathrm{T},\min}$ places a hard upper bound at dipion mass $M_{\pi\pi}$ (where $p_{\mathrm{T}}^- \le 2p^* = \sqrt{M_{\pi\pi}^2 - 4 m_\pi^2}$):

$$|\cos\Delta\Phi| < |\cos\Delta\Phi|_{\max}(p_{\mathrm{T}}^+, M_{\pi\pi}) = \frac{(p_{\mathrm{T}}^+)^2 + (2p^*)^2 - 4 p_{\mathrm{T},\min}^2}{2\,p_{\mathrm{T}}^+\,(2p^*)}.$$

Whenever $|\cos\Delta\Phi|_{\max} < 1$ (which occurs around the $\rho^0$ peak for $p_{\mathrm{T}}^+ > 2p^* - 2p_{\mathrm{T},\min} = 0.317\ \mathrm{GeV}$ at $p_{\mathrm{T},\min} = 0.20\ \mathrm{GeV}$), collinear configurations near $\Delta\Phi = 0$ and $\pm\pi$ fall into **exact zero-acceptance dead zones ($\varepsilon_{\mathrm{acc}} = 0$)** that single-track efficiency weights $1/\varepsilon_{\mathrm{trk}}$ cannot populate. In completely unpolarized $\rho^0 \to \pi^+\pi^-$ decays, this carving produces a large **negative** modulation $A_{\mathrm{phys}} \approx -0.19\text{ to }-0.22$ (along with a negative $\cos 4\Delta\Phi$ harmonic $A_4 < 0$), whereas $p_{\mathrm{T}}(\pi^+\pi^-) < 0.15\ \mathrm{GeV}$ remains free of zero-acceptance holes for $p_{\mathrm{T},\min} \le 0.20\ \mathrm{GeV}$.

Both histogram normalization conventions used in the literature are output side-by-side:
- **Unit-mean convention:** $y_i = N_i / \bar{N} = 1 + A_{\mathrm{phys}}\cos(2\Delta\Phi_i)$
- **Sum-shifted $N_{\mathrm{bins}}$-bin convention:** $y_i^{(N_{\mathrm{bins}})} = 1 + (N_i - \bar{N}) / \sum_{j=1}^{N_{\mathrm{bins}}} N_j = 1 + (A_{\mathrm{phys}} / N_{\mathrm{bins}})\cos(2\Delta\Phi_i)$.

---

## 2. Repository Structure

```text
├── pyproject.toml
├── README.md
├── results/
│   ├── ppb_theory_predictions.json
│   ├── star_pau_rp_benchmark.json
│   ├── kinematic_acceptance_scan.json
│   ├── fig1_ppb_physical_mechanisms.png
│   ├── fig2_kinematic_threshold_deadzones.png
│   └── fig3_unpolarized_generator_comparison.png
├── src/ppb_rho_anisotropy/
│   ├── __init__.py
│   ├── cli.py                 # Unified CLI entrypoint (`ppb-rho-anisotropy`)
│   ├── theory.py              # Coordinate-space joint (B, q_T) QCD+QED solver
│   ├── star_pau_benchmark.py  # STAR 200 GeV p+Au Roman-Pot benchmark
│   ├── kinematics.py          # Relativistic 4-vector unpolarized fiducial acceptance study
│   └── plotting.py            # Diagnostic figure generator (public benchmarks only)
└── tests/
    ├── test_physics_calculations.py
    └── test_no_unpublished_cms_data.py
```

---

## 3. Installation & Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run the complete calculation & figure pipeline
ppb-rho-anisotropy --output-dir results all --n-events 3000000 --n-bins 14 --seed 20261215

# Run physics validation & zero-unpublished-data hygiene tests
pytest -v
```

Individual subcommands can also be executed separately:

```bash
ppb-rho-anisotropy --output-dir results theory
ppb-rho-anisotropy --output-dir results star-benchmark
ppb-rho-anisotropy --output-dir results kinematics --n-events 3000000
ppb-rho-anisotropy --output-dir results plots
```

---

## 4. Published Literature References

1. **STAR Collaboration**, *Tomography of ultrarelativistic nuclei with polarized photon-gluon collisions*, Sci. Adv. **9** (2023) eabq3903, [arXiv:2204.01625](https://arxiv.org/abs/2204.01625).
2. **ALICE Collaboration**, *Measurement of the impact-parameter dependent azimuthal anisotropy in coherent $\rho^0$ photoproduction in Pb–Pb collisions at $\sqrt{s_{\mathrm{NN}}} = 5.02\ \mathrm{TeV}$*, Phys. Lett. B **858** (2024) 139017, [arXiv:2405.14525](https://arxiv.org/abs/2405.14525).
3. **CMS Collaboration**, *Measurement of exclusive $\rho(770)^0$ photoproduction in ultraperipheral pPb collisions at $\sqrt{s_{\mathrm{NN}}} = 5.02\ \mathrm{TeV}$*, Eur. Phys. J. C **79** (2019) 702, [arXiv:1902.01339](https://arxiv.org/abs/1902.01339).
4. **ZEUS Collaboration**, * Exclusive electroproduction of $\rho^0$ and $J/\psi$ mesons at HERA*, Eur. Phys. J. C **14** (2000) 213, [arXiv:hep-ex/9910038](https://arxiv.org/abs/hep-ex/9910038).
5. **H. Xing, C. Zhang, J. Zhou, Y.-J. Zhou**, *Through the lens of gluon tomography: $\cos 2\phi$ azimuthal asymmetry in exclusive $\rho^0$ production*, JHEP **10** (2020) 064, [arXiv:2006.05490](https://arxiv.org/abs/2006.05490).
6. **Y. Hagiwara, Y. Hatta, R. Pasechnik, M. Tasevsky, O. Teryaev**, *Accessing the gluon Wigner distribution in ultraperipheral $pA$ collisions*, Phys. Rev. D **96** (2017) 034009, [arXiv:1706.01765](https://arxiv.org/abs/1706.01765).
7. **H. Mäntysaari, F. Salazar, B. Schenke**, *Nuclear geometry at high energy from exclusive vector meson production*, Phys. Lett. B **831** (2022) 137217, [arXiv:2201.05071](https://arxiv.org/abs/2201.05071).
8. **Y. Hatta, B.-W. Xiao, F. Yuan, J. Zhou**, *Azimuthal angular asymmetry of soft gluon radiation in jet production*, Phys. Rev. Lett. **126** (2021) 142001, [arXiv:2010.10774](https://arxiv.org/abs/2010.10774).
9. **S. R. Klein, J. Nystrand, J. Seger, Y. Gorbunov, J. Butterworth**, *STARlight: A Monte Carlo simulation program for ultra-peripheral collisions of relativistic ions*, Comput. Phys. Commun. **212** (2017) 258, [arXiv:1607.03838](https://arxiv.org/abs/1607.03838).
