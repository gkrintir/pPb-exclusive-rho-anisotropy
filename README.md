# Exclusive ρ⁰ → π⁺π⁻ Azimuthal Anisotropy Predictions in pPb Collisions at 8.16 TeV

First-principles coordinate-space QCD+QED predictions and relativistic fiducial-acceptance calculations for $`\cos(2\Delta\Phi)`$ azimuthal modulations in ultra-peripheral $`p\mathrm{Pb} \to p + \rho^0(\to \pi^+\pi^-) + \mathrm{Pb}`$ collisions at $`\sqrt{s_{\mathrm{NN}}} = 8.16\,\mathrm{TeV}`$.

> [!NOTE]
> **Data Policy:** This repository contains strictly theoretical predictions, standalone relativistic 4-vector kinematic acceptance calculations, and comparisons against **published** peer-reviewed measurements (ALICE 2024, STAR 2023, ZEUS 2000, and the published CMS 2019 5.02 TeV diffractive slope). It contains **zero unpublished experimental data**.

---

## 1. Physics Overview & Theoretical Predictions

For exclusive dipion photoproduction $`\rho^0 \to \pi^+\pi^-`$, we define the transverse-momentum sum and difference vectors

```math
\vec{p}_{\mathrm{T}}^{\,+} = \vec{p}_{\mathrm{T}}(\pi^+) + \vec{p}_{\mathrm{T}}(\pi^-), \qquad \vec{p}_{\mathrm{T}}^{\,-} = \vec{p}_{\mathrm{T}}(\pi^+) - \vec{p}_{\mathrm{T}}(\pi^-), \qquad \cos\Delta\Phi = \frac{\vec{p}_{\mathrm{T}}^{\,+} \cdot \vec{p}_{\mathrm{T}}^{\,-}}{\lvert\vec{p}_{\mathrm{T}}^{\,+}\rvert\,\lvert\vec{p}_{\mathrm{T}}^{\,-}\rvert}
```

with random charge-assignment symmetrization ($`\pi^+ \leftrightarrow \pi^-`$) to cancel odd P-wave interference harmonics, and parameterize the azimuthal distribution as

```math
\frac{1}{\sigma}\frac{\mathrm{d}\sigma}{\mathrm{d}\Delta\Phi} = \frac{1}{2\pi}\Bigl[1 + A_{\mathrm{phys}}\cos(2\Delta\Phi)\Bigr]
```

### A. Coordinate-Space QCD + QED Mechanisms (`src/ppb_rho_anisotropy/theory.py`)

In asymmetric $`p\mathrm{Pb}`$ collisions, the vector-meson production amplitude at impact parameter $`\vec{B}`$ (with the $`\mathrm{Pb}`$ nucleus at $`\vec{0}`$ and the proton at $`\vec{B}`$) coherently sums both photon-exchange directions:

```math
\mathcal{M}^i(\vec{B}, \vec{q}_\perp) = e^{-i\vec{q}_\perp\cdot\vec{B}}\int \frac{\mathrm{d}^2 k_\perp}{(2\pi)^2}\, e^{i\vec{k}_\perp\cdot\vec{B}}\, E_{\mathrm{Pb}}^j(x_\gamma^{\mathrm{Pb}}, \vec{k}_\perp)\,\mathcal{A}_p^{ji}(\vec{q}_\perp - \vec{k}_\perp) + \int \frac{\mathrm{d}^2 k_\perp}{(2\pi)^2}\, e^{-i\vec{k}_\perp\cdot\vec{B}}\, E_p^j(x_\gamma^p, \vec{k}_\perp)\,\mathcal{A}_{\mathrm{Pb}}^{ji}(\vec{q}_\perp - \vec{k}_\perp)
```

To eliminate 2D FFT periodic-box aliasing from the long-range Coulomb tail, the quasi-real Weizsäcker–Williams electric field is evaluated analytically via the modified Bessel function $`\omega_{\min} K_1(\omega_{\min} r_\perp)`$ plus a short-range 1D Hankel form-factor subtraction $`[F_{\mathrm{em}}(k_\perp^2 + \omega_{\min}^2) - 1]`$. Five physical mechanisms are evaluated in full phase space:

1. **Single-source linearly polarized quasi-real photon** ($`\vec{E}_\perp \parallel \vec{k}_\perp`$) coupled with optical-Glauber hadronic non-interaction survival $`P_{\mathrm{nohad}}(B) = \exp[-\sigma_{NN} A_{\mathrm{Pb}} T_{\mathrm{Pb}}(B)]`$ in both $`\gamma_{\mathrm{Pb}} + p \to \rho^0 + p`$ and $`\gamma_p + \mathrm{Pb} \to \rho^0 + \mathrm{Pb}`$.
2. **Residual asymmetric two-source quantum interference** $`2\,\mathrm{Re}(\mathcal{M}_{\gamma_{\mathrm{Pb}} p}\,\mathcal{M}_{\gamma_p \mathrm{Pb}}^*)`$ including the double-slit phase $`e^{-i\vec{q}_\perp\cdot\vec{B}}`$.
3. **Off-forward quark-dipole double-helicity-flip amplitude** ($`s`$-channel helicity non-conservation $`-2 r^{04}_{1-1}(t)`$, retaining the finite dipole-size off-forward phase $`e^{i(z - 1/2)\vec{\Delta}_\perp\cdot\vec{r}_\perp}`$).
4. **Proton elliptic gluon Wigner / GTMD distribution** ($`1/N_c^2`$ color-domain CGC model).
5. **Final-state soft QED photon radiation recoil** ($`\rho^0 \to \pi^+\pi^- \gamma_{\mathrm{soft}}`$).

![Figure 1: Physical cos(2ΔΦ) mechanisms in pPb at 8.16 TeV and published benchmarks](results/fig1_ppb_physical_mechanisms.png)

**Figure 1:** (a) Full-phase-space physical $`\cos(2\Delta\Phi)`$ modulation amplitude $`A_{\mathrm{phys}}(p_{\mathrm{T}})`$ in $`p\mathrm{Pb}`$ collisions at $`\sqrt{s_{\mathrm{NN}}} = 8.16\,\mathrm{TeV}`$, decomposed into all five QCD+QED mechanisms and compared against published STAR $`p+\mathrm{Au}`$ (200 GeV) and ZEUS HERA $`\gamma p \to \rho^0 p`$ ($`-2r^{04}_{1-1}`$) measurements. (b) Rapidity dependence across $`y_{\mathrm{lab}} \in \{-1.6, 0.0, +1.6\}`$ (with published ALICE Pb–Pb `0n0n` benchmark) and the coherent nuclear-target fraction $`f(\gamma_p\mathrm{Pb} \to \rho^0\mathrm{Pb})`$.

#### Table 1: Validation Against Published Experimental Benchmarks

| System & Selection | Observable | This Calculation | Published Measurement | Reference |
| :--- | :--- | :---: | :---: | :--- |
| **ALICE Pb–Pb 5.02 TeV** (`0n0n`, $`p_{\mathrm{T}} < 0.10\,\mathrm{GeV}`$) | $`A_{\mathrm{phys}}`$ | `+0.041` | `+0.028 ± 0.011` | [Phys. Lett. B 858 (2024) 139017](https://arxiv.org/abs/2405.14525) |
| **ALICE Pb–Pb 5.02 TeV** (`XnXn`, $`p_{\mathrm{T}} < 0.10\,\mathrm{GeV}`$) | $`A_{\mathrm{phys}}`$ | `+0.307` | `+0.250 ± 0.060` | [Phys. Lett. B 858 (2024) 139017](https://arxiv.org/abs/2405.14525) |
| **STAR p+Au 200 GeV** (Roman-Pot $`0.15 \le p'_{\mathrm{T},p} \le 0.48\,\mathrm{GeV}`$) | $`A_{\mathrm{phys}}`$ | `+0.017` | `-0.005 ± 0.015` | [Sci. Adv. 9 (2023) eabq3903](https://arxiv.org/abs/2204.01625) |
| **ZEUS HERA γp → ρ⁰p** ($`\lvert t \rvert < 0.5\,\mathrm{GeV}^2`$) | $`-2 r^{04}_{1-1}`$ | `+0.014` to `+0.039` | `+0.020 ± 0.028` | [Eur. Phys. J. C 14 (2000) 213](https://arxiv.org/abs/hep-ex/9910038) |

#### Table 2: Full-Phase-Space Physical Predictions in pPb at 8.16 TeV (`|y_lab| < 2.4` avg.)

| Kinematic Window | $`f(\gamma_p\mathrm{Pb})`$ | Single-Source $`\gamma_{\mathrm{Pb}}p`$ | 2-Source Coherent | Off-Forward Flip $`-2r^{04}_{1-1}`$ | Elliptic Gluon GTMD | Soft-γ QED Recoil | **Total Physical** $`A_{\mathrm{phys}}`$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Coherent-enhanced** ($`p_{\mathrm{T}} < 0.06\,\mathrm{GeV}`$) | `61.4%` | `< +0.0001` | `+0.0904` | `+0.0002` | `+0.0008` | `< +0.0001` | **`+0.0907`** |
| **Proton-diffractive bulk** ($`0.15 < p_{\mathrm{T}} < 0.55\,\mathrm{GeV}`$) | `0.22%` | `< +0.0001` | `+0.0030` | `+0.0135` | `+0.0331` | `< +0.0001` | **`+0.0491`** |
| **Full integrated** ($`0 < p_{\mathrm{T}} < 0.80\,\mathrm{GeV}`$) | `4.11%` | `+0.0001` | `+0.0097` | `+0.0175` | `+0.0279` | `< +0.0001` | **`+0.0546`** |

**Key theoretical result:** Every genuine physical mechanism in $`p\mathrm{Pb}`$ at $`\sqrt{s_{\mathrm{NN}}} = 8.16\,\mathrm{TeV}`$ predicts a **positive** modulation ($`A_{\mathrm{phys}} > 0`$), opposite in sign to the kinematic single-track $`p_{\mathrm{T}}`$ threshold bias.

---

## 2. Single-Track pT Threshold Sculpting & Zero-Acceptance Dead Zones (`src/ppb_rho_anisotropy/kinematics.py`)

From exact 2D transverse kinematics $`\vec{p}_{\mathrm{T}}(\pi^\pm) = \frac{1}{2}(\vec{p}_{\mathrm{T}}^{\,+} \pm \vec{p}_{\mathrm{T}}^{\,-})`$, the softer daughter pion satisfies

```math
\left(p_{\mathrm{T},\mathrm{sub}}\right)^2 = \frac{1}{4}\Bigl[(p_{\mathrm{T}}^+)^2 + (p_{\mathrm{T}}^-)^2 - 2\,p_{\mathrm{T}}^+\,p_{\mathrm{T}}^-\,\lvert\cos\Delta\Phi\rvert\Bigr]
```

Imposing a single-track threshold $`\min(p_{\mathrm{T}}(\pi^+), p_{\mathrm{T}}(\pi^-)) > p_{\mathrm{T},\min}`$ places a hard upper bound at dipion mass $`M_{\pi\pi}`$ (where $`p_{\mathrm{T}}^- \le 2p^* = \sqrt{M_{\pi\pi}^2 - 4 m_\pi^2}`$):

```math
\lvert\cos\Delta\Phi\rvert < \lvert\cos\Delta\Phi\rvert_{\max}(p_{\mathrm{T}}^+, M_{\pi\pi}) = \frac{(p_{\mathrm{T}}^+)^2 + (2p^*)^2 - 4 p_{\mathrm{T},\min}^2}{2\,p_{\mathrm{T}}^+\,(2p^*)}
```

Whenever $`\lvert\cos\Delta\Phi\rvert_{\max} < 1`$ (which sets in around the $`\rho^0`$ peak for $`p_{\mathrm{T}}^+ > 2p^* - 2p_{\mathrm{T},\min} = 0.317\,\mathrm{GeV}`$ at $`p_{\mathrm{T},\min} = 0.20\,\mathrm{GeV}`$), collinear configurations near $`\Delta\Phi = 0`$ and $`\pm\pi`$ fall into **exact zero-acceptance dead zones** ($`\varepsilon_{\mathrm{acc}} = 0`$) that multiplicative track-efficiency weights $`1/\varepsilon_{\mathrm{trk}}`$ cannot populate. Conversely, the low-$`p_{\mathrm{T}}`$ region $`p_{\mathrm{T}}(\pi^+\pi^-) < 0.15\,\mathrm{GeV}`$ remains completely free of zero-acceptance holes for $`p_{\mathrm{T},\min} \le 0.20\,\mathrm{GeV}`$.

![Figure 2: Unpolarized daughter-pT threshold sculpting and 2D zero-acceptance dead zones](results/fig2_kinematic_threshold_deadzones.png)

**Figure 2:** (a) Spurious negative modulation $`A_{\mathrm{phys}}`$ (left axis) and 14-bin sum-shifted $`A_{\mathrm{sum}}^{(14)} = A_{\mathrm{phys}}/14`$ (right axis) induced purely by single-track $`p_{\mathrm{T},\min}`$ cuts across four unpolarized baselines. (b) Differential unpolarized bias versus pair $`p_{\mathrm{T}}(\pi^+\pi^-)`$, highlighting the dead-zone-free window $`p_{\mathrm{T}}(\pi^+\pi^-) < 0.15\,\mathrm{GeV}`$. (c) Two-dimensional fiducial acceptance $`\varepsilon(p_{\mathrm{T}}(\pi^+\pi^-), \Delta\Phi)`$ within $`\lvert\eta\rvert < 2.4`$ for $`p_{\mathrm{T}}^{\mathrm{trk}} > 0.20\,\mathrm{GeV}`$, overlaid with the analytical $`\varepsilon = 0`$ boundary.

Both azimuthal histogram normalization conventions used in the literature are output side-by-side:
- **Unit-mean convention:** $`y_i = N_i / \bar{N} = 1 + A_{\mathrm{phys}}\cos(2\Delta\Phi_i)`$
- **Sum-shifted convention** ($`N_{\mathrm{bins}}`$ bins): $`y_i^{(N_{\mathrm{bins}})} = 1 + (N_i - \bar{N}) / \sum_{j=1}^{N_{\mathrm{bins}}} N_j = 1 + (A_{\mathrm{phys}} / N_{\mathrm{bins}})\cos(2\Delta\Phi_i)`$

![Figure 3: Unpolarized generator comparison and fiducial bias vs physical scale](results/fig3_unpolarized_generator_comparison.png)

**Figure 3:** (a) Pure unpolarized generator-level $`\Delta\Phi`$ distributions before cuts and under fiducial cuts ($`\lvert\eta\rvert < 2.4`$, $`\Delta\phi_{\pi\pi} \ge \pi/2`$, $`p_{\mathrm{T}}^{\mathrm{trk}} > 0.20\,\mathrm{GeV}`$), exhibiting sharp $`\varepsilon = 0`$ dips at $`\Delta\Phi = 0, \pm\pi`$ that generate both $`A_2 < 0`$ and $`A_4 < 0`$. (b) Comparison on a common unit-mean $`A_{\mathrm{phys}}`$ scale between unpolarized fiducial threshold biases, published STAR $`p+\mathrm{Au}`$ and ZEUS HERA measurements, and 8.16 TeV $`p\mathrm{Pb}`$ QCD+QED predictions.

#### Table 3: Unpolarized 4-Vector Generator Sculpting (`|η| < 2.4`, `Δφ_ππ ≥ π/2`, `N_bins = 14`)

| Unpolarized Generator Baseline | Rest-Frame $`A(\phi^*)`$ | No Track-$`p_{\mathrm{T}}`$ Cut $`A_{\mathrm{phys}}`$ | Fiducial ($`p_{\mathrm{T}}^{\mathrm{trk}} > 0.20\,\mathrm{GeV}`$) $`A_{\mathrm{phys}}`$ | Fiducial $`A_{\mathrm{sum}}^{(14)}`$ | Fiducial 4th Harmonic $`A_{4,\mathrm{phys}}`$ | Fiducial Acceptance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`starlight_mode4`** (dipole $`F_p`$, $`\sin^2\theta^*`$) | `0.000` | `+0.069` | **`-0.192`** | `-0.0136` | `-0.112` | `46.3%` |
| **`pomeron_slope_b11_sin2`** ($`b = 11\,\mathrm{GeV}^{-2}`$, $`\sin^2\theta^*`$) | `0.000` | `+0.012` | **`-0.139`** | `-0.0099` | `-0.050` | `53.2%` |
| **`pomeron_slope_b11_isotropic`** ($`b = 11\,\mathrm{GeV}^{-2}`$, isotropic) | `0.000` | `+0.031` | **`-0.179`** | `-0.0127` | `-0.045` | `43.0%` |
| **`coherent_pb_b400`** ($`b = 400\,\mathrm{GeV}^{-2}`$, $`\gamma\mathrm{Pb}`$ target) | `0.000` | `+0.0003` | **`-0.006`** | `-0.0004` | `+0.001` | `60.2%` |

---

## 3. Repository Structure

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
    ├── test_data_policy_hygiene.py
    └── test_physics_calculations.py
```

---

## 4. Installation & Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run the complete calculation & figure pipeline
ppb-rho-anisotropy --output-dir results all --n-events 3000000 --n-bins 14 --seed 20261215

# Run physics validation & zero-unpublished-data hygiene tests
pytest -v
```

Individual subcommands can also be run independently:

```bash
ppb-rho-anisotropy --output-dir results theory
ppb-rho-anisotropy --output-dir results star-benchmark
ppb-rho-anisotropy --output-dir results kinematics --n-events 3000000
ppb-rho-anisotropy --output-dir results plots
```

---

## 5. Published Literature References

1. **STAR Collaboration**, *Tomography of ultrarelativistic nuclei with polarized photon-gluon collisions*, Sci. Adv. **9** (2023) eabq3903, [arXiv:2204.01625](https://arxiv.org/abs/2204.01625).
2. **ALICE Collaboration**, *Measurement of the impact-parameter dependent azimuthal anisotropy in coherent ρ⁰ photoproduction in Pb–Pb collisions at 5.02 TeV*, Phys. Lett. B **858** (2024) 139017, [arXiv:2405.14525](https://arxiv.org/abs/2405.14525).
3. **CMS Collaboration**, *Measurement of exclusive ρ(770)⁰ photoproduction in ultraperipheral pPb collisions at 5.02 TeV*, Eur. Phys. J. C **79** (2019) 702, [arXiv:1902.01339](https://arxiv.org/abs/1902.01339).
4. **ZEUS Collaboration**, *Exclusive electroproduction of ρ⁰ and J/ψ mesons at HERA*, Eur. Phys. J. C **14** (2000) 213, [arXiv:hep-ex/9910038](https://arxiv.org/abs/hep-ex/9910038).
5. **H. Xing, C. Zhang, J. Zhou, Y.-J. Zhou**, *Through the lens of gluon tomography: cos 2φ azimuthal asymmetry in exclusive ρ⁰ production*, JHEP **10** (2020) 064, [arXiv:2006.05490](https://arxiv.org/abs/2006.05490).
6. **Y. Hagiwara, Y. Hatta, R. Pasechnik, M. Tasevsky, O. Teryaev**, *Accessing the gluon Wigner distribution in ultraperipheral pA collisions*, Phys. Rev. D **96** (2017) 034009, [arXiv:1706.01765](https://arxiv.org/abs/1706.01765).
7. **H. Mäntysaari, F. Salazar, B. Schenke**, *Nuclear geometry at high energy from exclusive vector meson production*, Phys. Lett. B **831** (2022) 137217, [arXiv:2201.05071](https://arxiv.org/abs/2201.05071).
8. **Y. Hatta, B.-W. Xiao, F. Yuan, J. Zhou**, *Azimuthal angular asymmetry of soft gluon radiation in jet production*, Phys. Rev. Lett. **126** (2021) 142001, [arXiv:2010.10774](https://arxiv.org/abs/2010.10774).
9. **S. R. Klein, J. Nystrand, J. Seger, Y. Gorbunov, J. Butterworth**, *STARlight: A Monte Carlo simulation program for ultra-peripheral collisions of relativistic ions*, Comput. Phys. Commun. **212** (2017) 258, [arXiv:1607.03838](https://arxiv.org/abs/1607.03838).
