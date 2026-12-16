# Exclusive ρ⁰ → π⁺π⁻ Azimuthal Anisotropy Predictions in pPb Collisions at 8.16 TeV

Coordinate-space QCD+QED spin-density calculations and relativistic 4-vector fiducial-acceptance simulations for $`\cos(2\Delta\Phi)`$ azimuthal modulations in ultra-peripheral $`p\mathrm{Pb} \to p + \rho^0(\to \pi^+\pi^-) + \mathrm{Pb}`$ collisions at $`\sqrt{s_{\mathrm{NN}}} = 8.16\,\mathrm{TeV}`$.

> [!NOTE]
> **Data Policy & Provenance:** This repository contains theoretical calculations, standalone relativistic 4-vector Monte Carlo decay/acceptance simulations, and comparisons against **published** peer-reviewed measurements (ALICE 2024, STAR 2023, ZEUS 1998, and CMS 2019 5.02 TeV). It contains **zero unpublished experimental data**. Every numerical input parameter is traced to its published source below; static hygiene tests (`tests/test_data_policy_hygiene.py`) screen tracked file extensions, text patterns, and finite JSON outputs.

---

## 1. Observables & Frame Definitions

For exclusive dipion photoproduction $`\rho^0 \to \pi^+\pi^-`$, the laboratory transverse-momentum sum and difference vectors are

```math
\vec{q}_{\mathrm{T}} \equiv \vec{p}_{\mathrm{T}}^{\,+} = \vec{p}_{\mathrm{T}}(\pi^+) + \vec{p}_{\mathrm{T}}(\pi^-), \qquad \vec{d}_{\mathrm{T}} \equiv \vec{p}_{\mathrm{T}}^{\,-} = \vec{p}_{\mathrm{T}}(\pi^+) - \vec{p}_{\mathrm{T}}(\pi^-), \qquad \cos\Delta\Phi = \frac{\vec{q}_{\mathrm{T}} \cdot \vec{d}_{\mathrm{T}}}{q\,d}
```

where $`q = \lvert\vec{q}_{\mathrm{T}}\rvert`$ and $`d = \lvert\vec{d}_{\mathrm{T}}\rvert`$, with random charge-assignment symmetrization ($`\pi^+ \leftrightarrow \pi^-`$) cancelling odd P-wave interference harmonics. Because a transverse boost from the $`\rho^0`$ rest frame ($`\gamma_{\mathrm{T}} = \sqrt{1 + q^2 / M_{\pi\pi}^2}`$) stretches the decay component parallel to $`\vec{q}_{\mathrm{T}}`$—producing an uncut laboratory baseline $`2(\gamma_{\mathrm{T}} - 1)/(\gamma_{\mathrm{T}} + 1) > 0`$ even for uniform rest-frame azimuth $`\phi^*`$—this package explicitly distinguishes two observables and bridges them via 4-vector decay propagation:

1. **Intrinsic $`\rho^0`$ rest-frame linear-polarization asymmetry** (`theory.py`):
   ```math
   A_{\mathrm{intr}}(q_{\mathrm{T}}, y_{\mathrm{lab}}) \equiv \frac{\sigma_\parallel(q_{\mathrm{T}}, y_{\mathrm{lab}}) - \sigma_\perp(q_{\mathrm{T}}, y_{\mathrm{lab}})}{\sigma_\parallel(q_{\mathrm{T}}, y_{\mathrm{lab}}) + \sigma_\perp(q_{\mathrm{T}}, y_{\mathrm{lab}})}
   ```
   controlling the rest-frame spin-density decay distribution $`W(\theta^*, \phi^*) \propto \sin^2\theta^*\,[1 + A_{\mathrm{intr}}\cos(2\phi^*)]`$ relative to $`\hat{q}_{\mathrm{T}}`$.
2. **Laboratory two-pion azimuthal moment** (`kinematics.py`):
   ```math
   A_2^{\mathrm{lab}} \equiv 2\langle\cos(2\Delta\Phi)\rangle
   ```
   evaluated directly on boosted $`\pi^+\pi^-`$ 4-vectors before and after fiducial selections, alongside the linear discrete-Fourier $`N_{\mathrm{bins}}`$-bin harmonic estimator $`A_2^{\mathrm{bin}}`$ and its exact sum-shifted scaling $`A_2^{\mathrm{sum}(N_{\mathrm{bins}})} \equiv A_2^{\mathrm{bin}} / N_{\mathrm{bins}}`$.

---

## 2. Coordinate-Space Spin-Density Theory (`src/ppb_rho_anisotropy/theory.py`)

At impact parameter $`\vec{B}`$ (with the $`\mathrm{Pb}`$ nucleus at $`\vec{0}`$ and the proton at $`\vec{B}`$), the vector-meson production amplitude sums both photon-exchange directions coherently:

```math
\mathcal{M}^i(\vec{B}, \vec{q}_{\mathrm{T}}) = e^{-i\vec{q}_{\mathrm{T}}\cdot\vec{B}}\int \frac{\mathrm{d}^2 u_\perp}{(2\pi)}\, e^{-i\vec{q}_{\mathrm{T}}\cdot\vec{u}_\perp}\, E_{\mathrm{Pb}}^j(x_\gamma^{\mathrm{Pb}}, \vec{B} + \vec{u}_\perp)\,\widetilde{\mathcal{A}}_p^{ji}(\vec{u}_\perp) + \int \frac{\mathrm{d}^2 u_\perp}{(2\pi)}\, e^{-i\vec{q}_{\mathrm{T}}\cdot\vec{u}_\perp}\, E_p^j(x_\gamma^p, \vec{u}_\perp - \vec{B})\,\widetilde{\mathcal{A}}_{\mathrm{Pb}}^{ji}(\vec{u}_\perp)
```

Key numerical and physical ingredients:

- **Opposite-sign longitudinal momentum fractions:** $`x_{\gamma,1} = (m_{\mathrm{T}}/\sqrt{s_{\mathrm{NN}}})e^{-Y_{\mathrm{cm}}}`$, $`x_{g,2} = (m_{\mathrm{T}}/\sqrt{s_{\mathrm{NN}}})e^{+Y_{\mathrm{cm}}}`$ (and swapped for channel 2) with $`m_{\mathrm{T}} = \sqrt{M_\rho^2 + q_{\mathrm{T}}^2}`$, satisfying $`x_\gamma x_g = m_{\mathrm{T}}^2 / s_{\mathrm{NN}}`$ identically in both channels.
- **Two-pole regulated Weizsäcker–Williams electric field:** Exact closed-form modified-Bessel solution for the proton dipole form factor $`G_E(Q^2) = (1 + Q^2 / 0.71\,\mathrm{GeV}^2)^{-2}`$, and analytical two-pole subtraction ($`\Lambda^2 = 0.04\,\mathrm{GeV}^2`$) plus smooth $`\mathcal{O}(k^{-6})`$ Hankel remainder for heavy nuclei—accurate across both the near field ($`r \sim R_A`$) and the asymptotic Coulomb tail ($`B \le 1.6 \times 10^5\,\mathrm{fm}`$).
- **Analytical Fourier–Bessel fast-phase integration:** The rapidly oscillating interference cross-term $`\int_0^{2\pi}\mathrm{d}\phi_B\,e^{-iqB\cos\phi_B}\,\mathcal{M}_1\mathcal{M}_2^*`$ is integrated analytically via angular Fourier harmonics and Bessel functions $`(-i)^{\lvert m\rvert} J_{\lvert m\rvert}(qB)`$, eliminating large-$`qB`$ quadrature aliasing and grid-origin sensitivity.
- **Consistent diffractive proton slope:** $`A_0(\Delta) \propto \exp(-\frac{1}{2} b_{\rho p}\Delta^2)`$ so that $`-\mathrm{d}\ln\lvert A_0\rvert^2 / \mathrm{d}\lvert t\rvert \equiv b_{\rho p}`$, with nominal $`b_{\rho p} = 10.9\,\mathrm{GeV}^{-2}`$ ([ZEUS 1998](https://arxiv.org/abs/hep-ex/9712020), p. 23) scanned across $`[9.2, 11.9]\,\mathrm{GeV}^{-2}`$ to span the linear slope $`b = 9.2 \pm 0.7\,\mathrm{GeV}^{-2}`$ of [CMS 2019](https://arxiv.org/abs/1902.01339) (p. 16) through ZEUS $`+1\sigma`$.
- **Cumulative model tiers (non-additive):**
  1. **Baseline 2-source eikonal:** Linearly polarized quasi-real photons ($`\vec{E}_\perp \parallel \vec{r}_\perp`$) with optical-Glauber non-interaction survival $`P_{\mathrm{nohad}}(B) = \exp[-\sigma_{\mathrm{NN}} A_{\mathrm{Pb}} T_{\mathrm{Pb}}(B)]`$ and coherent $`\gamma_{\mathrm{Pb}}p + \gamma_p\mathrm{Pb}`$ interference.
  2. **+ Exploratory non-forward quark-dipole phase:** Retains the off-forward light-cone dipole factor $`e^{i(z - 1/2)\vec{\Delta}_\perp\cdot\vec{r}_\perp}`$ via coordinate-space $`J_2(\Delta u)`$ tensor convolution with $`\vec{\Delta}_\perp = \vec{q}_{\mathrm{T}} - \vec{k}_\perp`$, benchmarked separately against ZEUS HERA $`-2r^{04}_{1-1}`$.
  3. **+ Exploratory elliptic-gluon GTMD tier:** Uncalibrated impact-parameter-correlated elliptic dipole ansatz parameterized by $`\kappa_{\mathrm{ell}} = 1/9`$ as an upper-tier model sensitivity variation (with soft-photon QED recoil $`\rho^0 \to \pi^+\pi^-\gamma_{\mathrm{soft}}`$ reported separately and not added to $`A_{\mathrm{intr}}`$).

![Figure 1: Intrinsic rho0 spin-density tiers in pPb at 8.16 TeV](results/fig1_ppb_physical_mechanisms.png)

**Figure 1:** (a) Rapidity-integrated ($`\lvert y_{\mathrm{lab}}\rvert \le 2.4`$, 9-node grid) intrinsic $`\rho^0`$ rest-frame polarization $`A_{\mathrm{intr}}(q_{\mathrm{T}})`$ in $`p\mathrm{Pb}`$ at $`\sqrt{s_{\mathrm{NN}}} = 8.16\,\mathrm{TeV}`$ across the three cumulative model tiers; shaded bands show the exact computed envelope over $`b_{\rho p} \in [9.2, 11.9]\,\mathrm{GeV}^{-2}`$. (b) Rapidity dependence across $`y_{\mathrm{lab}} \in \{-1.8, 0.0, +1.8\}`$ alongside the qualitative ALICE Pb–Pb `0n0n` benchmark, and coherent nuclear-target fraction $`f(\gamma_p\mathrm{Pb}) = \sigma_2 / (\sigma_1 + \sigma_2)`$.

#### Table 1: External Published Benchmarks & Contextual Comparisons

| System & Kinematic Domain | Observable | This Calculation | Published Measurement (stat. ± syst.) | Scope & Reference |
| :--- | :--- | :---: | :---: | :--- |
| **ALICE Pb–Pb 5.02 TeV** (`0n0n`, $`\lvert y\rvert < 0.8`$, $`q < 0.10\,\mathrm{GeV}`$) | $`A_{\mathrm{intr}}`$ (eikonal) | `+0.0303` | `+0.028 ± 0.011 ± 0.003` | Qualitative spin-density check · [Phys. Lett. B 858 (2024) 139017](https://arxiv.org/abs/2405.14525) |
| **ALICE Pb–Pb 5.02 TeV** (`XnXn`, $`\lvert y\rvert < 0.8`$, $`q < 0.10\,\mathrm{GeV}`$) | $`A_{\mathrm{intr}}`$ (eikonal) | `+0.3070` | `+0.250 ± 0.060 ± 0.030` | Qualitative spin-density check · [Phys. Lett. B 858 (2024) 139017](https://arxiv.org/abs/2405.14525) |
| **ZEUS HERA γp → ρ⁰p** ($`\langle W_{\gamma p}\rangle = 71.7\,\mathrm{GeV}`$, $`\lvert t\rvert < 0.50\,\mathrm{GeV}^2`$) | $`-2 r^{04}_{1-1}`$ | `+0.0106` | `+0.020 ± 0.020 ± 0.020` | Dedicated HERA helicity-flip check · [Eur. Phys. J. C 2 (1998) 247](https://arxiv.org/abs/hep-ex/9712020) |
| **STAR p+Au 200 GeV** ($`q < 0.060\,\mathrm{GeV}`$, $`0.65 < M_{\pi\pi} < 0.90\,\mathrm{GeV}`$) | $`A_2^{\mathrm{lab}}`$ (TPC cuts) | `+0.0114 ± 0.0074` (untagged)<br>`-0.0348 ± 0.0119` (param. tag) | `-0.005 ± 0.012 ± 0.009` | Contextual / exploratory (Run-15 RP aperture untabulated) · [Sci. Adv. 9 (2023) eabq3903](https://arxiv.org/abs/2204.01625) |

#### Table 2: Converged Intrinsic Spin-Density Predictions $`A_{\mathrm{intr}}`$ in pPb at 8.16 TeV ($`\lvert y_{\mathrm{lab}}\rvert \le 2.4`$)

Each window integrates numerator and denominator cross sections separately with exact endpoint interpolation (`[9.2, 11.9] GeV⁻²` proton-slope scan range in brackets):

| $`q_{\mathrm{T}}`$ Window | $`f(\gamma_p\mathrm{Pb})`$ | Single-Source $`\gamma_{\mathrm{Pb}}p`$ | Baseline 2-Source Eikonal | + Non-Forward Dipole Tier | + Exploratory GTMD Tier | Separate Soft-γ Recoil Est. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Coherent-enhanced** ($`0.001 \le q_{\mathrm{T}} \le 0.060\,\mathrm{GeV}`$) | `59.3%` | `< +0.0001` | `+0.0805` [`+0.0803, +0.0805`] | `+0.0806` | `+0.0810` [`+0.0808, +0.0810`] | `< +0.0001` |
| **Mass-wide control** ($`0.001 \le q_{\mathrm{T}} \le 0.140\,\mathrm{GeV}`$) | `28.8%` | `< +0.0001` | `+0.0484` | `+0.0493` | `+0.0531` | `< +0.0001` |
| **Proton-diffractive bulk** ($`0.150 \le q_{\mathrm{T}} \le 0.550\,\mathrm{GeV}`$) | `0.35%` | `+0.0001` | `+0.0045` [`+0.0040, +0.0048`] | `+0.0164` [`+0.0162, +0.0167`] | `+0.0384` [`+0.0368, +0.0416`] | `< +0.0001` |
| **Full grid** ($`0.001 \le q_{\mathrm{T}} \le 0.800\,\mathrm{GeV}`$) | `7.60%` | `+0.0001` | `+0.0157` | `+0.0256` | `+0.0415` | `< +0.0001` |

Across all tested windows $`0.001 \le q_{\mathrm{T}} \le 0.800\,\mathrm{GeV}`$ and rapidities $`\lvert y_{\mathrm{lab}}\rvert \le 2.4`$, the cumulative intrinsic polarization $`A_{\mathrm{intr}}`$ remains positive.

---

## 3. Relativistic Dead-Zone Envelope, Söding Line Shape & Decay Propagation (`src/ppb_rho_anisotropy/kinematics.py`)

### A. Boost-Included Two-Sided Relativistic Envelope

From exact 2D transverse kinematics $`\vec{p}_{\mathrm{T}}(\pi^\pm) = \frac{1}{2}(\vec{q}_{\mathrm{T}} \pm \vec{d}_{\mathrm{T}})`$, the softer pion satisfies $`4 p_{\mathrm{T},\mathrm{sub}}^2 = q^2 + d^2 - 2 q d c`$ where $`c = \lvert\cos\Delta\Phi\rvert`$. Including the transverse Lorentz boost at dipion mass $`M = M_{\pi\pi}`$ stretches the maximum transverse difference to

```math
d_{\max}(q, c, M) = \frac{\sqrt{M^2 - 4 m_\pi^2}}{\sqrt{1 - q^2 c^2 / (M^2 + q^2)}}
```

Under the opening-angle cut $`\Delta\phi_{\pi\pi} \ge \pi/2 \iff d \ge q`$ and single-track threshold $`p_{\mathrm{T},\mathrm{sub}} > p_{\mathrm{T},\min}`$, accepted events at mass $`M`$ must satisfy $`d_{\max}(q, c, M) \ge q`$ and $`q^2 + d_{\max}^2 - 2 q d_{\max} c > 4 p_{\mathrm{T},\min}^2`$, confining $`c`$ to a closed-form two-sided interval $`c \in [c_{\min}(q, M), c_{\max}(q, M)]`$ (verified with **0 violations across all 5,611,679 accepted fiducial events** in regression testing).

For $`p_{\mathrm{T},\min} = 0.20\,\mathrm{GeV}`$, collinear configurations ($`c = 1`$) become kinematically excluded above a mass-dependent threshold $`q_{\mathrm{col}}(M)`$:
- $`M = 0.6000\,\mathrm{GeV}`$: $`q_{\mathrm{col}} = 0.1468\,\mathrm{GeV}`$
- $`M = M_\rho = 0.7685\,\mathrm{GeV}`$: $`q_{\mathrm{col}} = 0.4128\,\mathrm{GeV}`$
- $`M = 0.9500\,\mathrm{GeV}`$: $`q_{\mathrm{col}} = 0.7672\,\mathrm{GeV}`$

Consequently, in a mass-integrated acceptance map over $`0.60 \le M_{\pi\pi} \le 0.95\,\mathrm{GeV}`$, the region $`0.147 < q < 0.767\,\mathrm{GeV}`$ exhibits progressive low-mass depletion around $`\Delta\Phi = 0, \pm\pi`$ before reaching strict mass-wide zero acceptance above $`0.767\,\mathrm{GeV}`$. Conversely, the low-$`q`$ control window **$`q < 0.14\,\mathrm{GeV}`$ across $`0.60 \le M_{\pi\pi} \le 0.95\,\mathrm{GeV}`$ and $`\lvert\eta_{\pi^\pm}\rvert < 2.4`$** lies strictly below $`q_{\mathrm{col}}(0.60\,\mathrm{GeV}) = 0.1468\,\mathrm{GeV}`$ and is free of transverse-threshold holes across the entire dipion mass range.

### B. ZEUS / CMS Söding + Relativistic P-Wave Breit–Wigner Line Shape

Dipion masses are sampled from the shared dimensional amplitude ([ZEUS 1998](https://arxiv.org/abs/hep-ex/9712020) Eq. 15; [CMS 2019](https://arxiv.org/abs/1902.01339) Eq. 1)

```math
\mathcal{A}_{\pi\pi}(m) = \frac{\sqrt{m M_\rho \Gamma(m)}}{m^2 - M_\rho^2 + i M_\rho \Gamma(m)} + \frac{B}{A}, \qquad \left[\mathcal{A}_{\pi\pi}\right] = \mathrm{GeV}^{-1/2}
```

with nominal $`B/A = -0.50\,\mathrm{GeV}^{-1/2}`$ ([CMS 2019](https://arxiv.org/abs/1902.01339), p. 11: $`\lvert B/A\rvert = 0.50 \pm 0.06\,\mathrm{GeV}^{-1/2}`$), producing constructive interference below $`M_\rho`$ and destructive interference above $`M_\rho`$ ($`\langle M_{\pi\pi}\rangle = 0.751\,\mathrm{GeV}`$ on $`[0.60, 0.95]\,\mathrm{GeV}`$). Varying $`B/A \in [-0.73, 0.00]\,\mathrm{GeV}^{-1/2}`$ (from ZEUS 1998 Table 1 to pure Breit–Wigner) shifts the unpolarized Pomeron ($`b = 10.9\,\mathrm{GeV}^{-2}`$) fiducial moment across $`A_2^{\mathrm{lab}} \in [-0.240, -0.171]`$.

![Figure 2: Unpolarized daughter-pT threshold sculpting and mass-dependent dead-zone envelopes](results/fig2_kinematic_threshold_deadzones.png)

**Figure 2:** (a) Unpolarized laboratory moment $`A_2^{\mathrm{lab}} = 2\langle\cos 2\Delta\Phi\rangle`$ (left axis, unclipped) and scaled $`A_2^{\mathrm{lab}}/14`$ (right axis) versus daughter track $`p_{\mathrm{T},\min}`$ across four unpolarized baselines. (b) Differential $`A_2^{\mathrm{lab}}(q)`$ versus pair $`q = p_{\mathrm{T}}(\pi^+\pi^-)`$, highlighting the mass-wide hole-free window $`q < 0.14\,\mathrm{GeV}`$. (c) Mass-integrated 2D acceptance in $`\lvert\eta\rvert < 2.4`$ for $`p_{\mathrm{T}}^{\mathrm{trk}} > 0.20\,\mathrm{GeV}`$ (bins with $`N < 25`$ masked in gray), overlaid with boost-included relativistic contours for $`M_{\pi\pi} \in \{0.60, 0.7685, 0.95\}\,\mathrm{GeV}`$.

![Figure 3: Unpolarized and theory-polarized 4-vector decay comparison in matched A2_lab observable](results/fig3_unpolarized_generator_comparison.png)

**Figure 3:** (a) Unit-mean laboratory $`\Delta\Phi`$ yields (`N_bins = 14`) for uncut decay, four unpolarized fiducial baselines, and the fiducial distribution after propagating upper-tier `pPb` theory polarization $`A_{\mathrm{intr}}(q, y)`$ through 4-vector decay. (b) Direct comparison in the same laboratory observable $`A_2^{\mathrm{lab}} = 2\langle\cos 2\Delta\Phi\rangle`$ showing MC statistical error bars, computed Söding ($`B/A \in [-0.73, 0]`$) and theory-tier envelopes, and contextual published STAR / ZEUS measurements.

#### Table 3: Unpolarized 4-Vector Baselines ($`A_{\mathrm{intr}} = 0`$, $`0.60 \le M_{\pi\pi} \le 0.95\,\mathrm{GeV}`$, $`\lvert\eta\rvert < 2.4`$, $`\Delta\phi_{\pi\pi} \ge \pi/2`$)

| Parametric Unpolarized Model | Rest-Frame $`2\langle\cos 2\phi^*\rangle`$ | No Track-$`p_{\mathrm{T}}`$ Cut $`A_2^{\mathrm{lab}}`$ | Fiducial ($`p_{\mathrm{T}}^{\mathrm{trk}} > 0.20\,\mathrm{GeV}`$) Unbinned $`A_2^{\mathrm{lab}}`$ | Fiducial Binned $`A_2^{\mathrm{bin}}`$ (`14` bins) | Fiducial $`A_2^{\mathrm{sum}(14)} \equiv A_2^{\mathrm{bin}}/14`$ | Fiducial Unbinned $`A_4^{\mathrm{lab}}`$ | Fiducial Acceptance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`starlight_like_dipole`** (energy-dep. $`k_\gamma(y)`$, dipole $`F_p`$, $`\sin^2\theta^*`$) | `-0.0003 ± 0.0008` | `+0.1345 ± 0.0011` | **`-0.2681 ± 0.0012`** | `-0.2603 ± 0.0012` | `-0.01859 ± 0.00009` | `-0.1549 ± 0.0013` | `41.8%` |
| **`pomeron_slope_sin2`** ($`b = 10.9\,\mathrm{GeV}^{-2}`$, $`\sin^2\theta^*`$) | `-0.0014 ± 0.0008` | `+0.0501 ± 0.0011` | **`-0.2206 ± 0.0011`** | `-0.2131 ± 0.0011` | `-0.01522 ± 0.00008` | `-0.0820 ± 0.0012` | `49.2%` |
| **`pomeron_slope_isotropic`** ($`b = 10.9\,\mathrm{GeV}^{-2}`$, isotropic) | `-0.0001 ± 0.0008` | `+0.0403 ± 0.0011` | **`-0.2757 ± 0.0013`** | `-0.2665 ± 0.0013` | `-0.01904 ± 0.00009` | `-0.0642 ± 0.0013` | `38.8%` |
| **`coherent_pb_b400`** ($`b = 400\,\mathrm{GeV}^{-2}`$, $`p`$-emitter $`\gamma_p\mathrm{Pb}`$) | `+0.0012 ± 0.0008` | `+0.0109 ± 0.0011` | **`-0.0314 ± 0.0011`** | `-0.0303 ± 0.0011` | `-0.00217 ± 0.00008` | `-0.0088 ± 0.0011` | `57.1%` |

#### Table 4: Propagation of `theory.py` Spin-Density Tiers Through 4-Vector $`\rho^0 \to \pi^+\pi^-`$ Decay (`pomeron_slope_sin2` kinematics)

| Spin-Density Tier Injected into Rest Frame | Rest-Frame $`2\langle\cos 2\phi^*\rangle`$ | Uncut Lab $`A_2^{\mathrm{lab}}`$ | Fiducial ($`p_{\mathrm{T}}^{\mathrm{trk}} > 0.20\,\mathrm{GeV}`$) $`A_2^{\mathrm{lab}}`$ | Shift $`\Delta A_2^{\mathrm{lab}}`$ vs. Unpolarized | Hole-Free Control ($`q < 0.14\,\mathrm{GeV}`$, Fiducial) $`A_2^{\mathrm{lab}}`$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Unpolarized baseline** ($`A_{\mathrm{intr}} = 0`$) | `+0.0011` | `+0.0737 ± 0.0012` | `-0.2167 ± 0.0016` | `0.0000` | `-0.0272 ± 0.0035` |
| **Baseline 2-source eikonal** $`A_{\mathrm{intr}}(q, y)`$ | `+0.0128` | `+0.0853 ± 0.0012` | **`-0.2024 ± 0.0016`** | `+0.0143` | **`+0.0136 ± 0.0035`** |
| **+ Non-forward quark-dipole** $`A_{\mathrm{intr}}(q, y)`$ | `+0.0237` | `+0.0962 ± 0.0012` | **`-0.1964 ± 0.0016`** | `+0.0203` | **`+0.0135 ± 0.0035`** |
| **+ Exploratory elliptic GTMD** $`A_{\mathrm{intr}}(q, y)`$ | `+0.0404` | `+0.1128 ± 0.0012` | **`-0.1786 ± 0.0016`** | `+0.0381` | **`+0.0201 ± 0.0035`** |

---

## 4. Repository Structure & Reproduction

```text
├── pyproject.toml             # Requires Python >= 3.10, NumPy >= 2.0, SciPy >= 1.11, Matplotlib >= 3.7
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
│   ├── cli.py                 # Validated CLI entrypoint (`ppb-rho-anisotropy`)
│   ├── theory.py              # Fourier-Bessel coordinate-space spin-density solver
│   ├── star_pau_benchmark.py  # Exploratory joint-vector STAR 200 GeV p+Au study
│   ├── kinematics.py          # Relativistic 4-vector decay, Söding line shape & dead-zone study
│   └── plotting.py            # Diagnostic figure generator from saved JSON outputs
└── tests/
    ├── test_data_policy_hygiene.py
    └── test_physics_calculations.py
```

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run the complete calculation, decay-propagation & figure pipeline
ppb-rho-anisotropy --output-dir results all --n-events 3000000 --n-bins 14 --seed 20261215

# Run all 10 physics regression & static hygiene tests
pytest -v
```

---

## 5. Published Literature References

1. **STAR Collaboration**, *Tomography of ultrarelativistic nuclei with polarized photon-gluon collisions*, Sci. Adv. **9** (2023) eabq3903, [arXiv:2204.01625](https://arxiv.org/abs/2204.01625).
2. **ALICE Collaboration**, *Measurement of the impact-parameter dependent azimuthal anisotropy in coherent ρ⁰ photoproduction in Pb–Pb collisions at 5.02 TeV*, Phys. Lett. B **858** (2024) 139017, [arXiv:2405.14525](https://arxiv.org/abs/2405.14525).
3. **CMS Collaboration**, *Measurement of exclusive ρ(770)⁰ photoproduction in ultraperipheral pPb collisions at 5.02 TeV*, Eur. Phys. J. C **79** (2019) 702, [arXiv:1902.01339](https://arxiv.org/abs/1902.01339).
4. **ZEUS Collaboration**, *Elastic and proton-dissociative ρ⁰ photoproduction at HERA*, Eur. Phys. J. C **2** (1998) 247, [arXiv:hep-ex/9712020](https://arxiv.org/abs/hep-ex/9712020).
5. **ZEUS Collaboration**, *Exclusive electroproduction of ρ⁰ and J/ψ mesons at HERA*, Eur. Phys. J. C **14** (2000) 213, [arXiv:hep-ex/9910038](https://arxiv.org/abs/hep-ex/9910038).
6. **H. Xing, C. Zhang, J. Zhou, Y.-J. Zhou**, *Through the lens of gluon tomography: cos 2φ azimuthal asymmetry in exclusive ρ⁰ electroproduction*, JHEP **10** (2020) 064, [arXiv:2006.06206](https://arxiv.org/abs/2006.06206).
7. **Y. Hagiwara, Y. Hatta, R. Pasechnik, M. Tasevsky, O. Teryaev**, *Accessing the gluon Wigner distribution in ultraperipheral pA collisions*, Phys. Rev. D **96** (2017) 034009, [arXiv:1706.01765](https://arxiv.org/abs/1706.01765).
8. **H. Mäntysaari, F. Salazar, B. Schenke**, *Nuclear geometry at high energy from exclusive vector meson production*, Phys. Rev. D **106** (2022) 074019, [arXiv:2207.03712](https://arxiv.org/abs/2207.03712).
9. **Y. Hatta, B.-W. Xiao, F. Yuan, J. Zhou**, *Azimuthal angular asymmetry of soft gluon radiation in jet production*, Phys. Rev. Lett. **126** (2021) 142001, [arXiv:2010.10774](https://arxiv.org/abs/2010.10774).
10. **S. R. Klein, J. Nystrand, J. Seger, Y. Gorbunov, J. Butterworth**, *STARlight: A Monte Carlo simulation program for ultra-peripheral collisions of relativistic ions*, Comput. Phys. Commun. **212** (2017) 258, [arXiv:1607.03838](https://arxiv.org/abs/1607.03838).
