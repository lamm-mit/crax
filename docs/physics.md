# Physics, assumptions and units

This page describes the model that CRAX solves and the protocols used in the paper, *Isotropic Failure Without
Symmetry: Stochastic Fracture Topology Optimization Converges on and Rivals Bioinspired Architected Materials*
(Berkovich and Buehler). Read it before you interpret a number that CRAX returns. Section numbers such as S5 refer
to the paper's Supplementary Information (SI); "Methods" refers to the main text.

Contents

1. [Summary](#1-summary)
2. [Units and dimensionless groups](#2-units-and-dimensionless-groups)
3. [The periodic cell and the design field](#3-the-periodic-cell-and-the-design-field)
4. [Kinematics and loading](#4-kinematics-and-loading)
5. [Material interpolation](#5-material-interpolation)
6. [Fracture model](#6-fracture-model)
7. [Staggered solve](#7-staggered-solve)
8. [Disorder fields](#8-disorder-fields)
9. [Responses](#9-responses)
10. [Risk measure](#10-risk-measure)
11. [Optimization](#11-optimization)
12. [Differentiation](#12-differentiation)
13. [Certification protocol and statistics](#13-certification-protocol-and-statistics)
14. [Beyond the single cell](#14-beyond-the-single-cell)
15. [Regime limits](#15-regime-limits)
16. [Known pitfalls](#16-known-pitfalls)
17. [Symbols](#17-symbols)
18. [References](#18-references)

## 1. Summary

CRAX simulates a two-dimensional periodic cell of a solid–void architecture under a macroscopic uniaxial *strain*
applied along a chosen direction. Fracture is quasi-brittle and is described by a phase-field cohesive-zone model
(PF-CZM). The tensile strength and the fracture energy of the solid vary in space as correlated lognormal random fields;
each draw of these fields is a *realization*. A simulation follows the macroscopic stress–strain curve through and past
its peak, and returns the absorbed work and the peak stress. *Optimization* changes the material layout of the cell to
maximize the lower tail (conditional value-at-risk, CVaR) of the absorbed work over batches of random realizations.
*Certification* re-evaluates finished designs under one fixed, converged protocol on held-out realizations that every
compared design shares.

## 2. Units and dimensionless groups

### Code units

CRAX works in consistent code units:

| Quantity | Unit |
|---|---|
| length | cell width $L$ ($L = 1$) |
| stress, modulus, strength | an arbitrary stress unit $S$ (the production material has $`E_0 = 210\,S`$) |
| fracture energy $G_c$ | $S \cdot L$ |
| strain | dimensionless |
| absorbed work $W$, a stress integrated over strain | $S$, an energy per unit cell volume (plane strain: per unit area and unit thickness) |

### Production values

| Symbol | Meaning | Value |
|---|---|---|
| $E_0$ | Young's modulus of the solid | 210 |
| $\nu$ | Poisson's ratio | 0.3 |
| $G_0$ | fracture energy (critical energy release rate) of the solid | $8.0\times10^{-4}$ |
| $f_0$ | tensile strength of the solid | 0.32 |
| $\ell_{ch} = E_0 G_0 / f_0^2$ | Irwin characteristic length | 1.64 $L$ |
| $\ell$ | phase-field regularization length | 0.025 $L$ |
| $\ell_c$ | correlation length of the disorder fields | 0.15 $L$ |
| $e_{\max}$ | applied strain window | 0.02 |
| $V$ | volume fraction of solid | 0.35 |

CRAX-MWΩ, the CRAX-WΩ recipe re-optimized for a more brittle material, lowers only the fracture energy, to
$G_0 = 5.02\times10^{-5}$, which gives $\ell_{ch}/L = 0.10$.

### Dimensionless groups

The response of a cell is set by dimensionless groups, not by the code values themselves:

- $\ell_{ch}/L$, the brittleness of the material relative to the cell (1.64 in production). This is the group the paper
  matches when it relates simulations to a physical material.
- $f_0/E_0 = 1.52\times10^{-3}$, which sets the strain at which the solid reaches its strength ($1.1\times10^{-3}$ for a
  uniform solid under the plane-strain uniaxial strain of the cell problem). It must lie well inside the strain window
  $e_{\max}$, or the cell will not fail within the simulation. If you change $f_0/E_0$, check that the
  stress–strain curve has passed its peak before $e_{\max}$.
- $\ell/L$ and $\ell/h$, with $h$ the element size: $\ell/h = 2.5$ at resolution 100 and 5 at resolution 200.
- $\nu$; the coefficients of variation, cross-correlation and $\ell_c/L$ of the disorder fields; the volume fraction.

### Mapping code units to physical units

Choose a physical cell width $L$ (m) and a physical Young's modulus $E$ (Pa). The stress unit is then $S = E/210$, and

- tensile strength $`f_t = 0.32\,S`$, fracture energy $`G_c = 8.0\times10^{-4}\,S\,L`$, $`\ell_{ch} = 1.64\,L`$;
- a stress or a work returned by CRAX is multiplied by $S$ (Pa, or J/m³ for work), an apparent toughness $K_Q$ by
  $S\sqrt{L}$ (Pa m$`^{1/2}`$);
- strains and specific (per solid volume) ratios are unchanged.

Example: $E = 210$ GPa and $L = 1$ mm give $S = 1$ GPa, $f_t = 320$ MPa, $G_c = 800$ J/m² and $\ell_{ch} = 1.64$ mm.

To represent a given material at a given cell size, match $\ell_{ch}/L = E G_c/(f_t^2 L)$. With a measured fracture
toughness $K_{IC}$, $\ell_{ch} = (K_{IC}/f_t)^2$ in plane stress and $(1-\nu^2)(K_{IC}/f_t)^2$ in plane strain, since
then $G_c = (1-\nu^2) K_{IC}^2/E$. SI S8.1 works this out for the printed resin: $E \approx 1.9$ GPa,
$f_t = 47.6$ MPa and a literature range $K_{IC} \approx 0.4$–0.8 MPa m$`^{1/2}`$ give $\ell_{ch} \approx 0.07$–0.28 mm, or
$\ell_{ch}/L \approx 0.04$ (0.02–0.07) at the printed cell width of 4.33 mm, about 40 times more brittle relative to the
cell than the production material; the plane-strain factor $1-\nu^2$ changes these values by about 10 %, well within
the range.

## 3. The periodic cell and the design field

**Mesh.** The cell $\Omega = (0,1)^2$ is meshed by $N \times N$ bilinear quadrilateral elements (Q4) of size $h = 1/N$
with $2\times2$ Gauss quadrature. Displacement and damage are nodal fields on the same mesh; the history field lives at
the Gauss points. Designs are optimized at $N = 100$ and certified at $N = 200$. The regular hexagon cannot tile a square
cell, so it lives on a rectangular $100\times173$ cell (aspect ratio 1.730, 0.12 % from $\sqrt3$).

**Torus.** Node $(i_x, i_y)$ is identified with $(i_x \bmod N, i_y \bmod N)$, so the mesh is a torus. Periodicity is
built into the mesh, no constraint equations are needed, and cracks can cross the cell boundary and wrap around.

**Design variables, filter and projection.** Each element carries a design variable $x_e \in [10^{-3}, 1]$. A periodic
linear-hat (cone) filter of radius $r_{\min} = 2.5$ elements smooths $x$ into $\tilde\rho$, and a smoothed Heaviside
projection with threshold $\eta = 0.5$ and sharpness $\beta$ (Guest et al. 2004; Wang et al. 2011) gives the physical density

```math
\hat\rho = \frac{\tanh(\beta\eta) + \tanh\big(\beta(\tilde\rho - \eta)\big)}{\tanh(\beta\eta) + \tanh\big(\beta(1-\eta)\big)} .
```

The physics sees only $\hat\rho$. Optimization raises $\beta$ from 1 toward 1024 (Section 11).

**Binarization for evaluation.** Finished designs are binarized before certification. Two rules are used: the *support
rule* (solid wherever $\hat\rho > 0.01$ at the final $\beta$ of the optimization) for the designs optimized at
$\ell_{ch}/L = 1.64$ and for the SIMP baselines, and the *0.5 rule* for the designs optimized at $\ell_{ch}/L = 0.10$. The
binary design is then evaluated at $\beta = 1024$. Solid fractions after binarization range from 0.350 to 0.384, so
designs are compared per unit solid volume (specific values, Section 9).

## 4. Kinematics and loading

**Affine plus periodic fluctuation.** As in computational homogenization (Michel et al. 1999; Andreassen and Andreasen
2014), the displacement is split into an affine part and a periodic fluctuation,

```math
u(X) = e\,\hat\varepsilon\,X + \tilde u(X), \qquad \tilde u \ \text{periodic},
```

where $X$ are reference coordinates, $e$ is the scalar strain amplitude and $\hat\varepsilon$ the unit load direction.
The affine part cannot live on the torus; it enters equilibrium through the consistent load
$`f = \sum_k K_k(d)\,u_k^{\mathrm{aff}}`$, assembled element by element with the damaged element stiffness $K_k(d)$ and the
affine nodal displacements $u_k^{\mathrm{aff}}$. The fluctuation solves $`K(d)\,\tilde u = -f`$. On the torus only the two
rigid translations are zero modes; one node is pinned to remove them. The fluctuation carries zero mean strain by
construction.

**Load direction.** The load is a rotated uniaxial strain, in Voigt notation
$(\varepsilon_{xx}, \varepsilon_{yy}, \gamma_{xy})$:

```math
\hat\varepsilon(\phi) = (\cos^2\phi,\ \sin^2\phi,\ 2\sin\phi\cos\phi).
```

Its trace is 1 at every angle, so an isotropic solid responds identically in all directions and any dependence on $\phi$
comes from the architecture or from the discretization. This is uniaxial *strain* (zero strain transverse to the load),
not the uniaxial *stress* of a tensile test. The applied strain is rotated, not the cell. Because $\phi$ and
$\phi + 180°$ are the same load, a full *rose* is covered by $0°$–$`165°`$ in $15°$ steps.

**Macroscopic stress.** The reaction conjugate to the amplitude is
$`R = \partial\Psi/\partial e = |\Omega|\,\bar\sigma : \hat\varepsilon`$, where $\Psi$ is the degraded elastic energy of
the cell and $\bar\sigma$ the homogenized stress.
Because $\partial\Psi/\partial\tilde u = 0$ at equilibrium, this partial derivative equals the total derivative
(Hill–Mandel condition, Hill 1963), and CRAX computes it by automatic differentiation. For the unit cell, $R$ is the
homogenized normal stress along the load direction ($\bar\sigma_{xx}$ at $\phi = 0$).

**Strain control.** A softening cell has no equilibrium past its peak under stress control, so every simulation
prescribes the strain, $`e_n = n\,e_{\max}/N_s`$ for $n = 0, \dots, N_s$ load steps with $e_{\max} = 0.02$, and follows the
response through and past the peak.

## 5. Material interpolation

The projected density $\hat\rho_e$ of element $e$ sets its Young's modulus $E_e$, fracture energy $G_e$ and tensile
strength $f_e$ through the power law of solid isotropic material with penalization (SIMP; Bendsøe 1989):

```math
E_e = E_{\min} + (E_0 - E_{\min})\hat\rho_e^{\,p}, \quad
G_e = \big[G_{\min} + (G_0 - G_{\min})\hat\rho_e^{\,p}\big]\,m^G_e, \quad
f_e = \big[f_{\min} + (f_0 - f_{\min})\hat\rho_e^{\,p}\big]\,m^f_e ,
```

with $p = 3$ for all three properties and fixed floors $E_{\min} = 10^{-9}E_0$, $`G_{\min} = 0.05\,G_0`$ and
$`f_{\min} = 0.02\,f_0`$. The multipliers $m^G_e$ and $m^f_e$ are the disorder fields (Section 8); the modulus carries no
disorder. Void elements are therefore not empty but a very compliant "ersatz" material. Every comparison must use the
same floors, because the ersatz material is the only load path across a cut strut.

## 6. Fracture model

CRAX uses the phase-field cohesive-zone model of Wu (2017) in the form of Wu and Nguyen (2018), a cohesive variant of
the regularized variational approach to fracture (Francfort and Marigo 1998; Bourdin et al. 2000; Miehe et al. 2010).
The damage field $d \in [0, 1]$ (0 intact, 1 fully broken) minimizes, together with the displacement, the potential

```math
\Pi(u, d) = \int_\Omega \big(\omega(d) + k_{\mathrm{res}}\big)\,E\,\psi_1(\varepsilon(u))\,dV
  + \int_\Omega \frac{G_c}{c_\alpha}\left(\frac{\alpha(d)}{\ell} + \ell\,|\nabla d|^2\right) dV ,
```

where

- $`\psi_1 = \tfrac12\lambda_0(\mathop{\mathrm{tr}}\varepsilon)^2 + \mu_0\,\varepsilon:\varepsilon`$ is the plane-strain elastic
  energy density at unit modulus, with $\lambda_0 = \nu/[(1+\nu)(1-2\nu)]$ and $\mu_0 = 1/[2(1+\nu)]$;
- $\alpha(d) = 2d - d^2$ is the crack geometric function and $c_\alpha = \pi$ its normalization;
- $`\omega(d) = (1-d)^2 / \big[(1-d)^2 + a_1 d\,(1 - d/2)\big]`$ is the energetic degradation function for linear
  softening, with $a_1 = 4\ell_{ch}/(\pi\ell)$ ($a_1 = 83.6$ in production);
- $\ell_{ch} = E_e G_e / f_e^2$ is evaluated element by element, so the disorder enters $\omega$;
- $k_{\mathrm{res}} = 10^{-9}$ is a residual stiffness.

**Rankine drive.** Damage is driven by $Y = \langle\sigma_1\rangle_+^2/(2E_e)$, where $\sigma_1$ is the major principal
stress of the *undamaged* material at the total strain and $\langle\cdot\rangle_+$ the positive part. The full elastic
energy is degraded, without a tension–compression split. Since $\omega'(0) = -a_1$ and $\alpha'(0) = 2$, damage stays
zero until $\sigma_1$ reaches the local strength $f_e$; there is no explicit threshold. Pure compression cannot damage the
material.

**Irreversibility.** Damage can only grow, enforced in two ways: the drive is the history field $H \leftarrow \max(H, Y)$,
the largest $Y$ reached so far at each Gauss point, and the damage solve is bounded, $d_{\mathrm{prev}} \le d \le 1$,
which stops the gradient term from healing the edges of a damage band.

**Length-scale insensitivity, and its limit.** The traction–separation law of the PF-CZM does not depend on $\ell$, so
structural responses converge as $\ell \to 0$ when $\ell$ is small compared with the structure. In CRAX cells the damage
band (about $`\pi\ell \approx 0.079\,L`$ wide) is as wide as the walls (median wall thickness 0.04–0.10 $L$), and absolute
work still depends on $\ell$: halving $\ell$ raised the work of square grids by 9–16 % at every wall thickness, and that
of the reference cells by 3–12 % (SI S5, S7.5). Mesh refinement at fixed $\ell$ changed it by at most 4 %. Thin members
are resolved; the $\ell$ dependence is a property of the regularized model. Designs must be compared at the same $\ell$.

**Regime.** With $`\ell_{ch} = 1.64\,L`$ and walls 0.04–0.10 $L$ thick, $\ell_{ch}/t \approx 16$–41. No crack-tip field fits
inside a wall, and walls fail in the strength-controlled, flaw-insensitive regime (Gao et al. 2003): within a wall the
model acts as a cohesive strength-and-softening law rather than resolving a crack tip. Crack propagation appears at the
lattice scale, where elastic–brittle lattice theory also sets toughness by the rupture strength of the struts (Fleck and
Qiu 2007). Multi-cell specimens probe that scale (Section 14).

## 7. Staggered solve

Each load step performs a fixed number of staggered sweeps. A sweep

1. solves for the displacement fluctuation at the current damage by Jacobi-preconditioned conjugate gradients
   (relative tolerance $10^{-8}$, absolute $10^{-12}$);
2. updates the history $H \leftarrow \max(H, Y)$ at the Gauss points;
3. solves for the damage subject to $d_{\mathrm{prev}} \le d \le 1$ by four projected Newton iterations.

The number of sweeps is fixed, not iterated to a tolerance, so the pair "load steps × sweeps" is part of the
discretization. Protocols used in the paper:

| Protocol | Resolution | Load steps × sweeps | Strain window |
|---|---|---|---|
| optimization | 100 | 20 × 2 | 2 % |
| optimization, CRAX-MWΩ | 100 | 40 × 12 | 2 % |
| certification | 200 | 136 × 6 | 2 % |
| supercells (SI S8) | 100 per cell | 68 × 6 | 2 % |

All computations are in double precision: active-set thresholds of $10^{-10}$–$`10^{-12}`$ and a stiffness contrast of
$10^9$ are not resolvable in single precision.

## 8. Disorder fields

**Lognormal multipliers.** The strength and fracture-energy multipliers are unit-mean lognormal fields,
$m = \exp(\sigma_g z - \sigma_g^2/2)$ with $\sigma_g^2 = \ln(1 + \mathrm{CoV}^2)$. With a coefficient of variation
$\mathrm{CoV} = 0.25$ for both, $\sigma_g = 0.246$.

**Correlation.** $z$ is a zero-mean, unit-variance stationary Gaussian field with the Gaussian autocorrelation

```math
C(r) = \exp\!\left(-\frac{\pi r^2}{4\ell_c^2}\right),
```

periodized on the torus, where $r$ is the distance between two points and $`\ell_c = 0.15\,L`$ is the integral length
($`\int_0^\infty C\,dr = \ell_c`$). The two fields share this autocorrelation and are cross-correlated: the
fracture-energy field is $`z_G = \rho_g z_f + \sqrt{1-\rho_g^2}\,z'`$ with an independent field $z'$, and $\rho_g = 0.756$ is
chosen so that the multipliers themselves have correlation 0.75, using
$\rho_m = (e^{\rho_g\sigma_f\sigma_G} - 1)/\sqrt{(e^{\sigma_f^2}-1)(e^{\sigma_G^2}-1)}$.

**Karhunen–Loève expansion on the torus.** On a torus the covariance operator is circulant, so its Karhunen–Loève
eigenfunctions are exactly the Fourier modes, and its eigenvalues are the discrete Fourier transform of the periodized
kernel. CRAX keeps the largest eigenvalues until 99 % of the field energy is captured (at most 256 modes; 55 modes capture
99.2 % at resolution 100), rescales the retained spectrum to unit marginal variance, and samples by spectral filtering of
white noise. The fields are seamless across the cell boundary, with the same correlation as in the interior. On a supercell
of $n\times n$ cells, $\ell_c$ is fixed in absolute units and the number of modes scales with the area, so larger domains
are not smoothed.

**Shared realizations.** Certification realizations are defined once on a $400\times400$ reference spectrum and restricted
to the evaluation mesh by spectral truncation, so every square-cell design and every resolution sees the same field.
The rectangular hexagon cell has its own realizations. A realization is identified by a seed and a sample index:

| Use | Seeds × samples | Count |
|---|---|---|
| optimization (fresh batch every iteration) | stream seed 12345 | 4 per iteration |
| optimization monitor and $W_{\mathrm{ref}}$ | seed 7 | 4 fixed |
| certification along $x$ | 424242–424244 × 0–15 | 48 |
| certification roses (same set at every direction) | 424242–424245 × 0–3 | 16 |

Held-out seeds are disjoint from the optimization stream.

**Status of the model.** These statistics were assumed, not calibrated to a material; designs are risk-averse with respect
to this model only.

## 9. Responses

All responses derive from the reaction history $R_n = R(e_n)$, $n = 0, \dots, N_s$, $R_0 = 0$.

| Response | Definition |
|---|---|
| absorbed work $W$ | trapezoidal integral $`\sum_n \tfrac12(\lvert R_n\rvert + \lvert R_{n-1}\rvert)\,\Delta e`$ up to $`e_{\max} = 2\,\%`$ |
| peak stress $\sigma_{\mathrm{pk}}$ | $\max_n \lvert R_n\rvert$ |
| stiffness $K$ | pre-damage modulus $\lvert R(e_1)\rvert/e_1$ of the undamaged cell at $e_1 = 10^{-3}$, usually relative to the solid cell |
| Young's modulus rose $E(\phi)$ | from the homogenized stiffness matrix $C$: $E(\phi) = 1/(u^\top C^{-1} u)$, $u = (\cos^2\phi, \sin^2\phi, \sin\phi\cos\phi)$ (uniaxial stress) |
| damage onset (certification) | first load step at which the maximum nodal damage exceeds 0.5 |
| specific value | value divided by the solid fraction $\bar\rho$ of the evaluated binary design |

$W$ is the work to the end of the 2 % window, not the work to complete separation.

## 10. Risk measure

$`\mathrm{CVaR}_\alpha`$ of the work (Rockafellar and Uryasev 2000; Kouri and Surowiec 2016) is the mean of the worst
fraction $\alpha$ of the realizations. In evaluation, $`\mathrm{CVaR}_\alpha`$ of $n$ values is the mean of the
$\lceil\alpha n\rceil$ smallest; the paper reports $`\mathrm{CVaR}_{0.5}`$, the mean of the worse half. In optimization,
$`\mathrm{CVaR}_{0.5}`$ over a batch of four is the mean of the worst two, a small-sample estimator of a moderate (not
extreme) tail.

## 11. Optimization

**Objective.** Each iteration draws four fresh realizations and minimizes

```math
L_{\mathrm{CVaR}} = \frac{1}{k}\sum_{s \in \text{worst-}k} L_s, \qquad L_s = -\frac{W_s}{W_{\mathrm{ref}}}, \qquad k = 2,
```

plus a grey penalty $`0.04 \cdot 4\,\overline{\hat\rho(1-\hat\rho)}`$ (element mean, density projected at $\eta = 0.5$).
$W_s$ is the work of realization $s$ and $W_{\mathrm{ref}}$ the work of a fixed monitor realization at the initial
design.

**Loading.** Uniaxial designs (CRAX-WU, CRAX-WU-LV) are optimized at $\phi = 0$. The random-direction recipe (CRAX-WΩ,
CRAX-MWΩ) draws $\phi$ independently and uniformly on $[0, \pi)$ for each of the four realizations at every iteration.

**Constraints.** The volume fraction is held at exactly 0.35 by an MMA constraint and an exact shift projection of the
design variables after every step. The optional local-volume constraint (CRAX-WU-LV, SIMP-KU-LV) requires the periodic
disk average of $\hat\rho$ over a radius of 6 elements to be at least 0.15 everywhere; it is imposed through a $p$-norm
smooth minimum ($p = 16$) both as a penalty (weight 20) and as an MMA constraint. The smooth minimum overestimates the true
minimum: CRAX-WU-LV satisfies the aggregate (0.152) but is marginally infeasible after binarization (0.145). Robust
projection, connectivity and damage penalties were off for all periodic paper designs.

**Optimizer.** The method of moving asymptotes (MMA; Svanberg 1987), implemented in JAX: asymptote half-width 0.35
(expanded by 1.2 or contracted by 0.7 according to the sign of successive changes), 80 dual iterations, move limit 0.012.

**Continuation.** $\beta$ starts at 1 and is multiplied by 1.5 (up to 1024) once the design has stabilized or after at
most 20 iterations, unless more than half of the elements would then sit where the projection slope vanishes (the slope
cap), in which case $\beta$ is held.

**Initial design.** Uniform density 0.35 with one central Gaussian dip (depth 0.175, width 0.15 $L$), followed by volume
projection. The dip breaks the symmetry that would otherwise make the initial stiffness gradient vanish; an exactly uniform
start gave the same certified performance for CRAX-WΩ.

**Run length.** 1000 iterations (600 for CRAX-MWΩ), 30–35 h on one NVIDIA A100 GPU.

**Stiffness-optimal baselines.** SIMP-KU, SIMP-KU-LV and SIMP-KΩ use the same mesh, filter, projection, continuation,
interpolation, MMA, volume projection and grey penalty, but maximize, deterministically and without a fracture solve, the
pre-damage homogenized modulus $K = |R(e_1)|/e_1$ at $e_1 = 10^{-3}$: along $x$ (SIMP-KU), along $x$ with the local-volume
constraint (SIMP-KU-LV), or for the worst of four load cases, uniaxial $x$, uniaxial $y$, shear and biaxial (SIMP-KΩ).

## 12. Differentiation

**Linear solves.** Every linear solve $K u = f$ is differentiated implicitly by one adjoint solve,

```math
K^{\top}\lambda = \bar u, \qquad \bar\theta \mathrel{+}= \lambda^{\top}\!\left(\frac{\partial f}{\partial\theta} - \frac{\partial K}{\partial\theta}\,u\right),
```

where $\bar u$ is the incoming gradient with respect to $u$, $\lambda$ the adjoint variable and $\bar\theta$ the
accumulated gradient with respect to the parameters $\theta$ (design or material). The conjugate-gradient iterations are
never unrolled.

**Exact adjoint of the damage solve.** For the bound-constrained damage solve, the exact adjoint (written out in SI
S1.9) freezes the converged active set, differentiates the stationarity conditions of the unclipped damage energy on
the inactive set (implicit function theorem), and is preceded by a complementarity polish of the forward iterate.
Against central finite differences it agrees to 0.04–1.8 % over five design states; without the polish the error rises
to 4 % (SI S7.3).

**Straight-through estimator.** The paper designs were optimized with straight-through estimators instead: the forward
pass is exact, the four projected Newton iterations of each damage solve are unrolled, and in the backward pass the
maximum, positive-part and clip operations are replaced by logistic weights of temperature $10^{-3}$. This gradient
pointed uphill at four of five tested states (cosine similarity 0.65–0.90 with the exact one), but not at the converged
CRAX-WΩ loaded along $x$ (SI S7.4). Re-optimizing CRAX-WΩ with the exact adjoint changed the cell about as much as
independent runs differ, but not its certified performance (SI S13).

**Sensitivity filter.** Before each update the gradient is smoothed by the same periodic linear-hat filter as the design
(Sigmund 1997).

**Memory and rematerialization.** The backward pass stores every load step and staggered sweep. At the certification
discretization it would need about 181 GB of GPU memory, which is why optimization uses 20 × 2. Rematerialization
(gradient checkpointing) recomputes stored steps during the backward pass, but the recomputed states differ from the
stored ones by rounding, and threshold-based active sets can turn that rounding into a different active set and an
order-one gradient error. It was not used for CRAX-WΩ, CRAX-WU or CRAX-WU-LV; it was used for CRAX-MWΩ and two
re-optimizations (SI S11.2).

## 13. Certification protocol and statistics

Optimization and evaluation are deliberately decoupled: designs are *discovered* under an economical discretization and
*certified* under a converged one. The certification protocol is fixed for every design, CRAX and reference alike:

1. Filter and project the binarized design at $\beta = 1024$ on its native grid ($100\times100$; $100\times173$ for the
   hexagon).
2. Block-replicate the physical density to $200\times200$ elements ($200\times346$ for the hexagon); $\ell/h = 5$.
3. Use the floors of the optimization runs ($E_{\min}$, $G_{\min}$, $f_{\min}$, $k_{\mathrm{res}}$), passed explicitly.
4. Use the phase-field length $`\ell = 0.025\,L`$ for **every** design.
5. Load to 2 % strain in 136 load steps of 6 staggered sweeps each.
6. Evaluate on held-out realizations: 48 under uniaxial strain along $x$, and 16 at each of 12 directions
   ($0°$–$`165°`$ in $15°$ steps) for roses.

**Accuracy.** Relative to 272 × 6, the 136 × 6 protocol overstates absolute work by 1.9–2.4 % and changes a design ratio by
0.5 %; refining the mesh from 200 to 300 changes work by −1 to −2 % (SI S5).

**Which loading each design is judged on.** Each design is compared on the loading it was designed for: uniaxially
optimized cells under uniaxial strain along $x$, random-direction cells on statistics over all 12 directions (the mean
over all directions and realizations, the worst-direction mean, and $\mathrm{CVaR}_{0.5}$ over all simulations).

**Paired statistics.** All square-cell designs see the same realizations, so comparisons are paired on the realization
(and on the direction for roses). A comparison reports the relative mean difference, a 95 % paired-bootstrap percentile
interval (10,000 resamples), a two-sided sign-flip randomization test (10,000 flips) and the number of realizations won;
on the rose, whole realizations are resampled and flipped jointly across directions. Holm adjustment runs across the
references within each statistic. The hexagon, on its own realizations, is compared by an unpaired bootstrap and a
label-permutation test.

**Direction dependence $D$.** For a design with direction means of the log response, let $\tau_a$ be the true mean log
value in direction $a$, $w_a$ the direction weights (equal for the 12 simulated directions) and
$D^2 = \sum_a w_a(\tau_a - \bar\tau_w)^2$. $D$ approximates the fractional variation between directions and is 0 when
directions differ no more than realizations do. It is estimated without bias as

```math
\hat D^2 = \sum_a w_a (m_a - \bar m_w)^2 - \frac{1}{n}\mathop{\mathrm{tr}}\!\big[(\mathop{\mathrm{diag}}(w) - w w^{\top})\,\Sigma\big],
\qquad D = \sqrt{\max(\hat D^2, 0)} ,
```

where $m_a$ is the observed mean of the log response over the $n$ realizations in direction $a$, $\bar m_w$ their weighted
mean and $\Sigma$ the covariance of the realization vectors across directions. A field that is weak at every direction
does not count toward $D$. Intervals come from a bias-centred bootstrap over realizations, paired across directions and
designs. For the deterministic Young's modulus, $D$ is the weighted standard deviation of the log moduli. The *swing* is
the maximum over the minimum of the direction means, never of single samples.

## 14. Beyond the single cell

The single periodic cell is the design unit. The paper also evaluates designs in larger domains (SI S8–S10):

- **Supercells.** $n\times n$ tilings of the design variables (tiling commutes with the periodic filter and the projection)
  on a larger torus, with element size, $\ell$ and disorder statistics fixed in absolute units and fresh fields on the
  supercell. A single-cell realization tiled $2\times2$ reproduces the single-cell reactions through the peak, but not
  after it, because once damage localizes the response need not stay cell-periodic.
- **Virtual single-edge-notched tension (SENT) specimens** of $8\times9$ cells, cracked to 0.45 of their width and cut at
  12 lattice angles. Their apparent toughness $K_Q$, the peak load scaled by an isotropic geometry factor, belongs to a
  specimen with a 4.4-cell ligament; it is not a material fracture toughness $K_{IC}$.
- **Virtual compact-tension (CT) specimens**, 11.7 cells wide, at six directions.
- **Single-member knockouts**, measured by the site robustness $r$, the peak load with the defect over the intact peak.
- **Finite dogbones** at $\ell_{ch}/L = 0.10$, used only for rankings against the printed tests.
- **Aperiodic standard problems** (notched and unnotched bending, SENT tension, shear and mixed mode, cantilevers,
  L-bracket). The verification against Wu and Nguyen (2018) runs in plane stress, as they assume; the production solver
  works in plane strain.

## 15. Regime limits

- **Two-dimensional, plane strain, small strain, quasi-static.** Loading is monotonic and rate-independent up to 2 %
  macroscopic strain; there is no inertia, dynamic fracture, viscoelasticity, cyclic loading or fatigue.
- **One fracture model.** PF-CZM with a Rankine drive, linear softening and isotropic degradation. Cracks do not close,
  pure compression cannot damage, and buckling, contact and self-contact are absent. The model covers quasi-brittle solids
  in tension, not soft, ductile or plastic ones, crushing or impact.
- **Uniaxial macroscopic strain.** Not uniaxial stress, and not biaxial, shear or mixed-mode states.
- **Strength-controlled walls.** At $\ell_{ch}/L = 1.64$ the walls are far thinner than $\ell_{ch}$ and fail by strength
  (Section 6). Conclusions drawn in this regime need not carry over to much more brittle materials; some of the paper's
  orderings change at $\ell_{ch}/L = 0.10$.
- **Single-cell work is a design proxy, not toughness.** Once softening localizes, no representative volume exists
  (Gitman et al. 2007), and periodicity imposes one crack per cell. On supercells of up to $16\times16$ cells the specific
  work per cell fell 1.8- to 3.8-fold and rankings partly changed, whereas the peak stress per cell changed by at most
  1.4 % from $8\times8$ to $16\times16$. Peak stress is a cell property; absorbed work depends on the domain over which
  damage can spread.
- **Assumed disorder.** The disorder statistics are assumed, not measured.
- **Design space.** Single-scale periodic solid–void cells at one volume fraction (0.35) on a square torus (the hexagon on
  a rectangular one); no hierarchy, grading, second phase or geometric disorder.
- **Local optima.** Independent runs of one recipe give different cells (intersection over union 0.16–0.26) whose
  certified performance differs by about 10 %. One run is one sample of its recipe.

## 16. Known pitfalls

1. **Discretization bias of the optimization protocol.** Coarse load stepping overstates the absorbed work of every
   design, most for sharply peaked, brittle responses: the elastic predictor outruns the lagging damage update, so a whole
   softening cascade can complete within one load step. At 20 × 2, the work of the stiffness-optimal SIMP-KU-LV (unbinarized) is
   overstated by 127 % and that of CRAX-WU-LV (unbinarized) by 61 %, which inverts their ratio (0.88, against 1.24
   converged; SI S5).
   Never rank designs under the optimization protocol. Certify them.
2. **Phase-field length must match.** Absolute work depends on $\ell$ (Section 6), so compared designs must use the same
   $\ell$. In the development code, an evaluation that read a design without its run settings fell back to $\ell = 2.5h$,
   which is $`0.0125\,L`$ at resolution 200, half the paper's value. In this package $\ell$ is an explicit field of every
   problem and protocol (default $`0.025\,L`$) and is never derived from the mesh. Check the $\ell$ echoed in every output.
3. **Grid-aligned walls.** On the structured square grid, walls aligned with the grid are favoured and walls at $\pm30°$
   are staircased. The regular hexagon's symmetry-equivalent directions differ by up to a factor of 1.76 in work, nearly
   its whole swing, so most of its simulated work anisotropy is a discretization effect. A design's rose must respect the
   design's own symmetry; use the symmetry-equivalent directions as an internal check.
4. **Resolution.** Compare designs at the same resolution. Refining from 100 to 200 raised the work of a
   fracture-optimized cell by about 11 % and lowered that of the canonical cells by 2–10 %.
5. **Binarization and solid fraction.** Binarization changes work (by +9–10 % for the stiffness-optimal cells and −8 to
   +1 % for the CRAX cells) and solid fractions differ between designs; compare binarized designs per unit solid volume.
6. **Floors.** Pass the same $E_{\min}$, $G_{\min}$, $f_{\min}$ and $k_{\mathrm{res}}$ to every evaluation.
7. **Realizations.** Compare designs on the same held-out realizations (paired), never on optimization seeds. Designs on
   different cell shapes cannot be paired.
8. **Precision.** Run in double precision.
9. **Rematerialization.** Can produce order-one gradient errors through active-set flips (Section 12).

## 17. Symbols

| Symbol | Meaning |
|---|---|
| $L$, $h$, $N$ | cell width, element size, elements per cell width ($h = L/N$) |
| $x_e$, $\tilde\rho$, $\hat\rho$ | design variable, filtered density, projected (physical) density |
| $r_{\min}$, $\eta$, $\beta$ | filter radius, projection threshold, projection sharpness |
| $\bar\rho$ | solid fraction of the evaluated binary design |
| $u$, $\tilde u$, $X$ | displacement, periodic fluctuation, reference coordinates |
| $e$, $\hat\varepsilon$, $\phi$ | strain amplitude, unit load direction (Voigt), load direction angle from the cell $x$ axis |
| $e_{\max}$, $N_s$ | strain window, number of load steps |
| $R$, $\bar\sigma$, $\Psi$ | macroscopic reaction (homogenized normal stress), homogenized stress, degraded cell energy |
| $E$, $\nu$, $G_c$, $f_t$ | Young's modulus, Poisson's ratio, fracture energy, tensile strength |
| $E_0$, $G_0$, $f_0$ | properties of the fully dense solid |
| $E_{\min}$, $G_{\min}$, $f_{\min}$ | interpolation floors |
| $p$ | SIMP exponent |
| $m^f$, $m^G$ | strength and fracture-energy disorder multipliers |
| $\ell$, $\ell_{ch}$, $\ell_c$ | phase-field length, characteristic length $E G_c/f_t^2$, disorder correlation length |
| $d$, $\omega$, $\alpha$, $c_\alpha$, $a_1$ | damage, degradation function, crack geometric function, its normalization, PF-CZM coefficient |
| $Y$, $H$, $\sigma_1$ | Rankine drive, history field, major principal stress |
| $k_{\mathrm{res}}$ | residual stiffness |
| $W$, $\sigma_{\mathrm{pk}}$, $K$ | absorbed work, peak stress, pre-damage modulus (in Section 12, $K$ is the system matrix of a linear solve) |
| $\mathrm{CVaR}_\alpha$ | mean of the worst fraction $\alpha$ of the realizations |
| $D$ | direction dependence (noise-corrected standard deviation of the log direction means) |
| $K_Q$ | apparent toughness of a virtual SENT specimen |

## 18. References

- Andreassen and Andreasen 2014. How to determine composite material properties using numerical homogenization.
  *Comput. Mater. Sci.* [doi:10.1016/j.commatsci.2013.09.006](https://doi.org/10.1016/j.commatsci.2013.09.006)
- Bendsøe 1989. Optimal shape design as a material distribution problem. *Struct. Optim.*
  [doi:10.1007/BF01650949](https://doi.org/10.1007/BF01650949)
- Bourdin, Francfort and Marigo 2000. Numerical experiments in revisited brittle fracture. *J. Mech. Phys. Solids.*
  [doi:10.1016/S0022-5096(99)00028-9](https://doi.org/10.1016/S0022-5096(99)00028-9)
- Fleck and Qiu 2007. The damage tolerance of elastic–brittle, two-dimensional isotropic lattices. *J. Mech. Phys.
  Solids.* [doi:10.1016/j.jmps.2006.08.004](https://doi.org/10.1016/j.jmps.2006.08.004)
- Francfort and Marigo 1998. Revisiting brittle fracture as an energy minimization problem. *J. Mech. Phys. Solids.*
  [doi:10.1016/S0022-5096(98)00034-9](https://doi.org/10.1016/S0022-5096(98)00034-9)
- Gao, Ji, Jäger, Arzt and Fratzl 2003. Materials become insensitive to flaws at nanoscale: lessons from nature. *PNAS.*
  [doi:10.1073/pnas.0631609100](https://doi.org/10.1073/pnas.0631609100)
- Gitman, Askes and Sluys 2007. Representative volume: existence and size determination. *Eng. Fract. Mech.*
  [doi:10.1016/j.engfracmech.2006.12.021](https://doi.org/10.1016/j.engfracmech.2006.12.021)
- Guest, Prévost and Belytschko 2004. Achieving minimum length scale in topology optimization using nodal design variables
  and projection functions. *Int. J. Numer. Methods Eng.* [doi:10.1002/nme.1064](https://doi.org/10.1002/nme.1064)
- Hill 1963. Elastic properties of reinforced solids: some theoretical principles. *J. Mech. Phys. Solids.*
  [doi:10.1016/0022-5096(63)90036-X](https://doi.org/10.1016/0022-5096(63)90036-X)
- Kouri and Surowiec 2016. Risk-averse PDE-constrained optimization using the conditional value-at-risk. *SIAM J. Optim.*
  [doi:10.1137/140954556](https://doi.org/10.1137/140954556)
- Michel, Moulinec and Suquet 1999. Effective properties of composite materials with periodic microstructure: a
  computational approach. *Comput. Methods Appl. Mech. Eng.*
  [doi:10.1016/S0045-7825(98)00227-8](https://doi.org/10.1016/S0045-7825(98)00227-8)
- Miehe, Hofacker and Welschinger 2010. A phase field model for rate-independent crack propagation. *Comput. Methods
  Appl. Mech. Eng.* [doi:10.1016/j.cma.2010.04.011](https://doi.org/10.1016/j.cma.2010.04.011)
- Rockafellar and Uryasev 2000. Optimization of conditional value-at-risk. *J. Risk.*
  [doi:10.21314/JOR.2000.038](https://doi.org/10.21314/JOR.2000.038)
- Sigmund 1997. On the design of compliant mechanisms using topology optimization. *Mech. Struct. Mach.*
  [doi:10.1080/08905459708945415](https://doi.org/10.1080/08905459708945415)
- Svanberg 1987. The method of moving asymptotes: a new method for structural optimization. *Int. J. Numer. Methods
  Eng.* [doi:10.1002/nme.1620240207](https://doi.org/10.1002/nme.1620240207)
- Wang, Lazarov and Sigmund 2011. On projection methods, convergence and robust formulations in topology optimization.
  *Struct. Multidiscip. Optim.* [doi:10.1007/s00158-010-0602-y](https://doi.org/10.1007/s00158-010-0602-y)
- Wu 2017. A unified phase-field theory for the mechanics of damage and quasi-brittle failure. *J. Mech. Phys. Solids.*
  [doi:10.1016/j.jmps.2017.03.015](https://doi.org/10.1016/j.jmps.2017.03.015)
- Wu and Nguyen 2018. A length scale insensitive phase-field damage model for brittle fracture. *J. Mech. Phys. Solids.*
  [doi:10.1016/j.jmps.2018.06.006](https://doi.org/10.1016/j.jmps.2018.06.006)
