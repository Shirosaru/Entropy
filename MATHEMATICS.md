# Mathematical formulation

This document describes the 3D model in [tensor3d.py](entropy/tensor3d.py).
The mathematical identities are distinct from the biological hypotheses.
All quantities below are in nm, ns, and `k_B T` as indicated.

Sequence input is optional. The coarse charge baseline is computed from
canonical residues and fixed pKa values; it is not an interface charge
measurement. Optional ESM2 residue embeddings are separate features and
are not inserted into the equations below as a binding-energy model.

## 1. Geometry and state

Let `\(\mathbb T_L^3=(\mathbb R/L\mathbb Z)^3\)`. VHH `i` has position
`\(x_i\in\mathbb T_L^3\)`, patch normal `\(n_i\in S^2\)`, and effective
charge `\(z_i\)`. The receptor is fixed at `\(x_R=(L/2,L/2,L/2)\)`.
Fixed obstacles have centers `\(y_j\)`. Let `\(\delta_L\)` denote the
minimum-image displacement and `\(e_i=\delta_L(x_i-x_R)/r_i\)`.

## 2. Receptor energy and forces

Write

```text
U_R/k_B T = U_C + U_H + U_core

U_C = l_B z_R z_i exp(-κs)/s
s   = sqrt(r_i² + a²),        κ = 3.04 sqrt(I)

U_H = -H exp[-(r_i-r_h)²/(2w²)] [max(0, -n_i·e_i)]^m
U_core = (k_core/2) [max(0,r_core-r_i)]².
```

`I` is ionic strength in mol/L; `a` is softening; `H`, `w`, `m`, and
`r_h` are effective parameters, not experimentally fitted here. The
electrostatic part is screened; at `I=0.15 M`, `κ⁻¹≈0.849 nm`.
For `z_R=2,z_i=-1`, `U_C≈-0.00075 k_B T` at `r=5 nm`: this is
not a credible long-range guidance term at that separation.

VHH–VHH and VHH–obstacle exclusion is separate:

```text
U_ij = (k_ex/2) [max(0, σ_i+σ_j-r_ij)]²
F_i = -∇_{x_i}(U_R + Σ_j U_ij).
```

Patch torque is `τ_i = n_i × (-∂U_R/∂n_i)`. The cutoff/contact criterion
is `r_core ≤ r_i ≤ R_b` and `-n_i·e_i ≥ c`; binding additionally requires
`U_R/(k_B T) ≤ E_b`. The receptor has one occupant, chosen as the nearest
eligible VHH when no current occupant remains eligible. This is a
bookkeeping rule, not an experimentally calibrated kinetic model.

## 3. Crowding tensor and directional transport

For a fixed-obstacle field, define

```text
u_ij = δ_L(y_j-x_i)/r_ij
w_ij = (1-r_ij/R)² 1{0<r_ij<R}
M_i  = Σ_j w_ij u_ij u_ijᵀ
t_i  = tr(M_i)
```

`M_i` is symmetric and positive semidefinite; `0 ≤ M_i ≤ t_i I`.
For the opt-in anisotropic mode and `0 ≤ a < 1`,

```text
D_i = D_0 [I - a M_i/(1+t_i)].
```

Its scalar control is

```text
D_i^scalar = D_0 [1 - a t_i/(3(1+t_i))] I.
```

The controls have the same trace at each position. The directional model
satisfies

```text
(1-a)D_0 I ≼ D_i ≼ D_0 I.
```

For a single obstacle, `M=t uuᵀ`; if `e` is any perpendicular direction,

```text
uᵀD_i u = D_0 [1 - a t/(1+t)]
eᵀD_i e = D_0.
```

The scalar control gives `D_0[1-at/(3(1+t))]` on every axis. Thus the
directional-minus-scalar x difference for one x-aligned obstacle is

```text
-2D_0 a t/[3(1+t)].
```

This is a derived, falsifiable prediction of the *model*. It is not
evidence that real crowding obeys this law.

With prescribed solvent velocity `v`, the Itô SDE used in code is

```text
dx_i = [v(x_i) + D_i F_i/(k_B T) + ∇·D_i] dt
       + sqrt(2) B_i dW_i,     B_i B_iᵀ = D_i.
```

Here `(∇·D)_k = Σ_l ∂_l D_{kl}`. The drift is required for the
fluctuation–dissipation convention when `D_i` is spatially varying.
For a fixed field and no solvent flow, the corresponding Fokker–Planck
equation is

```text
∂_t p = -∇·[D F p/(k_B T) - D ∇p],
```

which has `p ∝ exp[-U/(k_B T)]` as a stationary density under suitable
boundary conditions. The implementation also uses moving VHHs and
obstacles, a separate global mobility factor, and a finite time step;
this formula is not a proof that a finite crowded simulation reaches
equilibrium. The local tensor field is built only from fixed obstacles;
VHH–VHH exclusion remains an explicit force.

## 4. Entropy and binding

For `c=0.7`, the geometric patch fraction on `S²` is
`\(f_\Omega=(1-c)/2\)`. The shell volume is
`\(V_b=4\pi(R_b^3-r_{\rm core}^3)/3\)`. The ideal restricted
association volume is

```text
K_a(z) = 2π ∫_{r_core}^{R_b} r² dr
           ∫_c^1 dc exp[-U_R(r,c)/(k_B T)] 1{eligible}
q = Σ_z N_z K_a(z)/L³
p_ideal = q/(1+q).
```

This is an illustrative one-site, independent-particle expression. It
does not include VHH–VHH exclusion, fixed obstacles, finite sampling, or
solvent/configurational entropy. The gridded Shannon entropy is
`-Σ_b p_b log p_b`; it diagnoses spatial uncertainty. It is not an
attractive force and does not steer particles. `p_ideal` is not `K_d`
or a measured affinity.

## 5. Validation and the open gap

For tracking intervals, the empirical covariance estimate is

```text
C_obs = ⟨Δx Δxᵀ/(2Δt)⟩
C_model = ⟨D(x)⟩.
```

The held-out directional statistic for an x-aligned obstacle is

```text
G = C_xx - (C_yy+C_zz)/2.
```

For the fixed one-obstacle geometry above, the anisotropic-minus-scalar
prediction is `-2D_0 a t/[3(1+t)]`. The scalar control has `G=0`.
The model predicts a negative `G`; its magnitude and whether it appears
in real data are empirical questions. The held-out component RMSE is

```text
sqrt(Σ_{ab} (C_obs,ab - C_model,ab)² / 9).
```

The code also reports a multi-seed synthetic recovery test: the data are
generated from the anisotropic model, then held out and scored against
`off`, `scalar`, and `anisotropic`. A positive result is a check that the
model can recover its own signal; it is not independent biological
evidence. The open scientific gap is whether measured protein motion has
this directional signature and whether it predicts encounter or binding
better than scalar crowding on independent held-out conditions.

## 6. What is actually proved

[Geometry.lean](proofs/Geometry.lean) formally proves elementary algebraic
identities (dyadic addition, congruence transitivity, a wire triangle
bound, and outer-product symmetry/trace), a positivity inequality for
the mobility numerator, and the scalar-versus-tensor trace identity.
Python checks numerical force/torque gradients,
`∇·D`, positive definiteness, and the scalar trace control. No formal
proof of OpenAI’s arithmetic tensor geometry, no new general theorem
about proteins, and no biological validation is claimed. The paper is a
geometric analogy, not the source of this mobility law.
