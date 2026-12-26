# Entropy: VHH binding in a simple molecular-dynamics model

**An open scientific collaboration project.** Contributions from biologists,
computational scientists, mathematicians, and developers are welcome.
The project is led by **Shirosaru** (GitHub: `@Shirosaru`). It is released
under [Apache-2.0](LICENSE); the license is not a transfer of authorship.
Third-party experimental data retain their own licenses and attribution.
See [CONTRIBUTING.md](CONTRIBUTING.md) and [CITATION.cff](CITATION.cff).

## Why collaborate

The hypothesis is that sequence-based work can help investigate protein
binding and motion in crowded environments without first mapping every
component of a cell. Public sequence and structure data can support
computational hypotheses, and targeted experiments can test them. Sequence
generation is not equivalent to biological validation: the current model
does not predict VHH affinity or establish a cellular mechanism. It can now
ingest canonical sequences, estimate coarse charge, and optionally compute
local ESM2 protein-language-model embeddings. The default receptor remains
illustrative; embeddings are not automatically converted to binding affinity.
Collaborators are welcome to help add sequence-aware inputs, matched
experimental controls, and independent tests. Please report negative
results and uncertainty as openly as positive results.

For the full mathematical formulation, see [MATHEMATICS.md](MATHEMATICS.md).
Public experimental downloads and their limits are listed in
[data/academic/SOURCES.md](data/academic/SOURCES.md). Inspect them with
`python -m entropy.academic tracking` and `python -m entropy.academic fret`.
For real 3D B-cell receptor tracks, run `python -m entropy.academic bcr`.

This is a runnable, **2D and 3D coarse-grained** demonstration of many VHHs (single-domain
antibody fragments) interacting with one fixed, generic receptor. No structure,
sequence, or binding data is assumed. The default receptor is a positively
charged illustrative target, not a named protein or a validated binding site.
If you want a particular receptor, its coordinates, charges, and binding data
must be supplied or calibrated separately.

## Run

Requires Python 3.10+, NumPy 1.24+, and SciPy 1.10+. Lean 4 is optional for
running the proof test, but is installed in the development environment. From
this directory:

```bash
python -m pip install -e .
python -m entropy
python -m entropy --vhhs 100000 --box 1000 --steps 1000 --flow-speed 0.1
python -m entropy --vhhs 1000 --steps 5000 --snapshot snapshot.svg
python -m entropy --vhhs 1000 --steps 500 --trajectory trajectory.csv --sample-every 10
python -m entropy --dimensions 3 --vhhs 2000 --crowders 500 --box 60 --steps 5000
python -m entropy --dimensions 3 --vhhs 1000 --crowders 100 --box 60 --steps 1000 --snapshot crowded.svg --tensor-output tensors.npz
python -m entropy.compare --seeds 42,43,44 --vhhs 2000 --crowders 500 --box 60 --steps 5000 --receptor-clearance 6
python -m unittest discover -s tests
lean proofs/Geometry.lean
```

## Sequence inputs and protein language models

Use an inline canonical amino-acid sequence or a FASTA file:

```bash
python -m entropy.sequence "ACDEFGHIKLMNPQRSTVWY"
python -m entropy.sequence sequence.fasta --ph 7.4
python -m entropy --dimensions 3 --vhhs 1000 --steps 500 --vhh-sequence "KKK" --receptor-sequence "DDD"
```

The repository includes [sequence.fasta](sequence.fasta) as a clearly
labeled synthetic example, not a real VHH. Replace it with your own FASTA
file when running the commands; a missing FASTA path is reported explicitly.

For a real published VHH–antigen example, use
[1MEL](data/examples/SOURCES.md): a camel single-domain antibody (cAb-Lys3)
and chicken lysozyme, from a 2.50 Å crystal structure. The combined FASTA
and individual FASTAs are in [data/examples](data/examples).

```bash
python -m entropy.sequence data/examples/1mel.fasta
python -m entropy.sequence data/examples/1mel.fasta --embeddings --output 1mel_embeddings.npz
python -m entropy --dimensions 3 --vhhs 1000 --steps 500 --vhh-sequence data/examples/1mel_vhh.fasta --receptor-sequence data/examples/1mel_lysozyme.fasta
```

This provides real sequences and a structural complex, not a measured
affinity or a sequence-to-interface prediction. The PDB example is
attributed separately; it does not replace the synthetic smoke test.

Sequence-derived charges are approximate, pH-dependent net-charge estimates
using fixed pKa values and terminal charges, not measured effective charges
at a binding interface. They are a baseline for the existing coarse-grained
model; the sequence is not used to infer a receptor binding site, structure,
or affinity. The VHH sequence sets a fixed charge for all VHHs; the receptor
sequence sets one receptor charge. The default remains unchanged when no
sequence is provided.

To compute **local** ESM2 residue and pooled embeddings:

```bash
python -m pip install -e '.[protein-lm]'
python -m entropy.sequence sequence.fasta --embeddings --output embeddings.npz
```

The default model is `facebook/esm2_t6_8M_UR50D`. The first run downloads
public model weights; inference runs locally and does not upload your
sequences. The NPZ contains `ids`, `sequences`, `model`, `residue_0`,
`pooled_0`, and so on, indexed in FASTA order. `--model` can select another
ESM2-compatible model; `--device cpu` is the default. ESM2 embeddings are
not a binding-energy prediction or a structure. A general language model
can help design and test the pipeline, but it does not replace a
protein-specific model, experimental labels, or a held-out benchmark.

The default is 1,000 VHHs, a 100 nm square, and 50 ns. The command prints JSON;
`--help` lists options. A snapshot is optional and has blue negative VHHs, red
positive VHHs, gray neutral VHHs, and a green occupied-site VHH. Lines show the
patch direction; the inner ring is the excluded core and the outer ring is the
contact radius. The optional CSV contains all VHHs at sampled steps; turn it off
for large runs if storage is a concern. Runtime scales as O(N × steps) and
memory as O(N), excluding optional output; the 2D mode has no pairwise VHH search.
The 2D default is unchanged; use `--dimensions 3` for the 3D crowding and
tensor mode. The 3D mode uses a periodic SciPy neighbor tree, with cost
dependent on local density and the number of neighbors, not a dense N×N matrix.

## Model and equations

Each VHH is a point with an effective charge and a patch orientation; the
receptor is fixed at the box center. The box is periodic and interactions use
the minimum image. The dimensionless potential, in units of `kBT`, is

```text
U/kBT = U_Coulomb + U_hydrophobic + U_core

U_Coulomb = l_B z_R z_V exp(-κs)/s,    s = sqrt(r² + a²)
U_hydrophobic = -H exp[-(r-r_h)²/(2w²)] [max(0, n·(-x/r))]^4
U_core = (k_core/2) max(0, r_core-r)²
```

Here `l_B = 0.7 nm` (water at room temperature), `a = 0.5 nm` is a softening
scale, `r_core = 1 nm`, `r_h = 1.6 nm`, `w = 0.65 nm`, and `k_core = 20
kBT/nm²`. `n` is the VHH patch direction and `-x/r` is the direction toward the
receptor. The electrostatic term is a screened Coulomb potential, not a
magnetic interaction. `κ = 3.04 sqrt(I) nm⁻¹` for a 1:1 aqueous salt, with `I`
in mol/L. The default effective receptor charge is +2 and VHH charges are
sampled uniformly from -1, 0 and +1. The hydrophobic term is an empirical
solvent-mediated contact potential, not a fundamental pair force; `H = 6 kBT`
by default. The core term prevents overlap with the receptor. VHH–VHH
interactions, protein flexibility, explicit ions/water, hydrogen bonding, and
hydrodynamic interactions between particles are omitted.

The overdamped Langevin equations are

```text
dx = [u(x) + D F/(kBT)] dt + sqrt(2 D dt) ξ
dθ = [D_r τ/(kBT)] dt + sqrt(2 D_r dt) ξ_r
F = -∇U,    τ = -∂U/∂θ
```

`D = 0.12 nm²/ns`, `D_r = 0.02/ns` and `kBT = 0.01380649 T pN nm` (T in K).
`ξ` and `ξ_r` are independent unit normal noises. The displacement in each step
is periodic. The timestep is 0.01 ns; excessive timesteps are rejected for the
chosen interactions. The receptor does not move.

### Navier–Stokes and electromagnetism are different layers

An optional 2D, steady Taylor–Green vortex is prescribed analytically:

```text
k = 2π/L
u_x = U sin(kx) cos(ky)
u_y = -U cos(kx) sin(ky)
∇·u = 0
u·∇u = -∇p/ρ
ν∇²u = -2νk²u
```

It solves incompressible Navier–Stokes **with a prescribed steady body force**
`f = 2νk²u` and a pressure gradient that balances advection; the model does not
numerically solve an arbitrary flow, nor a fluid–structure interaction. Without
forcing it is a decaying Taylor–Green vortex; the code instead prescribes a
steady one. The default `U = 0` disables flow; `--flow-speed 0.1` turns it on.
`ν` defaults to `1000 nm²/ns`, an illustrative water-like value. The receptor
is at the central stagnation point, but nearby VHHs experience flow/shear.
Flow transports VHHs and can affect encounter or escape; it does not replace
the molecular forces. Electrostatics comes from the potential above, not from
Navier–Stokes. At molecular length scales, inertia is usually negligible for
VHHs, whereas a continuum solvent model and Brownian motion are approximations.

### Binding and entropy

Contact means `r_core ≤ r ≤ r_binding` and `cos ≥ 0.7`; binding additionally
requires interaction energy `≤ -0.5 kBT`. The receptor has **one** binding
slot: a current occupant remains while eligible; when it leaves, the nearest
eligible VHH takes the slot (index breaks ties). Others can occupy the same
space in this dilute, noninteracting-VHH approximation, but cannot count as
bound. This is a bookkeeping rule, not an explicit on/off kinetic model.

The JSON contains:

- `occupancy`: fraction of simulation time the receptor has an occupant;
- `mean_contact_count`: average number of VHHs in the geometric contact zone,
  regardless of energy or slot occupancy;
- `binding_events`: new occupants after step zero, including exchanges;
- `spatial_entropy_kb`: `-Σ p_i ln p_i` for a time-averaged, gridded VHH
  distribution, in `k_B` units; `spatial_entropy_max_kb` is `ln(number of bins)`;
- `binding_state_entropy_kb`: binary Shannon entropy of occupancy, in `k_B`
  units; this is not the total thermodynamic entropy;
- `geometric_translational_entropy_loss_kb` and
  `geometric_orientation_entropy_loss_kb`: `-ln(A_contact/A_box)` and
  `-ln(acos(0.7)/π)` for one VHH, respectively. They are ideal geometric
  restrictions, not the full binding entropy; solvent, conformational, and
  mixing contributions are absent.

The restricted association area is estimated by numerical quadrature:

```text
K_a(z) = ∫_site r dr dθ exp[-U(r,θ)/(kBT)] 1{eligible}
q = Σ_z N_z K_a(z) / A_box
p_ideal = q/(1+q)
```

The eligibility indicator includes the geometric and energy gates. The
position-angle integral contributes `2π` and cancels the `1/(2π)` normalization
of the relative orientation; `θ` is the VHH patch angle relative to the
receptor direction. It is not a 3D `K_a` and is not a measured `K_d`. The
ideal estimate ignores flow, VHH–VHH crowding and
finite sampling; it is separate from the observed `occupancy`. A 2D density
cannot be converted directly to a 3D molar concentration without a physical
third dimension. The default simulation is not guaranteed to reach equilibrium.

## 3D: arithmetic tensor geometry, crowding and Lean

The primary reference is OpenAI’s
[Arithmetic tensor geometry, December 11, 2026](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf)
([arithmetic preprint](https://raw.githubusercontent.com/openai/math/main/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf)).
It studies tensor restrictions, shared indices, distances between tensor sites,
and arithmetic/divisibility precision. The planar theorem uses half the convex
hull perimeter as a wire weight; for a two-site wire that weight is simply
the Euclidean distance. The preprint is **not a molecular force field** and
does not predict proteins or validate the assumptions below. This project
borrows two concrete ideas for diagnostics: distance-weighted pairwise wires
in 3D and dyadic (power-of-two denominator) tensor precision. It does not claim
to implement the full arithmetic theory or its planar theorem in 3D.

In 3D, VHH positions are in `R³` and patch orientations are unit vectors on
`S²`. The receptor and electrostatic/hydrophobic potentials are the same
effective functions as above, evaluated at 3D distances. The 3D patch torque
is `n × (-∂U/∂n)`; orientations evolve via projected Brownian noise and are
renormalized. The geometric orientation fraction is `(1-c)/2` for `cos ≥ c`.
An eligible shell has volume `4π(R³-r_core³)/3`. The numerical association
volume is

```text
K_a(z) = 2π ∫ r² dr ∫[c,1] dc exp[-U(r,c)/(kBT)] 1{eligible}
q = Σ_z N_z K_a(z) / L³
p_ideal = q/(1+q)
```

The `2π` is the position-angle integral `4π` times the orientation
normalization `1/(4π)`, then the remaining orientation azimuth `2π`. This is
the 3D `K_a` in nm³ for a restricted geometric state, not a measured `K_d`.
Density is `N/L³`; `1 nm⁻³ = 1.66054 mol/L` for a conversion to a 3D
concentration, but it is not a calibrated biological concentration.

### Thick microenvironments

- VHHs repel at overlap through `U_pair = (k/2) max(0, r_i+r_j-r)²`; all
  VHHs have radius `--vhh-radius` (default 1.5 nm).
- `--crowders` adds fixed, nonoverlapping spherical obstacles of radius
  `--crowder-radius` (default 2 nm). They repel VHHs but do not move.
- `--receptor-clearance 6` reserves 6 nm from the receptor center for VHH
  access; fixed obstacle centers cannot enter that radius. The default `0`
  keeps the original placement rule: centers stay at least
  `core_radius + crowder_radius` from the receptor. For complete clearance of
  the outer binding shell, use `binding_radius + vhh_radius + crowder_radius`
  (default: 6 nm). This does not remove crowding elsewhere in the box.
- VHHs are sampled uniformly except for the receptor core and fixed obstacles;
  initial VHH–VHH overlaps are allowed and relax under pair forces.
- Separate seeded streams control VHH initialization, obstacle placement,
  Brownian motion, and initial-position rejection, so a fixed seed supports
  comparisons with and without obstacles.
- `--crowding-drag` scales both mobilities globally:
  `D_eff = D/(1 + drag × (φ_VHH + φ_crowder))`, where `φ` is the geometric
  packing fraction. The model does not infer a local hydrodynamic mobility
  from the tensor; explicit VHH/obstacle exclusion provides local hindrance.
- The optional 3D flow is the ABC field
  `u = U (sin(kz)+cos(ky), sin(kx)+cos(kz), sin(ky)+cos(kx))`.
  It is incompressible and `curl(u)=k u`. Its steady forced Navier–Stokes
  interpretation uses `f=νk²u`; it is not a coupled fluid–structure solve.

At each VHH, the local crowding tensor is

```text
M_i = Σ_j (1-r_ij/R)² (u_ij ⊗ u_ij),   r_ij < R
```

`u_ij` is the periodic unit direction to neighbor `j`, and `R` is
`--crowding-radius` (default 4 nm). Fixed obstacles contribute to VHH
diagnostics; obstacle–obstacle edges are excluded. The tensor is symmetric
and positive semidefinite. Its trace measures weighted neighbor density;
anisotropy is `sqrt(3/2 Σ_a(λ_a/trace - 1/3)²)` when trace is nonzero
(zero for isotropy, one for a single direction). The binary wire diagnostic
is `Σ r_ij log₂(2) = Σ r_ij` on unique VHH–VHH or VHH–crowder edges
within the cutoff; it is a geometry-inspired diagnostic, not a molecular
energy or a theorem-derived information capacity for proteins.

`--tensor-bits` (default 8) rounds each component to the nearest integer
multiple of `2⁻ᵇ` (ties to even). The maximum possible component error is
`2⁻ᵇ⁻¹`. The JSON reports sampled mean neighbor count, tensor trace,
anisotropy, wire cost per VHH, and mean/maximum sampled dyadic rounding
error. `--tensor-output tensors.npz` saves final tensors, their dyadic
approximations, neighbors, trace, anisotropy, positions, orientations,
charges, and fixed crowders. `--snapshot` is an XY projection in 3D with
depth-dependent opacity; `--trajectory` includes z and the orientation
vector. The 3D code is in [tensor3d.py](entropy/tensor3d.py).

The output also reports `min_receptor_distance_nm`,
`mean_min_receptor_distance_nm`, `mean_near_receptor_count` (within twice
the binding radius), and `nearest_crowder_to_receptor_nm`. The preferred
and outer shell clear fractions sample 4,096 directions and report the
fraction not overlapping a fixed obstacle at the VHH center radius
`hydrophobic_radius` and `binding_radius`, respectively. They are geometric
diagnostics, not probabilities of a VHH reaching the receptor. The ideal
equilibrium estimate ignores all fixed obstacles, VHH–VHH exclusion and
finite simulation time; zero contacts mean no VHH met the geometric contact
criterion, not that the thermodynamic estimate is zero.

### Controlled comparisons and fitting a cellular environment

Use the paired comparison to separate electrostatic guidance from access to
the receptor:

```bash
python -m entropy.compare --seeds 42,43,44,45,46 --vhhs 2000 --crowders 500 --box 60 --steps 5000 --receptor-clearance 6
```

It runs receptor charge off/on at clearance 0/6 nm for each seed. The output
includes each condition, paired differences, and a 95% t interval across
seeds for occupancy, contact count, near-receptor count, and radial motion.
The intervals describe model sensitivity to seeds, not experimental
uncertainty or proof of biological accuracy. Use more seeds and longer runs
to check stability; independent cellular data are still needed. Occupancy
and shell-clearance intervals are clipped to their physical bounds.

`radial_displacement_nm` is the mean change in distance to the receptor per
step for VHHs that started between `binding_radius` and
`guidance_radius` (default: the smaller of twice the binding radius and
half the box, 5 nm in the example). Negative is toward the receptor. The
output also reports it by VHH charge. This is a diagnostic, not a force:
ordinary 3D diffusion can have positive radial drift, and crowding or
selection at the annulus boundaries can affect it. Compare charge off/on
using the same seed; do not interpret the sign alone as electrostatic
guidance. `--guidance-radius` can be changed to examine a different range.

The model combines equations in distinct layers:

```text
F_total = -∇U_receptor - ∇U_exclusion
dx = [u + D_eff F_total/(kBT)] dt + sqrt(2 D_eff dt) ξ
```

Here the receptor potential contains electrostatics and the local patch
term; excluded volume supplies a separate conservative force. The optional
flow is transport, not another binding energy. The global mobility
adjustment is phenomenological and the tensor is diagnostic only; neither
should be added again as an independent physical force in the default mode.

An opt-in alternative tests the gap directly. `--tensor-coupling anisotropic
--tensor-mobility 0.5` makes fixed obstacles affect motion directionally:

```text
M_i = Σ_fixed j w_ij u_ij⊗u_ij,  w_ij=(1-r_ij/R)²
D_i = D_base [I - a M_i/(1 + tr M_i)],  0 ≤ a < 1
dx = [u + D_i F_total/(kBT) + ∇·D_i] dt + sqrt(2 dt) B_i ξ
B_i B_iᵀ = D_i
```

The default remains `--tensor-coupling off`. The `scalar` control uses
`D_i = D_base [1 - a tr M_i/(3(1+tr M_i))] I`: it matches the directional
model's mean mobility and isolates the effect of anisotropy at fixed trace.
Only fixed obstacles enter this local mobility field, so it is a prescribed
spatial environment, not a moving VHH-dependent diffusion coefficient.
VHH–VHH exclusion remains separate. The field is not a force toward the
receptor: it suppresses motion along crowded directions and may affect access.
The explicit `∇·D` drift is the Itô convention for a spatially varying
mobility; without it, a spatially varying noise alone is not a consistent
fluctuation–dissipation model. The diffusion tensor is positive definite
for `0 ≤ a < 1`. The noise is obtained from its symmetric square root.
`mean_local_mobility_fraction` is the mean trace of `D_i/D_base` divided
by three; it is 1 in the off mode and for empty local neighborhoods.

```bash
python -m entropy.compare --tensor-control --tensor-mobility 0.5 --seeds 42,43,44 --vhhs 2000 --crowders 500 --box 60 --steps 5000 --receptor-clearance 6
```

This compares `off`, `scalar`, and `anisotropic` at fixed receptor charge
and clearance. The key paired effect is `anisotropic_minus_scalar`: it
tests whether direction matters beyond scalar crowding. The hypothesis is
not yet validated; a positive result in the model would only show that the
mechanism matters under these assumptions. The tensor diagnostics for all
VHH/obstacle neighbors remain separate from the fixed-obstacle mobility
field. The arithmetic paper supplies a geometric analogy, not this mobility
law or its biological validity.

To establish that this fusion fits a real cellular environment:

1. Specify the environment and target (for example extracellular fluid,
   cytoplasm, receptor, VHH, temperature, salt, pH, and crowding density).
2. Fit diffusion/viscosity to independent particle-tracking data and
   geometric parameters to structural or concentration data. Fit binding
   parameters separately to measured occupancy or association/dissociation
   data, where available.
3. Hold out conditions not used for fitting, such as salt, crowding, or
   receptor charge/sequence variants. Compare observed and simulated
   occupancy, encounter rates, radial motion, and residence times, with
   uncertainty. A single same-seed run cannot establish a fit.
4. Use controls: charge off/on, crowding off/on, clearance off/on, and
   timestep halving. Check that the conclusions survive these controls and
   are not explained by finite sampling or numerical instability.

Without those data, the model can demonstrate consistency and sensitivity;
it cannot prove that it fits a real cell. A language model or Lean can help
formulate and check the model, but neither supplies missing biological
measurements.

### Directional benchmark and held-out tracking

Run a synthetic benchmark with a single fixed obstacle and matched Brownian
noise:

```bash
python -m entropy.validate benchmark --samples 20000 --tensor-mobility 0.5
```

To repeat the held-out recovery test across independent synthetic seeds:

```bash
python -m entropy.validate replicate --seeds 42,43,44,45,46 --tracks 100 --steps 50 --tensor-mobility 0.8
```

It reports the paired RMSE difference and a directional statistic
`G = C_xx - (C_yy+C_zz)/2`. The latter is designed to detect the
directional effect without letting unrelated off-diagonal covariance
dominate the comparison. The generated data use the anisotropic model;
this is a recovery test, not independent cellular validation.

It compares `off`, `scalar`, and `anisotropic` diffusion in all three axes.
The anisotropic and scalar modes share the same trace; a one-obstacle
geometry should suppress motion along the obstacle direction more than the
scalar control. This is a model sanity check, not experimental validation.

To score real tracking data, provide a CSV with these columns:

```text
track_id,time_ns,x_nm,y_nm,z_nm
A,0,10,10,10
A,0.1,10.1,10.0,10.0
B,0,20,10,10
B,0.1,20.0,10.1,10.0
```

```bash
python -m entropy.validate tracks tracks.csv --box 60 --fit-diffusion --holdout-fraction 0.3
```

The repository includes [tracks.csv](tracks.csv) and [crowders.csv](crowders.csv)
as **synthetic examples only**, not real cellular measurements. Their `source`
column is `synthetic`; the tracking command prints `data_sources`. To reproduce
them or create fresh examples:

```bash
python -m entropy.validate synthetic-tracks --output tracks.csv --crowders-output crowders.csv --overwrite
python -m entropy.validate tracks tracks.csv --crowders crowders.csv --box 60 --crowding-radius 6 --fit-diffusion --holdout-fraction 0.3
```

Real 3D B-cell receptor tracks can instead be checked with:

```bash
python -m entropy.academic bcr --output data/academic/bcr_tracks.csv
python -m entropy.validate tracks data/academic/bcr_tracks.csv --box 1000000 --nonperiodic --fit-diffusion --holdout-fraction 0.3
```

The 3D coordinates are in nm after conversion; frame duration defaults to
the authors' 20 ms script setting. `--nonperiodic` preserves negative
coordinates and uses raw displacements; no obstacle geometry is supplied, so this
tests the off mode only; it is not a validation of the directional model
or of VHH binding.

Optional `--crowders obstacles.csv` accepts `x_nm,y_nm,z_nm` for fixed
obstacles; `--tensor-mobility 0.5` and `--crowding-radius 4` control the
local prediction. The validator splits whole tracks reproducibly (not
adjacent steps), fits an optional scalar diffusion coefficient on training
tracks only, and compares empirical covariance `Δx Δxᵀ/(2Δt)` with model
predictions on held-out tracks. It reports component and trace errors.
Positions must lie within the box; periodic minimum images are used.
This is a first transport validation, not a fit of binding kinetics. It
does not estimate localization error, drift, track uncertainty, or
hydrodynamic interactions, and it does not claim biological validity.

### What Lean checks

[Geometry.lean](proofs/Geometry.lean) formally proves exact identities:
dyadic addition, transitivity of integer congruences modulo `2^q`, the
triangle wire-cost identity and lower bound, and symmetry/trace of a 3D
outer-product tensor plus nonnegative diagonal entries. Run `lean proofs/Geometry.lean`; the Python suite also
runs this if Lean is available. These are exact algebraic identities, not a
formal verification of OpenAI’s paper, floating-point execution, physical
forces, or biological conclusions. The Python tests check numerical force
and torque gradients, Newton’s third law for VHH pairs, crowding, 3D flow
divergence/curl, tensor diagnostics, and CLI output.
Lean also proves the mobility numerator’s positivity and the scalar/tensor
trace-matching identity.

## Scientific scope

This unites transport, electrostatics, a solvent-inspired binding term,
orientational restriction and entropy in a simple demonstration. It is not a
predictor of real VHH–protein affinity, off-rates or specificity. For a real
target, use a known VHH–receptor structure, explicit solvent and ions, a
validated molecular force field (for example OpenMM), and calibrated binding
criteria. In a 3D study, compare enhanced-sampling binding free energies
against experiments, and add hydrodynamic or fluid effects only if the
relevant length/time scales require them. A language model can help formulate
and evaluate such a model; it should not replace a force field or invent
physical evidence.
