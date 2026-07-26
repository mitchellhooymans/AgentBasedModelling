# ONTOLOGY — EvoDyna Knowledge Source & Data Dictionary

> **Purpose:** Queryable reference for humans and AI assistants. Defines scientific meaning of code symbols, Stage 0 observables, output artifacts, and cross-domain analogies.  
> **Scope:** Stages 0–3 (through dual inheritance: genes + culture).

---

## Document Index

| Section | Contents |
|---------|----------|
| [§1 Core State Variables](#1-core-state-variables-soa) | SoA arrays ↔ population genetics |
| [§2 Parameters](#2-parameters) | Rates and mutation scale |
| [§3 Observables](#3-observables-stage-0) | Metrics recorded each timestep |
| [§4 Theory Mapping](#4-theory-mapping) | Code quantities ↔ formal theory |
| [§5 Astrophysical Analogues](#5-alife--astrophysical-analogues) | ALife concepts ↔ N-body / plasma |
| [§6 Output Artifacts](#6-stage-0-output-artifacts) | Files passed from sim → `viz/` |
| [§7 Ensemble Conventions](#7-ensemble-conventions) | Multi-seed naming and aggregation |
| [§8 Stage 1 State & Parameters](#8-stage-1-state--parameters) | Spatial arrays, thermal selection |
| [§9 Stage 1 Concepts](#9-stage-1-concepts) | Cline, fitness landscape, migration–selection balance |
| [§10 Stage 1 Output Artifacts](#10-stage-1-output-artifacts) | Spatial snapshots for `viz/` |
| [§11 Stage 2 State & Parameters](#11-stage-2-state--parameters) | Cooperation trait, energy, PGG |
| [§12 Stage 2 Concepts](#12-stage-2-concepts) | PGG, Hamilton's rule, spatial reciprocity |
| [§13 Stage 2 Output Artifacts](#13-stage-2-output-artifacts) | Cooperation time series for `viz/` |
| [§14 Stage 3 State & Parameters](#14-stage-3-state--parameters) | Cultural trait, dual inheritance |
| [§15 Stage 3 Concepts](#15-stage-3-concepts) | Dual inheritance, conformist/prestige bias |
| [§16 Stage 3 Output Artifacts](#16-stage-3-output-artifacts) | Gene–culture diagnostics for `viz/` |

---

## 1. Core State Variables (SoA)

All per-agent quantities are length-`N_max` NumPy arrays; live agents are selected via `alive` mask or compact index list.

| Symbol (code) | Type | Shape | Scientific term | Description |
|---------------|------|-------|-------------------|-------------|
| `is_alive` | `bool` | `[N]` | **Viability indicator** | `True` if agent survived selection this timestep |
| `n_alive` | `int` | scalar | **Census size** \(N(t)\) | Count of live agents before reproduction refills |
| `N` | `int` | scalar | **Population capacity** | Fixed census after Wright–Fisher reproduction |
| `pos_x`, `pos_y` | `float64` | `[N]` | **Spatial coordinates** | Domain \([0, 100] \times [0, 100]\) |
| `trait_temp_opt` | `float64` | `[N]` | **Thermal optimum trait** | Agent's ideal temperature; under selection tracks \(T(x,y)\) |
| `local_temperature` | `float64` | `[N]` | **Local environmental temperature** | Cached field value at each agent position |
| `trait_z` *(Stage 0 alias)* | `float64` | `[N]` | **Neutral quantitative trait** | Renamed to `trait_temp_opt` in Stage 1+ |
| `age` | `float64` | `[N_max]` | **Inter-event time / clock** | Optional; time since birth or last demographic event |
| `id` | `int64` | `[N_max]` | **Lineage label** | Optional unique identifier for pedigree tracking (Stage 0: not required) |

**Indexing convention:** Operations on live agents use `z[alive]` or a cached `live_idx` array. Dead slots are inert garbage unless reused on birth.

**Domain topology:** Toroidal (wrap-around). Coordinates use periodic boundaries on `[0, 100)` — exiting left re-enters on the right via `core.geometry.wrap_coord`. Spatial interactions use periodic `cKDTree` queries (`boxsize`).

---

## 2. Parameters

| Symbol (code) | Type | Scientific term | Description |
|---------------|------|-----------------|-------------|
| `b` or `birth_rate` | `float` | **Per-capita birth intensity** | Rate of reproduction events (model-specific units) |
| `d` or `death_rate` | `float` | **Per-capita death intensity** | Rate of mortality events |
| `mu` | `float` | **Neutral mutation rate** | Per-individual, per-timestep (or per-reproduction) variance increment to `z` |
| `sigma_mut` | `float` | **Mutation step std. dev.** | If mutation is Gaussian: \(\Delta z \sim \mathcal{N}(0, \sigma_{\mathrm{mut}}^2)\) |
| `N_e` | `float` | **Effective population size** | Theory parameter; estimated from simulated drift if demography is variable |
| `dt` | `float` | **Timestep** | Discrete step size for event scheduling or Euler updates |
| `seed` | `int` | **Stochastic replicate label** | RNG seed for one ensemble member |

---

## 3. Observables (Stage 0)

Recorded each timestep (or each census event) for validation and visualization.

| Symbol | Definition | Scientific term | Use |
|--------|------------|-----------------|-----|
| \(N(t)\) | `n_alive` at time `t` | **Population size** / census | Demographic stochasticity; compare to branching-process or LV mean |
| \(\bar{z}(t)\) | `z[alive].mean()` | **Mean trait value** / **allele frequency proxy** | First moment of neutral trait distribution |
| \(\mathrm{Var}(z)(t)\) | `z[alive].var()` | **Trait variance** / **standing genetic variance** | Drift erodes variance; mutation replenishes (mutation–drift balance) |
| \(\Delta \bar{z}\) | \(\bar{z}(t+\Delta t) - \bar{z}(t)\) | **Frequency increment** | Used to estimate drift diffusion coefficient |
| \(H(t)\) | e.g. `z[alive].var()` or binned entropy | **Neutral diversity** | Optional; tracks decay under pure drift |
| \(\hat{N}_e(t)\) | from slope of \(\mathrm{Var}(\bar{z})\) across replicates | **Effective population size (empirical)** | Estimated via drift formula (see §4) |

**Primary Stage 0 validation targets:**

1. \(\mathrm{Var}(\bar{z})\) across replicate runs scales \(\propto 1/N_e\) (Wright–Fisher / Fokker–Planck limit).
2. \(N(t)\) matches mean-field or branching-process moments when birth/death are calibrated.
3. Stationary \(\mathrm{Var}(z)\) under mutation–drift balance consistent with \(\theta = 4 N_e \mu\) (discrete-locus models) or Gaussian mutation–drift steady state (continuous trait).

---

## 4. Theory Mapping

Maps implementation quantities to formal population genetics and statistical mechanics.

| Code / observable | Formal term | Limit / equation |
|-------------------|-------------|------------------|
| `z`, \(\bar{z}\) | **Allele frequency** (continuous trait limit) | State variable in 1D WF diffusion |
| `z[alive].var()` | **Genetic variance** / **heterozygosity proxy** | Decays as \(\exp(-t/(2N_e))\) under pure drift |
| Fluctuation of \(\bar{z}\) across replicates | **Genetic drift** | \(\mathrm{Var}(\bar{z}) \approx \bar{z}(1-\bar{z}) / (2N_e)\) per generation (biallelic WF) |
| Continuous \(\bar{z}\) diffusion | **Fokker–Planck / forward diffusion** | \(\partial_t p = -\partial_\mu[\mu p] + \frac{1}{2}\partial_{\mu\mu}[\sigma^2 p]\) with \(\sigma^2 \propto 1/N_e\) |
| `mu`, `sigma_mut` | **Neutral mutation** | Increases variance input; no fitness gradient |
| `birth_rate`, `death_rate` | **Demographic stochasticity** | **Branching process** / **Lotka–Volterra** mean-field when \(N\) is large |
| Ensemble over `seed` | **Monte Carlo over stochastic realizations** | Required for estimating drift diffusion coefficient |
| Wright–Fisher mapping | **Diffusion limit** | Discrete WF ↔ continuous diffusion as \(N_e \to \infty\) |
| Moran process (future note) | **Birth–death with fixed \(N\)** | Alternative drift scaling; Stage 0 may implement variable \(N\) first |

**Drift coefficient (continuous trait, useful for tests):**

\[
D \approx \frac{1}{2N_e}, \qquad
\mathrm{Var}(\bar{z}_{t+\Delta t} - \bar{z}_t) \approx \frac{\bar{z}(1-\bar{z})}{N_e}
\]

(Estimate \(N_e\) by regressing simulated increment variance against \(\bar{z}(1-\bar{z})\) across ensemble.)

---

## 5. ALife ↔ Astrophysical Analogues

Cross-domain mapping for intuition and architecture—not a claim of physical identity.

| ALife / population genetics | Astrophysical / N-body analogue | Shared structure |
|-----------------------------|----------------------------------|------------------|
| **Genetic drift** | **Collisional relaxation** (e.g. two-body encounters isotropizing velocities) | Finite-\(N\) fluctuations drive state toward equilibrium |
| **Effective population size** \(N_e\) | **Relaxation timescale** \(\tau \sim N / \nu\) | Larger \(N\) → slower macroscopic change |
| **Neutral mutation** | **External heating / noise injection** | Prevents collapse to fixed point; maintains dispersion |
| **Demographic birth/death** | **Source/sink terms, accretion, evaporation** | Particle (agent) number not conserved |
| **Well-mixed population** | **Mean-field / spatially homogeneous box** | No spatial gradients (Stage 0) |
| **Trait variance \(\mathrm{Var}(z)\)** | **Velocity dispersion** \(\sigma_v^2\) | Second moment of distribution relaxes under "collisions" |
| **Ensemble over seeds** | **Monte Carlo over initial conditions** | Single trajectory insufficient for phase-space statistics |
| **SoA agent arrays** | **SoA particle arrays** (`x`, `y`, `z`, `vx`, …) | Vectorized force/drift updates |
| **Boolean `alive` mask** | **Active particle mask** / **sink particles** | Dead slots inactive but array not reallocated |
| **Wright–Fisher diffusion** | **Fokker–Planck for stellar dynamics** (Bahcall–Wolf cusp) | Macroscopic limit of discrete stochastic process |

---

## 6. Stage 0 Output Artifacts

The simulation **writes**; `viz/` **reads**. No imports from `viz/` in `src/`.

### Directory layout

```
artifacts/
└── {run_id}/
    ├── meta.json           # parameters, seed, git hash, stage=0
    ├── timeseries.npz      # primary time series (required)
    └── population_final.npz  # optional snapshot at termination
```

### `meta.json` (required fields)

```json
{
  "stage": 0,
  "run_id": "string",
  "seed": 0,
  "birth_rate": 0.0,
  "death_rate": 0.0,
  "mu": 0.0,
  "sigma_mut": 0.0,
  "dt": 0.0,
  "n_steps": 0,
  "git_commit": "string or null"
}
```

### `timeseries.npz` (required arrays)

| Array name | dtype | shape | Description |
|------------|-------|-------|-------------|
| `t` | `float64` | `[T]` | Time axis |
| `n_alive` | `int64` | `[T]` | \(N(t)\) census |
| `z_mean` | `float64` | `[T]` | \(\bar{z}(t)\) over live agents |
| `z_var` | `float64` | `[T]` | \(\mathrm{Var}(z)(t)\) over live agents |

Optional (ensemble aggregation in `viz/`):

| Array name | dtype | shape | Description |
|------------|-------|-------|-------------|
| `z_mean_replicates` | `float64` | `[R, T]` | One row per seed |
| `n_alive_replicates` | `int64` | `[R, T]` | Population traces per seed |

### `population_final.npz` (optional)

| Array name | dtype | shape | Description |
|------------|-------|-------|-------------|
| `z` | `float64` | `[N_final]` | Live trait values at end |
| `alive` | `bool` | `[N_max]` | Final mask (if full capacity saved) |

---

## 7. Ensemble Conventions

| Concept | Convention |
|---------|------------|
| Replicate index | `r = 0, \ldots, R-1`; distinct `seed` per replicate |
| Run ID | `{experiment_name}_{timestamp}` or UUID; one folder per replicate or parent folder with `R` subfolders |
| Aggregates | Mean and std computed in `viz/` or `experiments/` **after** simulation; core loop never calls matplotlib |
| Valid evidence | Report \(\mathrm{mean} \pm \mathrm{std}\) or credible intervals over `R` seeds; state `R` in figures and papers |

---

## 8. Stage 1 State & Parameters

| Symbol (code) | Type | Scientific term | Description |
|---------------|------|-----------------|-------------|
| `pos_x`, `pos_y` | `float64` `[N]` | **Spatial coordinates** | Uniform init on \([0,100]^2\); updated by migration |
| `trait_temp_opt` | `float64` `[N]` | **Thermal optimum** / **local adaptation trait** | Init \(\mathcal{N}(50, 5^2)\); selected to match local \(T\) |
| `local_temperature` | `float64` `[N]` | **Environmental temperature field** | Stage 1: \(T(x,y) = x\) (linear cline along \(x\)-axis) |
| `sigma_sel` | `float` | **Selection strength** | Gaussian fitness width: \(w_i = \exp\bigl(-(z_i - T_i)^2 / (2\sigma_{\mathrm{sel}}^2)\bigr)\) |
| `sigma_mig` | `float` | **Migration step std. dev.** | Random-walk dispersal increment per timestep |
| `is_alive` | `bool` `[N]` | **Viability mask** | Set `False` when uniform draw \(r > w_i\); culled at reproduction |

**Timestep mechanism order (Stage 1):** migration → thermal landscape → thermal selection → Wright–Fisher reproduction → neutral mutation.

---

## 9. Stage 1 Concepts

### Cline

A **cline** is a smooth spatial gradient in allele frequency or phenotypic trait value across a geographic axis, maintained by a balance of selection (pushing trait toward a local environmental optimum) and migration (dismantling local adaptation by gene flow).

| Code / observable | Formal term | Stage 1 instance |
|-------------------|-------------|------------------|
| Mean `trait_temp_opt` binned by `pos_x` | **Spatial trait cline** | Should track \(T(x) = x\) at equilibrium |
| `plot_cline_validation` | **Cline diagnostic** | Overlays binned mean trait vs. environmental gradient |

**Validation target:** After sufficient timesteps, \(\mathbb{E}[\texttt{trait\_temp\_opt} \mid x] \approx T(x) = x\) within bins, with residual width set by \(\sigma_{\mathrm{sel}}\), \(\sigma_{\mathrm{mig}}\), and mutation.

### Fitness Landscape

A **fitness landscape** maps phenotype (or genotype) to expected reproductive success. Stage 1 uses a **local Gaussian fitness function** over a **fixed thermal landscape**:

\[
w_i = \exp\!\left(-\frac{(\texttt{trait\_temp\_opt}_i - T(x_i, y_i))^2}{2\sigma_{\mathrm{sel}}^2}\right)
\]

| Term | Meaning |
|------|---------|
| \(T(x,y)\) | **Environmental fitness landscape** (exogenous scalar field) |
| \(w_i\) | **Individual viability** (survival probability per timestep) |
| \(\sigma_{\mathrm{sel}}\) | **Landscape steepness** — small \(\sigma_{\mathrm{sel}}\) = strong selection |

This is a **single-peaked local landscape**: each location has one optimal trait value; no epistasis or frequency dependence (Stage 2+ may add game-theoretic landscapes).

### Migration–Selection Balance

**Migration–selection balance** determines whether adaptation can track an environmental gradient or is swamped by gene flow.

| Limit | Condition | Outcome |
|-------|-----------|---------|
| Selection dominates | \(\sigma_{\mathrm{mig}} \ll \sigma_{\mathrm{sel}}\) | Tight cline; mean trait closely tracks \(T(x)\) |
| Migration dominates | \(\sigma_{\mathrm{mig}} \gg \sigma_{\mathrm{sel}}\) | Flattened cline; trait poorly matched to local \(T\) |
| Neutral limit | \(\sigma_{\mathrm{sel}} \to \infty\) | Reduces to Stage 0 neutral drift (no viability filtering) |

**Reaction–diffusion intuition:** cline shape satisfies a balance between selection as a restoring force toward \(T(x)\) and migration as diffusion in trait–space induced by dispersal.

| ALife / genetics | Astrophysical analogue |
|------------------|------------------------|
| **Cline** | **Radial gradient** (e.g. metallicity vs. galactocentric radius) |
| **Fitness landscape** | **Potential field** \(\Phi(\mathbf{x})\) governing equilibrium distribution |
| **Migration–selection balance** | **Diffusion vs. forcing** in phase-space (collisional spread vs. external gradient) |

---

## 10. Stage 1 Output Artifacts

Extends Stage 0 time series with a **final spatial snapshot** embedded in the same `.npz` (or separate `population_final.npz`).

### `stage1_history.npz` (required arrays)

| Array name | dtype | shape | Description |
|------------|-------|-------|-------------|
| `t` | `float64` | `[T]` | Time axis |
| `n_alive` | `int64` | `[T]` | Census before reproduction each step |
| `z_mean` | `float64` | `[T]` | Mean `trait_temp_opt` over live agents |
| `z_var` | `float64` | `[T]` | Variance of `trait_temp_opt` over live agents |
| `pos_x` | `float64` | `[N]` | Final \(x\) coordinates |
| `pos_y` | `float64` | `[N]` | Final \(y\) coordinates |
| `trait_temp_opt` | `float64` | `[N]` | Final thermal optimum traits |

### `viz/plot_stage1.py` outputs

| Figure | Description |
|--------|-------------|
| Spatial trait map | 2D scatter: color = `trait_temp_opt` at \(t = T_{\mathrm{end}}\) |
| Cline validation | Binned mean trait vs. \(T(x)=x\) along \(x\)-axis |

---

## 11. Stage 2 State & Parameters

| Symbol (code) | Type | Scientific term | Description |
|---------------|------|-----------------|-------------|
| `trait_coop` | `float64` `[N]` | **Cooperation propensity** | Donation fraction / probability in \([0, 1]\); init \(\mathcal{N}(0.1, 0.05^2)\) clipped |
| `energy` | `float64` `[N]` | **Post-interaction payoff** | Reset to `ENERGY_BASELINE` (= 10) each generation before PGG |
| `interaction_radius` | `float` | **Interaction range** \(R\) | Ball-query radius for spatial neighbor graph (rebuilt each generation) |
| `cost_multiplier` | `float` | **Cooperation cost** \(C\) | Per-unit donation cost subtracted from donor energy |
| `benefit_multiplier` | `float` | **Cooperation benefit scale** \(B\) | Public pool multiplier; require \(B > C\) |
| `dispersal_sigma` | `float` | **Viscous dispersal** | Gaussian jitter on inherited offspring positions |

**Timestep mechanism order (Stage 2):** spatial public goods game → energy-weighted reproduction → neutral mutation (including `trait_coop`).

**Stage 2 isolation:** No `ThermalSelection`; uniform environment to isolate social dynamics.

---

## 12. Stage 2 Concepts

### Public Goods Game (PGG)

A **public goods game** is a social dilemma in which individuals pay a private cost to contribute to a shared pool that is then distributed among group members. In EvoDyna Stage 2:

| Step | Code / equation |
|------|-----------------|
| Donation cost | \(\Delta E_i \mathrel{-}= \texttt{trait\_coop}_i \cdot C\) |
| Public pool | \(\text{pool}_i = \texttt{trait\_coop}_i \cdot B\) |
| Local group | Neighbors within radius \(R\) via `cKDTree.query_ball_tree` |
| Benefit share | Each neighbor receives \(\text{pool}_i / \lvert \mathcal{N}_i \rvert\) |

| Parameter regime | Outcome |
|------------------|---------|
| \(B \leq C\) | Defection dominates (contributors always worse off) |
| \(B > C\) | Cooperation can be globally beneficial but still invaded by free-riders in well-mixed populations |
| Spatial structure | Local clustering can sustain cooperation via reciprocity |

**Implementation note:** The KD-tree is **rebuilt every generation** inside `SpatialPublicGoodsGame.apply()` because agents move, die, and reproduce.

### Hamilton's Rule (\(rb > c\))

**Hamilton's rule** states that a cooperative allele spreads when relatedness-boosted inclusive fitness exceeds cost:

\[
r \cdot b > c
\]

| Symbol | Code mapping | Meaning |
|--------|--------------|---------|
| \(c\) | `cost_multiplier` \(C\) | Marginal cost of cooperating |
| \(b\) | \(B - C\) (net marginal group benefit) | Benefit increment from one unit of cooperation |
| \(r\) | **Relatedness** among interaction partners | Elevated when viscous dispersal (`dispersal_sigma` small) clusters kin |

**Validation target:** Mean `trait_coop` may fall initially (free-rider invasion), then rise if spatial clustering yields effective \(r\) such that local \(rb > c\). Diagnose with `coop_mean(t)` time series and spatial map at \(T_{\mathrm{end}}\).

### Spatial / Network Reciprocity

**Spatial reciprocity** (or **network reciprocity**) allows cooperation to persist because interactors are not drawn uniformly at random from the global pool—they are **local neighbors** on a graph defined by geographic proximity.

| Mechanism | Stage 2 implementation |
|-----------|------------------------|
| **Interaction graph** | Undirected ball graph from `scipy.spatial.cKDTree`, radius \(R\) |
| **Kin clustering** | `EnergyWeightedReproduction` + small `dispersal_sigma` → offspring near parents |
| **Free-rider shielding** | Cooperator clusters receive pooled benefits locally; defectors at cluster edges suffer |

| ALife / game theory | Astrophysical analogue |
|---------------------|------------------------|
| **Public goods pool** | **Collective potential** shared by local cluster |
| **Free-rider** | **Passive tracer** extracting field energy without contribution |
| **Spatial reciprocity** | **Local equilibration** before global mixing (collisional vs. mean-field) |
| **Hamilton's \(r\)** | **Correlation function** of particle states at separation \(< R\) |

---

## 13. Stage 2 Output Artifacts

### `stage2_history.npz` (required arrays)

| Array name | dtype | shape | Description |
|------------|-------|-------|-------------|
| `t` | `float64` | `[T]` | Generation axis |
| `n_alive` | `int64` | `[T]` | Census |
| `z_mean` | `float64` | `[T]` | Mean `trait_temp_opt` (logged; not under selection in Stage 2) |
| `z_var` | `float64` | `[T]` | Variance of `trait_temp_opt` |
| `coop_mean` | `float64` | `[T]` | Mean `trait_coop` — primary cooperation diagnostic |
| `pos_x` | `float64` | `[N]` | Final \(x\) coordinates |
| `pos_y` | `float64` | `[N]` | Final \(y\) coordinates |
| `trait_coop` | `float64` | `[N]` | Final cooperation traits |

### `viz/plot_stage2.py` outputs

| Figure | Description |
|--------|-------------|
| Mean cooperation | `coop_mean` vs. generation |
| Spatial cooperation map | 2D scatter colored by `trait_coop` at \(t = T_{\mathrm{end}}\) |

### Trajectory arrays (video)

When `record_frames=True`, artifacts include per-frame spatial state:

| Array name | dtype | shape | Description |
|------------|-------|-------|-------------|
| `frame_t` | `float64` | `[F]` | Generation index per stored frame |
| `pos_x_history` | `float64` | `[F, N]` | \(x\) positions over time |
| `pos_y_history` | `float64` | `[F, N]` | \(y\) positions over time |
| `trait_temp_opt_history` | `float64` | `[F, N]` | Thermal trait per frame |
| `trait_coop_history` | `float64` | `[F, N]` | Cooperation trait per frame |

Rendered by `viz/make_video.py` → `.mp4` (ffmpeg) or `.gif` (pillow).

---

## 14. Stage 3 State & Parameters

| Symbol (code) | Type | Scientific term | Description |
|---------------|------|-----------------|-------------|
| `trait_coop` | `float64` `[N]` | **Genetic cooperation** | Vertically inherited; mutated each generation |
| `trait_culture` | `float64` `[N]` | **Learned cultural trait** | Horizontal transmission; init uniform on \([0,1]\) |
| `learning_rate` | `float` | **Cultural adoption rate** | Step size (conformist) or adoption probability (prestige) |
| `inherit_culture_vertically` | `bool` | **Vertical cultural inheritance flag** | Stage 3 default `False`: offspring `trait_culture ← 0` |

**Timestep mechanism order (Stage 3):** dual-inheritance reproduction → genetic mutation → spatial PGG → prestige/conformist transmission. Snapshots record post-learning culture before the next generation's reproduction.

---

## 15. Stage 3 Concepts

### Dual Inheritance Theory

**Dual inheritance theory** models two semi-independent transmission channels:

| Channel | Code | Transmission mode | Stage 3 behavior |
|---------|------|-------------------|-------------------|
| **Genetic** | `trait_coop` | Vertical (reproduction + mutation) | Copied from energy-weighted parent; Gaussian mutation |
| **Cultural** | `trait_culture` | Horizontal (lifetime learning) | Reset to 0 at birth; learned via spatial interaction |

**Gene–culture coevolution** occurs when genetic and cultural traits respond to the same social game (PGG energy) but diffuse on different timescales and topologies. Diagnostic: plot `coop_mean(t)` vs. `culture_mean(t)`.

| ALife / anthropology | Astrophysical analogue |
|----------------------|------------------------|
| **Dual inheritance** | **Two-fluid model** (collisionless + collisional components) |
| **Horizontal culture** | **Field advection** without particle ID inheritance |
| **Vertical genes** | **Conserved tracer** advected with offspring particles |

### Conformist Bias

**Conformist transmission** shifts an agent's cultural trait toward the local neighborhood mean:

\[
z_i \leftarrow z_i + \alpha \bigl(\bar{z}_{\mathcal{N}_i} - z_i\bigr)
\]

| Code | Mapping |
|------|---------|
| `ConformistTransmission` | Implements conformist bias with `learning_rate` = \(\alpha\) |
| `local_mean` | Mean `trait_culture` over cKDTree ball neighbors |

**Effect:** Homogenizes culture within spatial clusters; amplifies local majorities (frequency-dependent cultural selection).

### Prestige Bias

**Prestige-biased transmission** copies cultural traits from successful (high-payoff) demonstrators:

| Code | Mapping |
|------|---------|
| `PrestigeTransmission` | Selects neighbor with max `energy` in interaction radius |
| Adoption | `updated = culture + \alpha (z_{\mathrm{prestige}} - culture)`; if \(z_{\mathrm{prestige}} \approx 0\), bootstrap from demonstrator `trait_coop` |

**Prestige bias** copies cultural traits from successful (high-payoff) demonstrators. When local `trait_culture ≈ 0` (tabula rasa offspring), agents bootstrap from the prestige model's **genetic** `trait_coop`—observed cooperative practice—before pure horizontal cultural diffusion dominates.

---

## 16. Stage 3 Output Artifacts

### `stage3_history.npz` (required arrays)

| Array name | dtype | shape | Description |
|------------|-------|-------|-------------|
| `t` | `float64` | `[T]` | Generation axis |
| `coop_mean` | `float64` | `[T]` | Mean genetic cooperation |
| `culture_mean` | `float64` | `[T]` | Mean learned cultural trait |
| `pos_x`, `pos_y` | `float64` | `[N]` | Final positions |
| `trait_coop` | `float64` | `[N]` | Final genetic trait |
| `trait_culture` | `float64` | `[N]` | Final cultural trait |
| `trait_culture_history` | `float64` | `[F, N]` | Optional trajectory for video |

### `viz/plot_stage3.py` outputs

| Figure | Description |
|--------|-------------|
| Gene–culture coevolution | `coop_mean(t)` and `culture_mean(t)` on same axes |
| Cultural clustering | 2D scatter colored by `trait_culture` on environment backdrop |
| Genetic speciation | 2D scatter colored by `species_id` on environment backdrop |

---

## 17. Environment Presets & Speciation

### Environment presets

| Preset | Field \(E(x,y)\) | Colormap | Typical use |
|--------|------------------|----------|-------------|
| `linear_x` | \(x\) | coolwarm | Stage 1 cline (legacy) |
| `radial` | \(\|(x,y) - (50,50)\|\) | inferno | Island / hotspot habitat |
| `sinusoidal` | \(50 + 40\sin(x/12)\cos(y/12)\) | terrain | Patchy heterogeneous landscape |
| `mosaic` | \(50 + 45\sin(x/10)\sin(y/10)\) | Spectral_r | Multi-zone cultural arenas |
| `dual_ridge` | \(\max(x,y)\) | YlOrRd | Corner gradient |
| `uniform` | constant 50 | bone | Neutral visual backdrop |

Implemented in `src/core/environment_fields.py` (`CompositeLandscape`) and mirrored in `viz/env_render.py`.

### Speciation

| Symbol | Type | Description |
|--------|------|-------------|
| `species_id` | `int64` `[N]` | Cluster label from `GeneticSpeciationTracker` |
| `n_species` | `int` | Distinct species count among live agents |

**`GeneticSpeciationTracker`:** optional; default behavior initializes once then stops. Species labels persist via **vertical inheritance** at reproduction (`species_id[child] = species_id[parent]`). Assortative mating samples parents within the same species pool.

Do **not** re-run k-means every timestep — cluster labels permute arbitrarily and break inheritance visuals.

---

## Changelog

| Date | Change |
|------|--------|
| Stage 0 bootstrap | Initial ontology: demography, neutral drift, artifact schema, astro analogues |
| Stage 1 | Spatial state, thermal selection, cline/fitness landscape/migration–selection concepts |
| Stage 2 | Public goods game, Hamilton's rule, spatial reciprocity, cooperation observables |
| Stage 3 | Dual inheritance, conformist/prestige bias, gene–culture coevolution |
| Viz upgrade | Multi-preset environment fields, speciation tracking, enriched spatial plots |
