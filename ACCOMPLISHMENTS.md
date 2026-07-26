# EvoDyna — Project Accomplishments

A concise record of what has been built to date. For usage instructions see [`README.md`](README.md); for scientific definitions see [`ONTOLOGY.md`](ONTOLOGY.md); for immutable constraints see [`RULES.md`](RULES.md).

---

## 1. Repository bootstrap

The project was established as a **minimal, theory-first** artificial-life platform with strict engineering discipline:

- **Governance docs:** `RULES.md` (SoA architecture, incremental staging, ensemble validation requirements) and `ONTOLOGY.md` (data dictionary, theory mappings, artifact schemas, astro analogues).
- **Python layout:** `src/` (simulation core), `tests/`, `experiments/`, `notebooks/`, `viz/` (decoupled visualization), `outputs/` (run artifacts, gitignored).
- **Dependencies:** `numpy`, `scipy`, `matplotlib`, `pillow`, `pytest` in `requirements.txt`.

---

## 2. Core architecture

A **data-oriented mechanism pipeline** was implemented—no OOP agents in the hot loop:

| Component | File | Role |
|-----------|------|------|
| `SimulationState` | `src/core/state.py` | Pure SoA container for all NumPy agent arrays |
| `BaseMechanism` | `src/mechanisms/base.py` | Abstract `apply(state)` contract for pluggable rules |
| `SimulationEngine` | `src/core/engine.py` | Registers mechanisms, runs timesteps, logs history |

**Design principles enforced:**

- Structure of Arrays (SoA), never Array of Structures (AoS).
- Vectorized NumPy operations and boolean masks throughout.
- Simulation core never imports `viz/` or plotting code.
- New stages add mechanisms via `register_mechanism()` without rewriting the engine loop.

---

## 3. Simulation stages implemented

### Stage 0 — Demography + neutral drift

**Script:** `src/run_stage0.py`

| Mechanism | Description |
|-----------|-------------|
| `WrightFisherReproduction` | Offspring traits sampled with replacement from parents |
| `NeutralContinuousMutation` | Gaussian noise on continuous traits |

**Purpose:** Null model for genetic drift and mutation–drift balance; validates against Wright–Fisher diffusion limits.

**Output:** `outputs/stage0_history.npz`

---

### Stage 1 — Space + selection gradient

**Script:** `src/run_stage1.py`

| Mechanism | Description |
|-----------|-------------|
| `RandomWalkMigration` | Gaussian random walk with reflective boundaries on `[0, 100]²` |
| `ThermalLandscape` | Static field \(T(x,y) = x\) |
| `ThermalSelection` | Gaussian viability: \(w_i = \exp(-(z_i - T_i)^2 / 2\sigma_{\mathrm{sel}}^2)\) |
| `WrightFisherReproduction` | Mask-aware reproduction from survivors |
| `NeutralContinuousMutation` | Trait noise |

**State added:** `pos_x`, `pos_y`, `trait_temp_opt`, `is_alive`, `local_temperature`

**Purpose:** Spatial cline formation—agents adapt `trait_temp_opt` to track the environmental temperature gradient.

**Outputs:** `outputs/stage1_history.npz`, `outputs/stage1_figures.png` (spatial map + cline validation via `viz/plot_stage1.py`)

---

### Stage 2 — Spatial social interaction + cooperation

**Script:** `src/run_stage2.py`

| Mechanism | Description |
|-----------|-------------|
| `SpatialPublicGoodsGame` | Local PGG via `scipy.spatial.cKDTree` ball queries (\(O(N \cdot \langle k \rangle)\), not \(O(N^2)\)) |
| `EnergyWeightedReproduction` | Parents sampled proportional to post-game `energy`; viscous dispersal |
| `NeutralContinuousMutation` | Mutation on `trait_temp_opt` and `trait_coop` (clipped to \([0,1]\)) |

**State added:** `trait_coop` (cooperation propensity), `energy` (payoff accumulator)

**Purpose:** Test whether cooperation can emerge via spatial reciprocity when \(B > C\). Thermal selection is **disabled** to isolate the social mechanism.

**Latest run (seed 42, N=1000, 1000 generations):**

- Mean cooperation rose from **0.10 → 0.25**, consistent with kin clustering under viscous reproduction.
- Artifacts: `outputs/stage2_history.npz`, `outputs/stage2_figures.png`, `outputs/stage2_simulation.gif`

---

## 4. Mechanism inventory

All mechanisms live under `src/mechanisms/`:

```
base.py          → BaseMechanism (ABC)
demography.py    → WrightFisherReproduction, EnergyWeightedReproduction
environment.py   → ThermalLandscape, ThermalSelection
migration.py     → RandomWalkMigration
mutation.py      → NeutralContinuousMutation
social.py        → SpatialPublicGoodsGame
```

---

## 5. Visualization layer

Strictly decoupled from `src/`—reads `.npz` artifacts only.

| Script | Function |
|--------|----------|
| `viz/plot_stage1.py` | Spatial trait map + cline validation (trait vs. \(T(x)=x\)) |
| `viz/plot_stage2.py` | Mean cooperation time series + spatial cooperation map |
| `viz/make_video.py` | Animated spatial simulation from trajectory arrays (`.mp4` via ffmpeg, else `.gif`) |

**Trajectory recording:** `engine.run(..., record_frames=True)` saves `pos_x_history`, `pos_y_history`, `trait_*_history` with shape `[F, N]` for frame-by-frame animation.

---

## 6. Documentation & knowledge base

`ONTOLOGY.md` defines queryable mappings for:

- SoA variables ↔ population genetics terminology
- ALife concepts ↔ astrophysical N-body analogues
- Stage-specific observables and artifact schemas
- Key concepts: **genetic drift**, **cline**, **fitness landscape**, **migration–selection balance**, **public goods game**, **Hamilton's rule**, **spatial reciprocity**

---

## 7. What is not yet done

| Item | Status |
|------|--------|
| **Stage 3** — dual inheritance (genes + culture) | Planned |
| **Ensemble runners** in `experiments/` | Scaffold only (`.gitkeep`) |
| **Analytical regression tests** in `tests/` | Scaffold only |
| **Stage 0 viz scripts** (`plot_population_trace.py`, etc.) | Documented in `viz/README.md`, not implemented |
| **Ensemble validation** over multiple seeds | Required by `RULES.md`; not yet automated |
| **MP4 video export** | Requires ffmpeg on PATH (currently falls back to GIF) |

---

## 8. Quick reference — run everything

```bash
pip install -r requirements.txt

cd src
python run_stage0.py    # neutral drift
python run_stage1.py    # spatial cline
python run_stage2.py    # cooperation

cd ..
python viz/plot_stage1.py --input outputs/stage1_history.npz
python viz/plot_stage2.py --input outputs/stage2_history.npz
python viz/make_video.py --input outputs/stage2_history.npz --stage 2 --output outputs/stage2_simulation.mp4
```

---

*Last updated: reflects Stages 0–2, trajectory video pipeline, and latest Stage 2 ensemble run.*
