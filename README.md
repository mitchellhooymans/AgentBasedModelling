# EvoDyna: Vectorized Agent-Based Evolution

A scalable, minimal artificial-life platform for studying the emergence of complex adaptive systems through **vectorized population dynamics**—not kitchen-sink agent models.

---

## Vision

Complex social and evolutionary phenomena—cooperation, spatial structure, cultural inheritance—often arise from simple local rules acting on large populations. EvoDyna pursues these questions with the same engineering discipline as astrophysical **N-body** simulators: isolate mechanisms, preallocate contiguous state, vectorize the hot loop, and validate against analytical theory before adding complexity.

The long-term goal is a modular pipeline where each stage introduces one well-defined mechanism (demography, space, games, dual inheritance) and must pass ensemble-level statistical checks against known limits. Single trajectories are anecdotes; ensemble averages and variance are evidence.

---

## Architecture

### Structure of Arrays (SoA) + mechanism pipeline

Agent state lives in **NumPy arrays**, not Python objects. Dynamics are applied by a ordered list of **mechanisms** (`BaseMechanism.apply(state)`) orchestrated by `SimulationEngine`:

```
pos_x[N], pos_y[N]           # spatial coordinates
trait_temp_opt[N]            # thermal optimum (Stage 1+)
trait_coop[N]                # cooperation propensity (Stage 2+)
energy[N]                    # post-interaction payoff (Stage 2+)
is_alive[N]                  # boolean viability mask
```

The inner loop never uses `class Agent:` dispatch. Birth, death, selection, migration, and game payoffs are array operations, masks, and batched RNG—mirroring N-body integrators.

| Module | Role |
|--------|------|
| `src/core/state.py` | Pure SoA data container (`SimulationState`) |
| `src/core/engine.py` | Mechanism pipeline, time series + trajectory logging |
| `src/mechanisms/` | Pluggable rules (demography, environment, migration, social, mutation) |
| `src/run_stage*.py` | Stage entry points |
| `viz/` | **Read-only** plotting and video (never imported by `src/`) |

See [`RULES.md`](RULES.md) for immutable constraints and [`ONTOLOGY.md`](ONTOLOGY.md) for variable definitions, observables, and artifact schemas.

---

## Stages

| Stage | Script | Mechanisms | Validation target |
|-------|--------|------------|-------------------|
| **0** | `run_stage0.py` | Wright–Fisher reproduction + neutral mutation | Genetic drift, WF diffusion |
| **1** | `run_stage1.py` | Migration, thermal gradient, Gaussian selection | Cline / reaction–diffusion |
| **2** | `run_stage2.py` | Spatial public goods game + energy-weighted reproduction | Hamilton's rule, spatial reciprocity |
| **3** *(planned)* | — | Dual inheritance (genes + culture) | Cultural drift null models |

Each stage is isolated: Stage 2 omits thermal selection so social dynamics can be studied in a uniform environment.

---

## Project layout

```
AgentBasedModelling/
├── README.md
├── RULES.md
├── ONTOLOGY.md
├── requirements.txt
├── src/
│   ├── core/              # SimulationState, SimulationEngine
│   ├── mechanisms/        # BaseMechanism implementations
│   ├── run_stage0.py
│   ├── run_stage1.py
│   └── run_stage2.py
├── tests/
├── experiments/
├── viz/
│   ├── plot_stage1.py
│   ├── plot_stage2.py
│   └── make_video.py      # trajectory → .mp4 / .gif
├── outputs/               # run artifacts (gitignored)
└── notebooks/
```

---

## Getting started

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

### Run a simulation

```bash
cd src
python run_stage2.py
```

This writes `outputs/stage2_history.npz` containing time series (`t`, `coop_mean`, …) and **trajectory arrays** (`pos_x_history`, `pos_y_history`, `trait_coop_history`, …) when `record_frames=True`.

### Static figures

```bash
python viz/plot_stage2.py --input outputs/stage2_history.npz --output outputs/stage2_figures.png
```

### Simulation video

After a run completes, render a spatial animation from the saved trajectory:

```bash
python viz/make_video.py \
  --input outputs/stage2_history.npz \
  --stage 2 \
  --output outputs/stage2_simulation.mp4 \
  --fps 10
```

- **Stage 1** — color agents by `trait_temp_opt` (thermal cline).
- **Stage 2** — color by `trait_coop`; includes a live mean-cooperation trace.
- **`.mp4`** requires [ffmpeg](https://ffmpeg.org/) on your `PATH`.
- If ffmpeg is unavailable, output automatically falls back to **`.gif`** (via pillow).

Use `--subsample 2` to render every other stored frame for faster encoding on long runs.

---

## Visualization contract

The simulator **writes**; `viz/` **reads**. No imports from `viz/` in `src/`.

| Artifact | Contents |
|----------|----------|
| Time series | `t`, `n_alive`, `z_mean`, `z_var`, `coop_mean` |
| Final snapshot | `pos_x`, `pos_y`, `trait_temp_opt`, `trait_coop` |
| Trajectory (video) | `frame_t`, `pos_*_history`, `trait_*_history` with shape `[F, N]` |

Enable trajectory recording:

```python
engine.run(timesteps=1000, record_frames=True, frame_stride=2)
engine.save_results("outputs/stage2_history.npz", include_spatial=True)
```

---

## Testing

```bash
pytest
```

---

## License

TBD.
