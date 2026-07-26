# RULES — Project Source of Truth

These rules are **immutable constraints** for all code, experiments, and AI-assisted development in this repository. When in doubt, read this file first.

## Architecture

- **Structure of Arrays (SoA), never Array of Structures (AoS).** All agent state lives in contiguous NumPy arrays indexed by agent ID (e.g., `fitness[N]`, `genotype[N, L]`, `alive[N]`).
- **No OOP agents in the simulation loop.** Do not use `class Agent:` or per-agent method dispatch in hot paths. Python classes may exist only for configuration, I/O, or orchestration outside the inner loop.
- **Vectorize the inner loop.** Birth, death, mutation, and sampling must be expressed as array operations, random draws, and boolean masks—mirroring N-body particle integrators.
- **Preallocate capacity.** Grow arrays by amortized doubling when population exceeds capacity; do not rebuild the full state each timestep.

## Scope Limitation

- **Build incrementally.** Each stage adds one mechanism family and must validate before the next stage begins.
- **Stage 0 (current):** Demography + neutral drift only—birth, death, finite population, neutral continuous mutation. No space, no networks, no culture, no selection beyond demographic filtering.
- **Never add features unless explicitly requested.** Spatial grids, interaction networks, game-theoretic payoffs, cultural transmission, and similar extensions belong to future stages—not opportunistic additions to Stage 0.
- **Minimal parameters.** Every new parameter must have a theoretical justification and a planned sensitivity or calibration experiment.

## Scientific Validation

- **Ensemble runs are mandatory.** A single stochastic trajectory is never sufficient evidence. All reported results must aggregate over independent random seeds (replicates).
- **Compare to analytical theory.** Stage 0 must be checked against Wright–Fisher diffusion limits, neutral drift expectations, and (where applicable) Lotka–Volterra or branching-process benchmarks.
- **Reproducibility.** Record seed, parameter vector, and code version (commit hash) for every experiment artifact.
- **Separate concerns.** Core dynamics (`src/`) must not depend on plotting, `viz/`, or notebook code. The sim writes NumPy artifacts (see `ONTOLOGY.md`); `viz/` reads them. Analysis orchestration lives in `experiments/`; exploration in `notebooks/`.

## Masking and Population bookkeeping

- **Track liveness with boolean masks.** Use `alive[i]` (or equivalent) rather than deleting agents from arrays mid-simulation.
- **Compaction is optional, not default.** When an agent dies, mark it dead; optionally swap dead slots to the tail or maintain a free list—avoid O(N) reallocation every death event.
- **Active count vs. capacity.** Distinguish `n_alive` (or `pop_size`) from array capacity `N_max`. Demographic events operate on the live subset via masks or compact indices.
- **Consistent indexing.** Document whether operations use full-array indexing with masks or compacted live-only views; do not mix conventions within a module.

## Mathematical Language and Mapping

Use population genetics and statistical mechanics terminology consistently:

| Code concept        | Theory term                          |
|---------------------|--------------------------------------|
| Finite population   | Genetic drift, effective population size \(N_e\) |
| Neutral mutation    | Neutral evolution, mutation–drift balance |
| Birth/death rates   | Demographic stochasticity, branching process |
| Ensemble over seeds | Ergodic averaging / Monte Carlo over stochastic realizations |
| Diffusion limit     | Wright–Fisher, Fokker–Planck forward equation |
| Allele frequency    | State variable in WF or Moran diffusion |

- Name variables and functions after the mechanism they implement (e.g., `wright_fisher_step`, `neutral_mutation`), not anthropomorphic labels (`agent_thinks`, `society_update`).
- Document expected scaling laws (e.g., drift variance \(\propto 1/N_e\)) in docstrings or experiment READMEs when introducing new dynamics.

## Repository Layout

- `src/` — vectorized core simulation (SoA state, timestep kernels).
- `tests/` — unit and regression tests against analytical results.
- `experiments/` — batch scripts, parameter sweeps, ensemble runners; writes `artifacts/`.
- `viz/` — **read-only** plotting layer; consumes `.npy`/`.npz` artifacts; Stage 0: 2D `matplotlib` line plots only.
- `notebooks/` — exploratory analysis only; must not be imported by `src/`.
- `ONTOLOGY.md` — data dictionary, scientific mappings, artifact schema (queryable knowledge source).

## Dependencies

- **Allowed runtime deps (Stage 0):** `numpy`, `scipy`, `matplotlib`, `pytest`.
- Do not introduce new dependencies without updating `requirements.txt` and justifying the need in an experiment or design note.
