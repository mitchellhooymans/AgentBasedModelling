# Visualization Layer (`viz/`)

**Strictly decoupled from the simulation core.** Nothing under `src/` may import from `viz/`.

## Workflow

1. **Simulate** — run a stage script from `src/` with `record_frames=True`.
2. **Static figures** — `plot_stage1.py`, `plot_stage2.py` for summary diagnostics.
3. **Video** — `make_video.py` reads trajectory arrays and renders `.mp4` or `.gif`.

```
src/run_stage2.py  →  outputs/stage2_history.npz
viz/plot_stage2.py →  outputs/stage2_figures.png
viz/make_video.py  →  outputs/stage2_simulation.mp4
```

## Trajectory artifact contract

When `engine.run(..., record_frames=True)` is used, `save_results()` embeds:

| Array | Shape | Description |
|-------|-------|-------------|
| `frame_t` | `[F]` | Generation index per frame |
| `pos_x_history` | `[F, N]` | Agent x positions over time |
| `pos_y_history` | `[F, N]` | Agent y positions over time |
| `trait_temp_opt_history` | `[F, N]` | Thermal trait per frame |
| `trait_coop_history` | `[F, N]` | Cooperation trait per frame |

See [`ONTOLOGY.md`](../ONTOLOGY.md) for full schemas.

## Scripts

| Script | Input | Output |
|--------|-------|--------|
| `plot_stage1.py` | `stage1_history.npz` | Spatial trait map + cline validation |
| `plot_stage2.py` | `stage2_history.npz` | Cooperation time series + spatial map |
| `make_video.py` | `.npz` with `*_history` arrays | `.mp4` (ffmpeg) or `.gif` (pillow) |

### Video rendering

```bash
python viz/make_video.py \
  --input outputs/stage2_history.npz \
  --stage 2 \
  --output outputs/stage2_simulation.mp4 \
  --fps 10
```

Options:

- `--stage 1|2` — preset colormap and color field
- `--field trait_coop_history` — override color array
- `--subsample N` — render every Nth stored frame (faster playback encoding)
- `.mp4` requires **ffmpeg** on `PATH`; otherwise output falls back to `.gif` via pillow

Stage 2 videos include a side panel tracking mean cooperation over time.
