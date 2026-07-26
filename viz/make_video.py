"""Generate simulation video from saved trajectory artifacts."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

sys.path.insert(0, str(Path(__file__).resolve().parent))

from env_render import draw_environment_background, read_preset_from_artifact, terrain_from_artifact
from lineage_render import lineage_facecolors
from speciation_render import species_facecolors

STAGE_FIELDS = {
    1: {
        "color_key": "trait_temp_opt_history",
        "label": "trait_temp_opt",
        "cmap": "coolwarm",
        "vmin": 0.0,
        "vmax": 100.0,
        "title": "Stage 1 — thermal optimum",
    },
    2: {
        "color_key": "trait_coop_history",
        "label": "trait_coop",
        "cmap": "viridis",
        "vmin": 0.0,
        "vmax": 1.0,
        "title": "Stage 2 — cooperation",
    },
    3: {
        "color_key": "trait_culture_history",
        "label": "trait_culture",
        "cmap": "plasma",
        "vmin": 0.0,
        "vmax": 1.0,
        "title": "Stage 3 — culture",
    },
}


def load_trajectory(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path)
    required = ("frame_t", "pos_x_history", "pos_y_history")
    missing = [key for key in required if key not in data.files]
    if missing:
        raise KeyError(
            f"Missing trajectory arrays {missing} in {path}. "
            "Re-run with engine.run(..., record_frames=True)."
        )
    return {key: data[key] for key in data.files}


def resolve_color_field(
    trajectory: dict[str, np.ndarray],
    stage: int | None,
    field: str | None,
) -> dict[str, object]:
    if field is not None:
        if field not in trajectory:
            raise KeyError(f"Color field '{field}' not found in artifact.")
        meta = {
            "color_key": field,
            "label": field.replace("_history", ""),
            "cmap": "viridis",
            "vmin": float(np.nanmin(trajectory[field])),
            "vmax": float(np.nanmax(trajectory[field])),
            "title": f"Simulation — {field.replace('_history', '')}",
        }
        return meta

    if stage is not None and stage in STAGE_FIELDS:
        meta = dict(STAGE_FIELDS[stage])
        if meta["color_key"] not in trajectory:
            raise KeyError(
                f"Stage {stage} expects '{meta['color_key']}' in artifact. "
                f"Available: {list(trajectory.keys())}"
            )
        return meta

    for candidate in ("trait_culture_history", "trait_coop_history", "trait_temp_opt_history"):
        if candidate in trajectory:
            if candidate.startswith("trait_culture"):
                fallback_stage = 3
            elif candidate.startswith("trait_coop"):
                fallback_stage = 2
            else:
                fallback_stage = 1
            return resolve_color_field(trajectory, fallback_stage, None)

    raise KeyError(
        "Could not infer color field. Pass --stage 1|2 or --field trait_coop_history."
    )


def subsample_frames(
    trajectory: dict[str, np.ndarray],
    subsample: int,
) -> dict[str, np.ndarray]:
    if subsample <= 1:
        return trajectory

    n_frames = trajectory["frame_t"].shape[0]
    indices = np.arange(0, n_frames, subsample, dtype=np.int64)
    if indices[-1] != n_frames - 1:
        indices = np.append(indices, n_frames - 1)

    reduced: dict[str, np.ndarray] = {}
    for key, value in trajectory.items():
        if value.ndim == 1 and value.shape[0] == n_frames:
            reduced[key] = value[indices]
        elif value.ndim == 2 and value.shape[0] == n_frames:
            reduced[key] = value[indices]
        else:
            reduced[key] = value
    return reduced


def pick_writer(output_path: Path, fps: int) -> tuple[str, object]:
    if output_path.suffix.lower() == ".mp4" and shutil.which("ffmpeg"):
        return "ffmpeg", FFMpegWriter(fps=fps, bitrate=2400)

    if output_path.suffix.lower() != ".gif":
        output_path = output_path.with_suffix(".gif")
    return "pillow", PillowWriter(fps=fps)


def render_video(
    trajectory: dict[str, np.ndarray],
    meta: dict[str, object],
    output_path: Path,
    *,
    fps: int = 10,
    dpi: int = 120,
    coop_mean: np.ndarray | None = None,
    coop_t: np.ndarray | None = None,
    env_preset: str = "mosaic",
    atol_centers_x: np.ndarray | None = None,
    atol_centers_y: np.ndarray | None = None,
    terrain_data: dict[str, np.ndarray | None] | None = None,
    color_by: str = "trait",
) -> Path:
    pos_x = trajectory["pos_x_history"]
    pos_y = trajectory["pos_y_history"]
    colors = trajectory[str(meta["color_key"])]
    frame_t = trajectory["frame_t"]
    n_frames = frame_t.shape[0]
    has_species = "species_id_history" in trajectory
    has_lineage = "novel_lineage_history" in trajectory

    has_coop_panel = coop_mean is not None and coop_t is not None
    if has_coop_panel:
        fig, (ax_space, ax_line) = plt.subplots(
            1, 2, figsize=(11, 5), gridspec_kw={"width_ratios": [1.2, 1.0]}
        )
    else:
        fig, ax_space = plt.subplots(figsize=(6, 6))
        ax_line = None

    ax_space.set_facecolor("#1a1a2e")
    terrain = terrain_data or {}
    draw_environment_background(
        ax_space,
        env_preset,
        atol_centers_x=atol_centers_x,
        atol_centers_y=atol_centers_y,
        terrain_axis=terrain.get("terrain_axis"),
        terrain_elevation=terrain.get("terrain_elevation"),
        terrain_temperature=terrain.get("terrain_temperature"),
        terrain_is_river=terrain.get("terrain_is_river"),
        terrain_is_peak=terrain.get("terrain_is_peak"),
        terrain_is_ocean=terrain.get("terrain_is_ocean"),
        alpha=0.5,
    )

    if color_by == "species":
        if has_species:
            species0 = trajectory["species_id_history"][0]
        else:
            raise KeyError(
                "species_id_history required for --color-by species; re-run simulation."
            )
        scatter = ax_space.scatter(
            pos_x[0],
            pos_y[0],
            c=species_facecolors(species0),
            s=10,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.15,
            zorder=2,
        )
    elif color_by == "lineage":
        if not has_lineage:
            raise KeyError(
                "novel_lineage_history required for --color-by lineage; re-run simulation."
            )
        lineage0 = trajectory["novel_lineage_history"][0]
        scatter = ax_space.scatter(
            pos_x[0],
            pos_y[0],
            c=lineage_facecolors(lineage0),
            s=10,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.15,
            zorder=2,
        )
    else:
        scatter = ax_space.scatter(
            pos_x[0],
            pos_y[0],
            c=colors[0],
            cmap=str(meta["cmap"]),
            s=10,
            alpha=0.85,
            vmin=float(meta["vmin"]),
            vmax=float(meta["vmax"]),
            edgecolors="white",
            linewidths=0.15,
            zorder=2,
        )
    ax_space.set_xlim(0, 100)
    ax_space.set_ylim(0, 100)
    ax_space.set_aspect("equal")
    ax_space.set_xlabel("Position x")
    ax_space.set_ylabel("Position y")
    title = ax_space.set_title(f"{meta['title']} — generation {int(frame_t[0])}")

    if color_by not in ("species", "lineage"):
        fig.colorbar(scatter, ax=ax_space, label=str(meta["label"]))

    line = None
    time_marker = None
    if has_coop_panel and ax_line is not None:
        (line,) = ax_line.plot(coop_t, coop_mean, color="0.7", linewidth=1.5)
        time_marker, = ax_line.plot(
            [frame_t[0]], [np.interp(frame_t[0], coop_t, coop_mean)],
            "o", color="tab:green", markersize=7,
        )
        ax_line.set_xlim(coop_t[0], coop_t[-1])
        ax_line.set_ylim(0.0, max(1.0, float(np.nanmax(coop_mean)) * 1.05))
        ax_line.set_xlabel("Generation")
        ax_line.set_ylabel("Mean trait_coop")
        ax_line.set_title("Mean cooperation")
        ax_line.grid(True, alpha=0.3)

    def update(frame_idx: int) -> list:
        scatter.set_offsets(np.column_stack((pos_x[frame_idx], pos_y[frame_idx])))
        if color_by == "species":
            if has_species:
                sid = trajectory["species_id_history"][frame_idx]
            else:
                raise KeyError(
                    "species_id_history missing from artifact; re-run simulation with "
                    "record_frames=True after species inheritance fix. "
                    "Per-frame k-means inference causes label flicker."
                )
            scatter.set_facecolors(species_facecolors(sid))
        elif color_by == "lineage":
            lid = trajectory["novel_lineage_history"][frame_idx]
            scatter.set_facecolors(lineage_facecolors(lid))
        else:
            scatter.set_array(colors[frame_idx])
        title.set_text(f"{meta['title']} — generation {int(frame_t[frame_idx])}")
        artists: list = [scatter, title]
        if line is not None and time_marker is not None and coop_t is not None:
            current_t = frame_t[frame_idx]
            current_mean = float(np.interp(current_t, coop_t, coop_mean))
            time_marker.set_data([current_t], [current_mean])
            artists.extend([time_marker])
        return artists

    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000 // fps, blit=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer_name, writer = pick_writer(output_path, fps)
    if writer_name == "pillow" and output_path.suffix.lower() == ".mp4":
        output_path = output_path.with_suffix(".gif")

    anim.save(output_path, writer=writer, dpi=dpi)
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render EvoDyna spatial simulation video from .npz trajectory."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/stage2_history.npz"),
        help="Simulation artifact with pos_*_history arrays",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/simulation.mp4"),
        help="Output video path (.mp4 if ffmpeg available, else .gif)",
    )
    parser.add_argument(
        "--stage",
        type=int,
        choices=(1, 2, 3),
        default=None,
        help="Stage preset for color field and colormap",
    )
    parser.add_argument(
        "--field",
        type=str,
        default=None,
        help="Override color array name (e.g. trait_coop_history)",
    )
    parser.add_argument("--fps", type=int, default=10, help="Playback frames per second")
    parser.add_argument("--dpi", type=int, default=120, help="Figure DPI")
    parser.add_argument(
        "--subsample",
        type=int,
        default=1,
        help="Use every Nth recorded frame when rendering",
    )
    parser.add_argument(
        "--env",
        type=str,
        default=None,
        help="Environment preset (linear_x, radial, sinusoidal, mosaic, dual_ridge)",
    )
    parser.add_argument(
        "--color-by",
        choices=("trait", "species", "lineage"),
        default="trait",
        help="Color agents by trait field, species cluster, or novel lineage",
    )
    args = parser.parse_args()

    trajectory = load_trajectory(args.input)
    trajectory = subsample_frames(trajectory, args.subsample)
    meta = resolve_color_field(trajectory, args.stage, args.field)
    env_preset = args.env or read_preset_from_artifact(trajectory, "mosaic")
    atol_x = trajectory.get("atol_centers_x")
    atol_y = trajectory.get("atol_centers_y")
    terrain_data = terrain_from_artifact(trajectory)

    coop_mean = None
    coop_t = None
    if "coop_mean" in trajectory and str(meta["color_key"]) == "trait_coop_history":
        coop_mean = trajectory["coop_mean"]
        coop_t = trajectory["t"]

    saved_path = render_video(
        trajectory,
        meta,
        args.output,
        fps=args.fps,
        dpi=args.dpi,
        coop_mean=coop_mean,
        coop_t=coop_t,
        env_preset=env_preset,
        atol_centers_x=atol_x,
        atol_centers_y=atol_y,
        terrain_data=terrain_data,
        color_by=args.color_by,
    )
    print(f"Saved simulation video to {saved_path}")


if __name__ == "__main__":
    main()
