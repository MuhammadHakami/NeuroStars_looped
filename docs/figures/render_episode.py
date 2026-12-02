"""Story figures of one episode: what the camera saw, the panorama PanoVLN read, and the path.

  # 1. rerun the episode with frame and panorama dumps (navigator server running; judging data only)
  repro/run_agent.sh val_unseen $W/repro/figs/parts $W/repro/valL_scratch/rewrites_val_unseen.json 1 \
      --only 1149 --network $W/repro/trained/network \
      --measurements DISTANCE_TO_GOAL SUCCESS COLLISIONS --dump-frames --keep-inputs
  # 2. extract (our runtime env): rebuilds the agent's own coloured point memory (lwsp/viewcloud.py)
  #    from the dumped RGB-D frames and poses, and writes docs/figures/data/episode_<id>.npz
  python docs/figures/render_episode.py extract 1149 $W/repro/figs/parts/0
  # 3. plot (any Python with matplotlib): docs/figures/episode_<id>_*.png
  uv run --no-project --with matplotlib --with numpy python docs/figures/render_episode.py plot 1149

Poses: positions are the simulator's (saved before every action); the heading is dead-reckoned from
the episode's start rotation and the 15-degree turns, and the pitch from the 30-degree looks.
The goal is drawn for the reader only; the agent never receives it.
"""
import gzip
import io
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "data"
OUT = Path(__file__).resolve().parent
CELL_M = 0.03                  # top-down raster
CEILING_M = 1.55               # drop points this high above the floor (ceilings, upper walls)
RANGE_M = 6.0                  # drop far, sparse points
TURN = math.radians(15.0)
TILT = math.radians(30.0)
KEY_FRAMES = {                 # episode 1149: the moments the README tells
    "1149": [(12, "scanning: a person stands right ahead"),
             (28, "two LOOK_DOWNs: the camera tilts 60\u00b0 to check the floor before stepping"),
             (46, "around the sofa, people resting on it"),
             (118, "someone in the way: the planned step is refused"),
             (200, "the kitchen, someone at the counter"),
             (214, "STOP at the island table, 0.50 m from the goal")],
}


# ------------------------------------------------------------------ extract ----
def _row(run_dir, episode_id):
    for path in sorted((run_dir / "partial").glob("*.json")):
        for row in json.loads(path.read_text())["rows"]:
            if row["episode_id"] == episode_id:
                return row
    raise SystemExit(f"episode {episode_id} not found in {run_dir}")


def _poses(row, start_rotation):
    """Heading and downward pitch at every saved frame (the observation before each action)."""
    sys.path.insert(0, str(ROOT))
    from lwsp.perception import heading_of
    heading, pitch, poses = heading_of(tuple(start_rotation)), 0, []
    for action in row["actions"]:
        poses.append((heading, pitch * TILT))
        heading += {"TURN_LEFT": TURN, "TURN_RIGHT": -TURN}.get(action, 0.0)
        pitch += {"LOOK_DOWN": 1, "LOOK_UP": -1}.get(action, 0)
    return poses


def _points(row, frames, poses):
    """Every frame through the agent's own ViewCloud projection -> (u, v, height above floor, rgb)."""
    from lwsp.viewcloud import ViewCloud
    cloud = ViewCloud(1.25, 90.0, 10.0, device="cpu")     # camera height, HFOV, max depth (task config)
    chunks = []
    for rgb, depth, place, (heading, pitch) in zip(frames["rgb"], frames["depth"], row["places"], poses):
        cloud.add(rgb, depth.astype(np.float32), place[:3], heading, pitch)
        xyz, colour = (t.numpy() for t in cloud.frames[-1])
        rise = xyz[:, 2] - place[1]
        near = np.hypot(xyz[:, 0] - place[0], xyz[:, 1] + place[2]) < RANGE_M
        keep = near & (rise < CEILING_M) & (rise > -0.3)
        chunks.append((xyz[keep, 0], xyz[keep, 1], rise[keep], colour[keep]))
    return [np.concatenate(parts) for parts in zip(*chunks)]


def _raster(u, v, rise, colour):
    """Top-down image: in every cell the highest point below the ceiling cut."""
    u0, v0 = u.min() - 0.5, v.min() - 0.5
    cols = int((u.max() + 0.5 - u0) / CELL_M) + 1
    rows = int((v.max() + 0.5 - v0) / CELL_M) + 1
    image = np.zeros((rows, cols, 3), np.uint8)
    filled = np.zeros((rows, cols), bool)
    order = np.argsort(rise)                                # later writes (higher points) win
    r = (rows - 1 - ((v[order] - v0) / CELL_M).astype(int))
    c = ((u[order] - u0) / CELL_M).astype(int)
    image[r, c] = colour[order]
    filled[r, c] = True
    return image, filled, (u0, u0 + cols * CELL_M, v0, v0 + rows * CELL_M)


def _panorama(inputs, index):
    from PIL import Image
    packed = np.load(inputs / f"{index:03d}.npz")
    return np.asarray(Image.open(io.BytesIO(packed[packed.files[-1]].tobytes())).convert("RGB"))


def extract(episode_id, run_dir):
    run_dir = Path(run_dir)
    work = Path(os.environ.get("W", Path.home() / "Documents/challenge/havln-work"))
    row = _row(run_dir, episode_id)
    episodes = json.load(gzip.open(work / "data/HA-R2R/val_unseen/val_unseen.json.gz", "rt"))["episodes"]
    episode = next(e for e in episodes if str(e["episode_id"]) == episode_id)
    frames = np.load(run_dir / "frames" / f"{episode_id}.npz")
    poses = _poses(row, episode["start_rotation"])
    image, filled, extent = _raster(*_points(row, frames, poses))
    rewrites = json.loads((work / "repro/valL_scratch/rewrites_val_unseen.json").read_text())
    instruction = " ".join(episode["instruction"]["instruction_text"].split())
    keys = KEY_FRAMES.get(episode_id, [])
    first = row["decisions"][0]
    np.savez_compressed(
        DATA / f"episode_{episode_id}.npz", topdown=image, filled=filled, extent=np.array(extent),
        path=np.array([[p[0], -p[2]] for p in row["places"]]), goal=np.array(episode["goals"][0]["position"])[[0, 2]] * [1, -1],
        actions=np.array(row["actions"]), modes=np.array(row["modes"]),
        panorama=_panorama(run_dir / "inputs" / episode_id, 0), scan=frames["rgb"][:18],
        key_index=np.array([k for k, _ in keys], int), key_frames=frames["rgb"][[k for k, _ in keys]] if keys else np.zeros(0),
        meta=json.dumps({"instruction": instruction, "rewrite": rewrites[episode_id],
                         "plan": first["actions"], "executed": [step[2] for step in row["log"][:2]],
                         "captions": [c for _, c in keys], "metrics": row["metrics"],
                         "scene": episode["scene_id"].split("/")[1], "actions": len(row["actions"])}))
    print("wrote", DATA / f"episode_{episode_id}.npz", image.shape)


# ------------------------------------------------------------------ plot ----
INK, INK2, SURFACE, HAIR = "#191919", "#666666", "#ffffff", "#e7e7e7"
MODE_COLOUR = {"plan": "#00b894", "tight": "#00b894", "route": "#f2a600", "nudge": "#ee7fac",
               "squeeze": "#008a17"}       # the action-budget chart's slots for the same modes
SCAN_COLOUR, LOOK_COLOUR = "#257de0", "#191919"
MAP_CELL_M = 0.05                          # display: the agent's own map resolution


def _coarse(data):
    """The 3 cm raster pooled to 5 cm cells (fewer holes), faded so the path stays readable."""
    image, filled = data["topdown"].astype(np.float32), data["filled"]
    k = int(round(MAP_CELL_M / CELL_M)) or 1
    rows, cols = (image.shape[0] // k) * k, (image.shape[1] // k) * k
    weight = filled[:rows, :cols].reshape(rows // k, k, cols // k, k).sum(axis=(1, 3))
    total = (image[:rows, :cols] * filled[:rows, :cols, None]).reshape(rows // k, k, cols // k, k, 3).sum(axis=(1, 3))
    colour = total / np.maximum(weight, 1)[..., None]
    faded = np.where(weight[..., None] > 0, 0.18 * 255 + 0.82 * colour, 250)
    u0, _, _, v1 = data["extent"]
    return faded.astype(np.uint8), (u0, u0 + (cols // k) * MAP_CELL_M, v1 - (rows // k) * MAP_CELL_M, v1)


def _path(ax, data):
    path, modes, actions = data["path"], data["modes"], data["actions"]
    for k in range(len(path) - 1):
        if actions[k] == "MOVE_FORWARD" and np.hypot(*(path[k + 1] - path[k])) > 0.01:
            xs, ys = zip(path[k], path[k + 1])
            ax.plot(xs, ys, color=SURFACE, linewidth=6.0, solid_capstyle="round", zorder=2)
            ax.plot(xs, ys, color=MODE_COLOUR.get(str(modes[k]), INK2), linewidth=3.0, solid_capstyle="round", zorder=3)
    ax.scatter(*path[0], s=110, color=SCAN_COLOUR, edgecolors=SURFACE, linewidths=2, zorder=5)
    looks = [k for k, a in enumerate(actions) if a == "LOOK_DOWN"]
    ax.scatter(path[looks, 0], path[looks, 1] - 0.18, marker="v", s=60, color=LOOK_COLOUR, edgecolors=SURFACE,
               linewidths=1.2, zorder=6)


def _map_axes(ax, data):
    import matplotlib.patches as patches
    image, extent = _coarse(data)
    ax.imshow(image, extent=extent, interpolation="nearest")
    _path(ax, data)
    path, goal = data["path"], data["goal"]
    ax.add_patch(patches.Circle(goal, 3.0, fill=False, edgecolor=INK2, linewidth=1.0, zorder=2))
    ax.scatter(*goal, marker="*", s=200, color=INK, edgecolors=SURFACE, linewidths=1.5, zorder=5)
    offsets = [(-12, 12), (12, 12), (-12, 12), (12, -12), (0, -15), (-14, 0)]
    for number, (k, offset) in enumerate(zip(data["key_index"], offsets), start=1):
        ax.annotate(str(number), path[k], xytext=offset, textcoords="offset points", fontsize=9, fontweight="bold",
                    color=SURFACE, ha="center", va="center", zorder=7,
                    bbox={"boxstyle": "circle,pad=0.25", "facecolor": INK, "edgecolor": SURFACE, "linewidth": 1.2})
    xs, ys = np.r_[path[:, 0], goal[0]], np.r_[path[:, 1], goal[1]]
    span = max(np.ptp(xs), np.ptp(ys)) / 2 + 1.0
    centre = ((xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2)
    ax.set_xlim(centre[0] - span, centre[0] + span)
    ax.set_ylim(centre[1] - span, centre[1] + span)
    ax.plot([centre[0] + span - 1.3, centre[0] + span - 0.3], [centre[1] - span + 0.35] * 2, color=INK, linewidth=2)
    ax.text(centre[0] + span - 0.8, centre[1] - span + 0.45, "1 m", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(HAIR)


def _legend(fig, anchor):
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=MODE_COLOUR["plan"], linewidth=3, label="planned step (PanoVLN plan, clear on the map)"),
               Line2D([], [], color=MODE_COLOUR["route"], linewidth=3, label="detour step (LoopedWSP route around a blocked step)"),
               Line2D([], [], color=MODE_COLOUR["nudge"], linewidth=3, label="nudge toward the wanted heading"),
               Line2D([], [], marker="o", linestyle="", color=SCAN_COLOUR, markersize=8, label="start: 18-turn scan"),
               Line2D([], [], marker="v", linestyle="", color=LOOK_COLOUR, markersize=7, label="LOOK_DOWN + LOOK_UP floor check"),
               Line2D([], [], marker="*", linestyle="", color=INK, markersize=10,
                      label="goal and 3 m success circle (for the reader; the agent never gets it)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=anchor, ncol=1, frameon=False, fontsize=8.5,
               labelcolor=INK2, handlelength=1.8)


def plot_story(episode_id, data, meta):
    import textwrap
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    fig = plt.figure(figsize=(13, 7.4), dpi=150, facecolor=SURFACE)
    left = fig.add_axes([0.0, 0.2, 0.45, 0.68])
    _map_axes(left, data)
    _legend(fig, (0.0, 0.195))
    width, gap = 0.17, 0.012
    for number, (frame, caption, k) in enumerate(zip(data["key_frames"], meta["captions"], data["key_index"]), start=1):
        row, col = divmod(number - 1, 3)
        cell = fig.add_axes([0.475 + col * (width + gap), 0.56 - row * 0.43, width, width * 13 / 7.4])
        cell.imshow(frame[..., :3], interpolation="bicubic")
        cell.set_xticks([])
        cell.set_yticks([])
        for spine in cell.spines.values():
            spine.set_visible(False)
        cell.text(0.0, -0.04, f"{number}  step {k}", transform=cell.transAxes, fontsize=9.5, fontweight="bold", va="top")
        cell.text(0.0, -0.13, "\n".join(textwrap.wrap(caption, 34)), transform=cell.transAxes, fontsize=8.5,
                  color=INK2, va="top", linespacing=1.3)
    m = meta["metrics"]
    fig.text(0.0, 0.985, f"val_unseen episode {episode_id}:  “{meta['rewrite']}”", fontsize=13,
             fontweight="bold", va="top")
    fig.text(0.0, 0.935, f"{len(meta['instruction'].split())}-word instruction rewritten to "
             f"{len(meta['rewrite'].split())} words · {meta['actions']} actions · success, "
             f"{m['distance_to_goal']:.2f} m from the goal · {m['collisions']} collisions · "
             "map = the agent's own coloured point memory seen from above", fontsize=9.5, color=INK2, va="top")
    fig.savefig(OUT / f"episode_{episode_id}_story.png", facecolor=SURFACE, bbox_inches="tight", pad_inches=0.2)


def _band(pano):
    """Rows of the panorama that hold any seen pixel (the level camera covers about +-35 deg)."""
    seen = np.where(pano.max(axis=(1, 2)) > 8)[0]
    return pano[seen.min():seen.max() + 1]


def _opening_turn(meta):
    turn = 0
    for action in (a for prefix in meta["executed"] for a in prefix):
        if action == "MOVE_FORWARD":
            break
        turn += 15 if action == "TURN_LEFT" else -15
    return turn


def plot_panorama(episode_id, data, meta):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    pano, scan = _band(data["panorama"]), data["scan"]
    fig = plt.figure(figsize=(13, 5.0), dpi=150, facecolor=SURFACE)
    side = 1.0 / 18
    for k in range(18):
        cell = fig.add_axes([k * side + 0.001, 0.70, side - 0.002, side * 13 / 5.0])
        cell.imshow(scan[k][..., :3], interpolation="bicubic")
        cell.axis("off")
    ax = fig.add_axes([0.0, 0.0, 1.0, 0.64])
    ax.imshow(pano, interpolation="bicubic", aspect="auto")
    height, width = pano.shape[:2]
    turn = _opening_turn(meta)
    x, y = width / 2 - turn / 360 * width, height * 0.80
    for colour, line, scale in ((SURFACE, 4.5, 24), (SCAN_COLOUR, 2.5, 20)):
        ax.annotate("", xy=(x, y), xytext=(width / 2, y),
                    arrowprops={"arrowstyle": "-|>", "color": colour, "linewidth": line, "mutation_scale": scale})
    side_word = "left" if turn > 0 else "right"
    ax.text((x + width / 2) / 2, y - height * 0.07, f"PanoVLN's plan: turn {abs(turn)}° {side_word}, then walk",
            ha="center", va="bottom", fontsize=10, fontweight="bold", color=INK,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": SURFACE, "edgecolor": "none", "alpha": 0.92})
    ax.text(width / 2, height * 0.03, "▼ start facing", ha="center", va="top", fontsize=9, color=SURFACE,
            fontweight="bold")
    ax.axis("off")
    fig.text(0.0, 0.875, "Look first: 18 turns of the single 90° camera (top) become the 360° panorama "
             "the navigator reads (bottom)", fontsize=12, fontweight="bold", va="bottom")
    fig.text(0.0, 0.655, "The panorama is re-rendered from the agent's coloured point memory; directions it has "
             "never seen stay black. Left in the image is left of the agent.", fontsize=9, color=INK2)
    fig.savefig(OUT / f"episode_{episode_id}_panorama.png", facecolor=SURFACE, bbox_inches="tight", pad_inches=0.2)


def plot(episode_id):
    data = np.load(DATA / f"episode_{episode_id}.npz")
    meta = json.loads(str(data["meta"]))
    plot_story(episode_id, data, meta)
    plot_panorama(episode_id, data, meta)
    print("wrote", *sorted(p.name for p in OUT.glob(f"episode_{episode_id}_*.png")))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    if sys.argv[1] == "extract":
        extract(sys.argv[2], sys.argv[3])
    else:
        plot(sys.argv[2])
