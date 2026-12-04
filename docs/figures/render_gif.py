"""Animated figures: an episode as the agent lived it, two runs of one episode, and the policy's loops.

Run in the runtime environment (needs lwsp/ and the frames dumped by `run_lwsp.py --explain --dump-frames`):

  python docs/figures/render_gif.py episode 1149 RUN_DIR out.gif [--label TEXT] [--split val_unseen]
  python docs/figures/render_gif.py compare 1149 RUN_A RUN_B out.gif --labels "TEXT A" "TEXT B"
  python docs/figures/render_gif.py loops 1149 RUN_DIR CALL out.gif          # CALL: index of a ROUTE call

Left of every panel: the camera frame before the action. Right: the agent's own coloured point memory
seen from above, growing as frames arrive, with the path so far. The goal and its 3 m circle are drawn
for the reader only; the agent never receives them.
"""
import argparse
import gzip
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_episode import CEILING_M, RANGE_M, _poses, _row  # noqa: E402

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
INK, INK2, SURFACE, HAIR, EMPTY = (25, 25, 25), (102, 102, 102), (255, 255, 255), (231, 231, 231), (246, 246, 246)
MODE_COLOUR = {"plan": (0, 184, 148), "tight": (0, 184, 148), "route": (242, 166, 0), "nudge": (238, 127, 172),
               "squeeze": (0, 138, 23)}
BUMP, AGENT = (214, 48, 49), (37, 125, 224)
MODE_TEXT = {"scan": "looking around (scan)", "align": "turning to the plan", "plan": "planned step",
             "tight": "planned step, tight", "route": "detour: route search in the looped policy",
             "nudge": "nudge toward the wanted heading", "squeeze": "squeeze through a gap", "": "floor check"}
SIDE, GAP, HEAD, FOOT = 300, 10, 34, 46          # panel geometry (pixels)
CELL_M = 0.04                                    # top-down raster
FRAMES, FPS, HOLD = 110, 10, 25                  # at most this many moving frames; frames held at the end


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


# ------------------------------------------------------------------ one run ----
class Run:
    """Everything one panel needs: frames, poses, the growing top-down raster, the outcome."""

    def __init__(self, episode_id, run_dir, split):
        from lwsp.viewcloud import ViewCloud
        run_dir = Path(run_dir)
        work = Path(os.environ.get("W", Path.home() / "Documents/challenge/havln-work"))
        self.row = _row(run_dir, episode_id)
        episodes = json.load(gzip.open(work / f"data/HA-R2R/{split}/{split}.json.gz", "rt"))["episodes"]
        episode = next(e for e in episodes if str(e["episode_id"]) == episode_id)
        frames = np.load(run_dir / "frames" / f"{episode_id}.npz")
        self.rgb = frames["rgb"]
        self.poses = _poses(self.row, episode["start_rotation"])
        self.path = np.array([[p[0], -p[2]] for p in self.row["places"]])
        self.goal = np.array(episode["goals"][0]["position"])[[0, 2]] * [1, -1]
        self.to_goal = [p[3] for p in self.row["places"]]
        self.bumps = np.cumsum(self.row["bumps"])
        allowance = work / f"data/HA-R2R-tools/collision_num_{split}.json"     # the official per-episode allowance
        self.allowed = json.loads(allowance.read_text()).get(episode_id, 0) if allowance.exists() else 0
        cloud, self.chunks = ViewCloud(1.25, 90.0, 10.0, device="cpu"), []
        for rgb, depth, place, (heading, pitch) in zip(self.rgb, frames["depth"], self.row["places"], self.poses):
            cloud.add(rgb, depth.astype(np.float32), place[:3], heading, pitch)
            xyz, colour = (t.numpy() for t in cloud.frames[-1])
            cloud.frames.clear()
            rise = xyz[:, 2] - place[1]
            keep = (np.hypot(xyz[:, 0] - place[0], xyz[:, 1] + place[2]) < RANGE_M) & (rise < CEILING_M) & (rise > -0.3)
            self.chunks.append((xyz[keep, 0], xyz[keep, 1], rise[keep], colour[keep]))

    def __len__(self):
        return len(self.row["actions"])


class TopDown:
    """The point memory seen from above inside a fixed square window, painted frame by frame."""

    def __init__(self, centre, half):
        self.u0, self.v0 = centre[0] - half, centre[1] - half
        self.n = int(2 * half / CELL_M)
        self.image = np.full((self.n, self.n, 3), EMPTY, np.uint8)
        self.height = np.full((self.n, self.n), -9.0, np.float32)
        self.scale = SIDE / (2 * half)

    def add(self, u, v, rise, colour):
        c, r = ((u - self.u0) / CELL_M).astype(int), self.n - 1 - ((v - self.v0) / CELL_M).astype(int)
        inside = (c >= 0) & (c < self.n) & (r >= 0) & (r < self.n)
        c, r, rise, colour = c[inside], r[inside], rise[inside], colour[inside]
        order = np.argsort(rise)                 # the highest point of a cell is written last
        c, r, rise, colour = c[order], r[order], rise[order], colour[order]
        higher = rise > self.height[r, c]
        self.image[r[higher], c[higher]] = 0.15 * 255 + 0.85 * colour[higher]
        self.height[r[higher], c[higher]] = rise[higher]

    def pixel(self, point, k=1):
        return ((point[0] - self.u0) * self.scale * k, (2 * (SIDE / self.scale / 2) - (point[1] - self.v0)) * self.scale * k)


def window(runs):
    points = np.concatenate([r.path for r in runs] + [runs[0].goal[None]])
    centre = (points.max(axis=0) + points.min(axis=0)) / 2
    return centre, max(np.ptp(points[:, 0]), np.ptp(points[:, 1])) / 2 + 1.5


def draw_map(run, top, step):
    """The map with everything known before action `step` (2x supersampled)."""
    k = 2
    image = Image.fromarray(top.image).resize((SIDE * k, SIDE * k), Image.NEAREST)
    draw = ImageDraw.Draw(image)
    gx, gy = top.pixel(run.goal, k)
    radius = 3.0 * top.scale * k
    draw.ellipse([gx - radius, gy - radius, gx + radius, gy + radius], outline=INK2, width=2)
    actions, modes = run.row["actions"], run.row["modes"]
    for i in range(min(step, len(run.path) - 1)):
        if actions[i] == "MOVE_FORWARD":
            a, b = top.pixel(run.path[i], k), top.pixel(run.path[i + 1], k)
            if run.row["bumps"][i]:
                draw.ellipse([a[0] - 7, a[1] - 7, a[0] + 7, a[1] + 7], fill=BUMP, outline=SURFACE, width=2)
            else:
                draw.line([a, b], fill=SURFACE, width=13)
                draw.line([a, b], fill=MODE_COLOUR.get(modes[i], INK2), width=9)
    star = [(gx + (9 if j % 2 == 0 else 4) * k * math.sin(j * math.pi / 5),
             gy - (9 if j % 2 == 0 else 4) * k * math.cos(j * math.pi / 5)) for j in range(10)]
    draw.polygon(star, fill=INK, outline=SURFACE)
    at = min(step, len(run.path) - 1)
    x, y = top.pixel(run.path[at], k)
    heading = run.poses[at][0]
    draw.polygon([(x + 20 * math.cos(heading + d) * (1 if d == 0 else 0.6), y - 20 * math.sin(heading + d) * (1 if d == 0 else 0.6))
                  for d in (0, 2.4, -2.4)], fill=AGENT, outline=SURFACE)
    draw.line([(SIDE * k - 20 - top.scale * k, SIDE * k - 16), (SIDE * k - 20, SIDE * k - 16)], fill=INK, width=4)
    draw.text((SIDE * k - 20 - top.scale * k / 2, SIDE * k - 22), "1 m", font=font(20), fill=INK, anchor="mb")
    return image.resize((SIDE, SIDE), Image.LANCZOS)


def panel(run, top, step, label):
    """One run at action `step`: header, camera, map, caption."""
    done = step >= len(run)
    at = min(step, len(run) - 1)
    image = Image.new("RGB", (2 * SIDE + GAP, HEAD + SIDE + FOOT), SURFACE)
    draw = ImageDraw.Draw(image)
    draw.text((0, 8), label, font=font(15, True), fill=INK)
    image.paste(Image.fromarray(run.rgb[at]).resize((SIDE, SIDE), Image.BICUBIC), (0, HEAD))
    image.paste(draw_map(run, top, step), (SIDE + GAP, HEAD))
    bumps = int(run.bumps[at]) if not done else int(run.bumps[-1])
    if done:
        metrics = run.row["metrics"]
        reached, clean = metrics["success"] > 0, metrics["collisions"] <= run.allowed
        good = reached and clean
        line = (f"SUCCESS · stopped {metrics['distance_to_goal']:.1f} m from the goal · {len(run)} actions" if good else
                f"NOT A SUCCESS (official rule): reached the goal, but {metrics['collisions']} collisions" if reached else
                f"FAILED · stopped {metrics['distance_to_goal']:.1f} m from the goal · {len(run)} actions")
        draw.text((0, HEAD + SIDE + 6), line, font=font(14, True), fill=(0, 138, 23) if good else BUMP)
    else:
        mode = MODE_TEXT.get(run.row["modes"][at], run.row["modes"][at])
        draw.text((0, HEAD + SIDE + 6), f"action {at + 1}: {run.row['actions'][at]} · {mode}", font=font(14), fill=INK)
    draw.text((0, HEAD + SIDE + 26), f"{run.to_goal[at]:.1f} m to the goal · collisions so far: {bumps}",
              font=font(13), fill=BUMP if bumps else INK2)
    return image


def frames_of(runs, labels, limit=FRAMES):
    centre, half = window(runs)
    tops = [TopDown(centre, half) for _ in runs]
    painted = [0] * len(runs)
    longest = max(len(r) for r in runs)
    for step in list(range(0, longest, max(2, -(-longest // limit)))) + [longest] * HOLD:
        panels = []
        for index, (run, top, label) in enumerate(zip(runs, tops, labels)):
            while painted[index] <= min(step, len(run) - 1):
                top.add(*run.chunks[painted[index]])
                painted[index] += 1
            panels.append(panel(run, top, step, label))
        sheet = Image.new("RGB", (panels[0].width, sum(p.height for p in panels) + 12 * (len(panels) - 1)), SURFACE)
        for index, part in enumerate(panels):
            sheet.paste(part, (0, index * (part.height + 12)))
        yield sheet


def write_gif(frames, out, fps=FPS):
    """PNG frames -> one shared palette -> GIF (ffmpeg), so a long episode stays a few MB."""
    with tempfile.TemporaryDirectory() as folder:
        count = 0
        for count, frame in enumerate(frames, start=1):
            frame.save(Path(folder) / f"{count:05d}.png")
        graph = "split[a][b];[a]palettegen=max_colors=200:stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{folder}/%05d.png",
                        "-filter_complex", graph, str(out)], check=True)
    print("wrote", out, f"{count} frames, {Path(out).stat().st_size / 1e6:.1f} MB")


# ------------------------------------------------------------------ the loops ----
def loop_frames(episode_id, run_dir, call):
    """What the shared block computes in each of its passes for one real ROUTE call."""
    import torch
    from lwsp.layout import CENTER, DIRS, GRID, HEADINGS, LOOPS, make_layout
    from lwsp.runner import LoopedTransformer
    saved = np.load(Path(run_dir) / "frames" / f"{episode_id}-routes.npz")
    tokens, at_step = saved["tokens"][call].astype(np.int64), int(saved["steps"][call])
    policy, layout = LoopedTransformer(ROOT / "lwsp/network", dtype=torch.float32), make_layout()
    cells = tokens[:GRID * GRID]
    blocked, source = cells[:, 3].reshape(GRID, GRID) > 0, cells[:, 4].reshape(GRID, GRID) > 0
    heading = int(tokens[-1, 5])
    action = policy.emit(tokens[None], loops=LOOPS)[0]
    first = np.full((GRID, GRID), -1)
    states = []
    for loop in range(LOOPS + 1):
        hidden = policy.hidden(tokens, loops=loop)[0].cpu().numpy()
        reached = hidden[:GRID * GRID, layout.reached].reshape(GRID, GRID) > 0.5
        first[(first < 0) & reached] = loop
        states.append((first.copy(), hidden[:GRID * GRID, layout.dir].reshape(GRID, GRID, 8).argmax(-1),
                       hidden[:GRID * GRID, layout.dir].reshape(GRID, GRID, 8).max(-1) > 0.5))
    size, pad, top = 14, 12, 58
    width = GRID * size + 2 * pad

    def box(u, v):
        return [pad + u * size, top + (GRID - 1 - v) * size, pad + (u + 1) * size - 1, top + (GRID - v) * size - 1]

    def mid(u, v):
        b = box(u, v)
        return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)

    for loop, (first, pointer, has) in enumerate(states):
        image = Image.new("RGB", (width, top + GRID * size + 104), SURFACE)
        draw = ImageDraw.Draw(image)
        draw.text((pad, 8), f"One shared block, pass {loop} of {LOOPS}", font=font(16, True), fill=INK)
        draw.text((pad, 32), f"real call: val_unseen episode {episode_id}, action {at_step + 1} · 33 × 33 cells of 10 cm",
                  font=font(12), fill=INK2)
        for u in range(GRID):
            for v in range(GRID):
                if blocked[u, v]:
                    colour = (70, 70, 70)
                elif first[u, v] >= 0:
                    shade = first[u, v] / LOOPS          # one hue, light (reached early) to dark (late)
                    colour = tuple(int(a + (b - a) * shade) for a, b in zip((214, 236, 250), (16, 78, 139)))
                else:
                    colour = EMPTY
                draw.rectangle(box(u, v), fill=colour)
        for u, v in zip(*np.where(source)):
            draw.rectangle(box(u, v), fill=(242, 166, 0))
        if loop == LOOPS:                                # read the route back along the parent pointers
            u, v, line = CENTER, CENTER, [mid(CENTER, CENTER)]
            for _ in range(4 * GRID):
                if source[u, v] or not has[u, v]:
                    break
                du, dv = DIRS[int(pointer[u, v])]
                u, v = u + du, v + dv
                line.append(mid(u, v))
            draw.line(line, fill=SURFACE, width=6)
            draw.line(line, fill=BUMP, width=3)
        x, y = mid(CENTER, CENTER)
        angle = 2 * math.pi * heading / HEADINGS
        draw.polygon([(x + 11 * math.cos(angle + d) * (1 if d == 0 else 0.6), y - 11 * math.sin(angle + d) * (1 if d == 0 else 0.6))
                      for d in (0, 2.4, -2.4)], fill=AGENT, outline=SURFACE)
        base = top + GRID * size + 8
        for index, (colour, text) in enumerate((((70, 70, 70), "blocked on the height map"), ((242, 166, 0), "sub-goal (wave source)"),
                                                ((90, 150, 200), "reached by the wave (darker = later pass)"))):
            draw.rectangle([pad + index * 0, base + index * 17, pad + 11, base + index * 17 + 11], fill=colour)
            draw.text((pad + 18, base + index * 17 - 2), text, font=font(12), fill=INK2)
        if loop == LOOPS:
            draw.line([(pad, base + 57), (pad + 11, base + 57)], fill=BUMP, width=3)
            draw.text((pad + 18, base + 49), "route to the sub-goal, read back along the parent pointers", font=font(12), fill=INK2)
            draw.text((pad, base + 70), f"read-out at the agent token: {action}", font=font(15, True), fill=BUMP)
        yield image
    for _ in range(18):
        yield image


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=("episode", "compare", "loops"))
    parser.add_argument("episode")
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--label", default="")
    parser.add_argument("--labels", nargs=2)
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--frames", type=int, default=FRAMES, help="most moving frames (file size)")
    args = parser.parse_args()
    if args.kind == "episode":
        run_dir, out = args.paths
        write_gif(frames_of([Run(args.episode, run_dir, args.split)], [args.label], args.frames), out)
    elif args.kind == "compare":
        run_a, run_b, out = args.paths
        runs = [Run(args.episode, run_a, args.split), Run(args.episode, run_b, args.split)]
        write_gif(frames_of(runs, args.labels, args.frames), out)
    else:
        run_dir, call, out = args.paths
        write_gif(loop_frames(args.episode, run_dir, int(call)), out, fps=6)


if __name__ == "__main__":
    main()
