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
COLS = 30                                        # panorama columns of 12 degrees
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


# ------------------------------------------------------------------ depth of the loop ----
def depth_frames(report_file, distances=(4, 10, 17, 29)):
    """Four real ROUTE calls with sub-goals at growing distance: the action becomes final when the wave arrives."""
    import torch
    from lwsp.layout import CENTER, GRID, HEADINGS, LOOPS, make_layout
    from lwsp.runner import LoopedTransformer
    sys.path.insert(0, str(ROOT / "scripts"))
    from rosetta_wsp import passes
    rows = json.loads(Path(report_file).read_text())["rows"]
    policy, layout = LoopedTransformer(ROOT / "lwsp/network", dtype=torch.float32), make_layout()
    calls = []
    for distance in distances:
        row = next(r for r in rows if r["distance"] == distance and r["settled"] == distance)
        tokens = np.load(row["file"])["tokens"][row["call"]].astype(np.int64)
        cells = tokens[:GRID * GRID]
        arrival, actions = np.full((GRID, GRID), -1), []
        for loop, hidden in enumerate(passes(policy, torch.as_tensor(tokens, device=policy.device)[None], LOOPS)):
            reached = (hidden[0, :GRID * GRID, layout.reached] > 0.5).reshape(GRID, GRID).cpu().numpy()
            arrival[(arrival < 0) & reached] = loop
            actions.append(policy.alphabet[int((hidden[0, -1] @ policy.out_w + policy.out_b).argmax())])
        calls.append({"blocked": cells[:, 3].reshape(GRID, GRID) > 0, "source": cells[:, 4].reshape(GRID, GRID) > 0,
                      "arrival": arrival, "actions": actions, "heading": int(tokens[-1, 5]), **row})
    size, pad, top, gap = 7, 10, 58, 14
    side = GRID * size
    width = 2 * pad + len(calls) * side + (len(calls) - 1) * gap
    for loop in list(range(LOOPS + 1)) + [LOOPS] * 14:
        image = Image.new("RGB", (width, top + side + 62), SURFACE)
        draw = ImageDraw.Draw(image)
        draw.text((pad, 8), f"The same block, pass {loop} of {LOOPS}, on four real route calls", font=font(16, True), fill=INK)
        draw.text((pad, 32), "farther sub-goal (orange) = more passes before the wave reaches the agent (blue) and the action is final",
                  font=font(12), fill=INK2)
        for index, call in enumerate(calls):
            x0 = pad + index * (side + gap)
            for u in range(GRID):
                for v in range(GRID):
                    first = call["arrival"][u, v]
                    if call["blocked"][u, v]:
                        colour = (70, 70, 70)
                    elif 0 <= first <= loop:
                        colour = tuple(int(a + (b - a) * first / LOOPS) for a, b in zip((214, 236, 250), (16, 78, 139)))
                    else:
                        colour = EMPTY
                    draw.rectangle([x0 + u * size, top + (GRID - 1 - v) * size, x0 + (u + 1) * size - 1,
                                    top + (GRID - v) * size - 1], fill=colour)
            for u, v in zip(*np.where(call["source"])):
                draw.rectangle([x0 + u * size - 2, top + (GRID - 1 - v) * size - 2, x0 + (u + 1) * size + 1,
                                top + (GRID - v) * size + 1], fill=(242, 166, 0))
            x, y = x0 + (CENTER + 0.5) * size, top + (GRID - 1 - CENTER + 0.5) * size
            angle = 2 * math.pi * call["heading"] / HEADINGS
            draw.polygon([(x + 9 * math.cos(angle + d) * (1 if d == 0 else 0.6), y - 9 * math.sin(angle + d) * (1 if d == 0 else 0.6))
                          for d in (0, 2.4, -2.4)], fill=AGENT, outline=SURFACE)
            final = loop >= call["settled"]
            draw.text((x0, top + side + 8), f"sub-goal {call['distance']} moves away", font=font(12), fill=INK2)
            draw.text((x0, top + side + 26), f"read-out: {call['actions'][loop] or '(none yet)'}", font=font(12, True),
                      fill=(0, 138, 23) if final else INK2)
            draw.text((x0, top + side + 43), f"final since pass {call['settled']}" if final else "not final yet",
                      font=font(12), fill=(0, 138, 23) if final else INK2)
        yield image


# ------------------------------------------------------------------ the Rosetta rose ----
ROSE_WSP, ROSE_NAV = (242, 166, 0), (37, 125, 224)


def rosetta_frames(episode_id, run_dir, map_file, split, limit):
    """An episode with, at every navigator decision, two free-space roses: the one the LoopedWSP policy
    computes on the height map, and the one read from the navigator's column states by ONE linear map
    that was fitted on train houses."""
    import torch
    from lwsp.layout import make_layout
    from lwsp.runner import LoopedTransformer
    sys.path.insert(0, str(ROOT / "scripts"))
    from rosetta_wsp import REACH_M, column_angles, pearson, rose, wave
    run = Run(episode_id, run_dir, split)
    part = next(p for p in Path(run_dir).glob("*") if (p / "frames" / f"{episode_id}.npz").exists()) \
        if not (Path(run_dir) / "frames").exists() else Path(run_dir)
    fitted = np.load(map_file)
    maps = np.load(part / "frames" / f"{episode_id}-maps.npz")
    by_step = {int(s): b for s, b in zip(maps["steps"], maps["blocked"])}
    columns = np.load(part / "states" / f"{episode_id}-cols.npy").astype(np.float32)
    policy, layout = LoopedTransformer(ROOT / "lwsp/network", dtype=torch.float32), make_layout()
    roses = {}
    for index, decision in enumerate(run.row["decisions"]):
        blocked = by_step.get(int(decision["step"]))
        if blocked is None:
            continue
        programmed = rose(wave(policy, layout, blocked), decision["facing"])[:, 0]
        read = ((columns[index] - fitted["x_mean"]) / fitted["x_scale"]) @ fitted["weights"]
        read = np.clip((read * fitted["y_scale"] + fitted["y_mean"])[:, 0], 0.0, REACH_M)
        roses[int(decision["step"])] = (programmed, read, column_angles(decision["facing"]), decision["facing"],
                                        len(roses) + 1)
    centre, half = window([run])
    top, painted, current = TopDown(centre, half), 0, None
    scale = (SIDE / 2 - 34) / REACH_M
    for step in list(range(0, len(run), max(2, -(-len(run) // limit)))) + [len(run)] * HOLD:
        while painted <= min(step, len(run) - 1):
            top.add(*run.chunks[painted])
            painted += 1
        latest = [s for s in roses if s <= step]
        current = roses[max(latest)] if latest else current
        left = panel(run, top, step, f"{split} episode {episode_id} · the submitted agent")
        sheet = Image.new("RGB", (left.width + GAP + SIDE, left.height), SURFACE)
        sheet.paste(left, (0, 0))
        k = 2
        dial = Image.new("RGB", (SIDE * k, SIDE * k), SURFACE)
        draw = ImageDraw.Draw(dial)
        mid = SIDE * k / 2
        for ring in (0.5, 1.0, 1.5):
            r = ring * scale * k
            draw.ellipse([mid - r, mid - r, mid + r, mid + r], outline=HAIR, width=2)
            draw.text((mid + 4, mid - r - 2), f"{ring} m", font=font(18), fill=INK2, anchor="lb")
        if current is not None:
            programmed, read, angles, facing, number = current
            point = lambda r, a: (mid + r * scale * k * math.cos(a), mid - r * scale * k * math.sin(a))
            draw.polygon([point(r, a) for r, a in zip(programmed, angles)], fill=(250, 226, 170), outline=ROSE_WSP)
            shape = [point(r, a) for r, a in zip(read, angles)]
            draw.line(shape + shape[:1], fill=ROSE_NAV, width=5, joint="curve")
            draw.line([(mid, mid), point(0.45, facing)], fill=INK, width=4)
            draw.ellipse([mid - 7, mid - 7, mid + 7, mid + 7], fill=INK)
        sheet.paste(dial.resize((SIDE, SIDE), Image.LANCZOS), (left.width + GAP, HEAD))
        draw = ImageDraw.Draw(sheet)
        x = left.width + GAP
        draw.text((x, 8), "free floor around the agent", font=font(15, True), fill=INK)
        if current is not None:
            draw.rectangle([x, HEAD + SIDE + 9, x + 11, HEAD + SIDE + 20], fill=(250, 226, 170), outline=ROSE_WSP)
            draw.text((x + 17, HEAD + SIDE + 6), "LoopedWSP wave (programmed)", font=font(13), fill=INK)
            draw.line([(x, HEAD + SIDE + 34), (x + 11, HEAD + SIDE + 34)], fill=ROSE_NAV, width=3)
            draw.text((x + 17, HEAD + SIDE + 26), f"navigator, one linear map · r = {pearson(current[0], current[1]):.2f}", font=font(13), fill=INK)
        yield sheet


# ------------------------------------------------------------------ inside the navigator ----
def ramp(value):
    """One hue, light (blocked) to dark (free): free reach 0 .. 1.6 m."""
    t = float(np.clip(value / 1.6, 0.0, 1.0))
    return tuple(int(a + (b - a) * t) for a, b in zip((232, 240, 248), (16, 78, 139)))


def inside_frames(episode_id, run_dir, table_file, map_file, split, limit):
    """Where the LoopedWSP geometry is inside the frozen navigator, along one episode: the camera, the
    column states on the two main axes of the one linear map, both free-space fields over the 30 panorama
    columns through time, and the read-outs. Table and map: scripts/rosetta_wsp.py build / fit."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from rosetta_wsp import pearson
    table, fitted = np.load(table_file), np.load(map_file)
    run = Run(episode_id, run_dir, split)
    read_all = lambda x: np.clip((((x - fitted["x_mean"]) / fitted["x_scale"]) @ fitted["weights"])
                                 * fitted["y_scale"] + fitted["y_mean"], 0.0, 1.6)
    axes = np.linalg.svd(fitted["weights"], full_matrices=False)[0][:, :2]      # the map's two main axes
    project = lambda x: ((x - fitted["x_mean"]) / fitted["x_scale"]) @ axes
    rng = np.random.default_rng(0)
    every = table["columns"].reshape(-1, table["columns"].shape[-1])
    pick = rng.choice(len(every), 9000, replace=False)
    cloud, cloud_reach = project(every[pick].astype(np.float32)), table["roses"].reshape(-1, 4)[pick, 0]
    rows = np.where(table["episode"] == episode_id)[0]
    rows = rows[np.argsort(table["step"][rows], kind="stable")]
    steps = table["step"][rows]
    states = table["columns"][rows].astype(np.float32)                           # (decisions, 30, 2560)
    programmed, read = table["roses"][rows][:, :, 0], read_all(states)[:, :, 0]
    points = project(states)
    agree = [pearson(a, b) for a, b in zip(programmed, read)]
    ahead = lambda field: field[:, 14:16].mean(axis=1)                           # the two centre columns
    sys.path.insert(0, str(ROOT / "scripts"))
    width, height = 1000, 690
    box = (470, 64, 980, 300)                                                    # scatter panel
    low, high = np.percentile(cloud, 0.5, axis=0), np.percentile(cloud, 99.5, axis=0)
    place = lambda p: (box[0] + 8 + (p[0] - low[0]) / (high[0] - low[0]) * (box[2] - box[0] - 16),
                       box[3] - 8 - (p[1] - low[1]) / (high[1] - low[1]) * (box[3] - box[1] - 16))
    back = Image.new("RGB", (width, height), SURFACE)
    draw = ImageDraw.Draw(back)
    draw.text((20, 12), "Inside the frozen navigator: where the LoopedWSP free-space geometry lives", font=font(18, True), fill=INK)
    draw.text((20, 42), "camera frame before the action", font=font(12), fill=INK2)
    draw.text((box[0], 42), f"navigator column states on the map's two main axes (9,000 of {len(every):,})", font=font(12), fill=INK2)
    draw.rectangle(box, fill=(250, 250, 250), outline=HAIR)
    for p, reach in zip(cloud, cloud_reach):
        if (p >= low).all() and (p <= high).all():
            x, y = place(p)
            draw.rectangle([x, y, x + 1, y + 1], fill=ramp(reach))
    for k in range(60):
        draw.line([(box[0] + k * 2, box[3] + 8), (box[0] + k * 2, box[3] + 18)], fill=ramp(k / 60 * 1.6), width=2)
    draw.text((box[0] + 128, box[3] + 6), "colour: free floor along the column (LoopedWSP wave), 0 to 1.6 m", font=font(11), fill=INK2)
    heat_x, heat_w, cell_h = 70, 910, 3
    heat_top = (370, 370 + COLS * cell_h + 26)
    for top, name in zip(heat_top, ("LoopedWSP wave (programmed): free floor per panorama column, left of the agent at the top",
                                    "read from the navigator's column states through the one linear map (fitted on train houses)")):
        draw.text((heat_x, top - 16), name, font=font(12), fill=INK2)
    line_box = (heat_x, 612, heat_x + heat_w, 660)
    draw.text((heat_x, line_box[1] - 16), "free floor straight ahead: programmed (orange) and read from the navigator (blue), 0 to 1.6 m",
              font=font(12), fill=INK2)
    draw.text((heat_x + heat_w // 2, line_box[3] + 2), "navigator decisions along the episode", font=font(11), fill=INK2, anchor="ma")
    count = len(rows)
    step_w = heat_w / count
    for top, field in zip(heat_top, (programmed, read)):
        for d in range(count):
            for c in range(COLS):
                draw.rectangle([heat_x + d * step_w, top + c * cell_h, heat_x + (d + 1) * step_w - 1, top + (c + 1) * cell_h - 1],
                               fill=ramp(field[d, c]))
    level = lambda v: line_box[3] - v / 1.6 * (line_box[3] - line_box[1])
    for field, colour in ((ahead(programmed), ROSE_WSP), (ahead(read), ROSE_NAV)):
        draw.line([(heat_x + (d + 0.5) * step_w, level(v)) for d, v in enumerate(field)], fill=colour, width=3)
    draw.line([(heat_x, line_box[3]), (heat_x + heat_w, line_box[3])], fill=HAIR)
    for step in list(range(0, len(run), max(2, -(-len(run) // limit)))) + [len(run)] * HOLD:
        at = min(step, len(run) - 1)
        done = int((steps <= at).sum())
        image = back.copy()
        draw = ImageDraw.Draw(image)
        image.paste(Image.fromarray(run.rgb[at]).resize((236, 236), Image.BICUBIC), (20, 64))
        draw.text((272, 70), f"action {at + 1} of {len(run)}", font=font(15, True), fill=INK)
        draw.text((272, 94), run.row["actions"][at], font=font(13), fill=INK)
        draw.text((272, 114), MODE_TEXT.get(run.row["modes"][at], ""), font=font(12), fill=INK2)
        draw.text((272, 142), f"{run.to_goal[at]:.1f} m to the goal", font=font(13), fill=INK2)
        if done:
            d = done - 1
            draw.text((272, 176), f"decision {done} of {count}", font=font(13, True), fill=INK)
            draw.text((272, 198), "two fields agree:", font=font(12), fill=INK2)
            draw.text((272, 216), f"r = {agree[d]:.2f}", font=font(20, True), fill=ROSE_NAV)
            draw.text((272, 246), "white dots: the 30 columns", font=font(11), fill=INK2)
            draw.text((272, 261), "of this decision", font=font(11), fill=INK2)
            for p, reach in zip(points[d], programmed[d]):
                x, y = place(np.clip(p, low, high))
                draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=SURFACE, outline=INK, width=2)
                draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=ramp(reach))
            x = heat_x + (d + 0.5) * step_w
            draw.line([(x, heat_top[0] - 2), (x, line_box[3] + 1)], fill=INK, width=2)
            later = heat_x + done * step_w                                        # not decided yet: veiled
            veil = Image.new("RGB", (int(heat_x + heat_w - later) + 1, line_box[3] - heat_top[0] + 4), SURFACE)
            image.paste(Image.blend(image.crop((int(later), heat_top[0] - 2, int(later) + veil.width, heat_top[0] - 2 + veil.height)),
                                    veil, 0.82), (int(later), heat_top[0] - 2))
        yield image


# ------------------------------------------------------------------ decisions over time ----
CLASSES = ("MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "STOP")
CLASS_TEXT = {"MOVE_FORWARD": "go forward", "TURN_LEFT": "turn left", "TURN_RIGHT": "turn right", "STOP": "stop"}
CLASS_COLOUR = {"MOVE_FORWARD": (37, 125, 224), "TURN_LEFT": (242, 166, 0), "TURN_RIGHT": (0, 158, 115),
                "STOP": (214, 48, 49)}
IDLE = (190, 190, 190)


def decision_states(run_dir, split):
    """The navigator's last-layer state, first planned action and four-way probabilities of every decision."""
    states, labels, four, episode = [], [], [], []
    for partial in sorted(Path(run_dir).glob(f"*/partial/{split}-*.json")):
        for row in json.loads(partial.read_text())["rows"]:
            file = partial.parents[1] / "states" / f"{row['episode_id']}.npy"
            if not file.exists():
                continue
            saved = np.load(file).astype(np.float32)
            for index, decision in enumerate(row["decisions"]):
                states.append(saved[index])
                labels.append(decision["actions"][0] if decision["actions"] else "STOP")
                four.append(decision["four"][0])
                episode.append(row["episode_id"])
    return np.stack(states), np.array(labels), np.exp(np.array(four)), np.array(episode)


def decisions_frames(episode_id, run_dir, train_dir, split, limit):
    """One episode, action by action: the camera, the area walked, the navigator's state among all its
    decisions (two main axes, fitted on train houses), and its decision and probabilities over time."""
    train_states, _, _, _ = decision_states(train_dir, "train")
    states, labels, four, episode = decision_states(run_dir, split)
    mean = train_states.mean(axis=0)
    _, spread, axes = np.linalg.svd(train_states - mean, full_matrices=False)
    share = spread ** 2 / (spread ** 2).sum()
    cloud = (states - mean) @ axes[:2].T
    column = {c: next(k for k in range(4) if int(np.bincount(four[labels == c].argmax(axis=1), minlength=4).argmax()) == k)
              for c in CLASSES if (labels == c).sum()}                 # which of the four numbers is which action
    part = next(p for p in Path(run_dir).glob("*") if (p / "frames" / f"{episode_id}.npz").exists())
    run = Run(episode_id, part, split)
    mine = np.where(episode == episode_id)[0]
    steps = np.array([d["step"] for d in run.row["decisions"]])
    in_force = lambda action: int((steps <= action).sum()) - 1          # index of the decision an action follows
    width, height = 1000, 650
    cam, area, box = (20, 64, 236), (272, 64, 300), (590, 64, 980, 364)
    low, high = np.percentile(cloud, 0.5, axis=0), np.percentile(cloud, 99.5, axis=0)
    place = lambda p: (box[0] + 10 + (np.clip(p[0], low[0], high[0]) - low[0]) / (high[0] - low[0]) * (box[2] - box[0] - 20),
                       box[3] - 10 - (np.clip(p[1], low[1], high[1]) - low[1]) / (high[1] - low[1]) * (box[3] - box[1] - 20))
    back = Image.new("RGB", (width, height), SURFACE)
    draw = ImageDraw.Draw(back)
    draw.text((20, 12), f"The navigator's decisions along one episode ({split} {episode_id})", font=font(18, True), fill=INK)
    draw.text((cam[0], 44), "camera", font=font(12), fill=INK2)
    draw.text((area[0], 44), "the area: path coloured by the decision it follows", font=font(12), fill=INK2)
    draw.text((box[0], 44), f"its state at {len(cloud):,} decisions, two main axes", font=font(12), fill=INK2)
    draw.rectangle(box, fill=(250, 250, 250), outline=HAIR)
    for p, label in zip(cloud, labels):
        x, y = place(p)
        draw.ellipse([x - 1.5, y - 1.5, x + 1.5, y + 1.5], fill=tuple(int(0.45 * 255 + 0.55 * v) for v in CLASS_COLOUR[label]))
    for index, name in enumerate(CLASSES):
        x = 20 + index * 150
        draw.rectangle([x, 380, x + 12, 392], fill=CLASS_COLOUR[name])
        draw.text((x + 18, 378), CLASS_TEXT[name], font=font(13), fill=INK)
    draw.rectangle([620, 380, 632, 392], fill=IDLE)
    draw.text((638, 378), "looking around, no decision yet", font=font(13), fill=INK)
    draw.text((box[0], box[3] + 34), f"axes: {share[0]:.0%} and {share[1]:.0%} of the variance (fitted on train houses)",
              font=font(11), fill=INK2)
    band, plot = (70, 428, 980, 452), (70, 492, 980, 606)
    draw.text((band[0], band[1] - 16), "the decision each action follows", font=font(12), fill=INK2)
    draw.text((plot[0], plot[1] - 18), "the navigator's probability of each first action at that decision", font=font(12), fill=INK2)
    draw.text(((plot[0] + plot[2]) / 2, plot[3] + 6), "actions of the episode", font=font(11), fill=INK2, anchor="ma")
    for value in (0.0, 0.5, 1.0):
        y = plot[3] - value * (plot[3] - plot[1])
        draw.line([(plot[0], y), (plot[2], y)], fill=HAIR)
        draw.text((plot[0] - 8, y), f"{value:g}", font=font(11), fill=INK2, anchor="rm")
    at_x = lambda action: band[0] + action / len(run) * (band[2] - band[0])
    for action in range(len(run)):
        d = in_force(action)
        draw.rectangle([at_x(action), band[1], at_x(action + 1), band[3]], fill=CLASS_COLOUR[labels[mine[d]]] if d >= 0 else IDLE)
    for name, k in column.items():
        line = []
        for d, row in enumerate(mine):
            end = steps[d + 1] if d + 1 < len(steps) else len(run)
            y = plot[3] - four[row, k] * (plot[3] - plot[1])
            line += [(at_x(steps[d]), y), (at_x(end), y)]
        draw.line(line, fill=CLASS_COLOUR[name], width=3)
    centre, half = window([run])
    top, painted = TopDown(centre, half), 0
    scale = area[2] / (2 * half)
    spot = lambda point, k: ((point[0] - top.u0) * scale * k, (2 * half - (point[1] - top.v0)) * scale * k)
    for step in list(range(0, len(run), max(2, -(-len(run) // limit)))) + [len(run)] * HOLD:
        at = min(step, len(run) - 1)
        while painted <= at:
            top.add(*run.chunks[painted])
            painted += 1
        image = back.copy()
        draw = ImageDraw.Draw(image)
        image.paste(Image.fromarray(run.rgb[at]).resize((cam[2], cam[2]), Image.BICUBIC), (cam[0], cam[1]))
        k = 2
        plan = Image.fromarray(top.image).resize((area[2] * k, area[2] * k), Image.NEAREST)
        pen = ImageDraw.Draw(plan)
        gx, gy = spot(run.goal, k)
        pen.ellipse([gx - 3 * scale * k, gy - 3 * scale * k, gx + 3 * scale * k, gy + 3 * scale * k], outline=INK2, width=2)
        for i in range(at):
            if run.row["actions"][i] == "MOVE_FORWARD":
                d = in_force(i)
                a, b = spot(run.path[i], k), spot(run.path[i + 1], k)
                pen.line([a, b], fill=SURFACE, width=13)
                pen.line([a, b], fill=CLASS_COLOUR[labels[mine[d]]] if d >= 0 else IDLE, width=9)
        for d, where in enumerate(steps):
            if where <= at:
                x, y = spot(run.path[min(where, len(run.path) - 1)], k)
                pen.ellipse([x - 9, y - 9, x + 9, y + 9], fill=CLASS_COLOUR[labels[mine[d]]], outline=SURFACE, width=3)
        pen.polygon([(gx + (9 if j % 2 == 0 else 4) * k * math.sin(j * math.pi / 5), gy - (9 if j % 2 == 0 else 4) * k * math.cos(j * math.pi / 5))
                     for j in range(10)], fill=INK, outline=SURFACE)
        x, y = spot(run.path[at], k)
        heading = run.poses[at][0]
        pen.polygon([(x + 20 * math.cos(heading + t) * (1 if t == 0 else 0.6), y - 20 * math.sin(heading + t) * (1 if t == 0 else 0.6))
                     for t in (0, 2.4, -2.4)], fill=INK, outline=SURFACE)
        image.paste(plan.resize((area[2], area[2]), Image.LANCZOS), (area[0], area[1]))
        d = in_force(at)
        trail = [place(cloud[mine[j]]) for j in range(d + 1)]
        if len(trail) > 1:
            draw.line(trail, fill=INK2, width=1)
        for j in range(d + 1):
            x, y = trail[j]
            r = 8 if j == d else 4
            draw.ellipse([x - r, y - r, x + r, y + r], fill=CLASS_COLOUR[labels[mine[j]]], outline=SURFACE if j < d else INK, width=2)
        draw.text((cam[0], cam[1] + cam[2] + 8), f"action {at + 1} of {len(run)}: {run.row['actions'][at]}", font=font(13, True), fill=INK)
        if d >= 0:
            name = labels[mine[d]]
            draw.text((cam[0], cam[1] + cam[2] + 30), f"following decision {d + 1} of {len(steps)}:", font=font(12), fill=INK2)
            draw.text((cam[0], cam[1] + cam[2] + 48), f"{CLASS_TEXT[name]}  (P = {four[mine[d], column[name]]:.2f})", font=font(15, True),
                      fill=CLASS_COLOUR[name])
        else:
            draw.text((cam[0], cam[1] + cam[2] + 30), "looking around before the first decision", font=font(12), fill=INK2)
        x = at_x(at + 0.5)
        draw.line([(x, band[1] - 3), (x, plot[3] + 2)], fill=INK, width=2)
        yield image


# ------------------------------------------------------------------ the scan ----
def scan_frames(episode_id):
    """18 turns of the single camera fill the panorama the navigator reads (data of render_episode.py extract)."""
    data = np.load(Path(__file__).resolve().parent / "data" / f"episode_{episode_id}.npz")
    meta, scan, pano = json.loads(str(data["meta"])), data["scan"], data["panorama"]
    seen = np.where(pano.max(axis=(1, 2)) > 8)[0]
    pano = pano[seen.min():seen.max() + 1]
    width, cell = 900, 50
    band = Image.fromarray(pano).resize((width, int(pano.shape[0] * width / pano.shape[1])), Image.BICUBIC)
    turn = 0
    for action in (a for prefix in meta["executed"] for a in prefix):
        if action == "MOVE_FORWARD":
            break
        turn += 15 if action == "TURN_LEFT" else -15
    top, pano_top = 34, 34 + cell + 30
    height = pano_top + band.height + 44
    for shown in list(range(1, 19)) + [18] * 16:
        image = Image.new("RGB", (width, height), SURFACE)
        draw = ImageDraw.Draw(image)
        draw.text((0, 8), f"Look: turn {min(shown, 18)} of 18 (15° each) with the single 90° camera", font=font(15, True), fill=INK)
        for k in range(shown):
            image.paste(Image.fromarray(scan[k][..., :3]).resize((cell - 2, cell - 2), Image.BICUBIC), (k * cell, top))
        draw.text((0, pano_top - 22), "the 360° panorama the navigator reads, re-rendered from the point memory "
                  "(left of the image = left of the agent)", font=font(12), fill=INK2)
        # the camera starts at the image centre and turns left: 15 degrees per turn, 90 degrees wide
        covered = (shown - 1) * 15 + 90
        left = max(0, int(width / 2 - (covered - 45) / 360 * width))
        right = int(width / 2 + 45 / 360 * width)
        view = Image.new("RGB", band.size, (20, 20, 20))
        if shown >= 18:                                # the last frame is the panorama exactly as the navigator got it
            view = band
        else:
            view.paste(band.crop((left, 0, right, band.height)), (left, 0))
            wrap = covered - 45 - 180                      # past the left edge: continues from the right edge
            if wrap > 0:
                start = int(width - wrap / 360 * width)
                view.paste(band.crop((start, 0, width, band.height)), (start, 0))
        image.paste(view, (0, pano_top))
        if shown >= 18:
            x, y = width / 2 - turn / 360 * width, pano_top + band.height * 0.8
            draw.line([(width / 2, y), (x, y)], fill=SURFACE, width=7)
            draw.line([(width / 2, y), (x, y)], fill=AGENT, width=3)
            side = 1 if x > width / 2 else -1
            draw.polygon([(x, y), (x - side * 14, y - 8), (x - side * 14, y + 8)], fill=AGENT, outline=SURFACE)
            draw.text((0, pano_top + band.height + 10), f"the navigator's plan: turn {abs(turn)}° "
                      f"{'left' if turn > 0 else 'right'}, then walk", font=font(15, True), fill=AGENT)
        yield image


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=("episode", "compare", "loops", "scan", "depth", "rosetta", "inside", "decisions"))
    parser.add_argument("episode")
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--label", default="")
    parser.add_argument("--labels", nargs=2)
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--frames", type=int, default=FRAMES, help="most moving frames (file size)")
    args = parser.parse_args()
    if args.kind == "depth":
        write_gif(depth_frames(args.episode), args.paths[0], fps=6)
    elif args.kind == "decisions":
        run_dir, train_dir, out = args.paths
        write_gif(decisions_frames(args.episode, run_dir, train_dir, args.split, args.frames), out)
    elif args.kind == "inside":
        run_dir, table, map_file, out = args.paths
        write_gif(inside_frames(args.episode, run_dir, table, map_file, args.split, args.frames), out)
    elif args.kind == "rosetta":
        run_dir, map_file, out = args.paths
        write_gif(rosetta_frames(args.episode, run_dir, map_file, args.split, args.frames), out)
    elif args.kind == "scan":
        write_gif(scan_frames(args.episode), args.paths[0], fps=4)
    elif args.kind == "episode":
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
