"""DIAGNOSTIC ONLY: PanoVLN with a free panorama at every step and no planner (validation only).

  python scripts/diag_pano_ideal.py SPLIT OUT_DIR --scans A,B [--texts ORIGINAL.json]
      [--every K] [--size N]

Renders the 8 surrounding views without spending actions, which no submission may do, so each
real constraint (instruction text, panorama rate, rotation cost, planner) can be added alone.
"""
import argparse
import gzip
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_lwsp  # noqa: E402
from lwsp.grounding import PanoVLNNavigator  # noqa: E402
from lwsp.panorama import Stitcher  # noqa: E402
from lwsp.perception import heading_of  # noqa: E402

VIEWS = 8


def released_prefix(actions, costs, low=4, high=8, budget=1.2, commit=10):
    if "STOP" in actions[:commit]:
        return actions[:actions.index("STOP") + 1]
    horizon, total = low, 0.0
    for position, cost in enumerate(costs[:high], start=1):
        total += cost
        if total > budget:
            break
        horizon = max(low, position)
    return actions[:horizon]


def rotated(q, yaw):
    """Habitat quaternion [x, y, z, w] turned left by yaw about +Y."""
    x, y, z, w = q.x, q.y, q.z, q.w
    s, c = math.sin(yaw / 2), math.cos(yaw / 2)
    return [c * x + s * z, c * y + s * w, c * z - s * x, c * w - s * y]


def panorama(sim, stitch):
    state = sim.get_agent_state()
    views = []
    for k in range(VIEWS):
        yaw = 2 * math.pi * k / VIEWS
        obs = sim.get_observations_at(state.position, rotated(state.rotation, yaw), False)
        views.append((obs["rgb"], yaw, 0.0))
    return stitch(views)


class CloudView:
    """Panoramas re-rendered from the RGB-D points seen so far."""

    def __init__(self, stitch, limit):
        from lwsp.viewcloud import ViewCloud
        self.cloud, self.stitch, self.limit, self.scans = ViewCloud(1.25, 90, 10.0), stitch, limit, 0

    def scan(self, sim):
        state = sim.get_agent_state()
        self.scans += 1
        for k in range(24):
            yaw = 2 * math.pi * k / 24
            q = rotated(state.rotation, yaw)
            obs = sim.get_observations_at(state.position, q, False)
            self.cloud.add(obs["rgb"], obs["depth"], state.position, heading_of(q))

    def look(self, sim, deciding):
        from lwsp.viewcloud import unseen_share
        state = sim.get_agent_state()
        q = state.rotation
        heading = heading_of((q.x, q.y, q.z, q.w))
        obs = sim.get_observations_at(state.position, [q.x, q.y, q.z, q.w], False)
        self.cloud.add(obs["rgb"], obs["depth"], state.position, heading)
        if self.scans == 0:
            self.scan(sim)
        image, seen = self.cloud.render(state.position, heading)
        if deciding and unseen_share(seen) > self.limit:
            self.scan(sim)
            image, seen = self.cloud.render(state.position, heading)
        fresh = self.stitch([(obs["rgb"], 0.0, 0.0)])
        mask = self.stitch.covered([(0.0, 0.0)], obs["rgb"].shape[0])
        return np.where(mask[..., None], fresh, image)


def sample(total, newest):
    first = max(0, newest - 99)
    count = min(11, newest - first + 1)
    if count == 1:
        return [newest]
    return [first + s * (newest - first) // (count - 1) for s in range(count)]


def main():
    work = Path(os.environ.get("W", Path.home() / "Documents/challenge/havln-work"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("val_seen", "val_unseen"))
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--scans", required=True)
    parser.add_argument("--episode-stride", type=int, default=8)
    parser.add_argument("--texts", type=Path)
    parser.add_argument("--camera", help="WxHxHFOV of the rendered views")
    parser.add_argument("--socket", default="/tmp/panovln.sock")
    parser.add_argument("--rescan", type=float, help="re-render panoramas from RGB-D points; "
                        "rotate (free here, counted) when this share of directions is unseen")
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--blind-history", action="store_true",
                        help="history holds only the panoramas of decision points")
    cli = parser.parse_args()
    args = SimpleNamespace(
        runtime_config=work / "rt/app/config/challenge_submission.yaml", data_root=work / "data",
        source_root=work / "src/HA-VLN", gpu=0, camera=cli.camera,
        measurements=("DISTANCE_TO_GOAL", "SUCCESS", "COLLISIONS"))
    texts = json.loads(cli.texts.read_text()) if cli.texts else None
    with gzip.open(args.data_root / f"HA-R2R/{cli.split}/{cli.split}.json.gz", "rt") as handle:
        episodes = sorted(json.load(handle)["episodes"], key=lambda e: int(e["episode_id"]))
    episodes = episodes[::cli.episode_stride]
    import habitat_extensions  # noqa: F401
    from vlnce_baselines.common.environments import HAVLNCEDaggerEnv
    from HASimulator.environments import HAVLNCE
    HAVLNCE._signal_sender = lambda self: None
    navigator, stitch = PanoVLNNavigator(cli.socket), Stitcher()
    for scan in cli.scans.split(","):
        shard = cli.out_dir / "shards" / f"{cli.split}-{scan}.json"
        if shard.exists():
            continue
        ids = [str(e["episode_id"]) for e in episodes if Path(e["scene_id"]).parent.name == scan]
        rows = []
        with HAVLNCEDaggerEnv(config=run_lwsp.build_config(args, cli.split, ids)) as env:
            ordered = sorted(env.episodes, key=lambda e: int(e.episode_id))
            env.habitat_env.episode_iterator = iter(ordered)
            sim = env.habitat_env.sim
            for episode in ordered:
                observation = env.reset()
                key = str(env.current_episode.episode_id)
                text = texts[key] if texts else observation["instruction"]["text"]
                history, queue, trace, log, done, info = [], [], [], [], False, {}
                closest = float("inf")
                view = CloudView(stitch, cli.rescan) if cli.rescan is not None else None
                while not done:
                    if view is not None:
                        history.append(view.look(sim, not queue))
                    else:
                        history.append(panorama(sim, stitch)
                                       if not queue or not cli.blind_history else None)
                    if not queue:
                        picks = sample(len(history), len(history) - 1)
                        kept = [k for k, image in enumerate(history) if image is not None]
                        picks = sorted({min(kept, key=lambda k: abs(k - w)) for w in picks})
                        actions, costs = navigator.predict(text, [history[k] for k in picks])
                        queue = released_prefix(actions, costs)
                        log.append((len(trace), list(queue)))
                    action = queue.pop(0) if len(trace) < cli.max_steps - 1 else "STOP"
                    trace.append(action)
                    run_lwsp.pace_humans(env, len(trace) - 1, 20)
                    observation, _, done, info = env.step(action)
                    closest = min(closest, float(info["distance_to_goal"]))
                rows.append({"episode_id": key, "actions": trace, "log": log, "closest": closest,
                             "scans": view.scans if view else 0,
                             "metrics": {"success": float(info["success"]),
                                         "distance_to_goal": float(info["distance_to_goal"]),
                                         "collisions": int(info["collisions"]["count"])}})
                shard.parent.mkdir(parents=True, exist_ok=True)
                run_lwsp.atomic_json(shard.with_suffix(".partial.json"), {"rows": rows})
        shard.parent.mkdir(parents=True, exist_ok=True)
        run_lwsp.atomic_json(shard, {"rows": rows})
        shard.with_suffix(".partial.json").unlink(missing_ok=True)
        print(f"ideal {scan}: {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
