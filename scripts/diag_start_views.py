"""DIAGNOSTIC: save the 8 start views (45 degrees apart) and the true first direction.

  python scripts/diag_start_views.py SPLIT OUT_DIR [--episode-stride 8] [--scans A,B]

The views are what an agent would see by rotating in place (24 TURN_LEFT actions); the true
direction is only for grading and is stored in a separate file.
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
from lwsp.perception import heading_of  # noqa: E402

FIRST_M = 1.5
RINGS = (("", ()), ("d", ("LOOK_DOWN",)), ("u", ("LOOK_UP", "LOOK_UP")))


def true_turn(sim, goal, position, heading):
    """Degrees of left turn from the start heading to the first 1.5 m of the shortest path."""
    import habitat_sim
    query = habitat_sim.ShortestPath()
    query.requested_start = np.array(position, dtype=np.float32)
    query.requested_end = np.array(goal, dtype=np.float32)
    if not sim.pathfinder.find_path(query):
        return None
    points = [np.array(p) for p in query.points]
    left, target = FIRST_M, points[-1]
    for a, b in zip(points, points[1:]):
        length = float(np.linalg.norm((b - a)[[0, 2]]))
        if length >= left > 0:
            target = a + (b - a) * left / length
            break
        left -= length
    want = math.atan2(-(target[2] - position[2]), target[0] - position[0])
    return math.degrees((want - heading + math.pi) % (2 * math.pi) - math.pi)


def main():
    from PIL import Image
    work = Path(os.environ.get("W", Path.home() / "Documents/challenge/havln-work"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("val_seen", "val_unseen"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--episode-stride", type=int, default=8)
    parser.add_argument("--scans")
    parser.add_argument("--pitched", action="store_true", help="also 30 degrees down and up")
    cli = parser.parse_args()
    args = SimpleNamespace(
        runtime_config=work / "rt/app/config/challenge_submission.yaml", data_root=work / "data",
        source_root=work / "src/HA-VLN", gpu=0, camera=None, measurements=("DISTANCE_TO_GOAL",))
    with gzip.open(args.data_root / f"HA-R2R/{cli.split}/{cli.split}.json.gz", "rt") as handle:
        episodes = sorted(json.load(handle)["episodes"], key=lambda e: int(e["episode_id"]))
    episodes = episodes[::cli.episode_stride]
    scans = sorted({Path(e["scene_id"]).parent.name for e in episodes})
    import habitat_extensions  # noqa: F401
    from vlnce_baselines.common.environments import HAVLNCEDaggerEnv
    cli.out.mkdir(parents=True, exist_ok=True)
    truth, texts = {}, {}
    for scan in (cli.scans.split(",") if cli.scans else scans):
        ids = [str(e["episode_id"]) for e in episodes if Path(e["scene_id"]).parent.name == scan]
        with HAVLNCEDaggerEnv(config=run_lwsp.build_config(args, cli.split, ids)) as env:
            ordered = sorted(env.episodes, key=lambda e: int(e.episode_id))
            env.habitat_env.episode_iterator = iter(ordered)
            for _ in ordered:
                observation = env.reset()
                episode = env.current_episode
                key = str(episode.episode_id)
                state = env.habitat_env.sim.get_agent_state()
                q = state.rotation
                truth[key] = {"scan": scan, "turn": true_turn(
                    env.habitat_env.sim, episode.goals[0].position, state.position,
                    heading_of((q.x, q.y, q.z, q.w)))}
                texts[key] = " ".join(observation["instruction"]["text"].split())
                for tag, looks in RINGS if cli.pitched else RINGS[:1]:
                    for look in looks:
                        observation, _, _, _ = env.step(look)
                    for view in range(8):
                        Image.fromarray(observation["rgb"][..., :3].astype(np.uint8)).save(
                            cli.out / f"{key}_{tag}{view}.jpg", quality=90)
                        for _ in range(3):
                            observation, _, _, _ = env.step("TURN_LEFT")
        run_lwsp.atomic_json(cli.out / "truth.json", truth)
        run_lwsp.atomic_json(cli.out / "texts.json", texts)
        print(f"views {scan}: {len(ids)}", flush=True)


if __name__ == "__main__":
    main()
