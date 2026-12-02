"""DIAGNOSTIC ONLY: replace the grounding with a perfect route-follower to isolate the controller.

  python scripts/diag_oracle.py SPLIT OUT_DIR --scans A,B [--passthrough] [--episode-stride 8]

Uses validation goals and the navmesh, which are forbidden at inference. Refuses any non-validation
split and lives outside lwsp/ and run_lwsp.py, so it cannot produce a submission.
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
from lwsp.agent import LoopedWSPAgent  # noqa: E402
from lwsp.perception import heading_of  # noqa: E402

ALLOWED = ("val_seen", "val_unseen")
GOAL_M, NEXT_M, TURN_TOLERANCE = 0.35, 0.30, math.radians(7.6)
LIVE = {}                      # the running environment, for navmesh queries


class RouteGrounding:
    """Closed loop: proposes the turn or advance along the current navmesh shortest path."""

    def __init__(self, goal_of_text):
        self.goal_of_text = goal_of_text
        self.pose = None
        self.reset()

    def reset(self):
        self.goal = None

    def propose(self, observation, last_action):
        import habitat_sim
        position, heading = self.pose
        if self.goal is None:
            self.goal = self.goal_of_text[" ".join(observation["instruction"]["text"].split())]
        query = habitat_sim.ShortestPath()
        query.requested_start = np.array(position, dtype=np.float32)
        query.requested_end = np.array(self.goal, dtype=np.float32)
        found = LIVE["env"].habitat_env.sim.pathfinder.find_path(query)
        gap = lambda p: math.hypot(p[0] - position[0], p[2] - position[2])  # noqa: E731
        if not found or query.geodesic_distance < GOAL_M:
            return "STOP"
        target = next((p for p in query.points[1:] if gap(p) > NEXT_M), query.points[-1])
        want = math.atan2(-(target[2] - position[2]), target[0] - position[0])
        error = (want - heading + math.pi) % (2 * math.pi) - math.pi
        if abs(error) <= TURN_TOLERANCE:
            return "MOVE_FORWARD"
        return "TURN_LEFT" if error > 0 else "TURN_RIGHT"


def watch_environments():
    import habitat_extensions  # noqa: F401
    from vlnce_baselines.common.environments import HAVLNCEDaggerEnv
    original = HAVLNCEDaggerEnv.__init__

    def recording(self, *args, **kwargs):
        LIVE["env"] = self
        original(self, *args, **kwargs)
    HAVLNCEDaggerEnv.__init__ = recording


class OracleRouteAgent(LoopedWSPAgent):
    def act(self, observation, position, rotation):
        self.grounding.pose = (tuple(float(c) for c in position), heading_of(rotation))
        return super().act(observation, position, rotation)


def main():
    work = Path(os.environ.get("W", Path.home() / "Documents/challenge/havln-work"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=ALLOWED)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--scans", required=True)
    parser.add_argument("--episode-stride", type=int, default=8)
    parser.add_argument("--passthrough", action="store_true")
    parser.add_argument("--no-detour", action="store_true")
    cli = parser.parse_args()
    args = SimpleNamespace(
        runtime_config=work / "rt/app/config/challenge_submission.yaml", data_root=work / "data",
        source_root=work / "src/HA-VLN", gpu=0, camera=None, steps_per_frame=20,
        measurements=("DISTANCE_TO_GOAL", "SUCCESS", "COLLISIONS"))
    with gzip.open(args.data_root / f"HA-R2R/{cli.split}/{cli.split}.json.gz", "rt") as handle:
        episodes = sorted(json.load(handle)["episodes"], key=lambda e: int(e["episode_id"]))
    episodes = episodes[::cli.episode_stride]
    goals = {" ".join(e["instruction"]["instruction_text"].split()): e["goals"][0]["position"]
             for e in episodes}
    agent = OracleRouteAgent(ROOT / "lwsp/network", RouteGrounding(goals), camera_height=1.25,
                             hfov_deg=90, max_depth=10.0, passthrough=cli.passthrough,
                             detour=not cli.no_detour)
    watch_environments()
    for scan in cli.scans.split(","):
        ids = [str(e["episode_id"]) for e in episodes if Path(e["scene_id"]).parent.name == scan]
        rows = run_lwsp.run_scan(args, cli.split, scan, ids, {"agent": agent})
        run_lwsp.atomic_json(cli.out_dir / "shards" / f"{cli.split}-{scan}.json", {"rows": rows})
        print(f"diagnosed {scan}: {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
