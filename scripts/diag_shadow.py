"""DIAGNOSTIC ONLY: drive the perfect route while recording what StreamVLN proposes at each step.

  python scripts/diag_shadow.py SPLIT OUT.json --scans A,B

Validation splits only. Locates grounding errors by phase without compounding drift.
"""
import argparse
import gzip
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import diag_oracle  # noqa: E402
import run_lwsp  # noqa: E402
from lwsp.grounding import StreamVLNGrounding  # noqa: E402


class ShadowGrounding(diag_oracle.RouteGrounding):
    def __init__(self, goals, shadow):
        self.shadow, self.log, self.key = shadow, {}, None
        super().__init__(goals)

    def reset(self):
        super().reset()
        self.shadow.reset()
        self.key = None

    def propose(self, observation, last_action):
        truth = super().propose(observation, last_action)
        guess = self.shadow.propose(observation, last_action)
        if self.key is None:
            self.key = str(diag_oracle.LIVE["env"].current_episode.episode_id)
            self.log[self.key] = []
        position, _ = self.pose
        gap = math.hypot(self.goal[0] - position[0], self.goal[2] - position[2])
        self.log[self.key].append([truth, guess, round(gap, 2)])
        return truth


def main():
    work = Path(os.environ.get("W", Path.home() / "Documents/challenge/havln-work"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=diag_oracle.ALLOWED)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scans", required=True)
    parser.add_argument("--episode-stride", type=int, default=8)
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
    grounding = ShadowGrounding(goals, StreamVLNGrounding())
    agent = diag_oracle.OracleRouteAgent(ROOT / "lwsp/network", grounding, camera_height=1.25,
                                         hfov_deg=90, max_depth=10.0, detour=True)
    diag_oracle.watch_environments()
    for scan in cli.scans.split(","):
        ids = [str(e["episode_id"]) for e in episodes if Path(e["scene_id"]).parent.name == scan]
        run_lwsp.run_scan(args, cli.split, scan, ids, {"agent": agent})
        run_lwsp.atomic_json(cli.out, grounding.log)
        print(f"shadowed {scan}", flush=True)


if __name__ == "__main__":
    main()
