"""DIAGNOSTIC: StreamVLN's closed-loop first direction (no planner), for the start-scan baseline.

  python scripts/diag_first_direction.py SPLIT TRUTH.json OUT.json [--episode-stride 8]

Runs each episode until 1.5 m from the start (or 40 steps) and records the direction walked,
as degrees of left turn from the initial heading.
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
import run_lwsp  # noqa: E402
from lwsp.grounding import StreamVLNGrounding  # noqa: E402
from lwsp.perception import heading_of  # noqa: E402

WALKED_M, MAX_STEPS = 1.5, 40


def main():
    work = Path(os.environ.get("W", Path.home() / "Documents/challenge/havln-work"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("val_seen", "val_unseen"))
    parser.add_argument("truth", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--episode-stride", type=int, default=8)
    cli = parser.parse_args()
    args = SimpleNamespace(
        runtime_config=work / "rt/app/config/challenge_submission.yaml", data_root=work / "data",
        source_root=work / "src/HA-VLN", gpu=0, camera=None, measurements=("DISTANCE_TO_GOAL",))
    with gzip.open(args.data_root / f"HA-R2R/{cli.split}/{cli.split}.json.gz", "rt") as handle:
        episodes = sorted(json.load(handle)["episodes"], key=lambda e: int(e["episode_id"]))
    episodes = episodes[::cli.episode_stride]
    import habitat_extensions  # noqa: F401
    from vlnce_baselines.common.environments import HAVLNCEDaggerEnv
    grounding = StreamVLNGrounding()
    done = json.loads(cli.out.read_text()) if cli.out.exists() else {}
    for scan in sorted({Path(e["scene_id"]).parent.name for e in episodes}):
        ids = [str(e["episode_id"]) for e in episodes if Path(e["scene_id"]).parent.name == scan]
        if all(i in done for i in ids):
            continue
        with HAVLNCEDaggerEnv(config=run_lwsp.build_config(args, cli.split, ids)) as env:
            ordered = sorted(env.episodes, key=lambda e: int(e.episode_id))
            env.habitat_env.episode_iterator = iter(ordered)
            for _ in ordered:
                observation = env.reset()
                grounding.reset()
                start = env.habitat_env.sim.get_agent_state()
                q = start.rotation
                heading = heading_of((q.x, q.y, q.z, q.w))
                actions, walked, last = [], None, None
                while len(actions) < MAX_STEPS:
                    last = grounding.propose(observation, last)
                    actions.append(last)
                    observation, _, over, _ = env.step(last)
                    p = env.habitat_env.sim.get_agent_state().position
                    dx, dz = p[0] - start.position[0], p[2] - start.position[2]
                    if math.hypot(dx, dz) > 0.2:
                        want = math.atan2(-dz, dx)
                        walked = math.degrees((want - heading + math.pi) % (2 * math.pi) - math.pi)
                    if over or math.hypot(dx, dz) >= WALKED_M:
                        break
                done[str(env.current_episode.episode_id)] = {"walked": walked, "actions": actions}
        run_lwsp.atomic_json(cli.out, done)
        print(f"{scan}: {len(ids)}", flush=True)


if __name__ == "__main__":
    main()
