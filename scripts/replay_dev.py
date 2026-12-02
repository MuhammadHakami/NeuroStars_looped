"""Replay recorded action sequences with the stock wall-clock human animation (development).

  python scripts/replay_dev.py SPLIT IN_DIR OUT_DIR

run_lwsp.py paces humans by executed steps; the official replay runs no model and uses the
wall clock. Replaying the saved shards open-loop shows how much the measured score depends on
that pacing assumption. OUT_DIR holds shards that score_dev.py and cv_dev.py can read.
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lwsp  # noqa: E402

MEASUREMENTS = ("DISTANCE_TO_GOAL", "SUCCESS", "COLLISIONS")


def replay_scan(args, split, rows):
    import habitat_extensions  # noqa: F401
    import vlnce_baselines
    import vlnce_baselines.common
    baseline = args.source_root / "agent/VLN-CE/vlnce_baselines"
    for package, extra in ((vlnce_baselines, baseline), (vlnce_baselines.common, baseline / "common")):
        if str(extra) not in package.__path__:
            package.__path__.append(str(extra))
    from vlnce_baselines.common.environments import HAVLNCEDaggerEnv
    actions = {r["episode_id"]: r["actions"] for r in rows}
    replayed = []
    with HAVLNCEDaggerEnv(config=run_lwsp.build_config(args, split, list(actions))) as env:
        episodes = sorted(env.episodes, key=lambda e: int(e.episode_id))
        env.habitat_env.episode_iterator = iter(episodes)
        for episode in episodes:
            env.reset()
            episode_id, done, info = str(env.current_episode.episode_id), False, {}
            if episode_id != str(episode.episode_id):
                raise ValueError("reset resolved the wrong episode")
            for action in actions[episode_id]:
                if done:
                    raise ValueError(f"episode {episode_id} ended before its actions did")
                _, _, done, info = env.step(action)
            if not done:
                raise ValueError(f"episode {episode_id} did not terminate")
            collisions = info.get("collisions") or {}
            replayed.append({"episode_id": episode_id, "actions": actions[episode_id], "metrics": {
                "success": float(info["success"]),
                "distance_to_goal": float(info["distance_to_goal"]),
                "collisions": int(collisions.get("count", 0))}})
    return replayed


def main():
    import os
    work = Path(os.environ.get("W", Path.home() / "Documents/challenge/havln-work"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split")
    parser.add_argument("in_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    cli = parser.parse_args()
    args = SimpleNamespace(
        runtime_config=work / "rt/app/config/challenge_submission.yaml", data_root=work / "data",
        source_root=work / "src/HA-VLN", gpu=0, camera=None, measurements=MEASUREMENTS)
    for shard in sorted((cli.in_dir / "shards").glob(f"{cli.split}-*.json")):
        target = cli.out_dir / "shards" / shard.name
        if not target.exists():
            rows = replay_scan(args, cli.split, json.loads(shard.read_text())["rows"])
            run_lwsp.atomic_json(target, {"rows": rows})
            print(f"replayed {shard.name}: {len(rows)} episodes", flush=True)


if __name__ == "__main__":
    main()
