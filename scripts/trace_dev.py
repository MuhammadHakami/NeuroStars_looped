"""Record per-step position and goal distance of saved runs (development analysis only).

  python scripts/trace_dev.py SPLIT OUT.json NAME=RUN_DIR [NAME=RUN_DIR ...]

Goal distances are for measuring ceilings; nothing here is available to the agent.
"""
import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lwsp  # noqa: E402
from score_dev import load_rows  # noqa: E402


def trace_scan(args, split, wanted):
    """wanted: {episode_id: {name: actions}} for one scan."""
    import habitat_extensions  # noqa: F401
    import vlnce_baselines
    import vlnce_baselines.common
    baseline = args.source_root / "agent/VLN-CE/vlnce_baselines"
    for package, extra in ((vlnce_baselines, baseline), (vlnce_baselines.common, baseline / "common")):
        if str(extra) not in package.__path__:
            package.__path__.append(str(extra))
    from vlnce_baselines.common.environments import HAVLNCEDaggerEnv
    out = {}
    names = sorted({n for runs in wanted.values() for n in runs})
    with HAVLNCEDaggerEnv(config=run_lwsp.build_config(args, split, list(wanted))) as env:
        episodes = sorted(env.episodes, key=lambda e: int(e.episode_id))
        for name in names:
            env.habitat_env.episode_iterator = iter(episodes)
            for _ in episodes:
                env.reset()
                episode_id = str(env.current_episode.episode_id)
                steps = []
                for action in wanted[episode_id][name]:
                    _, _, _, info = env.step(action)
                    p = env.habitat_env.sim.get_agent_state().position
                    steps.append([round(float(x), 3) for x in p]
                                 + [round(float(info["distance_to_goal"]), 3),
                                    int(bool((info.get("collisions") or {}).get("is_collision")))])
                out.setdefault(episode_id, {})[name] = steps
    return out


def main():
    work = Path(os.environ.get("W", Path.home() / "Documents/challenge/havln-work"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split")
    parser.add_argument("out", type=Path)
    parser.add_argument("runs", nargs="+")
    cli = parser.parse_args()
    args = SimpleNamespace(
        runtime_config=work / "rt/app/config/challenge_submission.yaml", data_root=work / "data",
        source_root=work / "src/HA-VLN", gpu=0, camera=None,
        measurements=("DISTANCE_TO_GOAL", "SUCCESS", "COLLISIONS"))
    runs = {}
    for item in cli.runs:
        name, _, directory = item.partition("=")
        runs[name] = {r["episode_id"]: r["actions"] for r in load_rows(directory, cli.split)}
    common = set.intersection(*(set(r) for r in runs.values()))
    import gzip
    with gzip.open(args.data_root / f"HA-R2R/{cli.split}/{cli.split}.json.gz", "rt") as handle:
        scan_of = {str(e["episode_id"]): Path(e["scene_id"]).parent.name
                   for e in json.load(handle)["episodes"]}
    result = {}
    for scan in sorted({scan_of[i] for i in common}):
        wanted = {i: {n: runs[n][i] for n in runs} for i in common if scan_of[i] == scan}
        result.update(trace_scan(args, cli.split, wanted))
        print(f"traced {scan}: {len(wanted)}", flush=True)
    run_lwsp.atomic_json(cli.out, result)


if __name__ == "__main__":
    main()
