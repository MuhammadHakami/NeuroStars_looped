"""DIAGNOSTIC ONLY: compare the perceived map with the navmesh along saved validation runs.

  python scripts/diag_map.py SPLIT RUN_DIR SCAN [--show EPISODE STEP]
"""
import argparse
import os
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_lwsp  # noqa: E402
from score_dev import load_rows  # noqa: E402
from lwsp.agent import NEXT_TILT, PITCH_STEPS  # noqa: E402
from lwsp.layout import CELL_M, CENTER, GRID, TILT_LEVEL, TILT_RAD  # noqa: E402
from lwsp.perception import OccupancyMemory, heading_of  # noqa: E402


def navigable(sim, position):
    out = np.zeros((GRID, GRID), dtype=bool)
    for u in range(GRID):
        for v in range(GRID):
            point = np.array([position[0] + (u - CENTER) * CELL_M, position[1],
                              position[2] - (v - CENTER) * CELL_M], dtype=np.float32)
            out[u, v] = sim.pathfinder.is_navigable(point, 0.6)
    return out


def corridor(heading):
    return [(CENTER + int(round(k * np.cos(heading))), CENTER + int(round(k * np.sin(heading))))
            for k in (1, 2, 3)]


def main():
    work = Path(os.environ.get("W", Path.home() / "Documents/challenge/havln-work"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("val_seen", "val_unseen"))
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("scan")
    parser.add_argument("--only", help="comma-separated episode ids")
    parser.add_argument("--show", nargs=2, type=int, action="append", default=[])
    cli = parser.parse_args()
    args = SimpleNamespace(
        runtime_config=work / "rt/app/config/challenge_submission.yaml", data_root=work / "data",
        source_root=work / "src/HA-VLN", gpu=0, camera=None, measurements=("DISTANCE_TO_GOAL",))
    import json
    shard = cli.run_dir / "shards" / f"{cli.split}-{cli.scan}.json"
    actions = {r["episode_id"]: r["actions"] for r in json.loads(shard.read_text())["rows"]
               if not cli.only or r["episode_id"] in cli.only.split(",")}
    import habitat_extensions  # noqa: F401
    import vlnce_baselines
    import vlnce_baselines.common
    baseline = args.source_root / "agent/VLN-CE/vlnce_baselines"
    for package, extra in ((vlnce_baselines, baseline), (vlnce_baselines.common, baseline / "common")):
        if str(extra) not in package.__path__:
            package.__path__.append(str(extra))
    from vlnce_baselines.common.environments import HAVLNCEDaggerEnv
    shows = {(str(a), b) for a, b in cli.show}
    total = Counter()
    with HAVLNCEDaggerEnv(config=run_lwsp.build_config(args, cli.split, list(actions))) as env:
        episodes = sorted(env.episodes, key=lambda e: int(e.episode_id))
        env.habitat_env.episode_iterator = iter(episodes)
        sim = env.habitat_env.sim
        for _ in episodes:
            observation = env.reset()
            episode_id = str(env.current_episode.episode_id)
            state = sim.get_agent_state()
            memory = OccupancyMemory(state.position, 1.25, 90, 10.0)
            tilt, count = TILT_LEVEL, Counter()
            for step, action in enumerate(actions[episode_id][:150]):
                state = sim.get_agent_state()
                q = state.rotation
                heading = heading_of((q.x, q.y, q.z, q.w))
                memory.integrate(observation["depth"], state.position, heading,
                                 PITCH_STEPS[tilt] * TILT_RAD)
                blocked, unseen = memory.window(state.position)
                if tilt == TILT_LEVEL:
                    truth = [bool(sim.pathfinder.is_navigable(np.array(
                        [state.position[0] + d * np.cos(heading), state.position[1],
                         state.position[2] - d * np.sin(heading)], dtype=np.float32), 0.6))
                        for d in (0.1, 0.18, 0.25)]
                    felt = any(blocked[c] for c in corridor(heading))
                    count[("map blocked" if felt else "map free",
                           "truly free" if all(truth) else "truly blocked")] += 1
                if (episode_id, step) in shows:
                    nav = navigable(sim, state.position)
                    print(f"episode {episode_id} step {step} heading {np.degrees(heading):.0f} "
                          "(# both blocked, X false-blocked, o missed obstacle, . free, A agent, * corridor)")
                    cells = set(corridor(heading))
                    for v in range(GRID - 1, -1, -1):
                        print("".join("A" if (u, v) == (CENTER, CENTER) else
                                      ("#" if not nav[u, v] else "X") if blocked[u, v] else
                                      ("*" if (u, v) in cells else "o" if not nav[u, v] else ".")
                                      for u in range(GRID)))
                if action.startswith("LOOK"):
                    tilt = NEXT_TILT[(action, tilt)]
                if (episode_id, step) in shows:
                    cause, _ = memory.causes(state.position)
                    print("cause  (s step, b body, i inflated, u unknown)")
                    for v in range(GRID - 1, -1, -1):
                        print("".join("A" if (u, v) == (CENTER, CENTER) else cause[u, v]
                                      for u in range(GRID)))
                    print("fine cells 5 cm: high-floor / low-floor, up to 0.8 m ahead (rows: far to near)")
                    here = np.array([state.position[0], -state.position[2]])
                    for f in np.arange(0.8, -0.01, -0.05):
                        line = []
                        for l in np.arange(-0.4, 0.41, 0.05):
                            flat, _ = memory._flat_index(here, heading, np.array([f]), np.array([l]))
                            hi, lo = memory.high[flat][0], memory.low[flat][0]
                            line.append("  --/--  " if not np.isfinite(hi) else
                                        f"{hi - state.position[1]:+.1f}/{lo - state.position[1]:+.1f}")
                        print(f"{f:.2f} " + " ".join(line))
                before = sim.get_agent_state().position
                observation, _, done, _ = env.step(action)
                if action == "MOVE_FORWARD":
                    after = sim.get_agent_state().position
                    moved = float(np.hypot(after[0] - before[0], after[2] - before[2]))
                    if moved < 0.20:
                        print(f"SHORT {episode_id} step {step} moved {moved:.2f} y {before[1]:.2f}")
                if done:
                    break
            total += count
            print(episode_id, {" / ".join(k): n for k, n in count.items()}, flush=True)
            env.habitat_env._episode_over = True
    print("TOTAL", {" / ".join(k): n for k, n in total.items()})


if __name__ == "__main__":
    main()
