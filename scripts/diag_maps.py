"""DIAGNOSTIC ONLY: agreement of two perceived maps with the navmesh along saved validation runs.

  python scripts/diag_maps.py SPLIT RUN_DIR SCANS OUT.json [--steps 150]
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_lwsp  # noqa: E402
from diag_map import corridor  # noqa: E402
from lwsp.agent import NEXT_TILT, PITCH_STEPS, SHORT_STEP_M  # noqa: E402
from lwsp.heightmap import HeightMemory  # noqa: E402
from lwsp.layout import TILT_LEVEL, TILT_RAD  # noqa: E402
from lwsp.perception import OccupancyMemory, heading_of  # noqa: E402

AHEAD_M = (0.08, 0.16, 0.25)


def truly_free(sim, state, heading):
    """The simulator would not report a collision for a forward step (its exact rule)."""
    start = np.array(state.position, dtype=np.float32)
    end = np.array([start[0] + 0.25 * np.cos(heading), start[1], start[2] - 0.25 * np.sin(heading)],
                   dtype=np.float32)
    reached = np.array(sim.pathfinder.try_step(start, end))
    before = float(((end - start) ** 2).sum())
    after = float(((reached - start) ** 2).sum())
    return after + 1e-5 >= before


def clearance(memory, position, heading):
    """Metres from the 0.25 m step segment to the nearest step/body/bump fine cell (by cause)."""
    from scipy import ndimage
    from lwsp.heightmap import drop_pits
    from lwsp.perception import FINE_M, STEP_RADIUS, STEP_M, MEMORY_CELLS
    low, high, body, known, flat = memory.layers(position)
    low, high = drop_pits(low, high, float(position[1]))
    near = ndimage.minimum_filter(low, size=2 * STEP_RADIUS + 1, mode="nearest")
    with np.errstate(invalid="ignore"):
        step = np.isfinite(high) & (high - near > STEP_M + 0.025)
        rise = np.isfinite(high) & (high - position[1] > STEP_M) & (high - near > STEP_M + 0.025)
    here = np.array([position[0], -position[2]], dtype=np.float64)
    u = (flat // MEMORY_CELLS - MEMORY_CELLS // 2 + 0.5) * FINE_M + memory.origin[0] - here[0]
    v = (flat % MEMORY_CELLS - MEMORY_CELLS // 2 + 0.5) * FINE_M + memory.origin[1] - here[1]
    f = u * np.cos(heading) + v * np.sin(heading)
    l = u * np.sin(heading) - v * np.cos(heading)
    out = []
    ahead = (f > 0.10) & (f < 0.40) & (np.abs(l) < 0.12)
    lows, highs = low[ahead], high[ahead]
    fine = np.isfinite(highs)
    out += [round(float(known[ahead].mean()), 2),
            round(float((lows[fine] - position[1]).min()), 2) if fine.any() else 9.0,
            round(float((highs[fine] - position[1]).max()), 2) if fine.any() else 9.0]
    under = (np.hypot(f, l) < 0.12) & np.isfinite(high)
    out.append(round(float((high[under] - position[1]).mean()), 2) if under.any() else 9.0)
    for layer in (step, body, memory.bumped[flat], rise):
        d = np.hypot(f - np.clip(f, 0.0, 0.25), l)[layer & (f > 0.0)]
        out.append(round(float(d.min()), 3) if d.size else 9.0)
    return out


def run_episode(env, actions, steps):
    sim = env.habitat_env.sim
    state = sim.get_agent_state()
    observation = env.last_observation
    maps = {"old": OccupancyMemory(state.position, 1.25, 90, 10.0),
            "new": HeightMemory(state.position, 1.25, 90, 10.0)}
    counts = {name: Counter() for name in maps}
    tilt, clock, gaps = TILT_LEVEL, Counter(), []
    for step, action in enumerate(actions[:steps]):
        state = sim.get_agent_state()
        q = state.rotation
        heading = heading_of((q.x, q.y, q.z, q.w))
        free = truly_free(sim, state, heading) if tilt == TILT_LEVEL else None
        for name, memory in maps.items():
            began = time.perf_counter()
            memory.integrate(observation["depth"], state.position, heading,
                             PITCH_STEPS[tilt] * TILT_RAD)
            blocked, _ = memory.window(state.position)
            clock[name] += time.perf_counter() - began
            if tilt == TILT_LEVEL:
                felt = any(blocked[c] for c in corridor(heading))
                counts[name]["blocked" if felt else "free", "free" if free else "blocked"] += 1
        if tilt == TILT_LEVEL:
            gaps.append([int(free), int(action == "MOVE_FORWARD")]
                        + clearance(maps["new"], state.position, heading))
        if action.startswith("LOOK"):
            tilt = NEXT_TILT[(action, tilt)]
        before = sim.get_agent_state().position
        run_lwsp.pace_humans(env, step, 20)
        observation, _, done, _ = env.step(action)
        if action == "MOVE_FORWARD":
            after = sim.get_agent_state().position
            if float(np.hypot(after[0] - before[0], after[2] - before[2])) < SHORT_STEP_M:
                for memory in maps.values():
                    memory.mark_bump(before, heading)
        if done:
            break
    return {n: {f"{a}/{b}": c for (a, b), c in k.items()} for n, k in counts.items()}, gaps


def main():
    work = Path(os.environ.get("W", Path.home() / "Documents/challenge/havln-work"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("val_seen", "val_unseen"))
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("scans")
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=150)
    cli = parser.parse_args()
    args = SimpleNamespace(
        runtime_config=work / "rt/app/config/challenge_submission.yaml", data_root=work / "data",
        source_root=work / "src/HA-VLN", gpu=0, camera=None, measurements=("DISTANCE_TO_GOAL",))
    import habitat_extensions  # noqa: F401
    import vlnce_baselines
    import vlnce_baselines.common
    baseline = args.source_root / "agent/VLN-CE/vlnce_baselines"
    for package, extra in ((vlnce_baselines, baseline), (vlnce_baselines.common, baseline / "common")):
        if str(extra) not in package.__path__:
            package.__path__.append(str(extra))
    from vlnce_baselines.common.environments import HAVLNCEDaggerEnv
    from HASimulator.environments import HAVLNCE
    HAVLNCE._signal_sender = lambda self: None
    result = {}
    for scan in cli.scans.split(","):
        shard = cli.run_dir / "shards" / f"{cli.split}-{scan}.json"
        actions = {r["episode_id"]: r["actions"] for r in json.loads(shard.read_text())["rows"]}
        with HAVLNCEDaggerEnv(config=run_lwsp.build_config(args, cli.split, list(actions))) as env:
            episodes = sorted(env.episodes, key=lambda e: int(e.episode_id))
            env.habitat_env.episode_iterator = iter(episodes)
            for _ in episodes:
                env.last_observation = env.reset()
                episode_id = str(env.current_episode.episode_id)
                result[episode_id] = run_episode(env, actions[episode_id], cli.steps)
                env.habitat_env._episode_over = True
        cli.out.write_text(json.dumps(result))
        print(f"done {scan}", flush=True)


if __name__ == "__main__":
    main()
