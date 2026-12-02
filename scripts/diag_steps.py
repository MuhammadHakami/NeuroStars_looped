"""DIAGNOSTIC ONLY: how often step rules of the height map block truly free steps (or pass
blocked ones) along saved validation runs, with stairs counted apart.

  python scripts/diag_steps.py SPLIT RUN_DIR SCANS OUT.json [--steps 200]
"""
import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_lwsp  # noqa: E402
from diag_maps import truly_free  # noqa: E402
from lwsp.agent import NEXT_TILT, PITCH_STEPS, SHORT_STEP_M  # noqa: E402
from lwsp.heightmap import HeightMemory, drop_pits  # noqa: E402
from lwsp.layout import TILT_LEVEL, TILT_RAD  # noqa: E402
from lwsp.perception import FINE_M, MEMORY_CELLS, heading_of  # noqa: E402

RULES = [(radius, rise) for radius in (1, 2) for rise in (0.225, 0.275, 0.325, 0.375)]


def gaps(memory, position, heading):
    """Clearance of the next step under each step rule, then of body and bump cells alone."""
    low, high, body, known, flat = memory.layers(position)
    low, high = drop_pits(low, high, float(position[1]))
    u = (flat // MEMORY_CELLS - MEMORY_CELLS // 2 + 0.5) * FINE_M + memory.origin[0] - position[0]
    v = (flat % MEMORY_CELLS - MEMORY_CELLS // 2 + 0.5) * FINE_M + memory.origin[1] + position[2]
    f = u * np.cos(heading) + v * np.sin(heading)
    distance = np.hypot(f - np.clip(f, 0.0, 0.25), u * np.sin(heading) - v * np.cos(heading))
    out = []
    layers = []
    for radius, rise in RULES:
        near = ndimage.minimum_filter(low, size=2 * radius + 1, mode="nearest")
        with np.errstate(invalid="ignore"):
            layers.append(np.isfinite(high) & (high - near > rise))
    for layer in [*layers, body, memory.bumped[flat]]:
        d = distance[layer & (f > 0.0)]
        out.append(round(float(d.min()), 3) if d.size else 9.0)
    return out


def main():
    work = Path(os.environ.get("W", Path.home() / "Documents/challenge/havln-work"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("val_seen", "val_unseen"))
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("scans")
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=200)
    cli = parser.parse_args()
    args = SimpleNamespace(
        runtime_config=work / "rt/app/config/challenge_submission.yaml", data_root=work / "data",
        source_root=work / "src/HA-VLN", gpu=0, camera=None, measurements=("DISTANCE_TO_GOAL",))
    import habitat_extensions  # noqa: F401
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
            sim = env.habitat_env.sim
            for _ in episodes:
                observation = env.reset()
                key = str(env.current_episode.episode_id)
                state = sim.get_agent_state()
                memory, tilt, rows = HeightMemory(state.position, 1.25, 90, 10.0), TILT_LEVEL, []
                for step, action in enumerate(actions[key][:cli.steps]):
                    state = sim.get_agent_state()
                    q = state.rotation
                    heading = heading_of((q.x, q.y, q.z, q.w))
                    memory.integrate(observation["depth"], state.position, heading,
                                     PITCH_STEPS[tilt] * TILT_RAD)
                    row = None
                    if tilt == TILT_LEVEL and action == "MOVE_FORWARD":
                        row = [int(truly_free(sim, state, heading))] + gaps(memory, state.position, heading)
                    if action.startswith("LOOK"):
                        tilt = NEXT_TILT[(action, tilt)]
                    run_lwsp.pace_humans(env, step, 20)
                    observation, _, done, _ = env.step(action)
                    after = sim.get_agent_state().position
                    if row is not None:
                        rows.append([round(float(after[1] - state.position[1]), 3)] + row)
                        if np.hypot(after[0] - state.position[0],
                                    after[2] - state.position[2]) < SHORT_STEP_M:
                            memory.mark_bump(state.position, heading)
                    if done:
                        break
                result[key] = rows
                env.habitat_env._episode_over = True
        cli.out.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
