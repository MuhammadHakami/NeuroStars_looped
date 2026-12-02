"""Closed-loop check on a public Habitat test scene (no Matterport3D, no humans, no CMA).

A scripted "grounding" proposes mostly MOVE_FORWARD with occasional turns. We count navmesh
collisions when its proposals are executed directly versus through the LoopedWSP policy.
"""
import sys
from pathlib import Path

import numpy as np
import habitat_sim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lwsp.agent import LoopedWSPAgent
from lwsp.grounding import ScriptedGrounding
from lwsp.perception import heading_of

CAMERA_HEIGHT, HFOV, MAX_DEPTH, STEPS = 1.25, 90.0, 10.0, 300
NAMES = {"MOVE_FORWARD": "move_forward", "TURN_LEFT": "turn_left", "TURN_RIGHT": "turn_right"}


def make_sim(scene):
    cfg = habitat_sim.SimulatorConfiguration()
    cfg.scene_id, cfg.allow_sliding = scene, True
    spec = habitat_sim.SensorSpec()
    spec.uuid, spec.sensor_type = "depth", habitat_sim.SensorType.DEPTH
    spec.resolution, spec.position = [256, 256], [0, CAMERA_HEIGHT, 0]
    spec.parameters["hfov"] = str(int(HFOV))
    agent = habitat_sim.agent.AgentConfiguration()
    agent.sensor_specifications, agent.radius, agent.height = [spec], 0.1, 1.5
    agent.action_space = {
        "move_forward": habitat_sim.agent.ActionSpec("move_forward", habitat_sim.agent.ActuationSpec(0.25)),
        "turn_left": habitat_sim.agent.ActionSpec("turn_left", habitat_sim.agent.ActuationSpec(15.0)),
        "turn_right": habitat_sim.agent.ActionSpec("turn_right", habitat_sim.agent.ActuationSpec(15.0)),
    }
    return habitat_sim.Simulator(habitat_sim.Configuration(cfg, [agent]))


def pose(sim):
    state = sim.get_agent(0).get_state()
    r = state.rotation
    return np.array(state.position), (r.x, r.y, r.z, r.w)


def observe(raw):
    return {"depth": np.clip(raw["depth"] / MAX_DEPTH, 0.0, 1.0)}


def rollout(sim, start, script, shielded, network):
    agent_state = habitat_sim.AgentState()
    agent_state.position = start
    sim.get_agent(0).set_state(agent_state)
    raw = sim.get_sensor_observations()
    grounding = ScriptedGrounding(script)
    agent = LoopedWSPAgent(network, grounding, CAMERA_HEIGHT, HFOV, MAX_DEPTH)
    position, rotation = pose(sim)
    agent.reset(position)
    collisions = moved = 0
    for _ in range(STEPS):
        if shielded:
            action = agent.act(observe(raw), position, rotation)
        else:
            action = grounding.propose(None, None)
        if action == "STOP":
            break
        before = heading_of(rotation)
        raw = sim.step(NAMES[action])
        collisions += bool(raw["collided"])
        new_position, rotation = pose(sim)
        if action == "TURN_LEFT":       # convention check: a left turn increases the heading
            assert np.sin(heading_of(rotation) - before) > 0
        moved += float(np.linalg.norm(new_position - position))
        position = new_position
    return collisions, moved


def main():
    scene, network = sys.argv[1], Path(__file__).resolve().parents[1] / "lwsp/network"
    sim = make_sim(scene)
    rng = np.random.default_rng(0)
    totals = {False: [0, 0.0], True: [0, 0.0]}
    for episode in range(int(sys.argv[2]) if len(sys.argv) > 2 else 6):
        start = sim.pathfinder.get_random_navigable_point()
        script = []
        while len(script) < STEPS:
            script += ["MOVE_FORWARD"] * int(rng.integers(4, 20))
            script += [rng.choice(["TURN_LEFT", "TURN_RIGHT"])] * int(rng.integers(1, 7))
        for shielded in (False, True):
            collisions, moved = rollout(sim, start, script[:STEPS], shielded, network)
            totals[shielded][0] += collisions
            totals[shielded][1] += moved
            print(f"episode {episode} {'LoopedWSP' if shielded else 'raw     '} "
                  f"collisions={collisions:3d} travelled={moved:5.1f} m", flush=True)
    for shielded, (collisions, moved) in totals.items():
        print(f"TOTAL {'LoopedWSP' if shielded else 'raw'}: collisions={collisions} travelled={moved:.1f} m")


if __name__ == "__main__":
    main()
