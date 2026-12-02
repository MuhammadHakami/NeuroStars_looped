"""The panoramic agent must scan, follow a plan exactly, route around obstacles and stop."""
import math
from pathlib import Path

import numpy as np
import pytest

from lwsp.pano_agent import PanoAgent, executed_prefix, history_indices

NETWORK = Path(__file__).resolve().parents[1] / "lwsp" / "network"
TURN = math.radians(15)


class World:
    """Flat endless floor with an optional wall panel; poses follow habitat conventions."""

    def __init__(self, wall=None):
        self.x, self.z, self.heading, self.pitch = 0.0, 0.0, 0.0, 0
        self.wall, self.hits = wall, 0         # (x, lowest y, highest y) with y = -z

    def step(self, action):
        if action == "MOVE_FORWARD":
            x = self.x + 0.25 * math.cos(self.heading)
            z = self.z - 0.25 * math.sin(self.heading)
            if self.wall and min(self.x, x) - 0.1 < self.wall[0] < max(self.x, x) + 0.1 \
                    and self.wall[1] - 0.1 < -z < self.wall[2] + 0.1:
                self.hits += 1
            else:
                self.x, self.z = x, z
        elif action == "TURN_LEFT":
            self.heading += TURN
        elif action == "TURN_RIGHT":
            self.heading -= TURN
        elif action in ("LOOK_DOWN", "LOOK_UP"):
            self.pitch += 1 if action == "LOOK_DOWN" else -1

    def observe(self):
        rows = (np.arange(256) + 0.5) / 256 * 2 - 1
        angle = math.sin(self.pitch * math.pi / 6) + rows * math.cos(self.pitch * math.pi / 6)
        depth = np.where(angle > 1e-6, 1.25 / np.maximum(angle, 1e-9), 10.0)
        depth = np.repeat(np.minimum(depth, 10.0)[:, None], 256, axis=1)
        if self.wall and self.pitch == 0:
            self._draw_wall(depth, rows)
        depth = depth / 10.0
        shade = int(round(math.degrees(self.heading) / 15)) % 24 * 10
        return {"rgb": np.full((224, 224, 3), shade, np.uint8), "depth": depth,
                "instruction": {"text": "go"}}

    def _draw_wall(self, depth, slope):
        """Ray-cast the vertical panel at x = wall[0] into a level depth image."""
        for column, side in enumerate(slope):
            ray = self.heading - math.atan(side)
            if abs(math.cos(ray)) < 1e-3:
                continue
            length = (self.wall[0] - self.x) / math.cos(ray)
            if length <= 0 or not self.wall[1] <= -self.z + length * math.sin(ray) <= self.wall[2]:
                continue
            z = length * math.cos(math.atan(side))
            hit = (1.25 - slope * z > 0.0) & (1.25 - slope * z < 1.8)
            depth[hit, column] = np.minimum(depth[hit, column], z)

    def rotation(self):                         # quaternion whose heading_of is self.heading
        yaw = self.heading - math.pi / 2
        return (0.0, math.sin(yaw / 2), 0.0, math.cos(yaw / 2))


class Script:
    def __init__(self, plans):
        self.plans, self.seen = list(plans), []

    def predict(self, instruction, panoramas):
        self.seen.append(panoramas)
        actions = self.plans.pop(0)
        return actions, [0.0] * len(actions)


def run(plans, limit=200, rings="level", wall=None):
    world, navigator = World(wall), Script(plans)
    agent = PanoAgent(NETWORK, navigator, 1.25, 90, 10.0, active_scan=False, rings=rings)
    agent.reset((0.0, 0.0, 0.0))
    trace = []
    while len(trace) < limit:
        action = agent.act(world.observe(), (world.x, 0.0, world.z), world.rotation())
        trace.append(action)
        if action == "STOP":
            break
        world.step(action)
    return world, navigator, trace


def test_the_released_confidence_rule_sets_the_horizon():
    plan = ["TURN_LEFT"] * 3 + ["MOVE_FORWARD"] * 15
    assert len(executed_prefix(plan, [0.0] * 18)) == 8
    assert len(executed_prefix(plan, [1.0] * 18)) == 4
    assert len(executed_prefix(plan, [0.2] * 18)) == 6
    assert executed_prefix(["MOVE_FORWARD"] * 9 + ["STOP"], [3.0] * 10)[-1] == "STOP"


def test_a_wall_across_the_plan_is_routed_around_without_bumping():
    world, _, trace = run([["MOVE_FORWARD"] * 8, ["STOP"]], wall=(0.9, -0.45, 0.45))
    assert world.x > 1.5 and world.hits == 0 and trace[-1] == "STOP"


def test_plan_is_followed_exactly_then_stops():
    world, navigator, trace = run([["TURN_LEFT"] * 2 + ["MOVE_FORWARD"] * 4, ["STOP"]])
    assert trace[:18] == ["TURN_LEFT"] * 18 and trace[-1] == "STOP"
    assert (world.x, -world.z) == pytest.approx((math.cos(2 * TURN), math.sin(2 * TURN)), abs=0.05)
    assert trace.count("MOVE_FORWARD") == 4


def test_turn_only_plans_cost_no_extra_scan():
    _, navigator, trace = run([["TURN_RIGHT"] * 4, ["TURN_RIGHT"] * 2, ["MOVE_FORWARD", "STOP"]])
    assert len(navigator.seen) == 3 and trace.count("TURN_LEFT") <= 18 + 12
    assert trace.count("MOVE_FORWARD") == 1


def test_the_panorama_is_centred_on_the_planned_facing_direction():
    _, navigator, _ = run([["TURN_RIGHT"] * 4, ["STOP"]])
    first, second = navigator.seen[0][-1], navigator.seen[1][-1]
    assert np.array_equal(np.roll(first, -4 * 40, axis=1), second)


def test_full_rings_end_level():
    world, _, trace = run([["MOVE_FORWARD", "STOP"]], rings="full")
    assert world.pitch == 0 and trace.count("LOOK_DOWN") == trace.count("LOOK_UP") == 2


def test_no_second_rotation_where_everything_was_seen():
    _, navigator, trace = run([["MOVE_FORWARD"] * 6, ["MOVE_FORWARD"] * 6, ["STOP"]])
    assert len(navigator.seen) == 3 and trace.count("TURN_LEFT") <= 18 + 6 + 2


def test_a_refused_plan_moves_elsewhere_without_bumping():
    box = (0.2, -5.0, 5.0)                      # the map sees a wall the plan insists on
    world, _, trace = run([["MOVE_FORWARD"] * 2] * 4 + [["STOP"]], wall=box, limit=160)
    assert world.hits == 0 and "MOVE_FORWARD" in trace and trace[-1] == "STOP"


def test_history_is_a_uniform_sample_of_the_last_hundred_steps():
    assert history_indices([0], 6) == [0]
    picks = history_indices(list(range(0, 150, 6)), 150)
    assert len(picks) <= 10 and min(picks) * 6 >= 48 and picks == sorted(picks)
