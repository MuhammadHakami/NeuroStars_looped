"""Per-step agent: frozen grounding command + perception -> tokens -> looped policy -> action."""
import math

import numpy as np
import torch

from .layout import (CMD_LEFT, CMD_PLAN, CMD_RIGHT, CMD_ROUTE, CMD_STOP, HEADINGS,
                     TILT_DOWN, TILT_GOING_DOWN, TILT_GOING_UP, TILT_LEVEL, TILT_RAD)
from .perception import (OccupancyMemory, carrot_sources, detour_points, heading_bin, heading_of,
                         point_sources)
from .runner import LoopedTransformer
from .tokenizer import tokenize

COMMAND_OF = {"STOP": CMD_STOP, "MOVE_FORWARD": CMD_PLAN, "TURN_LEFT": CMD_LEFT,
              "TURN_RIGHT": CMD_RIGHT}
MAX_STEPS = 500
LOOK_RESERVE = 8               # no new downward look this close to the action limit
SHORT_STEP_M = 0.20            # a 0.25 m forward step shorter than this was obstructed
ROUTE_STEPS = 60               # longest detour toward one rejoin point
ROUTE_STALL = 26               # turns without a forward step: no route exists
REJOINED_M = 0.25              # the detour is over this close to a rejoin point
DETOUR_TURNS = 24              # one full rotation: the longest a blocked advance stays latched
NEXT_TILT = {("LOOK_DOWN", TILT_LEVEL): TILT_GOING_DOWN, ("LOOK_DOWN", TILT_GOING_DOWN): TILT_DOWN,
             ("LOOK_UP", TILT_DOWN): TILT_GOING_UP, ("LOOK_UP", TILT_GOING_UP): TILT_LEVEL}
PITCH_STEPS = {TILT_LEVEL: 0, TILT_GOING_DOWN: 1, TILT_DOWN: 2, TILT_GOING_UP: 1}


class LoopedWSPAgent:
    """Stateless weights, per-episode memory. `grounding(observation, last_action)` returns the
    frozen instruction-follower's proposed action name.

    Sub-goal latch: when the grounding asks to advance and the policy has to turn away from an
    obstacle, the "advance" sub-goal and the chosen turn side stay latched until the policy
    finds a free corridor and steps forward (or a full rotation finds none).

    Detour: if the free floor beyond the obstacle is visible, its world position becomes the
    sub-goal instead: the policy routes to it (ROUTE command) without consulting the grounding,
    then turns back to the interrupted heading. The latch is the fallback when it fails.

    Active scan: the policy may pitch the camera down to inspect floor it has never seen. The
    grounding model is not shown the pitched frames; its proposal is held until the camera is
    level again."""

    def __init__(self, network_dir, grounding, camera_height, hfov_deg, max_depth,
                 passthrough=False, active_scan=True, detour=False):
        self.use_detour = detour
        self.passthrough = passthrough          # baseline mode: execute proposals unchanged
        self.active_scan = active_scan
        self.policy = LoopedTransformer(network_dir, dtype=torch.float32)
        self.grounding = grounding
        self.sensor = (camera_height, hfov_deg, max_depth)
        self.reset_state()

    def reset_state(self):
        self.memory = None
        self.last_move = None                   # last non-look action, as the grounding sees it
        self.last_pose = None
        self.steps = 0
        self.proposals = []
        self.latch_turns = 0
        self.latch_side = None
        self.tilt = TILT_LEVEL
        self.held = None
        self.route = None                       # active detour: points, heading, steps, stall
        self.route_failed = False               # no second detour until a forward step
        self.realign = None                     # heading to restore after a detour

    def reset(self, position):
        self.reset_state()
        self.memory = OccupancyMemory(position, *self.sensor)
        self.grounding.reset()

    def _latched(self, action):
        """Apply the sub-goal latch to the policy's answer for an "advance" command."""
        if action == "MOVE_FORWARD":
            self.latch_turns, self.latch_side = 0, None
            return action
        if self.latch_turns == 0:
            self.latch_turns, self.latch_side = DETOUR_TURNS, action
            return action
        self.latch_turns -= 1
        side = self.latch_side
        if self.latch_turns == 0:
            self.latch_side = None
        return side

    def _emit(self, position, heading, command, points=None):
        blocked, unseen = self.memory.window(position)
        allow_scan = self.active_scan and self.steps < MAX_STEPS - LOOK_RESERVE
        source = (carrot_sources(blocked, heading) if points is None
                  else point_sources(points, position))
        tokens = tokenize(blocked, source, heading_bin(heading), command,
                          final=False, unseen=unseen if allow_scan else None, tilt=self.tilt)
        action = self.policy.emit(tokens)[0]
        if not action:
            raise RuntimeError("policy emitted no action")
        return action

    def _finish(self, action, proposal):
        if action == "MOVE_FORWARD":
            self.route_failed = False
        if action in ("LOOK_DOWN", "LOOK_UP"):
            self.tilt = NEXT_TILT[(action, self.tilt)]
            self.held = proposal
        else:
            self.held = None
            self.last_move = action
        self.steps += 1
        return action

    def _start_route(self, position, heading):
        """Begin a detour around a blocked advance if floor beyond the obstacle is visible."""
        if not self.use_detour or self.route_failed or self.latch_turns > 0:
            return False
        blocked, _ = self.memory.window(position)
        points = detour_points(blocked, position, heading)
        if not len(points):
            return False
        self.route = {"points": points, "heading": heading, "steps": 0, "stall": 0}
        return True

    def _route_step(self, position, heading):
        """One ROUTE action, or None when the detour has ended (then maybe realigning)."""
        route = self.route
        here = np.array([position[0], position[2]])
        gap = np.linalg.norm(route["points"] - here, axis=1).min()
        if gap <= REJOINED_M:
            self.route, self.realign = None, route["heading"]
            return None
        if route["steps"] >= ROUTE_STEPS or route["stall"] >= ROUTE_STALL:
            self.route, self.realign, self.route_failed = None, route["heading"], True
            return None
        action = self._emit(position, heading, CMD_ROUTE, route["points"])
        stall = 0 if action == "MOVE_FORWARD" else route["stall"] + action.startswith("TURN")
        self.route = {**route, "steps": route["steps"] + 1, "stall": stall}
        return action

    def _realign_step(self, position, heading):
        difference = (heading_bin(self.realign) - heading_bin(heading)) % HEADINGS
        if difference == 0:
            self.realign = None
            return None
        return self._emit(position, heading, CMD_LEFT if difference <= HEADINGS // 2 else CMD_RIGHT)

    def _detour_action(self, position, heading):
        if self.route is not None:
            action = self._route_step(position, heading)
            if action is not None:
                return action
        return self._realign_step(position, heading) if self.realign is not None else None

    def act(self, observation, position, rotation):
        if self.steps >= MAX_STEPS - 1:
            return "STOP"
        heading = heading_of(rotation)
        if self.tilt != TILT_LEVEL:             # mid-scan: map the pitched view, keep scanning
            self.memory.integrate(observation["depth"], position, heading,
                                  PITCH_STEPS[self.tilt] * TILT_RAD)
            if self.tilt == TILT_DOWN:
                self.memory.mark_inspected(position, heading)
            return self._finish(self._emit(position, heading, CMD_PLAN), self.held)
        if self.last_move == "MOVE_FORWARD" and self.held is None:
            before, before_heading = self.last_pose
            moved = math.hypot(position[0] - before[0], position[2] - before[2])
            if moved < SHORT_STEP_M:
                self.memory.mark_bump(before, before_heading)
        self.last_pose = (tuple(float(c) for c in position), heading)
        self.memory.integrate(observation["depth"], position, heading)
        action = self._detour_action(position, heading)
        if action is not None:
            return self._finish(action, "MOVE_FORWARD")
        if self.held is not None:
            proposal = self.held
        else:
            proposal = self.grounding.propose(observation, self.last_move)
            self.proposals.append(proposal)
        if self.passthrough:
            return self._finish(proposal, proposal)
        advancing = proposal == "MOVE_FORWARD" or (self.latch_turns > 0 and proposal != "STOP")
        action = self._emit(position, heading, CMD_PLAN if advancing else COMMAND_OF[proposal])
        if action in ("LOOK_DOWN", "LOOK_UP"):
            return self._finish(action, proposal)
        if advancing and action != "MOVE_FORWARD" and self._start_route(position, heading):
            return self._finish(self._detour_action(position, heading), proposal)
        if advancing:
            action = self._latched(action)
        else:
            self.latch_turns, self.latch_side = 0, None
        return self._finish(action, proposal)
