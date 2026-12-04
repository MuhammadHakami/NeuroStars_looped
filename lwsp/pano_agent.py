"""Panoramic LoopedWSP agent: rotate -> panorama -> frozen navigator's plan -> looped policy.

The agent rotates the single forward camera to see its surroundings, keeps every RGB-D point and
re-renders the panorama at later positions; it rotates again only when too much is unseen. The
frozen navigator (PanoVLN) turns panorama + instruction into a short action plan. The weight-space-programmed
looped policy executes it on the perceived height map and, when a planned step is not clear,
routes around the obstacle to the plan's remaining waypoints. Every action is emitted by the policy.
"""
import math

import numpy as np
import torch

from .heightmap import STEP_CLEAR_M, HeightMemory
from .layout import (CENTER, CMD_LEFT, CMD_PLAN, CMD_RIGHT, CMD_ROUTE, CMD_STOP, GRID,
                     HEADINGS, TILT_DOWN, TILT_GOING_DOWN, TILT_LEVEL, TILT_RAD)
from .agent import MAX_STEPS, NEXT_TILT, PITCH_STEPS, SHORT_STEP_M
from .panorama import Stitcher, recentre
from .perception import carrot_sources, heading_bin, heading_of
from .routes import cell_of, closest_reachable, connected_floor, free_point_along
from .runner import LoopedTransformer
from .tokenizer import tokenize
from .viewcloud import ViewCloud, unseen_share

TURN_RAD = 2.0 * math.pi / HEADINGS
RING = 18                      # 18 x 15 deg + the 90 deg field of view = 360 deg
SCANS = {                      # camera motion of one panorama, level first
    "level": ["L"] * RING,
    "down": ["L"] * RING + ["d"] + ["R"] * RING + ["u"],
    "full": ["L"] * RING + ["d"] + ["R"] * RING + ["u", "u"] + ["L"] * RING + ["d"],
}
PITCH_OF = {"d": 1, "u": -1}
REACHED_M = 0.20               # a detour ends this close to the plan's last waypoint
ROUTE_STEPS = 40               # longest detour for one plan
ROUTE_STALL = 13               # the farthest heading is 12 turns away: no way through
BLIND_CELLS = 13               # the level camera sees the floor only beyond its 1.25 m height
CLEARANCES = (0.15, 0.11)      # permissive maps tried when the careful one has no way through
TIGHT_M = 0.14                 # a planned step this clear is taken when no detour replaces it
ON_TARGET_M = 0.30             # a detour ending this close to the waypoint replaces the plan
HORIZON = (4, 8)               # actions executed before the next decision
BUDGET = 1.2                   # the released policy's cumulative -log probability budget
STOP_COMMIT = 10               # a STOP predicted this soon is executed
LOOK_RESERVE = 8               # no new downward look this close to the action limit
STEP_RESERVE = 10              # actions kept for moving after the last panorama
MEMORY_FRAMES, MEMORY_IMAGES = 100, 10       # the navigator's own history window
UNSEEN_LIMIT = 0.08            # rotate when this much more of the panorama band is unseen
RESCAN_M = 0.75                # than right after the last rotation, at least this far from it
NUDGES = 3                     # refused plans in a row before squeezing through
SQUEEZE_M = 0.12               # the smallest gap the 0.10 m agent may try
VETOES = 2                     # detour steps refused for being tighter than SQUEEZE_M
STUCK_M = 0.20                 # closer than this to the last decision's place: not moved
STUCK_LIMIT = 2                # decisions at one place before escaping without asking again
ROUTE_CLEAR_M = 0.12           # side clearance a detour or squeeze step needs (plan steps: 0.20)
PHOTO_M, PHOTO_GAP, PHOTO_FRAMES = 0.05, 6, 40   # same place, views at most 90 deg apart
MEMORY_SIZE = (448, 224)       # the navigator shrinks history panoramas to this size
SPIN_LIMIT = 6                 # pure-turn plans in a row before the first step is forced



def keep_inputs(folder, index, images):
    """Save one decision's panoramas (oldest first, current last) as JPEG bytes."""
    import io
    from PIL import Image
    folder.mkdir(parents=True, exist_ok=True)
    packed = []
    for image in images:
        buffer = io.BytesIO()
        Image.fromarray(np.asarray(image)).save(buffer, "JPEG", quality=90)
        packed.append(np.frombuffer(buffer.getvalue(), np.uint8))
    np.savez(folder / f"{index:03d}.npz", *packed)


HEAD_FORWARD = 4               # forward steps after a heading chosen by the view head (then ask again)
HEAD_COLUMNS = np.array([-(c - 14.5) * 12.0 for c in range(30)])   # degrees left of facing


def opening_turn(actions):
    """Net turn (degrees, left positive) before the plan's first forward step or stop."""
    turn = 0
    for action in actions:
        if action == "TURN_LEFT":
            turn += 15
        elif action == "TURN_RIGHT":
            turn -= 15
        else:
            break
    return turn


class ViewHead:
    """Decision head on the navigator's sensory states: a score per heading column (shared
    weights, a bias per column, a pull towards the navigator's own choice) and a stop score on
    the last prompt state. Weights come from scripts/fit_view_head.py (training split only)."""

    def __init__(self, path):
        z = np.load(path)
        self.__dict__.update({k: np.squeeze(z[k]).astype(np.float32) for k in z.files})

    def __call__(self, columns, last, actions):
        view = (np.asarray(columns, np.float32) - self.mu) / self.sd
        state = (np.asarray(last, np.float32) - self.mu_s) / self.sd_s
        cols = np.maximum(view @ self.W1 + self.b1, 0.0) if hasattr(self, "W1") else view   # projection head
        pull = np.exp(-0.5 * (((HEAD_COLUMNS - opening_turn(actions)) + 180) % 360 - 180) ** 2 / 400.0)
        score = cols @ self.w + self.b + self.a * pull
        if hasattr(self, "U"):                  # view x prompt-state term
            score = score + (view @ np.atleast_2d(self.U.T).T) @ np.atleast_1d(state @ np.atleast_2d(self.V.T).T)
        prob = np.exp(score - score.max())
        prob /= prob.sum()
        stop = float(state @ self.v + self.c)
        return HEAD_COLUMNS[int(prob.argmax())], float(prob.max()), stop

    def prefix(self, columns, last, actions, mode, executed=()):
        """The executed prefix the head chooses, or None to keep the navigator's. As an arbiter
        it only redirects movement: a plan that stops (even beyond the executed part) means the
        navigator believes the goal is near, which the head was never trained to judge, so the
        navigator's plan is kept."""
        heading, confidence, stop = self(columns, last, actions)
        if mode == "control":
            if stop > 0:
                return ["STOP"]
        elif mode == "steer":                   # the head steers; the navigator keeps its stop decision
            if "STOP" in executed or "STOP" in actions:
                return None
        elif ("STOP" in executed or "STOP" in actions or confidence < self.threshold
              or abs((heading - opening_turn(actions) + 180) % 360 - 180) <= 45):
            return None
        turns = int(round(heading / 15.0))
        return ["TURN_LEFT" if turns > 0 else "TURN_RIGHT"] * abs(turns) + ["MOVE_FORWARD"] * HEAD_FORWARD


def history_indices(steps, newest):
    """Stored panoramas closest to the navigator's uniform sample of its last 100 steps."""
    first = max(0, newest - MEMORY_FRAMES + 1)
    count = min(MEMORY_IMAGES + 1, newest - first + 1)
    wanted = ([newest] if count == 1 else
              [first + slot * (newest - first) // (count - 1) for slot in range(count)])
    picks = {min(range(len(steps)), key=lambda k: (abs(steps[k] - w), k)) for w in wanted[:-1]}
    return sorted(picks)


def executed_prefix(actions, costs):
    """The released confidence rule: through a STOP that is near, else 4 to 8 actions while the
    accumulated -log probability stays within the budget."""
    if "STOP" in actions[:STOP_COMMIT]:
        return actions[:actions.index("STOP") + 1]
    horizon, total = HORIZON[0], 0.0
    for position, cost in enumerate(costs[:HORIZON[1]], start=1):
        total += cost
        if total > BUDGET:
            break
        horizon = max(horizon, position)
    return actions[:horizon]


class PanoAgent:
    """`navigator.predict(instruction, panoramas)` -> (action names, -log probabilities)."""

    def __init__(self, network_dir, navigator, camera_height, hfov_deg, max_depth,
                 active_scan=True, rings="level", unseen_limit=UNSEEN_LIMIT, rewrites=None):
        self.policy = LoopedTransformer(network_dir, dtype=torch.float32)
        self.navigator = navigator
        self.sensor = (camera_height, hfov_deg, max_depth)
        self.stitcher = Stitcher(hfov_deg)
        self.small_stitcher = Stitcher(hfov_deg, *MEMORY_SIZE)
        self.explain = False                    # development: record navigator numbers
        self.photo_ring = False                 # experiment: show scan photographs, not points
        self.decision_history = False           # experiment: no re-rendered views in memory
        self.view_head = None                   # ViewHead, if the head steers
        self.start_head = None                  # ViewHead for the first decision only (no history yet)
        self.head_mode = "arbiter"              # "control": the head decides every decision
        self.active_scan = active_scan
        self.direct = False                     # ablation: execute the navigator's plan without the map
        self.route_trace = None                 # diagnostic: a list collects (step, tokens) of ROUTE calls
        self.map_trace = None                   # diagnostic: (step, facing, careful blocked map) at decisions
        self.script = SCANS[rings]
        self.unseen_limit = unseen_limit
        self.rewrites = rewrites                # {given text: text shown to the navigator}
        self.fixed_cache = {}
        self.reset_state()

    def reset_state(self):
        self.memory = None
        self.cloud = None
        self.scans = 0
        self.nudges = 0
        self.modes = []                         # why each action was taken (diagnosis)
        self.mode = ""
        self.instruction = None
        self.steps = 0
        self.tilt = TILT_LEVEL
        self.scan_step = None                   # position in the rotation script, if rotating
        self.pitch = 0                          # 30-degree steps down during a scan
        self.facing = None                      # heading the navigator believes it has
        self.plan = []                          # [(heading, x, z, nav step after it)] still to do
        self.stop_after = False
        self.route = None
        self.squeeze = None                     # heading of a last-resort step, if any
        self.asked = None                       # (place of the last decisions, how many)
        self.tried = set()                      # squeeze headings already tried there
        self.scan_place = None                  # where the last rotation ended
        self.scan_floor = 0.0                   # share still unseen right after it
        self.last_action = None
        self.last_pose = None
        self.nav_steps = 0                      # actions as the navigator counts them
        self.panoramas = []                     # [(nav step, image)]
        self.pending_step = None                # nav step reached by the last forward action
        self.log = []                           # (nav step, executed prefix) per decision
        self.decisions = []                     # navigator numbers per decision (explain)
        self.gaps = []                          # clearance of each forward step (explain)
        self.input_dir = getattr(self, "input_dir", None)
        self.recent = []                        # last level frames: (rgb, heading bin, place)
        self.proposals = []

    def reset(self, position):
        self.reset_state()
        self.memory = HeightMemory(position, *self.sensor)
        self.cloud = ViewCloud(*self.sensor)

    # -- policy calls ---------------------------------------------------------------------
    def _fixed(self, command, heading, tilt=TILT_LEVEL):
        """The policy's answer to a command that does not depend on the map (computed once)."""
        key = (command, heading_bin(heading), tilt)
        if key not in self.fixed_cache:
            empty = np.zeros((GRID, GRID), dtype=bool)
            self.fixed_cache[key] = self.policy.emit(
                tokenize(empty, empty, key[1], command, final=False, tilt=tilt))[0]
        return self.fixed_cache[key]

    def _advance(self, position, heading, gap=0.0):
        """The policy's answer to "step forward": free map except an obstructed corridor."""
        blocked = np.zeros((GRID, GRID), dtype=bool)
        if gap and not self.memory.step_clear(position, heading, gap):
            for k in (1, 2, 3):
                blocked[CENTER + int(round(k * math.cos(heading))),
                        CENTER + int(round(k * math.sin(heading)))] = True
        tokens = tokenize(blocked, carrot_sources(blocked, heading), heading_bin(heading),
                          CMD_PLAN, final=False, unseen=self._look_map(position), tilt=self.tilt)
        return self.policy.emit(tokens)[0]

    def _look_map(self, position):
        """Floor cells that must be inspected before being entered (None: no actions left)."""
        if not self.active_scan or self.steps >= MAX_STEPS - LOOK_RESERVE:
            return None
        return self.memory.window(position)[1]

    def _maps(self, position):
        return self.memory.windows(position, BLIND_CELLS, CLEARANCES)

    def _start_route(self, position, target, kind):
        """Route toward the reachable point closest to the target; False when there is none."""
        found = closest_reachable(self._maps(position), position, target)
        if found is None:
            return False
        self.route = {"goal": found[0], "map": found[1], "kind": kind, "target": target,
                      "steps": 0, "stall": 0, "moved": False}
        return True

    def _route_action(self, position, heading):
        """The policy's ROUTE step toward the detour's goal, or None when it is cut off."""
        floor, connected = connected_floor(self._maps(position)[self.route["map"]])
        u, v = cell_of(position, self.route["goal"])
        if not (0 < u < GRID - 1 and 0 < v < GRID - 1) or not connected[u, v] or (u, v) == (CENTER, CENTER):
            return None
        source = np.zeros((GRID, GRID), dtype=bool)
        source[u, v] = True
        unseen = self._look_map(position)
        for _ in range(VETOES + 1):
            tokens = tokenize(floor, source, heading_bin(heading), CMD_ROUTE,
                              final=False, unseen=unseen, tilt=self.tilt)
            if self.route_trace is not None:
                self.route_trace.append((self.steps, tokens.astype(np.uint8)))
            action = self.policy.emit(tokens)[0]
            if action != "MOVE_FORWARD" or self.memory.step_clear(position, heading, ROUTE_CLEAR_M):
                return action
            for k in (1, 2, 3):                 # the step itself is too tight: close that way
                floor[CENTER + int(round(k * math.cos(heading))),
                      CENTER + int(round(k * math.sin(heading)))] = True
        return None

    # -- navigator ------------------------------------------------------------------------
    def _panorama(self, position, heading, rgb, centre, small=False):
        """Re-rendered surroundings centred on a direction, with the live view pasted in."""
        stitcher = self.small_stitcher if small else self.stitcher
        image, seen = self.cloud.render(position, centre, *stitcher.shape[::-1])
        if self.pitch == 0 and self.tilt == TILT_LEVEL:
            yaw = (heading_bin(heading) - heading_bin(centre)) * TURN_RAD
            fresh = recentre(stitcher([(np.asarray(rgb), 0.0, 0.0)]), -yaw)
            mask = recentre(stitcher.covered([(0.0, 0.0)], rgb.shape[0]), -yaw)
            image, seen = np.where(mask[..., None], fresh, image), seen | mask
        if not small and self.photo_ring:
            image, seen = self._photographed(position, centre, image, seen)
        return image, seen

    def _photographed(self, position, centre, image, seen):
        """Paste the camera frames taken while rotating at this very place over the re-rendered
        points: where the agent has just looked, the navigator gets the photograph itself."""
        here = {}
        for rgb, facing, place in self.recent:
            if math.hypot(place[0] - position[0], place[2] - position[2]) < PHOTO_M:
                here[(facing - heading_bin(centre)) % HEADINGS] = rgb
        offsets = sorted(here)
        if not offsets:
            return image, seen
        gaps = [(b - a) % HEADINGS for a, b in zip(offsets, offsets[1:] + offsets[:1])]
        if len(offsets) > 1 and max(gaps) > PHOTO_GAP:
            return image, seen
        if len(offsets) == 1:
            return image, seen
        views = [(here[k], k * TURN_RAD, 0.0) for k in offsets]
        mask = self.stitcher.covered([(yaw, 0.0) for _, yaw, _ in views], views[0][0].shape[0])
        return np.where(mask[..., None], self.stitcher(views), image), seen | mask

    def _decide(self, position, heading, rgb):
        """Ask the navigator until its plan contains a forward step or a stop. Plans that only
        turn cost no action: the same panorama is recentred on the new facing direction."""
        image, _ = self._panorama(position, heading, rgb, self.facing)
        self.plan, self.stop_after = [], False
        if self.map_trace is not None:
            self.map_trace.append((self.steps, float(self.facing), self._maps(position)[0].copy()))
        for _ in range(SPIN_LIMIT):
            chosen = ([self.panoramas[k][1] for k in
                       history_indices([s for s, _ in self.panoramas], self.nav_steps)]
                      if self.panoramas else [])
            head = None
            if self.explain or self.view_head is not None:
                actions, costs, extra = self.navigator.predict(self.instruction, chosen + [image], "columns")
                prefix = executed_prefix(actions, costs)
                if self.view_head is not None:
                    judge = self.start_head if (self.start_head is not None and not self.log) else self.view_head
                    head = judge.prefix(extra["columns"], extra["last"], actions, self.head_mode, prefix)
                    prefix = head or prefix
            else:
                actions, costs = self.navigator.predict(self.instruction, chosen + [image])
                prefix = executed_prefix(actions, costs)
            if self.explain:                    # development: keep the navigator's numbers
                self.decisions.append({"step": self.steps, "nav_step": self.nav_steps,
                                       "actions": actions, **extra, "head": head,
                                       "position": [round(float(v), 3) for v in position],
                                       "facing": round(float(self.facing), 4)})
                if self.input_dir is not None:  # development: the exact images the navigator saw
                    keep_inputs(self.input_dir, len(self.decisions) - 1, chosen + [image])
            self.log.append((self.nav_steps, self.steps, prefix))
            before = self.facing
            self._remember_turns(image, prefix)
            self._queue(position, prefix)
            self.nav_steps += len(prefix)
            if self.plan or self.stop_after:
                return
            image = recentre(image, self.facing - before)
        self._queue(position, ["MOVE_FORWARD"])

    def _remember_turns(self, image, prefix):
        """The views during the opening turn are exactly the same panorama, recentred."""
        self.panoramas.append((self.nav_steps, image))
        turned = 0
        for count, action in enumerate(prefix, start=1):
            if not action.startswith("TURN"):
                break
            turned += 1 if action == "TURN_LEFT" else -1
            self.panoramas.append((self.nav_steps + count, recentre(image, turned * TURN_RAD)))

    def _remember_step(self, position, heading, rgb):
        """History view after a forward step."""
        if self.pending_step is not None and self.decision_history:
            self.pending_step = None             # experiment: remember decision views only
        if self.pending_step is not None:
            self.panoramas.append((self.pending_step,
                                   self._panorama(position, heading, rgb, heading, True)[0]))
            self.pending_step = None

    def _queue(self, position, prefix):
        x, z, heading = float(position[0]), float(position[2]), self.facing
        for count, action in enumerate(prefix, start=1):
            if action == "TURN_LEFT":
                heading += TURN_RAD
            elif action == "TURN_RIGHT":
                heading -= TURN_RAD
            elif action == "MOVE_FORWARD":
                x += 0.25 * math.cos(heading)
                z -= 0.25 * math.sin(heading)
                self.plan.append((heading, x, z, self.nav_steps + count))
            else:
                self.stop_after = True
                break
        self.facing = heading

    # -- execution ------------------------------------------------------------------------
    def _finish(self, action):
        if not action:
            raise RuntimeError("policy emitted no action")
        self.modes.append(self.mode)
        if self.explain:                        # development: map clearance of every forward step
            gap = (self.memory.step_gaps(self.last_pose[0], [self.last_pose[1]])[0]
                   if action == "MOVE_FORWARD" and self.last_pose else -1.0)
            self.gaps.append(round(min(float(gap), 9.0), 3))
        if action in ("LOOK_DOWN", "LOOK_UP") and self.scan_step is None:
            self.tilt = NEXT_TILT[(action, self.tilt)]
        self.last_action = action
        self.steps += 1
        return action

    def _align(self, heading, target):
        difference = (heading_bin(target) - heading_bin(heading)) % HEADINGS
        if difference == 0:
            return None
        return self._fixed(CMD_LEFT if difference <= HEADINGS // 2 else CMD_RIGHT, heading)

    def _must_rotate(self, position, heading, rgb):
        if self.scans == 0:
            return True
        if self.steps + len(self.script) + STEP_RESERVE >= MAX_STEPS:
            return False
        moved = math.hypot(position[0] - self.scan_place[0], position[2] - self.scan_place[2])
        if moved < RESCAN_M:
            return False
        unseen = unseen_share(self._panorama(position, heading, rgb, heading, True)[1])
        return unseen > self.scan_floor + self.unseen_limit

    def _scan(self, heading):
        """One camera motion, or None once the rotation is complete."""
        self.mode = "scan"
        if self.scan_step == len(self.script):
            self.scan_step = None
            return None
        move = self.script[self.scan_step]
        self.scan_step += 1
        if move in PITCH_OF:
            self.pitch += PITCH_OF[move]
            return self._fixed(CMD_PLAN, heading, TILT_GOING_DOWN if move == "d" else TILT_DOWN)
        return self._fixed(CMD_LEFT if move == "L" else CMD_RIGHT, heading)

    def _drive(self, position, heading):
        """Next action of the queued plan, or None when it is done or cannot continue."""
        if self.direct:                         # ablation: no clearance test, no route search
            return self._planned_step(position, heading, self.plan[0][0], 0.0) if self.plan else None
        if self.squeeze is not None:
            self.mode = "squeeze"
            action = self._align(heading, self.squeeze)
            if action is None:
                self.squeeze, self.nudges = None, 0
                if not self.memory.step_clear(position, heading, ROUTE_CLEAR_M):
                    return self._fixed(CMD_LEFT, heading)       # too tight to step: look elsewhere
                action = self._advance(position, heading)
            return action
        if self.route is None and self.plan:
            target = self.plan[0][0]
            gap = float(self.memory.step_gaps(position, [target])[0])
            last = np.array(self.plan[-1][1:3])
            if gap >= STEP_CLEAR_M:
                return self._planned_step(position, heading, target, STEP_CLEAR_M)
            if not self._start_route(position, last, "route"):
                if gap >= TIGHT_M:
                    return self._planned_step(position, heading, target, TIGHT_M)
                return self._refused(position, heading)
            if gap >= TIGHT_M and np.linalg.norm(self.route["goal"] - last) > ON_TARGET_M:
                self.route = None
                return self._planned_step(position, heading, target, TIGHT_M)
        return self._detour(position, heading) if self.route is not None else None

    def _planned_step(self, position, heading, target, gap):
        self.mode = "align"
        action = self._align(heading, target)
        if action is not None:
            return action
        self.mode = "plan" if gap == STEP_CLEAR_M else "tight"
        action = self._advance(position, heading, gap)
        if action == "MOVE_FORWARD":
            self.pending_step = self.plan[0][3]
            self.plan, self.nudges = self.plan[1:], 0
        return action

    def _refused(self, position, heading):
        """The plan cannot be executed: go to a free point in the wanted direction instead."""
        self.plan, self.route = [], None
        point = (free_point_along(self._maps(position), position, self.facing)
                 if self.nudges < NUDGES else None)
        if point is None:
            return None
        self.nudges, self.stop_after = self.nudges + 1, False
        self.route = {"goal": point[0], "map": point[1], "kind": "nudge", "target": point[0],
                      "steps": 0, "stall": 0, "moved": False}
        return self._detour(position, heading)

    def _detour(self, position, heading):
        """Next ROUTE action toward the detour's goal, or None when it is over."""
        route = self.route
        self.mode = route["kind"]
        here = np.array([position[0], position[2]])
        action = None
        if (np.linalg.norm(route["goal"] - here) > REACHED_M and route["steps"] < ROUTE_STEPS
                and route["stall"] < ROUTE_STALL):
            action = self._route_action(position, heading)
        if action is None or action == "STOP":
            if route["kind"] == "route" and not route["moved"]:
                return self._refused(position, heading)
            self.route, self.plan = None, []
            return None
        forward = action == "MOVE_FORWARD"
        if forward and self.plan:
            self.pending_step = self.plan[0][3]
        stall = 0 if forward else route["stall"] + action.startswith("TURN")
        self.route = {**route, "steps": route["steps"] + 1, "stall": stall,
                      "moved": route["moved"] or forward}
        return action

    def act(self, observation, position, rotation):
        if self.steps >= MAX_STEPS - 1:
            return "STOP"
        heading = heading_of(rotation)
        if self.instruction is None:
            self.instruction = " ".join(observation["instruction"]["text"].split())
            if self.rewrites is not None:
                self.instruction = self.rewrites[self.instruction]
        if self.tilt != TILT_LEVEL:             # mid-look: map the pitched view, keep looking
            self.memory.integrate(observation["depth"], position, heading,
                                  PITCH_STEPS[self.tilt] * TILT_RAD)
            if PITCH_STEPS[self.tilt] == 2:
                self.memory.mark_inspected(position, heading)
            return self._finish(self._advance(position, heading))
        if self.photo_ring and self.pitch == 0:
            frame = (np.asarray(observation["rgb"]).copy(), heading_bin(heading), tuple(position))
            self.recent = (self.recent + [frame])[-PHOTO_FRAMES:]
        if self.last_action == "MOVE_FORWARD":
            before, before_heading = self.last_pose
            if math.hypot(position[0] - before[0], position[2] - before[2]) < SHORT_STEP_M:
                self.memory.mark_bump(before, before_heading)
        self.last_pose = (tuple(float(c) for c in position), heading)
        self.memory.integrate(observation["depth"], position, heading, self.pitch * TILT_RAD)
        self.cloud.add(observation["rgb"], observation["depth"], position, heading,
                       self.pitch * TILT_RAD)
        self._remember_step(position, heading, observation["rgb"])
        return self._finish(self._next(position, heading, observation["rgb"]))

    def _next(self, position, heading, rgb):
        """Drive the plan, rotate, or decide on a new plan: the policy's next action."""
        if self.scan_step is None:
            action = self._drive(position, heading)
            if action is not None:
                return action
            if self.stop_after or self.steps >= MAX_STEPS - STEP_RESERVE:
                return self._fixed(CMD_STOP, heading)
            self.facing = heading if self.facing is None else self.facing
            if self._must_rotate(position, heading, rgb):
                self.scan_step, self.scans = 0, self.scans + 1
        if self.scan_step is not None:
            action = self._scan(heading)
            if action is not None:
                return action
            self.scan_place = tuple(float(c) for c in position)
            self.scan_floor = unseen_share(self._panorama(position, heading, rgb, heading, True)[1])
        if self.direct or not self._stuck(position):
            self._decide(position, heading, rgb)
            action = self._drive(position, heading)
            if action is not None:
                return action
            if self.stop_after:
                return self._fixed(CMD_STOP, heading)
        self.squeeze = self._squeeze_heading(position, heading)
        return self._drive(position, heading)

    def _stuck(self, position):
        """Whether the last STUCK_LIMIT decisions were all taken at this place."""
        here = (float(position[0]), float(position[2]))
        if self.asked and math.dist(here, self.asked[0]) < STUCK_M:
            self.asked = (self.asked[0], self.asked[1] + 1)
        else:
            self.asked, self.tried = (here, 1), set()
        return self.asked[1] > STUCK_LIMIT

    def _squeeze_heading(self, position, heading):
        """Every plan was refused: the clearest heading closest to the wanted one."""
        base = heading_bin(heading) * TURN_RAD
        headings = base + np.arange(HEADINGS) * TURN_RAD
        gaps = self.memory.step_gaps(position, headings)
        fresh = np.array([heading_bin(h) not in self.tried for h in headings])
        fresh = fresh if fresh.any() else np.ones_like(fresh)
        allowed = fresh & (gaps >= min(SQUEEZE_M, gaps[fresh].max()))
        along = np.cos(headings - self.facing)
        target = headings[np.where(allowed, along + np.minimum(gaps, 0.25), -9.0).argmax()]
        self.tried = {*self.tried, heading_bin(target)}
        return target
