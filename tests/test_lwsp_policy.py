"""The hand-written transformer must reproduce a plain-Python wavefront planner exactly."""
import numpy as np
import pytest

from lwsp.build_weights import build
from lwsp.layout import (AHEAD_CELLS, CENTER, CMD_LEFT, CMD_NONE, CMD_PLAN, CMD_RIGHT, CMD_ROUTE, CMD_STOP, DIRS,
                         GRID, HEADINGS, TURN_PRIORITY, LOOPS, ORTHOGONAL, PRIORITY, action_for, ahead_offset,
                         make_layout)
from lwsp.runner import LoopedTransformer
from lwsp.tokenizer import tokenize


@pytest.fixture(scope="module")
def net(tmp_path_factory):
    directory = tmp_path_factory.mktemp("network")
    build(directory)
    return LoopedTransformer(directory)


def reference_action(blocked, source, heading, command, final, loops=LOOPS, unseen=None,
                     tilt=0):
    """Synchronous 8-connected wavefront with the same priority and corner rule."""
    tokens = tokenize(blocked, source, heading, command, final, unseen, tilt)
    unseen = tokens[:GRID * GRID, 8].reshape(GRID, GRID).astype(bool)
    if tilt:
        return "LOOK_DOWN" if tilt == 1 else "LOOK_UP"
    blocked = tokens[:GRID * GRID, 3].reshape(GRID, GRID).astype(bool)
    source = tokens[:GRID * GRID, 4].reshape(GRID, GRID).astype(bool)
    if command == CMD_STOP:
        return "STOP"
    if command == CMD_PLAN and final and source[CENTER, CENTER]:
        return "STOP"
    if command == CMD_LEFT:
        return "TURN_LEFT"
    if command == CMD_RIGHT:
        return "TURN_RIGHT"
    if command != CMD_PLAN:
        return "TURN_LEFT"
    probes = [ahead_offset(heading, n) for n in AHEAD_CELLS]
    if not any(blocked[CENTER + du, CENTER + dv] for du, dv in probes):
        if any(unseen[CENTER + du, CENTER + dv] for du, dv in probes):
            return "LOOK_DOWN"
        return "MOVE_FORWARD"
    reached, parent = source.copy(), -np.ones((GRID, GRID), dtype=int)
    for _ in range(loops - 1):            # the agent reads its cell one loop after it latches
        new_reached = reached.copy()
        for u in range(1, GRID - 1):
            for v in range(1, GRID - 1):
                if blocked[u, v] or reached[u, v]:
                    continue
                for j in PRIORITY:
                    du, dv = DIRS[j]
                    if not reached[u + du, v + dv]:
                        continue
                    if j not in ORTHOGONAL and (blocked[u + du, v] or blocked[u, v + dv]):
                        continue
                    new_reached[u, v], parent[u, v] = True, j
                    break
        reached = new_reached
    direction = parent[CENTER, CENTER]
    return "TURN_LEFT" if direction < 0 else action_for(direction, heading)


def reference_route(blocked, source, heading, unseen=None):
    """First free-corridor heading reached by the wave; ties go to the smallest turn."""
    tokens = tokenize(blocked, source, heading, CMD_ROUTE, False, unseen)
    unseen = tokens[:GRID * GRID, 8].reshape(GRID, GRID).astype(bool)
    blocked = tokens[:GRID * GRID, 3].reshape(GRID, GRID).astype(bool)
    reached = tokens[:GRID * GRID, 4].reshape(GRID, GRID).astype(bool)
    corridor = {k: [(CENTER + du, CENTER + dv) for du, dv in
                    (ahead_offset((heading + k) % HEADINGS, n) for n in AHEAD_CELLS)]
                for k in range(HEADINGS)}
    free = [k for k in TURN_PRIORITY if not any(blocked[c] for c in corridor[k])]
    for _ in range(LOOPS - 2):              # fire, latch and act take the last passes
        ready = [k for k in free if reached[corridor[k][-1]]]
        if ready:
            if ready[0] == 0:
                return "LOOK_DOWN" if any(unseen[c] for c in corridor[0]) else "MOVE_FORWARD"
            return "TURN_LEFT" if ready[0] <= HEADINGS // 2 else "TURN_RIGHT"
        new_reached = reached.copy()
        for u in range(1, GRID - 1):
            for v in range(1, GRID - 1):
                if blocked[u, v] or reached[u, v]:
                    continue
                for j, (du, dv) in enumerate(DIRS):
                    if reached[u + du, v + dv] and (j in ORTHOGONAL or not (
                            blocked[u + du, v] or blocked[u, v + dv])):
                        new_reached[u, v] = True
                        break
        reached = new_reached
    return "TURN_LEFT"


def test_route_command_matches_reference_race(net):
    rng = np.random.default_rng(7)
    cases = []
    for _ in range(120):
        blocked, source, heading, _ = random_problem(rng)
        blocked[CENTER - 2:CENTER + 3, CENTER - 2:CENTER + 3] &= rng.random((5, 5)) < 0.3
        unseen = rng.random((GRID, GRID)) < rng.choice([0.0, 0.0, 0.3])
        cases.append((blocked, source, heading, unseen))
    tokens = np.stack([tokenize(b, s, h, CMD_ROUTE, False, n) for b, s, h, n in cases])
    got = [a for k in range(0, len(tokens), 40) for a in net.emit(tokens[k:k + 40])]
    want = [reference_route(b, s, h, n) for b, s, h, n in cases]
    assert got == want
    assert {"MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "LOOK_DOWN"} <= set(want)


def random_problem(rng):
    blocked = rng.random((GRID, GRID)) < rng.choice([0.0, 0.15, 0.3, 0.45])
    source = np.zeros((GRID, GRID), dtype=bool)
    for _ in range(rng.integers(1, 4)):
        source[rng.integers(1, GRID - 1), rng.integers(1, GRID - 1)] = True
    return blocked, source, int(rng.integers(HEADINGS)), int(rng.integers(2))


def test_layout_channels_do_not_overlap():
    layout = make_layout()
    used = []
    for value in vars(layout).values():
        used += list(range(value.start, value.stop)) if isinstance(value, slice) else []
    assert len(used) == len(set(used)) and max(used) < layout.d_model


def test_matches_reference_planner_on_random_maps(net):
    rng = np.random.default_rng(0)
    problems = [random_problem(rng) for _ in range(120)]
    tokens = np.stack([tokenize(b, s, h, CMD_PLAN, f) for b, s, h, f in problems])
    got = []
    for start in range(0, len(tokens), 40):
        got += net.emit(tokens[start:start + 40])
    expected = [reference_action(b, s, h, CMD_PLAN, f) for b, s, h, f in problems]
    assert got == expected
    assert {"MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT"} <= set(expected)


def test_wall_forces_detour_and_never_enters_blocked_cells(net):
    blocked = np.zeros((GRID, GRID), dtype=bool)
    blocked[CENTER + 2, CENTER - 4:CENTER + 5] = True      # wall straight ahead (+u)
    source = np.zeros((GRID, GRID), dtype=bool)
    source[CENTER + 6, CENTER] = True
    u, v, steps = CENTER, CENTER, 0
    tokens = tokenize(blocked, source, 0, CMD_PLAN, False)
    hidden = net.hidden(tokens)[0].cpu().numpy()
    layout = make_layout()
    parent = hidden[:GRID * GRID, layout.dir].reshape(GRID, GRID, 8)
    while not source[u, v]:
        j = int(parent[u, v].argmax())
        assert parent[u, v, j] > 0.99
        u, v, steps = u + DIRS[j][0], v + DIRS[j][1], steps + 1
        assert not blocked[u, v] and steps < 40
    assert steps > 6                                      # longer than the blocked straight line


def test_command_stop_arrival_and_scan(net):
    free = np.zeros((GRID, GRID), dtype=bool)
    here = np.zeros((GRID, GRID), dtype=bool)
    here[CENTER, CENTER] = True
    enclosed = free.copy()
    enclosed[CENTER - 1:CENTER + 2, CENTER - 1:CENTER + 2] = True
    far = np.zeros((GRID, GRID), dtype=bool)
    far[CENTER + 5, CENTER] = True
    wall = free.copy()
    wall[CENTER + 2, CENTER + 1:CENTER + 6] = wall[CENTER + 2, CENTER - 5:CENTER] = True
    cases = [
        (tokenize(free, far, 0, CMD_STOP, 0), "STOP"),
        (tokenize(free, here, 0, CMD_PLAN, 1), "STOP"),
        (tokenize(free, here, 0, CMD_PLAN, 0), "MOVE_FORWARD"),      # not final: keep going
        (tokenize(free, far, 5, CMD_LEFT, 0), "TURN_LEFT"),
        (tokenize(free, far, 5, CMD_RIGHT, 0), "TURN_RIGHT"),
        (tokenize(free, far, 0, CMD_PLAN, 0), "MOVE_FORWARD"),
        (tokenize(free, far, 2, CMD_PLAN, 0), "MOVE_FORWARD"),       # corridor free: go straight
        (tokenize(wall, far, 2, CMD_PLAN, 0), "TURN_RIGHT"),         # blocked: follow the detour
        (tokenize(wall, far, 22, CMD_PLAN, 0), "TURN_LEFT"),
        (tokenize(enclosed, far, 0, CMD_PLAN, 0), "TURN_LEFT"),      # no route: scan
        (tokenize(free, far, 0, CMD_NONE, 0), "TURN_LEFT"),
    ]
    got = net.emit(np.stack([t for t, _ in cases]))
    assert got == [expected for _, expected in cases]


def test_active_scan_looks_down_then_levels(net):
    rng = np.random.default_rng(3)
    cases = []
    for _ in range(60):
        blocked, source, heading, _ = random_problem(rng)
        unseen = rng.random((GRID, GRID)) < rng.choice([0.0, 0.3, 0.9])
        command = int(rng.choice([CMD_PLAN, CMD_PLAN, CMD_LEFT, CMD_STOP]))
        cases.append((blocked, source, heading, command, unseen, int(rng.choice([0, 0, 1, 2, 3]))))
    tokens = np.stack([tokenize(b, s, h, c, False, u, t) for b, s, h, c, u, t in cases])
    got = net.emit(tokens)
    want = [reference_action(b, s, h, c, False, unseen=u, tilt=t) for b, s, h, c, u, t in cases]
    assert got == want
    assert {"LOOK_DOWN", "LOOK_UP"} <= set(want)
