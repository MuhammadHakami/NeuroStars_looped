"""Residual-stream layout, token fields and constants shared by the LoopedWSP policy.

Planning frame: u = +X (world), v = -Z (world). Heading phi is measured counter-clockwise
from +u, so TURN_LEFT increases phi. Direction j (0..7) is the grid offset at 45*j degrees.
"""
import math
from dataclasses import dataclass

ACTIONS = ("STOP", "MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "LOOK_UP", "LOOK_DOWN")
ALPHABET = ("",) + ACTIONS

GRID = 33                      # cells per side of the agent-centred planning window (3.3 m)
CELL_M = 0.10                  # metres per cell (MOVE_FORWARD covers 2.5 cells)
CENTER = GRID // 2
HEADINGS = 24                  # 15-degree heading bins (equals TURN angle)
LOOPS = 32                     # passes of the shared block per simulator step

# Direction j -> (du, dv). Index order is also the angle order (45 deg * j).
DIRS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
ORTHOGONAL = (0, 2, 4, 6)
# Parent-pointer priority: straight moves first, then diagonals.
PRIORITY = (0, 2, 4, 6, 1, 3, 5, 7)

AHEAD_CELLS = (1, 2, 3)        # forward-corridor probes, in cells along the heading

# Token fields (one embedding table each). Sizes are table sizes.
FIELDS = (
    ("type", 3),               # 0 cell, 1 agent, 2 candidate heading
    ("u", GRID),
    ("v", GRID),
    ("blocked", 2),            # obstacle, unknown-unsafe, or human personal space
    ("source", 2),             # wavefront source (sub-goal region)
    ("heading", HEADINGS + 1), # agent only; last index = none
    ("command", 6),            # agent only: 0 none, 1 plan, 2 left, 3 right, 4 stop, 5 route
    ("final", 2),              # agent only: the current sub-goal is the last one
    ("unseen", 2),             # cell never observed (camera blind zone) and not yet inspected
    ("tilt", 4),               # agent only: 0 level, 1 pitching down, 2 fully down, 3 coming up
    ("turn", HEADINGS + 1),    # candidate only: left turns from the agent heading; last = none
)
CMD_NONE, CMD_PLAN, CMD_LEFT, CMD_RIGHT, CMD_STOP, CMD_ROUTE = range(6)
# Candidate headings in tie-break order: the smallest turn first, left before right.
TURN_PRIORITY = tuple(sorted(range(HEADINGS), key=lambda k: (min(k, HEADINGS - k), k)))
TILT_LEVEL, TILT_GOING_DOWN, TILT_DOWN, TILT_GOING_UP = range(4)
TILT_RAD = math.radians(30.0)    # LOOK_UP / LOOK_DOWN pitch step


@dataclass(frozen=True)
class Layout:
    """Named, non-overlapping channel ranges of the residual stream."""
    pu: slice
    pv: slice
    one: int
    is_cell: int
    is_agent: int
    block: int
    reached: int
    src: int
    dir: slice
    nb: slice
    nbb: slice
    head: slice
    cmd: slice
    final: int
    a_src: int
    a_dir: slice
    ahead: slice
    unseen: int
    tilt: int
    tilt_down: int
    ahead_unseen: slice
    is_cand: int
    turn: slice
    end_reached: int
    fire: slice
    win: slice
    chosen: slice
    won: int
    act: slice
    d_model: int


def make_layout() -> Layout:
    cursor = 0

    def take(n):
        nonlocal cursor
        start = cursor
        cursor += n
        return slice(start, cursor) if n > 1 else start

    return Layout(
        pu=take(GRID), pv=take(GRID), one=take(1), is_cell=take(1), is_agent=take(1),
        block=take(1), reached=take(1), src=take(1), dir=take(8), nb=take(8), nbb=take(4),
        head=take(HEADINGS), cmd=take(5), final=take(1), a_src=take(1), a_dir=take(8),
        ahead=take(len(AHEAD_CELLS)), unseen=take(1), tilt=take(1), tilt_down=take(1),
        ahead_unseen=take(len(AHEAD_CELLS)), is_cand=take(1), turn=take(HEADINGS),
        end_reached=take(1), fire=take(HEADINGS), win=take(HEADINGS), chosen=take(HEADINGS),
        won=take(1), act=take(len(ACTIONS)), d_model=cursor,
    )


def ahead_offset(heading_bin: int, cells: int):
    """Grid offset of the probe `cells` ahead of the agent for a 15-degree heading bin."""
    angle = math.radians(360.0 / HEADINGS * heading_bin)
    return round(cells * math.cos(angle)), round(cells * math.sin(angle))


def action_for(direction: int, heading_bin: int) -> str:
    """Turn toward the 45-degree direction; move once the heading bin matches it."""
    diff = (3 * direction - heading_bin) % HEADINGS
    if diff == 0:
        return "MOVE_FORWARD"
    return "TURN_LEFT" if diff <= HEADINGS // 2 else "TURN_RIGHT"
