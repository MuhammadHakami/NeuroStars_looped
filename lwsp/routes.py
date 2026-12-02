"""Sub-goal choice for detours: which reachable free cell brings the agent closest to a point.

Only connectivity of the perceived floor is used; the route itself is found by the policy.
"""
import math

import numpy as np
from scipy import ndimage

from .layout import CELL_M, CENTER, GRID

OFFSETS = (np.arange(GRID) - CENTER) * CELL_M
GAIN_M = 0.15                  # a detour must end this much closer to its target
SLACK_M = 0.25                 # a more careful map may end this much farther away
NUDGE_M = (0.5, 1.4)           # distance of the free point taken when a plan is refused


def connected_floor(blocked):
    """Copy of the map with the agent's cell free and the rim blocked, and its floor region."""
    floor = np.array(blocked, dtype=bool)
    floor[CENTER, CENTER] = False
    floor[0, :] = floor[-1, :] = floor[:, 0] = floor[:, -1] = True
    area, _ = ndimage.label(~floor, structure=np.ones((3, 3), dtype=int))
    return floor, area == area[CENTER, CENTER]


def world_of(position, cell):
    return np.array([position[0] + OFFSETS[cell[0]], position[2] - OFFSETS[cell[1]]])


def cell_of(position, point):
    return (CENTER + int(round((point[0] - position[0]) / CELL_M)),
            CENTER - int(round((point[1] - position[2]) / CELL_M)))


def closest_reachable(maps, position, target):
    """(goal point, map index) of the most careful map that gets about as close to the target as
    any map does, or None when no map gets GAIN_M closer than the agent already is."""
    x, z = np.meshgrid(position[0] + OFFSETS, position[2] - OFFSETS, indexing="ij")
    away = np.hypot(x - target[0], z - target[1])
    found = []
    for blocked in maps:
        reach = np.where(connected_floor(blocked)[1], away, np.inf)
        found.append(np.unravel_index(reach.argmin(), reach.shape))
    closest = min(away[cell] for cell in found)
    for index, cell in enumerate(found):
        if away[cell] <= closest + SLACK_M and away[CENTER, CENTER] - away[cell] >= GAIN_M:
            return world_of(position, cell), index
    return None


def free_point_along(maps, position, facing):
    """(point, map index) of a reachable cell in the wanted direction, or None."""
    u, v = np.meshgrid(OFFSETS, OFFSETS, indexing="ij")
    far = np.hypot(u, v)
    along = (u * math.cos(facing) + v * math.sin(facing)) / np.maximum(far, 1e-6)
    for index, blocked in enumerate(maps):
        allowed = connected_floor(blocked)[1] & (far >= NUDGE_M[0]) & (far <= NUDGE_M[1])
        if allowed.any():
            cell = np.unravel_index(np.where(allowed, along, -2.0).argmax(), along.shape)
            return world_of(position, cell), index
    return None
