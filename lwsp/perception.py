"""Frozen geometric perception: pose + forward depth -> persistent height-map memory.

Uses only what the task permits at inference: the agent pose (GPS + compass) and the single
forward depth image. Every depth pixel is projected into a 5 cm world grid that keeps the
lowest and highest surface seen in each cell. A cell is an obstacle when it holds a step the
agent cannot climb or something standing in its body height; stairs (small steps) stay free.
Furniture, walls and people are all just geometry here, and what was seen stays remembered.
"""
import math

import numpy as np
from scipy import ndimage

from .layout import CELL_M, CENTER, GRID, HEADINGS

FINE = 2                       # memory cells per planning cell side
FINE_M = CELL_M / FINE         # 0.05 m
MEMORY_CELLS = 2048            # 102 m square world memory centred on the start pose
BAND_LOW_M = -1.5              # heights kept, relative to the agent's floor when observed
BAND_HIGH_M = 1.6              # above this the agent (1.5 m tall) passes underneath
STEP_M = 0.25                  # a rise larger than this within 10 cm is not climbable
BODY_M = 0.45                  # surfaces this far above the agent's floor block outright
STEP_RADIUS = 2                # fine cells searched for the neighbouring low surface
INFLATE = 3                    # fine cells of clearance (agent radius 0.10 m + margin)
PIT_DEPTH_M = 0.40             # a reading this far below the agent's floor is a drop...
PIT_CELLS = 8                  # ...unless the whole pit is at most this many fine cells (a mesh hole)
NEAR_CELLS = 6                 # unseen cells this close (blind zone under the camera) are assumed free
MIN_RANGE_M = 0.05
RANGE_MARGIN = 0.98            # readings at the sensor's far limit carry no surface
INSPECT_AHEAD = 14             # fine cells (0.7 m) ahead cleared by one downward look
INSPECT_SIDE = 6               # fine cells (0.3 m) to each side
CARROT_CELLS = 7               # sub-goal distance ahead when grounding says "advance"
DETOUR_CELLS = (7, 15)         # a detour rejoins the blocked heading 0.7-1.5 m ahead
DETOUR_SIDE = 3                # and at most 0.3 m to its side
PAD = INFLATE + STEP_RADIUS + 1

_span = np.arange(-INFLATE, INFLATE + 1)
DISC = (_span[:, None] ** 2 + _span[None, :] ** 2) <= INFLATE ** 2


def heading_of(rotation):
    """Planar heading (radians, CCW from +X toward -Z) of a habitat [x, y, z, w] quaternion."""
    x, y, z, w = (float(c) for c in rotation)
    forward_x = -2.0 * (x * z + w * y)
    forward_z = -(1.0 - 2.0 * (x * x + y * y))
    return math.atan2(-forward_z, forward_x)


def heading_bin(heading):
    return int(round(heading / (2.0 * math.pi / HEADINGS))) % HEADINGS


def drop_mesh_holes(low, high, floor):
    """Copies of the layers with tiny isolated pits (holes in the scene mesh) made unknown.
    Larger low regions are real ledges and stay."""
    with np.errstate(invalid="ignore"):
        deep = low < floor - PIT_DEPTH_M
    labels, count = ndimage.label(deep, structure=np.ones((3, 3), dtype=int))
    if count == 0:
        return low, high
    sizes = ndimage.sum_labels(deep, labels, index=np.arange(count + 1))
    hole = deep & (sizes[labels] <= PIT_CELLS)
    surface = hole & (high >= floor - PIT_DEPTH_M)      # floor seen too: keep the floor reading
    low = np.where(surface, high, np.where(hole, np.inf, low))
    return low, np.where(hole & ~surface, -np.inf, high)


class OccupancyMemory:
    """Persistent per-cell lowest/highest observed surface height (absolute metres)."""

    def __init__(self, start_position, camera_height, hfov_deg, max_depth):
        self.origin = np.array([start_position[0], -start_position[2]], dtype=np.float64)
        self.camera_height = float(camera_height)
        self.max_depth = float(max_depth)
        self.focal_scale = math.tan(math.radians(hfov_deg) / 2.0)
        self.low = np.full(MEMORY_CELLS * MEMORY_CELLS, np.inf, dtype=np.float32)
        self.high = np.full(MEMORY_CELLS * MEMORY_CELLS, -np.inf, dtype=np.float32)
        self.inspected = np.zeros(MEMORY_CELLS * MEMORY_CELLS, dtype=bool)

    def _flat_index(self, here, heading, forward, lateral):
        u = here[0] + forward * math.cos(heading) + lateral * math.sin(heading)
        v = here[1] + forward * math.sin(heading) - lateral * math.cos(heading)
        iu = np.floor((u - self.origin[0]) / FINE_M).astype(np.int64) + MEMORY_CELLS // 2
        iv = np.floor((v - self.origin[1]) / FINE_M).astype(np.int64) + MEMORY_CELLS // 2
        inside = (iu >= 0) & (iu < MEMORY_CELLS) & (iv >= 0) & (iv < MEMORY_CELLS)
        return iu * MEMORY_CELLS + iv, inside

    def _store(self, here, heading, forward, lateral, height):
        flat, inside = self._flat_index(here, heading, forward, lateral)
        np.minimum.at(self.low, flat[inside], height[inside])
        np.maximum.at(self.high, flat[inside], height[inside])

    def integrate(self, depth, position, heading, pitch_down=0.0):
        """Project one normalised depth image (H, W[, 1]) into the world height map.
        `pitch_down` is the camera's downward pitch in radians (after LOOK_DOWN actions)."""
        depth = np.asarray(depth, dtype=np.float64).reshape(depth.shape[0], depth.shape[1])
        z = depth * self.max_depth
        rows, cols = z.shape
        x_slope = ((np.arange(cols) + 0.5) / cols * 2.0 - 1.0) * self.focal_scale
        y_slope = (1.0 - (np.arange(rows) + 0.5) / rows * 2.0) * self.focal_scale * rows / cols
        lateral = z * x_slope[None, :]
        rise = z * y_slope[:, None]
        forward = z * math.cos(pitch_down) + rise * math.sin(pitch_down)
        relative = self.camera_height - z * math.sin(pitch_down) + rise * math.cos(pitch_down)
        keep = ((z > MIN_RANGE_M) & (z < self.max_depth * RANGE_MARGIN)
                & (relative > BAND_LOW_M) & (relative < BAND_HIGH_M))
        here = np.array([position[0], -position[2]], dtype=np.float64)
        height = (relative[keep] + float(position[1])).astype(np.float32)
        self._store(here, heading, forward[keep], lateral[keep], height)

    def mark_inspected(self, position, heading):
        """The camera looked straight down at the corridor ahead: it is no longer unseen."""
        here = np.array([position[0], -position[2]], dtype=np.float64)
        forward, lateral = np.meshgrid(np.arange(-2, INSPECT_AHEAD) * FINE_M,
                                       np.arange(-INSPECT_SIDE, INSPECT_SIDE + 1) * FINE_M)
        flat, inside = self._flat_index(here, heading, forward.ravel(), lateral.ravel())
        self.inspected[flat[inside]] = True

    def mark_bump(self, position, heading):
        """A forward step that fell short hit something unseen: raise a wall just ahead."""
        here = np.array([position[0], -position[2]], dtype=np.float64)
        forward, lateral = np.meshgrid(np.arange(3, 8) * FINE_M, np.arange(-2, 3) * FINE_M)
        forward, lateral = forward.ravel(), lateral.ravel()
        floor = float(position[1])
        for height in (floor, floor + 1.0):
            self._store(here, heading, forward, lateral,
                        np.full(forward.shape, height, dtype=np.float32))

    def causes(self, position):
        """Diagnosis: which rule blocks each planning cell (s step, b body, i inflated, u unknown)."""
        here = np.array([position[0], -position[2]], dtype=np.float64)
        centre = np.round((here - self.origin) / FINE_M).astype(int) + MEMORY_CELLS // 2
        first = centre - (GRID * FINE) // 2 - PAD
        span = GRID * FINE + 2 * PAD
        grid = np.ix_(*(np.clip(first[k] + np.arange(span), 0, MEMORY_CELLS - 1) for k in (0, 1)))
        low = self.low.reshape(MEMORY_CELLS, MEMORY_CELLS)[grid]
        high = self.high.reshape(MEMORY_CELLS, MEMORY_CELLS)[grid]
        low, high = drop_mesh_holes(low, high, float(position[1]))
        known = np.isfinite(high)
        floor = float(position[1])
        near = ndimage.minimum_filter(low, size=2 * STEP_RADIUS + 1, mode="nearest")
        with np.errstate(invalid="ignore"):
            step = known & (high - near > STEP_M)
        body = known & (high > floor + BODY_M) & (low < floor + BAND_HIGH_M)
        core = slice(PAD, PAD + GRID * FINE)
        pool = lambda x: x[core, core].reshape(GRID, FINE, GRID, FINE).any(axis=(1, 3))  # noqa: E731
        out = np.full((GRID, GRID), ".")
        out[~pool(known)] = "u"
        out[pool(ndimage.binary_dilation(step | body, structure=DISC))] = "i"
        out[pool(step)] = "s"
        out[pool(body)] = "b"
        rel = np.where(known, high - floor, np.nan)[core, core].reshape(GRID, FINE, GRID, FINE)
        with np.errstate(all="ignore"):
            top = np.nanmax(np.nanmax(rel, axis=3), axis=1)
        return out, top

    def window(self, position):
        """Agent-centred (GRID, GRID) maps on the planning grid, world-axis aligned:
        blocked (obstacle or far unknown) and unseen (no observation at all, not inspected)."""
        here = np.array([position[0], -position[2]], dtype=np.float64)
        centre = np.round((here - self.origin) / FINE_M).astype(int) + MEMORY_CELLS // 2
        first = centre - (GRID * FINE) // 2 - PAD
        span = GRID * FINE + 2 * PAD
        iu = np.clip(first[0] + np.arange(span), 0, MEMORY_CELLS - 1)
        iv = np.clip(first[1] + np.arange(span), 0, MEMORY_CELLS - 1)
        grid = np.ix_(iu, iv)
        low = self.low.reshape(MEMORY_CELLS, MEMORY_CELLS)[grid]
        high = self.high.reshape(MEMORY_CELLS, MEMORY_CELLS)[grid]
        low, high = drop_mesh_holes(low, high, float(position[1]))
        known = np.isfinite(high)
        inspected = self.inspected.reshape(MEMORY_CELLS, MEMORY_CELLS)[grid]
        floor = float(position[1])
        nearby_low = ndimage.minimum_filter(low, size=2 * STEP_RADIUS + 1, mode="nearest")
        with np.errstate(invalid="ignore"):
            step = known & (high - nearby_low > STEP_M)
        body = known & (high > floor + BODY_M) & (low < floor + BAND_HIGH_M)
        obstacle = ndimage.binary_dilation(step | body, structure=DISC)
        core = slice(PAD, PAD + GRID * FINE)

        def pooled(layer):
            return layer[core, core].reshape(GRID, FINE, GRID, FINE).any(axis=(1, 3))

        offsets = np.abs(np.arange(GRID) - CENTER)
        near = np.maximum(offsets[:, None], offsets[None, :]) <= NEAR_CELLS
        seen = pooled(known)
        return pooled(obstacle) | ~(seen | near), ~(seen | pooled(inspected))


def detour_points(blocked, position, heading):
    """World (x, z) of the free cells ahead where a detour may rejoin the blocked heading."""
    offsets = np.arange(GRID) - CENTER
    du, dv = np.meshgrid(offsets, offsets, indexing="ij")
    ahead = du * math.cos(heading) + dv * math.sin(heading)
    side = np.abs(du * math.sin(heading) - dv * math.cos(heading))
    strip = (ahead >= DETOUR_CELLS[0]) & (ahead <= DETOUR_CELLS[1]) & (side <= DETOUR_SIDE)
    strip &= ~blocked & (np.maximum(np.abs(du), np.abs(dv)) < CENTER)
    return np.stack([position[0] + du[strip] * CELL_M, position[2] - dv[strip] * CELL_M], axis=1)


def point_sources(points, position):
    """Window cells holding the given world points."""
    source = np.zeros((GRID, GRID), dtype=bool)
    u = CENTER + np.round((points[:, 0] - position[0]) / CELL_M).astype(int)
    v = CENTER - np.round((points[:, 1] - position[2]) / CELL_M).astype(int)
    inside = (u > 0) & (u < GRID - 1) & (v > 0) & (v < GRID - 1)
    source[u[inside], v[inside]] = True
    return source


def carrot_sources(blocked, heading):
    """Free cells around the point CARROT_CELLS ahead: the wavefront's sources."""
    tu = CENTER + int(round(CARROT_CELLS * math.cos(heading)))
    tv = CENTER + int(round(CARROT_CELLS * math.sin(heading)))
    source = np.zeros((GRID, GRID), dtype=bool)
    for reach in (1, 2, 3, 4):
        lo_u, hi_u = max(tu - reach, 1), min(tu + reach, GRID - 2)
        lo_v, hi_v = max(tv - reach, 1), min(tv + reach, GRID - 2)
        source[lo_u:hi_u + 1, lo_v:hi_v + 1] = ~blocked[lo_u:hi_u + 1, lo_v:hi_v + 1]
        if source.any():
            break
    return source
