"""Persistent height-layered occupancy memory built from pose and forward depth only.

Each 5 cm world cell keeps one bit per 5 cm of height, so a lintel above the agent's head and
the floor beneath it stay distinct whichever floor the agent stands on. Anything a later view
sees through (a person who walked away) is erased. Forward steps that fell short leave a
permanent mark, because what stopped them was not visible.
"""
import math

import numpy as np
from scipy import ndimage

from .layout import CELL_M, CENTER, GRID
from .perception import (BODY_M, DISC, FINE, FINE_M, INSPECT_AHEAD, INSPECT_SIDE, MEMORY_CELLS,
                         MIN_RANGE_M, NEAR_CELLS, PAD, PIT_CELLS, PIT_DEPTH_M, RANGE_MARGIN,
                         STEP_RADIUS)

BIN_M = 0.05                   # height resolution
WORDS = 3                      # 192 bins: 9.6 m of height centred on the start floor
BINS = 64 * WORDS
BELOW_M = 1.5                  # lowest surface considered, relative to the agent's floor
HEADROOM_M = 1.75              # the 1.5 m agent's navmesh headroom after 0.2 m voxel rounding
STEP_M = 0.20                  # a rise larger than this (plus half a bin) is not climbable
STORE_HIGH_M = 2.5             # highest surface stored, relative to the observing floor
CLEAR_RANGE_CELLS = 70         # erase seen-through surfaces up to 3.5 m away
CLEAR_ABOVE_M = 0.15           # the floor itself is never erased
CLEAR_MARGIN_M = 0.25          # the new reading must lie this far behind the stored surface
STEP_CLEAR_M = 0.20            # agent radius 0.10 m + map and navmesh resolution
FORWARD_M = 0.25
CLEAR_PATCH = 5                # pixels: every reading in the patch must lie behind it


class HeightMemory:
    """Same interface as perception.OccupancyMemory."""

    def __init__(self, start_position, camera_height, hfov_deg, max_depth):
        self.origin = np.array([start_position[0], -start_position[2]], dtype=np.float64)
        self.base = float(start_position[1]) - BINS * BIN_M / 2
        self.camera_height = float(camera_height)
        self.max_depth = float(max_depth)
        self.focal = math.tan(math.radians(hfov_deg) / 2.0)
        self.bits = np.zeros((MEMORY_CELLS * MEMORY_CELLS, WORDS), dtype=np.uint64)
        self.inspected = np.zeros(MEMORY_CELLS * MEMORY_CELLS, dtype=bool)
        self.bumped = np.zeros(MEMORY_CELLS * MEMORY_CELLS, dtype=bool)

    def _flat_index(self, here, heading, forward, lateral):
        u = here[0] + forward * math.cos(heading) + lateral * math.sin(heading)
        v = here[1] + forward * math.sin(heading) - lateral * math.cos(heading)
        iu = np.floor((u - self.origin[0]) / FINE_M).astype(np.int64) + MEMORY_CELLS // 2
        iv = np.floor((v - self.origin[1]) / FINE_M).astype(np.int64) + MEMORY_CELLS // 2
        inside = (iu >= 0) & (iu < MEMORY_CELLS) & (iv >= 0) & (iv < MEMORY_CELLS)
        return iu * MEMORY_CELLS + iv, inside

    def _bin(self, height):
        return np.floor((np.asarray(height) - self.base) / BIN_M).astype(np.int64)

    def _centre(self, here):
        return np.round((here - self.origin) / FINE_M).astype(int) + MEMORY_CELLS // 2

    def _erase_seen_through(self, z, here, heading, floor, pitch):
        rows, cols = z.shape
        nearest = ndimage.minimum_filter(z, size=CLEAR_PATCH, mode="nearest")
        centre = self._centre(here)
        axes = [np.clip(centre[k] + np.arange(-CLEAR_RANGE_CELLS, CLEAR_RANGE_CELLS + 1),
                        0, MEMORY_CELLS - 1) for k in (0, 1)]
        flat = (axes[0][:, None] * MEMORY_CELLS + axes[1][None, :]).ravel()
        first = max(int(self._bin(floor + CLEAR_ABOVE_M)), 0)
        last = min(int(self._bin(floor + HEADROOM_M)), BINS - 1)
        if last < first:
            return
        flat = flat[self.bits[flat].any(axis=1)]
        cell, height_bin = np.nonzero(self._unpack(flat)[:, first:last + 1])
        flat, height_bin = flat[cell], height_bin + first
        du = (flat // MEMORY_CELLS - MEMORY_CELLS // 2 + 0.5) * FINE_M + self.origin[0] - here[0]
        dv = (flat % MEMORY_CELLS - MEMORY_CELLS // 2 + 0.5) * FINE_M + self.origin[1] - here[1]
        forward = du * math.cos(heading) + dv * math.sin(heading)
        lateral = du * math.sin(heading) - dv * math.cos(heading)
        above = self.base + (height_bin + 0.5) * BIN_M - floor - self.camera_height
        depth = forward * math.cos(pitch) - above * math.sin(pitch)
        rise = forward * math.sin(pitch) + above * math.cos(pitch)
        ahead = depth > MIN_RANGE_M
        safe = np.where(ahead, depth, 1.0)
        col = np.floor((lateral / safe / self.focal + 1.0) / 2.0 * cols).astype(np.int64)
        row = np.floor((1.0 - rise / safe / (self.focal * rows / cols)) / 2.0 * rows).astype(np.int64)
        visible = ahead & (col >= 0) & (col < cols) & (row >= 0) & (row < rows)
        gone = np.zeros(len(flat), dtype=bool)
        gone[visible] = nearest[row[visible], col[visible]] > depth[visible] + CLEAR_MARGIN_M
        np.bitwise_and.at(self.bits, (flat[gone], height_bin[gone] // 64),
                          ~(np.uint64(1) << (height_bin[gone] % 64).astype(np.uint64)))

    def _unpack(self, flat):
        raw = self.bits[flat].astype("<u8").view(np.uint8).reshape(len(flat), WORDS * 8)
        return np.unpackbits(raw, axis=1, bitorder="little").astype(bool)

    def integrate(self, depth, position, heading, pitch_down=0.0):
        """Project one normalised depth image (H, W[, 1]) into the world height map.
        `pitch_down` is the camera's downward pitch in radians (after LOOK_DOWN actions)."""
        depth = np.asarray(depth, dtype=np.float64).reshape(depth.shape[0], depth.shape[1])
        z = depth * self.max_depth
        rows, cols = z.shape
        floor = float(position[1])
        here = np.array([position[0], -position[2]], dtype=np.float64)
        self._erase_seen_through(z, here, heading, floor, pitch_down)
        x_slope = ((np.arange(cols) + 0.5) / cols * 2.0 - 1.0) * self.focal
        y_slope = (1.0 - (np.arange(rows) + 0.5) / rows * 2.0) * self.focal * rows / cols
        lateral = z * x_slope[None, :]
        rise = z * y_slope[:, None]
        forward = z * math.cos(pitch_down) + rise * math.sin(pitch_down)
        relative = self.camera_height - z * math.sin(pitch_down) + rise * math.cos(pitch_down)
        keep = ((z > MIN_RANGE_M) & (z < self.max_depth * RANGE_MARGIN)
                & (relative > -BELOW_M) & (relative < STORE_HIGH_M))
        flat, inside = self._flat_index(here, heading, forward[keep], lateral[keep])
        height_bin = self._bin(relative[keep] + floor)
        inside &= (height_bin >= 0) & (height_bin < BINS)
        code = np.unique(flat[inside] * BINS + height_bin[inside])
        flat, height_bin = code // BINS, code % BINS
        np.bitwise_or.at(self.bits, (flat, height_bin // 64),
                         np.uint64(1) << (height_bin % 64).astype(np.uint64))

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
        flat, inside = self._flat_index(here, heading, forward.ravel(), lateral.ravel())
        self.bumped[flat[inside]] = True

    def layers(self, position):
        """Fine-grid window: lowest and highest walkable-height surface, body obstacles, known."""
        here = np.array([position[0], -position[2]], dtype=np.float64)
        first = self._centre(here) - (GRID * FINE) // 2 - PAD
        span = GRID * FINE + 2 * PAD
        axes = [np.clip(first[k] + np.arange(span), 0, MEMORY_CELLS - 1) for k in (0, 1)]
        flat = (axes[0][:, None] * MEMORY_CELLS + axes[1][None, :]).ravel()
        occupied = self._unpack(flat).reshape(span, span, BINS)
        floor = float(position[1])
        bottom = max(int(self._bin(floor - BELOW_M)), 0)
        knee = min(max(int(self._bin(floor + BODY_M)), bottom), BINS - 1)
        head = min(int(self._bin(floor + HEADROOM_M)), BINS)
        ground = occupied[:, :, bottom:knee + 1]
        some = ground.any(axis=2)
        to_height = lambda index: self.base + (index + bottom + 0.5) * BIN_M  # noqa: E731
        low = np.where(some, to_height(ground.argmax(axis=2)), np.inf)
        high = np.where(some, to_height(ground.shape[2] - 1 - ground[:, :, ::-1].argmax(axis=2)),
                        -np.inf)
        body = occupied[:, :, knee + 1:head].any(axis=2)
        return low, high, body, some | body, flat.reshape(span, span)

    def _obstacles(self, position):
        low, high, body, known, flat = self.layers(position)
        low, high = drop_pits(low, high, float(position[1]))
        nearby_low = ndimage.minimum_filter(low, size=2 * STEP_RADIUS + 1, mode="nearest")
        with np.errstate(invalid="ignore"):
            step = np.isfinite(high) & (high - nearby_low > STEP_M + BIN_M / 2)
        return step | body | self.bumped[flat], known, flat

    def step_gaps(self, position, headings):
        """Metres between the next 0.25 m forward step and the nearest known obstacle ahead of
        it, for each heading."""
        obstacle, _, flat = self._obstacles(position)
        flat = flat[obstacle]
        du = (flat // MEMORY_CELLS - MEMORY_CELLS // 2 + 0.5) * FINE_M + self.origin[0] - position[0]
        dv = (flat % MEMORY_CELLS - MEMORY_CELLS // 2 + 0.5) * FINE_M + self.origin[1] + position[2]
        gaps = []
        for heading in headings:
            forward = du * math.cos(heading) + dv * math.sin(heading)
            lateral = du * math.sin(heading) - dv * math.cos(heading)
            gap = np.hypot(forward - np.clip(forward, 0.0, FORWARD_M), lateral)[forward > 0.0]
            gaps.append(float(gap.min()) if gap.size else math.inf)
        return np.array(gaps)

    def step_clear(self, position, heading, gap_m=STEP_CLEAR_M):
        """No known obstacle comes within gap_m of the next 0.25 m forward step."""
        return bool(self.step_gaps(position, [heading])[0] >= gap_m)

    def window(self, position, near_cells=NEAR_CELLS):
        """Agent-centred (GRID, GRID) maps on the planning grid, world-axis aligned:
        blocked (obstacle or far unknown) and unseen (no observation at all, not inspected).
        Unseen cells up to near_cells away count as free floor."""
        obstacle, known, flat = self._obstacles(position)
        blocked = self._pooled(ndimage.binary_dilation(obstacle, structure=DISC))
        unknown = self._unknown(known, near_cells)
        return blocked | unknown, ~(self._pooled(known) | self._pooled(self.inspected[flat]))

    def windows(self, position, near_cells, clearances):
        """Blocked maps from careful to permissive: `window`'s, then one per clearance, where a
        cell is blocked only if its centre lies closer than that to an obstacle."""
        obstacle, known, _ = self._obstacles(position)
        unknown = self._unknown(known, near_cells)
        distance = ndimage.distance_transform_edt(~obstacle) * FINE_M
        centre = self._core(distance).reshape(GRID, FINE, GRID, FINE).mean(axis=(1, 3))
        return [self._pooled(ndimage.binary_dilation(obstacle, structure=DISC)) | unknown,
                *((centre < gap) | unknown for gap in clearances)]

    @staticmethod
    def _core(layer):
        core = slice(PAD, PAD + GRID * FINE)
        return layer[core, core]

    def _pooled(self, layer):
        return self._core(layer).reshape(GRID, FINE, GRID, FINE).any(axis=(1, 3))

    def _unknown(self, known, near_cells):
        offsets = np.abs(np.arange(GRID) - CENTER)
        near = np.maximum(offsets[:, None], offsets[None, :]) <= near_cells
        return ~(self._pooled(known) | near)


def drop_pits(low, high, floor):
    """Tiny isolated pits are holes in the scene mesh: unknown, not ledges."""
    deep = low < floor - PIT_DEPTH_M
    labels, count = ndimage.label(deep, structure=np.ones((3, 3), dtype=int))
    if count == 0:
        return low, high
    sizes = ndimage.sum_labels(deep, labels, index=np.arange(count + 1))
    hole = deep & (sizes[labels] <= PIT_CELLS)
    surface = hole & (high >= floor - PIT_DEPTH_M)      # floor seen too: keep the floor reading
    return (np.where(surface, high, np.where(hole, np.inf, low)),
            np.where(hole & ~surface, -np.inf, high))
