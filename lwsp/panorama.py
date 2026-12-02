"""Panorama built by rotating the single forward camera: stitches level views into a 360-degree
equirectangular image (centre column = reference heading, left half = left of it)."""
import math

import numpy as np

PANO_W, PANO_H = 960, 480       # the navigator's input size; 40 columns per 15-degree turn


def _directions(width, height):
    azimuth = math.pi * (1.0 - 2.0 * (np.arange(width) + 0.5) / width)        # left positive
    elevation = math.pi / 2 * (1.0 - 2.0 * (np.arange(height) + 0.5) / height)
    a, e = np.meshgrid(azimuth, elevation)
    return np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)            # forward, left, up


def _project(directions, yaw, pitch_down, half_tan):
    """Normalised image coordinates of unit directions in a camera at (yaw left, pitch down)."""
    forward, left, up = directions
    ahead = forward * math.cos(yaw) + left * math.sin(yaw)
    side = left * math.cos(yaw) - forward * math.sin(yaw)
    depth = ahead * math.cos(pitch_down) - up * math.sin(pitch_down)
    rise = ahead * math.sin(pitch_down) + up * math.cos(pitch_down)
    safe = np.where(depth > 1e-6, depth, 1.0)
    return depth, -side / safe / half_tan, rise / safe / half_tan


def _bilinear(image, x, y):
    rows, cols = image.shape[:2]
    px = np.clip((x + 1.0) / 2.0 * cols - 0.5, 0, cols - 1)
    py = np.clip((1.0 - y) / 2.0 * rows - 0.5, 0, rows - 1)
    x0, y0 = np.floor(px).astype(int), np.floor(py).astype(int)
    x1, y1 = np.minimum(x0 + 1, cols - 1), np.minimum(y0 + 1, rows - 1)
    fx, fy = (px - x0)[:, None], (py - y0)[:, None]
    top = image[y0, x0] * (1 - fx) + image[y0, x1] * fx
    bottom = image[y1, x0] * (1 - fx) + image[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


def stitch(views, hfov_deg=90.0, width=PANO_W, height=PANO_H, fill="edge"):
    """views: [(rgb HxWx3 uint8 (square), yaw_left_rad, pitch_down_rad)] relative to the reference
    heading. Each direction is sampled from the view that looks most directly at it. Directions
    no view covers are filled per column from the nearest covered row ("edge") or left black."""
    directions = _directions(width, height)
    half_tan = math.tan(math.radians(hfov_deg) / 2.0)
    best = np.full((height, width), -1.0)
    chosen = np.full((height, width), -1, dtype=int)
    coordinates = np.zeros((height, width, 2))
    for index, (_, yaw, pitch) in enumerate(views):
        depth, x, y = _project(directions, yaw, pitch, half_tan)
        better = (depth > 1e-6) & (np.abs(x) <= 1.0) & (np.abs(y) <= 1.0) & (depth > best)
        best[better], chosen[better] = depth[better], index
        coordinates[better, 0], coordinates[better, 1] = x[better], y[better]
    out = np.zeros((height, width, 3))
    for index, (rgb, _, _) in enumerate(views):
        mask = chosen == index
        if mask.any():
            out[mask] = _bilinear(np.asarray(rgb, dtype=np.float64)[..., :3],
                                  coordinates[mask, 0], coordinates[mask, 1])
    covered = chosen >= 0
    if fill == "edge":
        columns = np.nonzero(covered.any(axis=0))[0]
        rows = np.arange(height)
        for column in columns:
            seen = rows[covered[:, column]]
            nearest = seen[np.abs(rows[:, None] - seen[None, :]).argmin(axis=1)]
            out[:, column] = out[nearest, column]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), covered


class Stitcher:
    """`stitch` with the pixel lookup cached per camera geometry; black where nothing is seen."""

    def __init__(self, hfov_deg=90.0, width=PANO_W, height=PANO_H):
        self.shape = (height, width)
        self.half_tan = math.tan(math.radians(hfov_deg) / 2.0)
        self.tables = {}

    def _table(self, poses, side):
        key = (tuple((round(math.degrees(y)), round(math.degrees(p))) for y, p in poses), side)
        if key not in self.tables:
            directions = _directions(self.shape[1], self.shape[0])
            best = np.full(self.shape, -1.0)
            chosen = np.full(self.shape, -1, dtype=np.int32)
            x_of, y_of = np.zeros(self.shape), np.zeros(self.shape)
            for index, (yaw, pitch) in enumerate(poses):
                depth, x, y = _project(directions, yaw, pitch, self.half_tan)
                better = (depth > 1e-6) & (np.abs(x) <= 1.0) & (np.abs(y) <= 1.0) & (depth > best)
                best[better], chosen[better] = depth[better], index
                x_of[better], y_of[better] = x[better], y[better]
            px = np.clip((x_of + 1.0) / 2.0 * side - 0.5, 0, side - 1)
            py = np.clip((1.0 - y_of) / 2.0 * side - 0.5, 0, side - 1)
            x0, y0 = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64)
            x1, y1 = np.minimum(x0 + 1, side - 1), np.minimum(y0 + 1, side - 1)
            fx, fy = (px - x0)[..., None].astype(np.float32), (py - y0)[..., None].astype(np.float32)
            base = np.maximum(chosen, 0).astype(np.int64) * side * side
            corner = [base + r * side + c for r in (y0, y1) for c in (x0, x1)]
            weight = [(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx]
            self.tables = {**self.tables, key: (corner, weight, chosen >= 0)}
        return self.tables[key]

    def covered(self, poses, side):
        """Panorama pixels seen by cameras at the given (yaw, pitch) poses."""
        return self._table(poses, side)[2]

    def __call__(self, views):
        """views: [(square RGB, yaw_left_rad, pitch_down_rad)], yaw relative to the centre."""
        side = views[0][0].shape[0]
        corner, weight, covered = self._table([(y, p) for _, y, p in views], side)
        pixels = np.stack([np.asarray(rgb)[..., :3] for rgb, _, _ in views]).reshape(-1, 3)
        out = sum(pixels[c].astype(np.float32) * w for c, w in zip(corner, weight))
        out[~covered] = 0.0
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def recentre(panorama, yaw_left):
    """The same panorama seen after turning left by yaw_left (a multiple of 15 degrees)."""
    return np.roll(panorama, round(yaw_left / (2.0 * math.pi) * panorama.shape[1]), axis=1)
