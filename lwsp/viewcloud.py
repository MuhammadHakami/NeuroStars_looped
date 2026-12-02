"""Coloured point memory of everything the single camera has seen, re-rendered as a panorama.

Built from the agent's own RGB-D frames and pose only. A panorama rendered at the current
position needs no rotation where the surroundings were already seen; directions never seen stay
black, and their share tells the agent when it has to rotate.
"""
import math

import torch

from .panorama import PANO_H, PANO_W

MIN_RANGE_M = 0.05
MAX_FRAMES = 120               # oldest frames are dropped beyond this
LEVELS = 4                     # hole filling: full, 1/2, 1/4 and 1/8 resolution
CULL_LEVEL = 3                 # occlusion test on the 1/8 resolution depth
CULL_RATIO, CULL_M = 1.12, 0.10
BAND_DEG = 35.0                # elevations the level camera sees at every azimuth


class ViewCloud:
    def __init__(self, camera_height, hfov_deg, max_depth, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.camera_height = float(camera_height)
        self.max_depth = float(max_depth)
        self.half_tan = math.tan(math.radians(hfov_deg) / 2.0)
        self.frames = []                        # [(xyz (n, 3), rgb (n, 3) uint8)]

    def add(self, rgb, depth, position, heading, pitch_down=0.0):
        colour = torch.as_tensor(rgb[..., :3].copy(), device=self.device)
        z = torch.as_tensor(depth, device=self.device, dtype=torch.float32).reshape(
            depth.shape[0], depth.shape[1]) * self.max_depth
        side = colour.shape[0]
        centre = (torch.arange(side, device=self.device) + 0.5) / side
        index = (centre * z.shape[0]).long()
        z = z[index][:, index]
        slope = centre * 2.0 - 1.0
        lateral, rise = z * slope[None, :] * self.half_tan, -z * slope[:, None] * self.half_tan
        forward = z * math.cos(pitch_down) + rise * math.sin(pitch_down)
        up = rise * math.cos(pitch_down) - z * math.sin(pitch_down)
        keep = z > MIN_RANGE_M
        u = position[0] + forward * math.cos(heading) + lateral * math.sin(heading)
        v = -position[2] + forward * math.sin(heading) - lateral * math.cos(heading)
        xyz = torch.stack([u, v, up + float(position[1]) + self.camera_height], dim=-1)[keep]
        self.frames = [*self.frames[-(MAX_FRAMES - 1):], (xyz, colour[keep])]

    @torch.no_grad()
    def render(self, position, heading, width=PANO_W, height=PANO_H):
        """(panorama uint8 (H, W, 3), seen mask) at the position, centred on the heading."""
        stride = max(1, (PANO_W // width) ** 2)     # small panoramas need fewer points
        xyz = torch.cat([f[0][::stride] for f in self.frames])
        rgb = torch.cat([f[1][::stride] for f in self.frames])
        eye = torch.tensor([position[0], -position[2], float(position[1]) + self.camera_height],
                           device=self.device, dtype=torch.float32)
        ray = xyz - eye
        flat = torch.hypot(ray[:, 0], ray[:, 1])
        distance = torch.hypot(flat, ray[:, 2])
        near = distance > MIN_RANGE_M
        ray, flat, distance, rgb = ray[near], flat[near], distance[near], rgb[near]
        azimuth = torch.atan2(ray[:, 1], ray[:, 0]) - heading
        azimuth = torch.remainder(azimuth + math.pi, 2.0 * math.pi) - math.pi
        col = ((1.0 - azimuth / math.pi) / 2.0 * width).long() % width
        row = ((1.0 - torch.atan2(ray[:, 2], flat) / (math.pi / 2)) / 2.0 * height).long()
        row = row.clamp(0, height - 1)
        kept = self._visible(col, row, distance, width, height)
        col, row, distance, rgb = col[kept], row[kept], distance[kept], rgb[kept]
        image = torch.zeros(height, width, 3, device=self.device)
        seen = torch.zeros(height, width, dtype=torch.bool, device=self.device)
        for level in range(LEVELS):
            w, h = width >> level, height >> level
            colour, filled = self._splat(col >> level, row >> level, distance, rgb, w, h)
            colour = colour.repeat_interleave(1 << level, 0).repeat_interleave(1 << level, 1)
            filled = filled.repeat_interleave(1 << level, 0).repeat_interleave(1 << level, 1)
            new = filled & ~seen
            image[new], seen = colour[new], seen | filled
        return image.round().clamp(0, 255).to(torch.uint8).cpu().numpy(), seen.cpu().numpy()

    def _visible(self, col, row, distance, width, height):
        """Drop points lying behind a nearer surface of the coarse depth image."""
        w, h = width >> CULL_LEVEL, height >> CULL_LEVEL
        cell = (row >> CULL_LEVEL) * w + (col >> CULL_LEVEL)
        order = torch.full((w * h,), float("inf"), device=self.device)
        order = order.scatter_reduce(0, cell, distance, "amin")
        return distance <= order[cell] * CULL_RATIO + CULL_M + 0.5 * self._spread(cell, distance, w * h)

    def _spread(self, cell, distance, size):
        """Depth variation inside a coarse cell: slanted floors must not cull themselves."""
        top = torch.zeros(size, device=self.device)
        mean = top.scatter_reduce(0, cell, distance, "mean", include_self=False)
        low = torch.full((size,), float("inf"), device=self.device).scatter_reduce(
            0, cell, distance, "amin")
        return (mean - low)[cell].clamp(max=0.3)

    def _splat(self, col, row, distance, rgb, w, h):
        cell = row * w + col
        nearest = torch.full((w * h,), float("inf"), device=self.device).scatter_reduce(
            0, cell, distance, "amin")
        front = distance <= nearest[cell] * 1.02 + 0.02
        total = torch.zeros(w * h, 3, device=self.device)
        total.index_add_(0, cell[front], rgb[front].float())
        count = torch.zeros(w * h, device=self.device)
        count.index_add_(0, cell[front], torch.ones_like(distance[front]))
        filled = count > 0
        total[filled] /= count[filled, None]
        return total.reshape(h, w, 3), filled.reshape(h, w)


def unseen_share(seen):
    """Share of the always-visible elevation band the cloud cannot fill."""
    height = seen.shape[0]
    half = int(round(BAND_DEG / 180.0 * height))
    band = seen[height // 2 - half:height // 2 + half]
    return float(1.0 - band.mean())
