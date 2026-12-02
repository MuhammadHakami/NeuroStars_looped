"""The re-rendered panorama must agree with what the camera actually sees."""
import math

import numpy as np

from lwsp.panorama import Stitcher
from lwsp.viewcloud import ViewCloud, unseen_share

SIZE, HALF, EYE = 224, 2.0, 1.25


def room(position, heading):
    """RGB-D of a 4 m square room centred on the origin; every wall has its own colour."""
    slope = (np.arange(SIZE) + 0.5) / SIZE * 2 - 1
    right, down = np.meshgrid(slope, slope)
    c, s = math.cos(heading), math.sin(heading)
    du, dv = c + right * s, s - right * c
    with np.errstate(divide="ignore", invalid="ignore"):
        hits = np.stack([np.where(du > 0, (HALF - position[0]) / du, np.inf),
                         np.where(du < 0, (-HALF - position[0]) / du, np.inf),
                         np.where(dv > 0, (HALF + position[2]) / dv, np.inf),
                         np.where(dv < 0, (-HALF + position[2]) / dv, np.inf),
                         np.where(down > 0, EYE / down, np.inf),
                         np.where(down < 0, -1.5 / down, np.inf)])
    hit = hits.argmin(axis=0)
    colours = np.array([[250, 20, 20], [20, 250, 20], [20, 20, 250], [240, 240, 20],
                        [120, 120, 120], [200, 200, 200]], dtype=np.uint8)
    return colours[hit], (hits.min(axis=0) / 10.0)[..., None]


def full_turn(cloud, position):
    for k in range(24):
        rgb, depth = room(position, math.radians(15 * k))
        cloud.add(rgb, depth, position, math.radians(15 * k))


def stitched(position, heading):
    return Stitcher()([(room(position, heading + math.radians(45 * k))[0], math.radians(45 * k), 0.0)
                       for k in range(8)])


def band(image):
    return image[160:320].astype(int)


def test_rerendered_panorama_matches_the_real_one_after_moving():
    cloud = ViewCloud(EYE, 90, 10.0)
    full_turn(cloud, (0.0, 0.0, 0.0))
    for position, heading in (((0.0, 0.0, 0.0), 0.0), ((0.8, 0.0, -0.5), math.radians(30))):
        image, seen = cloud.render(position, heading)
        assert unseen_share(seen) < 0.02
        wrong = np.abs(band(image) - band(stitched(position, heading))).max(axis=2) > 40
        assert wrong.mean() < 0.05


def test_one_view_leaves_three_quarters_unseen():
    cloud = ViewCloud(EYE, 90, 10.0)
    rgb, depth = room((0.0, 0.0, 0.0), 0.0)
    cloud.add(rgb, depth, (0.0, 0.0, 0.0), 0.0)
    _, seen = cloud.render((0.0, 0.0, 0.0), 0.0)
    assert 0.70 < unseen_share(seen) < 0.80
