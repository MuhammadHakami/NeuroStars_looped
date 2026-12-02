"""Faults found in the two-height map on the 187 untuned validation episodes must stay fixed."""
import math

import numpy as np
import pytest

from lwsp.heightmap import HeightMemory
from lwsp.layout import CENTER

CAMERA, HFOV, FAR, SIZE = 1.25, 90.0, 10.0, 256


VISIBLE = range(14, 16)        # the level camera sees the floor only beyond its 1.25 m height


def render(boxes, position=(0.0, 0.0, 0.0), floor=0.0):
    """Depth image of a floor plane and axis-aligned vertical panels facing the agent.
    boxes: (forward distance, left, right, bottom, top), heights absolute, agent facing +X."""
    slope = (np.arange(SIZE) + 0.5) / SIZE * 2.0 - 1.0
    right, down = np.meshgrid(slope, slope)
    depth = np.full((SIZE, SIZE), FAR)
    with np.errstate(divide="ignore"):
        ground = np.where(down > 0, (position[1] + CAMERA - floor) / np.maximum(down, 1e-9), FAR)
    depth = np.minimum(depth, ground)
    for ahead, lo, hi, bottom, top in boxes:
        z = ahead - position[0]
        if z <= 0.05:
            continue
        lateral, height = right * z, position[1] + CAMERA - down * z
        hit = (lateral >= lo) & (lateral <= hi) & (height >= bottom) & (height <= top)
        depth = np.where(hit, np.minimum(depth, z), depth)
    return depth / FAR


def memory():
    return HeightMemory((0.0, 0.0, 0.0), CAMERA, HFOV, FAR)


def blocked_ahead(m, position=(0.0, 0.0, 0.0), reach=range(3, 12)):
    blocked, _ = m.window(position)
    return bool(blocked[[CENTER + k for k in reach], CENTER].any())


def test_open_floor_is_free_and_a_wall_blocks():
    m = memory()
    m.integrate(render([]), (0.0, 0.0, 0.0), 0.0)
    assert not blocked_ahead(m, reach=VISIBLE)
    m = memory()
    m.integrate(render([(0.8, -1.0, 1.0, 0.0, 2.0)]), (0.0, 0.0, 0.0), 0.0)
    assert blocked_ahead(m)


def test_lintel_above_the_agent_does_not_block_after_walking_down():
    """Body height on the upper floor, 2.0 m above the lower one."""
    m = memory()
    m.integrate(render([(1.45, -1.0, 1.0, 1.3, 1.65)], floor=-0.7), (0.0, 0.0, 0.0), 0.0)
    low = (0.0, -0.7, 0.0)
    m.integrate(render([(1.45, -1.0, 1.0, 1.3, 1.65)], low, floor=-0.7), low, 0.0)
    assert not blocked_ahead(m, low, reach=VISIBLE)


@pytest.mark.parametrize("leaves", [False, True])
def test_a_person_blocks_only_while_there(leaves):
    m = memory()
    person = [(1.5, -0.25, 0.25, 0.0, 1.7)]
    m.integrate(render(person), (0.0, 0.0, 0.0), 0.0)
    assert blocked_ahead(m, reach=VISIBLE)
    m.integrate(render([] if leaves else person), (0.0, 0.0, 0.0), 0.0)
    assert blocked_ahead(m, reach=VISIBLE) is (not leaves)


def test_a_bump_is_never_erased():
    m = memory()
    m.mark_bump((0.0, 0.0, 0.0), 0.0)
    m.integrate(render([]), (0.0, 0.0, 0.0), 0.0)
    assert blocked_ahead(m, reach=range(2, 4))


def test_pitched_view_agrees_with_the_level_view():
    m = memory()
    pitch = math.radians(30.0)
    slope = (np.arange(SIZE) + 0.5) / SIZE * 2.0 - 1.0
    _, down = np.meshgrid(slope, slope)
    angle = np.sin(pitch) + down * np.cos(pitch)
    depth = np.where(angle > 1e-6, CAMERA / np.maximum(angle, 1e-9), FAR)
    m.integrate(np.minimum(depth, FAR) / FAR, (0.0, 0.0, 0.0), 0.0, pitch)
    assert not blocked_ahead(m, reach=range(4, 12))


@pytest.mark.parametrize("lateral,clear", [(0.10, False), (0.35, True)])
def test_step_clear_depends_on_the_gap_beside_the_step(lateral, clear):
    m = memory()
    panel = [(1.5, lateral, lateral + 0.3, 0.0, 1.7)]
    m.integrate(render(panel), (0.0, 0.0, 0.0), 0.0)
    assert m.step_clear((1.2, 0.0, 0.0), 0.0) is clear
    assert m.step_clear((0.0, 0.0, 0.0), 0.0)


@pytest.mark.parametrize("bottom,passes", [(1.65, False), (1.85, True)])
def test_headroom_matches_the_navmesh(bottom, passes):
    m = memory()
    m.integrate(render([(1.5, -1.0, 1.0, bottom, bottom + 0.2)]), (0.0, 0.0, 0.0), 0.0)
    assert blocked_ahead(m, reach=VISIBLE) is (not passes)
