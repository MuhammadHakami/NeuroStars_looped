"""Height-map faults found on validation runs must stay fixed."""
import numpy as np

from lwsp.layout import CENTER
from lwsp.perception import FINE_M, OccupancyMemory


def floor_memory(drop=()):
    memory = OccupancyMemory((0.0, 0.0, 0.0), 1.25, 90, 10.0)
    here = np.array([0.0, 0.0])
    forward, lateral = np.meshgrid(np.arange(-40, 41) * FINE_M, np.arange(-40, 41) * FINE_M)
    height = np.zeros(forward.size, dtype=np.float32)
    for f, l in drop:
        height[(np.abs(forward.ravel() - f) < 0.01) & (np.abs(lateral.ravel() - l) < 0.01)] = -1.0
    memory._store(here, 0.0, forward.ravel() + 0.01, lateral.ravel() + 0.01, height)
    return memory


def blocked_ahead(memory):
    blocked, _ = memory.window((0.0, 0.0, 0.0))
    return bool(blocked[CENTER + 3:CENTER + 9, CENTER - 1:CENTER + 2].any())


def test_flat_floor_is_free():
    assert not blocked_ahead(floor_memory())


def test_mesh_hole_in_a_doorway_is_not_a_step():
    assert not blocked_ahead(floor_memory([(0.5, 0.0), (0.5, 0.05), (0.55, 0.0)]))


def test_real_ledge_still_blocks():
    ledge = [(0.5 + 0.05 * i, 0.05 * j) for i in range(6) for j in range(-6, 7)]
    assert blocked_ahead(floor_memory(ledge))
