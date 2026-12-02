"""Label-free choice between several runs of one test episode (no goals, no reference paths).

End places are dead-reckoned from the actions alone (15 degree turns, 0.25 m steps). With three or
more runs, the run whose end place most other runs share (within VOTE_M) wins; ties go to the run
that revisits least and is shortest. With two runs (the submitted one and one regenerated with the
view head) the regenerated run is taken. Measured on val_unseen (judging only, several runs per
episode): one run 0.540, vote of three 0.590, best of three (oracle) 0.646.
"""
import math

import numpy as np

VOTE_M = 2.0


def places(actions):
    x = z = h = 0.0
    out = []
    for action in actions:
        out.append((x, z))
        if action == "TURN_LEFT":
            h += math.pi / 12
        elif action == "TURN_RIGHT":
            h -= math.pi / 12
        elif action == "MOVE_FORWARD":
            x += 0.25 * math.cos(h)
            z -= 0.25 * math.sin(h)
    out.append((x, z))
    return np.array(out)


def revisit(actions):
    """Share of (every 4th) places that come back within 0.6 m of a place visited 8+ samples earlier."""
    points = places(actions)[:-1][::4]
    if len(points) < 3:
        return 0.0
    gap = np.linalg.norm(points[:, None] - points[None], axis=-1)
    return float(np.mean([(gap[i, :max(0, i - 8)] < 0.6).any() for i in range(len(points))]))


def weakness(actions):
    return revisit(actions) + len(actions) / 500


def choose(runs):
    """runs[0] is the submitted run, the rest are regenerated ones; returns the index chosen."""
    if len(runs) == 1:
        return 0
    if len(runs) == 2:
        return 1
    ends = np.array([places(actions)[-1] for actions in runs])
    support = (np.linalg.norm(ends[:, None] - ends[None], axis=-1) < VOTE_M).sum(1)
    weak = [weakness(actions) for actions in runs]
    return max(range(len(runs)), key=lambda i: (support[i], -weak[i]))
