"""Turn one planning problem into the policy's token fields. No planning happens here."""
import numpy as np

from .layout import CENTER, CMD_NONE, FIELDS, GRID, HEADINGS

N_FIELDS = len(FIELDS)


def tokenize(blocked, source, heading_bin, command, final, unseen=None, tilt=0):
    """blocked/source: (GRID, GRID) boolean arrays indexed [u, v], agent at the centre.

    The outer ring is always blocked (it has no neighbours to read), and the agent's own
    cell is always free so a route out exists even when something is very close.
    Returns a (GRID*GRID + HEADINGS + 1, N_FIELDS) integer array: cells, one candidate token
    per heading (indexed by left turns from the current heading), then the agent token.
    """
    blocked = np.array(blocked, dtype=bool)
    source = np.array(source, dtype=bool)
    if blocked.shape != (GRID, GRID) or source.shape != (GRID, GRID):
        raise ValueError(f"expected {GRID}x{GRID} grids")
    if not 0 <= int(heading_bin) < HEADINGS:
        raise ValueError("heading bin out of range")
    blocked[0, :] = blocked[-1, :] = blocked[:, 0] = blocked[:, -1] = True
    blocked[CENTER, CENTER] = False
    source = source & ~blocked
    unseen = np.zeros((GRID, GRID), dtype=bool) if unseen is None else np.array(unseen, dtype=bool)
    if unseen.shape != (GRID, GRID):
        raise ValueError(f"expected {GRID}x{GRID} grids")
    unseen[CENTER, CENTER] = False
    tokens = np.zeros((GRID * GRID + HEADINGS + 1, N_FIELDS), dtype=np.int64)
    u, v = np.meshgrid(np.arange(GRID), np.arange(GRID), indexing="ij")
    cells = tokens[:GRID * GRID]
    tokens[:, 10] = HEADINGS
    for k in range(HEADINGS):
        tokens[GRID * GRID + k] = (2, CENTER, CENTER, 0, 0, (int(heading_bin) + k) % HEADINGS,
                                   CMD_NONE, 0, 0, 0, k)
    cells[:, 1], cells[:, 2] = u.ravel(), v.ravel()
    cells[:, 3], cells[:, 4] = blocked.ravel(), source.ravel()
    cells[:, 5], cells[:, 6] = HEADINGS, CMD_NONE
    cells[:, 8] = unseen.ravel()
    tokens[-1] = (1, CENTER, CENTER, 0, 0, int(heading_bin), int(command), int(bool(final)), 0,
                  int(tilt), HEADINGS)
    return tokens
