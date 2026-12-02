"""Heading of each of the 30 panorama columns and the soft heading target shared by the
view head's fit and the agent (left of the image is the agent's left)."""
import numpy as np

CEN = np.array([-(c - 14.5) * 12.0 for c in range(30)], np.float32)   # degrees left of facing


def pull(turn, width=20.0):
    return np.exp(-0.5 * ((((CEN - turn) + 180) % 360 - 180) / width) ** 2).astype(np.float32)
