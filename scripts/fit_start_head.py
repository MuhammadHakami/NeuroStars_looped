"""Does the navigator's state at the first decision hold the right start direction?

  python scripts/fit_start_head.py WORK_DIR

Fits, in closed form on training-split episodes only, a System-One head that reads the turn the
route needs (as cos/sin) from the frozen navigator's state at the first decision, then judges it
on val_unseen next to the navigator's own first turn. Validation is never fitted.
"""
import glob
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

RIDGE = (1.0, 10.0, 100.0, 1000.0)
CODE = (32, 128, 512)
VARIANT = "rewritten/level"


def forward(q):
    x, y, z, w = q
    return -(2 * (x * z + w * y)), -(1 - 2 * (x * x + y * y))


def first_direction(path, distance=2.0):
    start = path[0]
    for point in path:
        if math.dist((point[0], point[2]), (start[0], start[2])) >= distance:
            return point[0] - start[0], point[2] - start[2]
    return path[-1][0] - start[0], path[-1][2] - start[2]


def yaw(v):
    return math.degrees(math.atan2(-v[0], -v[1]))


def wrap(a):
    return (a + 180) % 360 - 180


def load(work, split, pattern):
    with gzip.open(work / f"data/HA-R2R/{split}/{split}.json.gz", "rt") as handle:
        episodes = {str(e["episode_id"]): e for e in json.load(handle)["episodes"]}
    states, need, own, scans = [], [], [], []
    for path in sorted(glob.glob(str(work / pattern))):
        for row in json.loads(Path(path).read_text())["rows"]:
            episode = episodes[row["episode_id"]]
            file = work / "first_states" / ("train" if split == "train" else "val") / \
                f"{row['episode_id']}-{VARIANT.replace('/', '-')}.npy"
            if not file.exists():
                continue
            states.append(np.load(file).astype(np.float64))
            need.append(wrap(yaw(first_direction(episode["reference_path"])) - yaw(forward(episode["start_rotation"]))))
            own.append(row[VARIANT]["turn"])
            scans.append(Path(episode["scene_id"]).parent.name)
    return np.stack(states), np.array(need), np.array(own), scans


def error(predicted, need):
    return np.abs((predicted - need + 180) % 360 - 180)


def solve(features, target, strength):
    gram = features @ features.T + strength * np.eye(len(features))
    return features.T @ np.linalg.solve(gram, target)


def main():
    work = Path(sys.argv[1])
    train = load(work, "train", "first_train?.json")
    val = load(work, "val_unseen", "first_val?.json")
    print(f"train {len(train[1])} episodes, val_unseen {len(val[1])} episodes")
    for name, (_, need, own, _) in (("train", train), ("val_unseen", val)):
        e = error(own, need)
        print(f"navigator's own first turn, {name:10s}: within 45 deg {np.mean(e < 45):.2f}  mean error {e.mean():.0f}")
    mean = train[0].mean(0)
    _, scale, directions = np.linalg.svd(train[0] - mean, full_matrices=False)
    target = np.stack([np.cos(np.radians(train[1])), np.sin(np.radians(train[1]))], 1)
    scan_ids = sorted(set(train[3]))
    fold = np.array([scan_ids.index(s) % 5 for s in train[3]])
    for size in CODE:
        basis = directions[:size].T / scale[:size] * math.sqrt(len(mean))
        code_train, code_val = (train[0] - mean) @ basis, (val[0] - mean) @ basis
        for strength in RIDGE:
            held = np.zeros(len(fold))
            for k in range(5):
                weights = solve(code_train[fold != k], target[fold != k], strength)
                out = code_train[fold == k] @ weights
                held[fold == k] = np.degrees(np.arctan2(out[:, 1], out[:, 0]))
            weights = solve(code_train, target, strength)
            out = code_val @ weights
            e_val = error(np.degrees(np.arctan2(out[:, 1], out[:, 0])), val[1])
            e_held = error(held, train[1])
            print(f"head: code {size:3d} ridge {strength:6g} | train scans held out: within 45 {np.mean(e_held < 45):.2f} "
                  f"| val_unseen: within 45 {np.mean(e_val < 45):.2f} mean error {e_val.mean():.0f} "
                  f"| right where navigator is wrong {np.mean(e_val[error(val[2], val[1]) >= 45] < 45):.2f}")


if __name__ == "__main__":
    main()
