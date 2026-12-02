"""DIAGNOSTIC: where inside the navigator does the first-turn decision form, and is the right
direction readable at any layer when the output is wrong?

  python scripts/diag_layers_start.py WORK_DIR

Uses per-layer states saved by diag_first_decision.py --states. For each layer: (1) what the
output head would choose there (lens), (2) a closed-form direction probe fitted on training-split
starts and judged on val_unseen starts.
"""
import glob
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_start_head import error, first_direction, forward, solve, wrap, yaw  # noqa: E402

VARIANT = "rewritten/level"
CODE, RIDGE = 64, 100.0


def load(work, split, pattern, folder):
    with gzip.open(work / f"data/HA-R2R/{split}/{split}.json.gz", "rt") as handle:
        episodes = {str(e["episode_id"]): e for e in json.load(handle)["episodes"]}
    states, need, own, lens = [], [], [], []
    for path in sorted(glob.glob(str(work / pattern))):
        for row in json.loads(Path(path).read_text())["rows"]:
            file = work / "layer_states" / folder / f"{row['episode_id']}-{VARIANT.replace('/', '-')}.npy"
            if not file.exists():
                continue
            episode = episodes[row["episode_id"]]
            states.append(np.load(file).astype(np.float32))
            need.append(wrap(yaw(first_direction(episode["reference_path"])) - yaw(forward(episode["start_rotation"]))))
            own.append(row[VARIANT]["turn"])
            lens.append(row[VARIANT + "/lens"])
    return np.stack(states), np.array(need), np.array(own), np.array(lens)


def group(angle):
    return np.where(np.abs(angle) < 45, 1, np.where(angle > 0, 2, 3))      # forward, left, right


def main():
    work = Path(sys.argv[1])
    train = load(work, "train", "layers_train?.json", "train")
    val = load(work, "val_unseen", "layers_val?.json", "val")
    wrong = error(val[2], val[1]) >= 45
    print(f"train starts {len(train[1])}, val_unseen starts {len(val[1])}, navigator wrong on val {wrong.mean():.2f}")
    target = np.stack([np.cos(np.radians(train[1])), np.sin(np.radians(train[1]))], 1)
    final = val[3][:, -1].argmax(1)
    print("layer | head read-out there: same first action as final, = needed class (val) | probe within 45: val, "
          "on navigator's errors | train-fit")
    for layer in range(train[0].shape[1]):
        lens = val[3][:, layer].argmax(1)
        x, v = train[0][:, layer].astype(np.float64), val[0][:, layer].astype(np.float64)
        mean = x.mean(0)
        _, scale, directions = np.linalg.svd(x - mean, full_matrices=False)
        basis = directions[:CODE].T / (scale[:CODE] + 1e-9) * math.sqrt(len(x))
        weights = solve((x - mean) @ basis, target, RIDGE)
        out = (v - mean) @ basis @ weights
        e = error(np.degrees(np.arctan2(out[:, 1], out[:, 0])), val[1])
        fit = (x - mean) @ basis @ weights
        e_fit = error(np.degrees(np.arctan2(fit[:, 1], fit[:, 0])), train[1])
        print(f"{layer:5d} | {np.mean(lens == final):.2f}  {np.mean(lens == group(val[1])):.2f} | "
              f"{np.mean(e < 45):.2f}  {np.mean(e[wrong] < 45):.2f} | {np.mean(e_fit < 45):.2f}")


if __name__ == "__main__":
    main()
