"""Start-direction head: keep the navigator's first choice, or take its second one?

  python scripts/fit_pair_head.py WORK_DIR

At the first decision the navigator is asked twice: as usual (choice A) and with the 90 degrees
around A hidden (choice B). The head answers one fixed question, "is A wrong?", from the
navigator's states of both calls. Its weights are solved in closed form (ridge) on training-split
starts; val_unseen is only judged. Reports first-turn accuracy for A alone, and for A/B chosen
by the head with a threshold picked on training starts.
"""
import glob
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_start_head import error, first_direction, forward, wrap, yaw  # noqa: E402

LAYERS = (16, 18, 24, 32)
CODES = (8, 32)
RIDGES = (10.0, 100.0, 1000.0)


def load(work, split, pattern, folder):
    with gzip.open(work / f"data/HA-R2R/{split}/{split}.json.gz", "rt") as handle:
        episodes = {str(e["episode_id"]): e for e in json.load(handle)["episodes"]}
    first, second, need, a, b, extra, scans = [], [], [], [], [], [], []
    for path in sorted(glob.glob(str(work / pattern))):
        for row in json.loads(Path(path).read_text())["rows"]:
            base = work / "pair_states" / folder
            files = base / f"{row['episode_id']}-rewritten-level.npy", base / f"{row['episode_id']}-masked.npy"
            if "masked" not in row or not all(f.exists() for f in files):
                continue
            episode = episodes[row["episode_id"]]
            first.append(np.load(files[0]).astype(np.float32)[list(LAYERS)])
            second.append(np.load(files[1]).astype(np.float32)[list(LAYERS)])
            need.append(wrap(yaw(first_direction(episode["reference_path"])) - yaw(forward(episode["start_rotation"]))))
            a.append(row["rewritten/level"]["turn"])
            b.append(row["masked"]["turn"])
            fa, fb = sorted(row["rewritten/level"]["four"], reverse=True), sorted(row["masked"]["four"], reverse=True)
            extra.append([fa[0] - fa[1], fb[0] - fb[1], abs(wrap(b[-1] - a[-1])) / 180, abs(a[-1]) / 180,
                          sum(row["masked"]["costs"][:8]) / 8])
            scans.append(Path(episode["scene_id"]).parent.name)
    return (np.stack(first), np.stack(second), np.array(need), np.array(a), np.array(b),
            np.array(extra), scans)


def auc(score, label):
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    return (ranks[label].sum() - label.sum() * (label.sum() + 1) / 2) / (label.sum() * (~label).sum())


def features(data, basis, size, use):
    parts = [data[5]] if "scalars" in use else []
    for k in range(len(LAYERS)):
        mean, directions = basis[k]
        if "A" in use:
            parts.append((data[0][:, k] - mean) @ directions[:, :size])
        if "B" in use:
            parts.append((data[1][:, k] - mean) @ directions[:, :size])
        if "diff" in use:
            parts.append((data[1][:, k] - data[0][:, k]) @ directions[:, :size])
    return np.hstack(parts)


def ridge(x, y, strength):
    mean, scale = x.mean(0), x.std(0) + 1e-6
    z = (x - mean) / scale
    weights = np.linalg.solve(z.T @ z + strength * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return lambda q: (q - mean) / scale @ weights + y.mean()


def accuracy(data, switch):
    turn = np.where(switch, data[4], data[3])
    return float(np.mean(error(turn, data[2]) < 45))


def main():
    work = Path(sys.argv[1])
    train = load(work, "train", "pair_train?.json", "train")
    val = load(work, "val_unseen", "pair_val?.json", "val")
    wrong_t, wrong_v = error(train[3], train[2]) >= 45, error(val[3], val[2]) >= 45
    print(f"train starts {len(wrong_t)} (A wrong {wrong_t.mean():.2f}), val_unseen starts {len(wrong_v)} (A wrong {wrong_v.mean():.2f})")
    for name, data, wrong in (("train", train, wrong_t), ("val_unseen", val, wrong_v)):
        print(f"{name:10s} A alone {accuracy(data, np.zeros(len(wrong), bool)):.3f} | B right when A wrong "
              f"{np.mean(error(data[4], data[2])[wrong] < 45):.2f} | perfect switching {accuracy(data, wrong):.3f}")
    basis = []
    for k in range(len(LAYERS)):
        x = np.concatenate([train[0][:, k], train[1][:, k]]).astype(np.float64)
        mean = x.mean(0)
        _, scale, directions = np.linalg.svd(x - mean, full_matrices=False)
        basis.append((mean, directions[:max(CODES)].T / scale[:max(CODES)] * math.sqrt(len(x))))
    scan_ids = sorted(set(train[6]))
    fold = np.array([scan_ids.index(s) % 5 for s in train[6]])
    for use in (("scalars",), ("A",), ("A", "B"), ("A", "B", "diff", "scalars")):
        for size in CODES:
            for strength in RIDGES:
                x, v = features(train, basis, size, use), features(val, basis, size, use)
                held = np.zeros(len(fold))
                for f in range(5):
                    held[fold == f] = ridge(x[fold != f], wrong_t[fold != f].astype(float), strength)(x[fold == f])
                cuts = np.quantile(held, np.linspace(0.5, 0.99, 50))
                cut = max(cuts, key=lambda c: accuracy(train, held > c))
                score = ridge(x, wrong_t.astype(float), strength)(v)
                print(f"{'+'.join(use):18s} code {size:2d} ridge {strength:6g} | train held-out AUC {auc(held, wrong_t):.2f} "
                      f"acc {accuracy(train, held > cut):.3f} | val AUC {auc(score, wrong_v):.2f} acc {accuracy(val, score > cut):.3f} "
                      f"switched {np.mean(score > cut):.2f}")
                if "scalars" in use and len(use) == 1:
                    break
            if "scalars" in use and len(use) == 1:
                break


if __name__ == "__main__":
    main()
