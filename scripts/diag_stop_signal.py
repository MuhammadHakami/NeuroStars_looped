"""Development diagnostic (train split only): does the frozen navigator already know when the
goal is reached, and does remembering its answers over time help?

  python scripts/diag_stop_signal.py OUT_DIR [OUT_DIR ...]

Reads rows written by run_lwsp.py --explain --measurements DISTANCE_TO_GOAL SUCCESS COLLISIONS.
Every decision is labelled by the simulator's distance to the goal at that moment (< 3 m).
Probes are fitted in closed form (ridge) and scored on held-out scans.
"""
import json
import sys
from pathlib import Path

import numpy as np

GOAL_M = 3.0
FOLDS = 5
RIDGE = (10.0, 100.0, 1000.0)


def load(folders):
    episodes = []
    for folder in map(Path, folders):
        for shard in sorted(folder.glob("**/partial/*.json")):
            if not shard.name.startswith("train-"):
                raise SystemExit(f"{shard}: only the train split may be used to fit a decision head")
            for row in json.loads(shard.read_text())["rows"]:
                states = np.load(shard.parent.parent / "states" / f"{row['episode_id']}.npy")
                episodes.append({"scan": shard.stem, "row": row, "states": states.astype(np.float32)})
    return episodes


def auc(score, label):
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    positive = label.sum()
    negative = len(label) - positive
    if not positive or not negative:
        return float("nan")
    return (ranks[label].sum() - positive * (positive + 1) / 2) / (positive * negative)


def table(episodes):
    """One line per decision: scalar readings, clock, label, episode index."""
    lines, states = [], []
    for index, episode in enumerate(episodes):
        row, best, mean = episode["row"], -1e9, 0.0
        total = len(row["actions"])
        for k, decision in enumerate(row["decisions"]):
            step = min(decision["step"], total - 1)
            stop = [four[0] for four in decision["four"]]
            best = max(best, stop[0])
            mean += (stop[0] - mean) / (k + 1)
            lines.append((index, step, k, stop[0], max(stop[:8]), best, mean,
                          row["places"][step][3] < GOAL_M))
            states.append(episode["states"][k])
    return np.array(lines, dtype=np.float64), np.stack(states)


def ridge_scores(features, label, group, strength):
    """Held-out scores of a closed-form ridge probe, folds split by episode group."""
    scores = np.zeros(len(label))
    for fold in range(FOLDS):
        test = group % FOLDS == fold
        mean, scale = features[~test].mean(0), features[~test].std(0) + 1e-6
        train = (features[~test] - mean) / scale
        target = label[~test] * 2.0 - 1.0
        gram = train @ train.T + strength * np.eye(len(train))
        weights = train.T @ np.linalg.solve(gram, target - target.mean())
        scores[test] = (features[test] - mean) / scale @ weights
    return scores


def main():
    episodes = load(sys.argv[1:])
    lines, states = table(episodes)
    label = lines[:, 7] > 0
    scans = sorted({e["scan"] for e in episodes})
    group = np.array([scans.index(episodes[int(i)]["scan"]) for i in lines[:, 0]])
    rows = [e["row"] for e in episodes]
    success = np.mean([r["metrics"]["success"] for r in rows])
    passed = np.mean([min(p[3] for p in r["places"]) < GOAL_M for r in rows])
    print(f"episodes {len(rows)}  scans {len(scans)}  decisions {len(label)}  at goal {label.mean():.3f}")
    print(f"success {success:.3f}   ever within {GOAL_M} m {passed:.3f}")
    for name, column in (("stop logp now", 3), ("max stop logp in plan[:8]", 4),
                         ("running max", 5), ("running mean", 6), ("clock (step)", 1)):
        print(f"AUC {name:28s} {auc(lines[:, column], label):.3f}")
    clock = np.stack([lines[:, 1], lines[:, 2], np.log1p(lines[:, 1])], 1)
    for name, features in (("state", states), ("state + clock", np.hstack([states, clock])),
                           ("state + clock + stop memory", np.hstack([states, clock, lines[:, 3:7]]))):
        best = max((auc(ridge_scores(features, label, group, s), label), s) for s in RIDGE)
        print(f"AUC ridge probe on {name:28s} {best[0]:.3f} (ridge {best[1]:g})")


if __name__ == "__main__":
    main()
