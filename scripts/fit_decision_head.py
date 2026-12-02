"""Fit and judge the temporal decision head on recorded training-split episodes (no simulator).

  python scripts/fit_decision_head.py OUT_DIR [OUT_DIR ...] [--save HEAD.npz]

Episodes come from run_lwsp.py --split train --explain --measurements DISTANCE_TO_GOAL SUCCESS
COLLISIONS. A head may only cut an episode short at one of its decisions, so each variant is
scored by replaying the recorded positions; scans are held out in turn.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lwsp.decision_head import answer, episode_features, fit_answer, fit_projection  # noqa: E402

GOAL_M = 3.0
FOLDS = 5
CODE_SIZES = (0, 16, 64)
STRENGTHS = (30.0, 300.0)
ROUNDS = 3                      # looped re-weighting of the decisions that cost episodes


def load(folders, split="train"):
    episodes = []
    for folder in map(Path, folders):
        for shard in sorted(folder.glob("**/partial/*.json")):
            if not shard.name.startswith(split + "-"):
                raise SystemExit(f"{shard}: expected the {split} split")
            for row in json.loads(shard.read_text())["rows"]:
                if not row.get("decisions"):
                    continue
                last = len(row["actions"]) - 1
                steps = np.array([min(d["step"], last) for d in row["decisions"]])
                episodes.append({
                    "scan": shard.stem, "id": row["episode_id"], "steps": steps,
                    "states": np.load(shard.parent.parent / "states" / f"{row['episode_id']}.npy"
                                      ).astype(np.float64),
                    "fours": [d["four"] for d in row["decisions"]],
                    "distance": np.array([p[3] for p in row["places"]]),
                    "bumps": np.cumsum(row["bumps"]), "final": row["metrics"]})
    return episodes


def outcome(episode, cut):
    """(success, distance) if the episode stops before the action at index `cut` (None: as run)."""
    if cut is None:
        return episode["final"]["success"] > 0 and episode["final"]["collisions"] == 0, \
            episode["final"]["distance_to_goal"]
    distance = episode["distance"][cut - 1] if cut else episode["distance"][0]
    clean = cut == 0 or episode["bumps"][cut - 1] == 0
    return distance < GOAL_M and clean, distance


def report(name, episodes, cuts):
    results = [outcome(e, c) for e, c in zip(episodes, cuts)]
    success = np.mean([r[0] for r in results])
    error = np.mean([r[1] for r in results])
    print(f"{name:44s} SR {success:.3f}  NE {error:.2f}  nav {100 * (0.8 * success + 0.6 / (3 + error)):.1f}")
    return 100 * (0.8 * success + 0.6 / (3 + error))


def first_cut(episode, scores, threshold):
    hits = np.flatnonzero(scores > threshold)
    return int(episode["steps"][hits[0]]) if len(hits) else None


def oracle_cut(episode):
    good = [int(s) for s in episode["steps"] if outcome(episode, int(s))[0]]
    return None if outcome(episode, None)[0] or not good else good[-1]


def held_out_scores(episodes, size, strength, rounds=ROUNDS):
    """Scores for every decision from heads fitted without that decision's scan."""
    scans = sorted({e["scan"] for e in episodes})
    scores = [None] * len(episodes)
    for fold in range(FOLDS):
        test = [i for i, e in enumerate(episodes) if scans.index(e["scan"]) % FOLDS == fold]
        train = [i for i in range(len(episodes)) if i not in set(test)]
        head = fit(episodes, train, size, strength, rounds)
        for i in test:
            scores[i] = answer(head["answer"], features_of(episodes[i], head["projection"]))
    return scores


def features_of(episode, projection):
    return episode_features(episode["states"], episode["fours"], episode["steps"], projection)


def targets_of(episode):
    return np.array([float(outcome(episode, int(s))[0]) for s in episode["steps"]])


def fit(episodes, chosen, size, strength, rounds=ROUNDS):
    states = np.concatenate([episodes[i]["states"] for i in chosen])
    projection = fit_projection(states, size) if size else (np.zeros(states.shape[1]),
                                                           np.zeros((states.shape[1], 0)))
    features = [features_of(episodes[i], projection) for i in chosen]
    targets = [targets_of(episodes[i]) for i in chosen]
    weights = [np.ones(len(t)) for t in targets]
    for _ in range(rounds):
        head = fit_answer(np.concatenate(features), np.concatenate(targets), strength,
                          np.concatenate(weights))
        threshold = best_threshold([episodes[i] for i in chosen], [answer(head, f) for f in features])
        for k, i in enumerate(chosen):              # looped adjustment: weigh the faulty decision
            scores = answer(head, features[k])
            wrong = (scores > threshold) != (targets[k] > 0)
            cut = first_cut(episodes[i], scores, threshold)
            if not outcome(episodes[i], cut)[0] and targets[k].any():
                weights[k] = weights[k] + 2.0 * wrong
    return {"projection": projection, "answer": head, "threshold": threshold}


def best_threshold(episodes, scores):
    candidates = np.quantile(np.concatenate(scores), np.linspace(0.5, 0.995, 60))
    def value(threshold):
        results = [outcome(e, first_cut(e, s, threshold)) for e, s in zip(episodes, scores)]
        return np.mean([r[0] for r in results]) * 0.8 + 0.6 / (3 + np.mean([r[1] for r in results]))
    return float(max(candidates, key=value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--judge", nargs="*", default=[],
                        help="val_unseen folders: judged only, never fitted (threshold from train)")
    args = parser.parse_args()
    episodes = load(args.folders)
    decisions = sum(len(e["steps"]) for e in episodes)
    print(f"episodes {len(episodes)}  scans {len({e['scan'] for e in episodes})}  decisions {decisions}")
    report("as run (released stop rule)", episodes, [None] * len(episodes))
    report("best possible cut at a decision", episodes, [oracle_cut(e) for e in episodes])
    best = None
    for size in CODE_SIZES:
        for strength in STRENGTHS:
            for rounds in (1, ROUNDS):
                scores = held_out_scores(episodes, size, strength, rounds)
                threshold = best_threshold(episodes, scores)
                value = report(f"head: state code {size}, ridge {strength:g}, rounds {rounds}", episodes,
                               [first_cut(e, s, threshold) for e, s in zip(episodes, scores)])
                best = max(best or (value, size, strength, rounds), (value, size, strength, rounds))
    print("best held-out variant", best)
    head = fit(episodes, list(range(len(episodes))), *best[1:])
    if args.judge:
        unseen = load(args.judge, "val_unseen")
        print(f"--- val_unseen (judged only): episodes {len(unseen)}")
        report("as run (released stop rule)", unseen, [None] * len(unseen))
        report("best possible cut at a decision", unseen, [oracle_cut(e) for e in unseen])
        scores = [answer(head["answer"], features_of(e, head["projection"])) for e in unseen]
        report("head fitted on train, train threshold", unseen,
               [first_cut(e, s, head["threshold"]) for e, s in zip(unseen, scores)])
        flat, goal = np.concatenate(scores), np.concatenate([targets_of(e) for e in unseen]) > 0
        order = np.argsort(flat)
        ranks = np.empty(len(flat))
        ranks[order] = np.arange(1, len(flat) + 1)
        print(f"decisions {len(flat)}  at goal {goal.mean():.3f}  AUC of the head "
              f"{(ranks[goal].sum() - goal.sum() * (goal.sum() + 1) / 2) / (goal.sum() * (~goal).sum()):.3f}")
        stop = np.concatenate([[f[0][0] for f in e["fours"]] for e in unseen])
        order = np.argsort(stop)
        ranks[order] = np.arange(1, len(stop) + 1)
        print(f"AUC of the navigator's own stop probability "
              f"{(ranks[goal].sum() - goal.sum() * (goal.sum() + 1) / 2) / (goal.sum() * (~goal).sum()):.3f}")
    if args.save:
        np.savez(args.save, mean=head["projection"][0], basis=head["projection"][1],
                 threshold=head["threshold"], **{"answer_" + k: v for k, v in head["answer"].items()})
        print("saved", args.save)


if __name__ == "__main__":
    main()
