"""Stratified K-fold comparison of measured configurations (development only).

  python scripts/cv_dev.py SPLIT NAME=OUT_DIR [NAME=OUT_DIR ...] [--folds 5]

Episodes common to all configurations are stratified by (scan, route-length tercile) and
dealt into folds. For each fold the configuration that scores best on the other folds is
selected and scored on the held-out fold, which estimates how well "pick the best on the
sample" transfers to unseen episodes. Also prints per-stratum scores for failure analysis.
"""
import argparse
import gzip
import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_dev import INFLUENCED, describe, load_rows, score_rows  # noqa: E402


def strata_of(episodes, ids):
    lengths = sorted(episodes[i]["info"]["geodesic_distance"] for i in ids)
    cuts = (lengths[len(lengths) // 3], lengths[2 * len(lengths) // 3])
    band = lambda d: "short" if d < cuts[0] else "mid" if d < cuts[1] else "long"  # noqa: E731
    return {i: (Path(episodes[i]["scene_id"]).parent.name,
                band(episodes[i]["info"]["geodesic_distance"])) for i in ids}


def deal_folds(strata, folds):
    """Deterministic stratified assignment: deal each stratum round-robin across folds."""
    groups = defaultdict(list)
    for episode_id, key in strata.items():
        groups[key].append(episode_id)
    fold_of, cursor = {}, 0
    for key in sorted(groups):
        for episode_id in sorted(groups[key], key=int):
            fold_of[episode_id] = cursor % folds
            cursor += 1
    return fold_of


def main():
    work = Path(os.environ.get("W", Path.home() / "Documents/challenge/havln-work"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=sorted(INFLUENCED))
    parser.add_argument("configs", nargs="+", help="NAME=OUT_DIR")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--data-root", type=Path, default=work / "data")
    args = parser.parse_args()
    data = args.data_root
    allowance = json.loads((data / f"HA-R2R-tools/collision_num_{args.split}.json").read_text())
    dataset = json.load(gzip.open(data / f"HA-R2R/{args.split}/{args.split}.json.gz", "rt"))
    episodes = {str(e["episode_id"]): e for e in dataset["episodes"]}
    runs = {}
    for item in args.configs:
        name, _, directory = item.partition("=")
        runs[name] = {r["episode_id"]: r for r in load_rows(directory, args.split)}
        if not runs[name]:
            raise SystemExit(f"{name}: no measured shards in {directory}")
    ids = sorted(set.intersection(*(set(r) for r in runs.values())), key=int)
    if len(ids) < args.folds:
        raise SystemExit(f"only {len(ids)} common episodes")
    strata = strata_of(episodes, ids)
    fold_of = deal_folds(strata, args.folds)
    score = lambda name, subset: score_rows([runs[name][i] for i in subset], allowance, args.split)  # noqa: E731

    print(f"{args.split}: {len(ids)} common episodes, {args.folds} stratified folds")
    for name in runs:
        print(f"  {name:12s} {describe(score(name, ids))}")
    held_out = []
    for fold in range(args.folds):
        train = [i for i in ids if fold_of[i] != fold]
        test = [i for i in ids if fold_of[i] == fold]
        best = max(runs, key=lambda name: score(name, train)["score"])
        held_out.append(score(best, test)["score"])
        print(f"  fold {fold}: selected {best}, held-out score {held_out[-1]:.2f} (n={len(test)})")
    spread = statistics.stdev(held_out) if len(held_out) > 1 else 0.0
    print(f"  cross-validated score {statistics.mean(held_out):.2f} +/- {spread:.2f}")
    for band in ("short", "mid", "long"):
        subset = [i for i in ids if strata[i][1] == band]
        if subset:
            print(f"  routes {band:5s} " + "  ".join(
                f"{name}: {score(name, subset)['score']:.1f} (SR {score(name, subset)['SR']:.2f})"
                for name in runs))


if __name__ == "__main__":
    main()
