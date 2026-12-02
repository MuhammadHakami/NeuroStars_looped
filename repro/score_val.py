"""Score a validation run of the agent with the official formula (judging only).

  python repro/score_val.py RUN_DIR [REFERENCE_RUN_DIR ...]

RUN_DIR is the output of repro/run_agent.sh with --measurements (rows in */partial/*.json).
With reference runs, every run is also scored on the episodes all of them share; with exactly two
runs, a paired bootstrap over those episodes (2,000 resamples, seed 0) gives a 95% interval of the
score difference. The formula and the per-episode collision allowance mirror the CodaBench scorer
(scripts/score_dev.py); subset CR is scaled from the full-split share of human-influenced episodes.
"""
import glob
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_dev import describe, score_rows  # noqa: E402

SPLIT = "val_unseen"
RESAMPLES = 2000


def rows_of(folder):
    rows = {}
    for path in sorted(glob.glob(f"{folder}/*/partial/{SPLIT}-*.json") + glob.glob(f"{folder}/partial/{SPLIT}-*.json")):
        for row in json.loads(Path(path).read_text())["rows"]:
            if row.get("actions") and "metrics" in row:
                rows.setdefault(row["episode_id"], row)
    return rows


def paired_interval(first, second, episodes, allowance):
    """95% bootstrap interval of score(first) - score(second), resampling the shared episodes."""
    def score(rows, sample):
        return score_rows([rows[e] for e in sample], allowance, SPLIT)["score"]
    rng = random.Random(0)
    differences = []
    for _ in range(RESAMPLES):
        sample = [rng.choice(episodes) for _ in episodes]
        differences.append(score(first, sample) - score(second, sample))
    differences.sort()
    return (score(first, episodes) - score(second, episodes),
            differences[int(0.025 * RESAMPLES)], differences[int(0.975 * RESAMPLES) - 1])


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    work = Path(os.environ.get("W", Path.home() / "Documents/challenge/havln-work"))
    allowance = json.loads((work / f"data/HA-R2R-tools/collision_num_{SPLIT}.json").read_text())
    runs = {folder: rows_of(folder) for folder in sys.argv[1:]}
    for folder, rows in runs.items():
        print(f"{folder}: {describe(score_rows(list(rows.values()), allowance, SPLIT))}")
    if len(runs) > 1:
        shared = set.intersection(*(set(rows) for rows in runs.values()))
        print(f"on the {len(shared)} shared episodes:")
        for folder, rows in runs.items():
            print(f"  {folder}: {describe(score_rows([rows[e] for e in sorted(shared)], allowance, SPLIT))}")
        if len(runs) == 2:
            first, second = runs.values()
            gap, low, high = paired_interval(first, second, sorted(shared), allowance)
            print(f"score difference (first - second): {gap:+.2f}, paired 95% interval {low:+.2f} .. {high:+.2f}")


if __name__ == "__main__":
    main()
