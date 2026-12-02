"""Development score of a run_lwsp.py output directory (needs --measurements shards).

  python scripts/score_dev.py OUT_DIR SPLIT [--data-root DIR]

Mirrors the official formula. CR's denominator (human-influenced episodes) is scaled from
the full-split count when the run covers only a subset, so subset scores are estimates.
"""
import argparse
import glob
import json
import os
from pathlib import Path

INFLUENCED = {"val_seen": (682, 778), "val_unseen": (1593, 1839)}


def load_rows(output_dir, split):
    rows = []
    for shard in sorted(glob.glob(str(Path(output_dir) / "shards" / f"{split}-*.json"))):
        rows += json.loads(Path(shard).read_text())["rows"]
    return rows


def score_rows(rows, allowance, split):
    """Official formula on measured rows; returns a dict of the reported quantities."""
    n = len(rows)
    if not n:
        raise ValueError("no rows to score")
    adjusted = [max(r["metrics"]["collisions"] - allowance[r["episode_id"]], 0) for r in rows]
    raw = sum(r["metrics"]["success"] for r in rows) / n
    sr = sum(r["metrics"]["success"] > 0 and a == 0 for r, a in zip(rows, adjusted)) / n
    ne = sum(r["metrics"]["distance_to_goal"] for r in rows) / n
    tcr = sum(adjusted) / n
    influenced, total = INFLUENCED[split]
    cr = min(sum(a > 0 for a in adjusted) / (n * influenced / total), 1.0)
    navigation = 0.80 * sr + 0.20 * 3.0 / (3.0 + ne)
    social = 0.75 * (1.0 - cr) + 0.25 / (1.0 + tcr)
    return {"n": n, "score": 100.0 * navigation * (0.70 + 0.30 * social), "SR": sr, "rawSR": raw,
            "NE": ne, "CR": cr, "TCR": tcr, "actions": sum(len(r["actions"]) for r in rows) / n}


def describe(result):
    return ("n={n} score={score:.2f} SR={SR:.3f} rawSR={rawSR:.3f} NE={NE:.2f} CR={CR:.3f} "
            "TCR={TCR:.2f} mean_actions={actions:.0f}").format(**result)


def main():
    work = Path(os.environ.get("W", Path.home() / "Documents/challenge/havln-work"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("split", choices=sorted(INFLUENCED))
    parser.add_argument("--data-root", type=Path, default=work / "data")
    args = parser.parse_args()
    allowance = json.loads((args.data_root / f"HA-R2R-tools/collision_num_{args.split}.json").read_text())
    rows = load_rows(args.output_dir, args.split)
    if not rows:
        raise SystemExit("no shards with rows found")
    print(f"{args.split}: {describe(score_rows(rows, allowance, args.split))}")


if __name__ == "__main__":
    main()
