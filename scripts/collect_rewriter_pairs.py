"""Training data for the instruction rewriter: (HA-R2R train text, original R2R train text) pairs.

  python scripts/collect_rewriter_pairs.py HA_R2R_TRAIN.json.gz R2R_TRAIN.json.gz OUT.json

HA-R2R train episodes are matched to the R2R-CE train episode they were written from: same
episode id, same trajectory id and start positions within 0.3 m. Only the TRAIN split of either
dataset is read; HA-R2R val_seen / val_unseen / test are never used. OUT is a JSON list of
[episode_id, ha_r2r_text, r2r_text] (whitespace collapsed), the input of train_rewriter.py.

This is the exact pairing that produced the submitted rewriter's training file on 2026-11-25
(10,819 pairs, sha256 a7c1a080...d4d369c4); it was first run inline and is kept here unchanged.
R2R-CE train comes from the public HF dataset Datawhale/VLNCE_data
(datasets/R2R_VLNCE_v1-2_preprocessed/train/train.json.gz).
"""
import gzip
import json
import sys

import numpy as np

START_TOLERANCE_M = 0.3


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    ha_path, r2r_path, out_path = sys.argv[1:]
    ha = json.load(gzip.open(ha_path))["episodes"]
    r2r = json.load(gzip.open(r2r_path))["episodes"]
    by_id = {str(e["episode_id"]): e for e in r2r}
    pairs = []
    for episode in ha:
        original = by_id.get(str(episode["episode_id"]))
        if (original and original["trajectory_id"] == episode["trajectory_id"]
                and np.allclose(original["start_position"], episode["start_position"],
                                atol=START_TOLERANCE_M)):
            pairs.append((str(episode["episode_id"]),
                          " ".join(episode["instruction"]["instruction_text"].split()),
                          " ".join(original["instruction"]["instruction_text"].split())))
    print(len(ha), len(r2r), "pairs", len(pairs))
    json.dump(pairs, open(out_path, "w"))


if __name__ == "__main__":
    main()
