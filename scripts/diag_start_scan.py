"""DIAGNOSTIC: score the 8 start views with StreamVLN under real, neutral and swapped text.

  python scripts/diag_start_scan.py VIEWS_DIR OUT.json --source SRC --model CKPT --tokenizer TOK

Stores the log-probabilities of (forward, left, right, stop) per view and text. Rules are graded
elsewhere; nothing is fitted here. Resumable.
"""
import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag_layers import Tracer  # noqa: E402
from streamvln_server import Shared  # noqa: E402

NEUTRAL = "Follow the route."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("views", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True)
    args = parser.parse_args()
    shared = Shared(SimpleNamespace(source=args.source, model=args.model, tokenizer=args.tokenizer,
                                    device="cuda:0", num_frames=32, num_history=8, sessions=1))
    tracer = Tracer(shared)
    texts = json.loads((args.views / "texts.json").read_text())
    truth = json.loads((args.views / "truth.json").read_text())
    keys = [k for k in sorted(texts, key=int) if truth[k]["turn"] is not None]
    random.Random(1).shuffle(keys)              # a partial run is still a fair sample
    rng = random.Random(0)
    done = json.loads(args.out.read_text()) if args.out.exists() else {}
    for n, k in enumerate(keys):
        other = rng.choice([j for j in keys if truth[j]["scan"] != truth[k]["scan"]])
        if k in done:
            continue
        row = {"real": [], "neutral": [], "swapped": []}
        for view in range(8):
            rgb = np.asarray(Image.open(args.views / f"{k}_{view}.jpg").convert("RGB"))
            for name, text in (("real", texts[k]), ("neutral", NEUTRAL), ("swapped", texts[other])):
                logits = torch.tensor(tracer.run(text, rgb)["logits"])
                row[name].append([round(float(x), 4) for x in logits.log_softmax(-1)])
        done[k] = row
        if n % 5 == 4:
            args.out.write_text(json.dumps(done))
    args.out.write_text(json.dumps(done))
    print("done", len(done), flush=True)


if __name__ == "__main__":
    main()
