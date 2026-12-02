"""DIAGNOSTIC: attribute StreamVLN's start-direction errors to vision, language or action head.

  python scripts/diag_attribution.py VIEWS_DIR OUT.json

Replaces one input at a time and records the first proposed action. Validation only.
"""
import argparse
import json
import math
import random
import re
import time
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
from PIL import Image

CENTRES = [0, 45, 90, 135, 180, -135, -90, -45]


def command_for(turn):
    if abs(turn) <= 30:
        return "Walk straight forward."
    if abs(turn) >= 150:
        return "Turn around and walk forward."
    return f"Turn {'left' if turn > 0 else 'right'} and walk forward."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("views", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--socket", default="/tmp/streamvln.sock")
    args = parser.parse_args()
    truth = json.loads((args.views / "truth.json").read_text())
    texts = json.loads((args.views / "texts.json").read_text())
    keys = [k for k in sorted(texts, key=int) if truth[k]["turn"] is not None]
    rng = random.Random(0)
    link = Client(args.socket, family="AF_UNIX")

    def first(text, image):
        link.send(("reset", text))
        link.recv()
        link.send(("step", image))
        return link.recv()

    view = lambda k, v: np.asarray(Image.open(args.views / f"{k}_{v}.jpg").convert("RGB"))  # noqa: E731
    blank = np.full((224, 224, 3), 128, dtype=np.uint8)
    done = json.loads(args.out.read_text()) if args.out.exists() else {}
    began = time.time()
    for n, k in enumerate(keys):
        if k in done:
            continue
        turn = truth[k]["turn"]
        other = rng.choice([j for j in keys if truth[j]["scan"] != truth[k]["scan"]])
        facing = min(range(8), key=lambda v: abs((CENTRES[v] - turn + 180) % 360 - 180))
        away = (facing + 4) % 8
        done[k] = {
            "real": first(texts[k], view(k, 0)),
            "command": first(command_for(turn), view(k, 0)),
            "swapped": first(texts[other], view(k, 0)),
            "blank": first(texts[k], blank),
            "sentence": first(re.split(r"(?<=[.!?]) ", texts[k])[0], view(k, 0)),
            "facing": first(texts[k], view(k, facing)),
            "away": first(texts[k], view(k, away)),
        }
        if n % 10 == 9:
            args.out.write_text(json.dumps(done))
            print(n + 1, round(time.time() - began), flush=True)
    args.out.write_text(json.dumps(done))


if __name__ == "__main__":
    main()
