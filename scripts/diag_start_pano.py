"""DIAGNOSTIC: PanoVLN's first direction from panoramas stitched out of the 8 saved start views.

  PYTHONPATH=$W/py-panovln:$W/src/PanoVLN python scripts/diag_start_pano.py VIEWS WEIGHTS OUT.json

Open loop: the 18 predicted actions are integrated without obstacles until 1.5 m is walked.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from lwsp.panorama import stitch  # noqa: E402
from panovln_model import PanoVLN  # noqa: E402

SOURCE = ROOT.parent / "havln-work/src/PanoVLN"


def walked(actions):
    x = y = heading = 0.0
    for action in actions:
        if action == "TURN_LEFT":
            heading += math.radians(15)
        elif action == "TURN_RIGHT":
            heading -= math.radians(15)
        elif action == "MOVE_FORWARD":
            x, y = x + 0.25 * math.cos(heading), y + 0.25 * math.sin(heading)
            if math.hypot(x, y) >= 1.5:
                break
        else:
            break
    if math.hypot(x, y) > 0.2:
        return math.degrees(math.atan2(y, x))
    return math.degrees(heading)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("views", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--variants", default="edge")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--texts", type=Path, help="JSON of replacement instructions by episode")
    cli = parser.parse_args()
    truth = json.loads((cli.views / "truth.json").read_text())
    texts = json.loads((cli.views / "texts.json").read_text())
    other = json.loads(cli.texts.read_text()) if cli.texts else {}
    began = time.time()
    model = PanoVLN(SOURCE, cli.weights)
    print(f"loaded in {time.time() - began:.0f} s", flush=True)
    (cli.out.parent / "panovln_loaded").touch()
    result = json.loads(cli.out.read_text()) if cli.out.exists() else {}
    ids = sorted(truth, key=int)
    for count, i in enumerate(ids[:cli.limit or None]):
        if i in result:
            continue
        rgb = [np.asarray(Image.open(cli.views / f"{i}_{k}.jpg").convert("RGB")) for k in range(8)]
        views = [(rgb[k], math.radians(45 * k), 0.0) for k in range(8)]
        row = {}
        rings = {"": views}
        for tag, pitch in (("d", 30), ("u", -30)):
            if (cli.views / f"{i}_{tag}0.jpg").exists():
                rings[tag] = [(np.asarray(Image.open(cli.views / f"{i}_{tag}{k}.jpg").convert("RGB")),
                               math.radians(45 * k), math.radians(pitch)) for k in range(8)]
        for variant in cli.variants.split(","):
            used = views + (rings["d"] if "down" in variant or "full" in variant else []) \
                + (rings["u"] if "full" in variant else [])
            pano, _ = stitch(used, fill="edge" if variant.startswith("edge") else "black")
            if variant.endswith("shift"):           # reference heading at the image border
                pano = np.roll(pano, pano.shape[1] // 2, axis=1)
            if variant.endswith("flip"):            # mirrored left/right convention
                pano = pano[:, ::-1].copy()
            began = time.time()
            text = other[i] if variant.endswith("orig") else texts[i]
            actions, costs = model.predict([(text, [pano])])[0]
            row[variant] = {"walked": walked(actions), "actions": actions, "costs": costs,
                            "seconds": round(time.time() - began, 2)}
        result[i] = row
        if count % 20 == 0:
            cli.out.write_text(json.dumps(result))
            print(count, i, truth[i]["turn"], {v: (round(r["walked"]), r["seconds"])
                                               for v, r in row.items()}, flush=True)
    cli.out.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
