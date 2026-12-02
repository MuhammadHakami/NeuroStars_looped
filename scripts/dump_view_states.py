"""Sensory states for the direction head: what the frozen navigator holds at each heading.

  python scripts/dump_view_states.py WORK_DIR CATALOGUE.jsonl INSTRUCTIONS.json OUT.npz

For every catalogued decision the navigator is run once (no generation) and the states of the
current panorama's image tokens are averaged per image column (30 columns of 12 degrees) at a
few layers. The image tokens follow the instruction, so from the middle layers on each column
state is the view in that heading as read under the instruction.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panovln_model import PanoVLN  # noqa: E402
from tune_faulty_layers import panoramas  # noqa: E402

LAYERS = (18,)                 # the layer the view head reads (panovln_model.COLUMN_LAYER)
COLUMNS, CURRENT_TOKENS = 30, 360


def main():
    work, catalogue, instructions, out = (Path(a) for a in sys.argv[1:5])
    rows = [json.loads(line) for line in catalogue.read_text().splitlines()]
    texts = json.loads(instructions.read_text())
    rows = [r for r in rows if Path(r["inputs"]).exists() and r["episode_id"] in texts]
    keep = int(sys.argv[5]) if len(sys.argv) > 5 else 1     # keep every k-th good decision
    rows = [r for k, r in enumerate(rows) if r["category"] != "ok" or k % keep == 0]
    skip = int(sys.argv[6]) if len(sys.argv) > 6 else 0      # resume: decisions already dumped
    print("decisions", len(rows), "from", skip, flush=True)
    navigator = PanoVLN(work / "src/PanoVLN", work / "weights/panovln")
    image_token = navigator.model.config.image_token_id
    columns, last = [], []
    chunk = 0
    for count, row in enumerate(rows):
        if count < skip:
            continue
        inputs = navigator._inputs([(texts[row["episode_id"]], panoramas(row["inputs"]))])
        with torch.inference_mode():
            states = navigator.model(**inputs, output_hidden_states=True).hidden_states
        where = (inputs["input_ids"][0] == image_token).nonzero().flatten()[-CURRENT_TOKENS:]
        grid = torch.stack([states[k][0, where] for k in LAYERS]).float()
        grid = grid.reshape(len(LAYERS), CURRENT_TOKENS // COLUMNS, COLUMNS, -1).mean(1)
        columns.append(grid.cpu().numpy().astype("float16"))
        last.append(torch.stack([states[k][0, -1] for k in LAYERS]).float().cpu().numpy().astype("float16"))
        if count % 150 == 149 or count == len(rows) - 1:      # small chunks: little memory
            save(out.with_name(f"{out.stem}-{chunk:02d}.npz"), columns, last, rows[count + 1 - len(columns):count + 1])
            columns, last, chunk = [], [], chunk + 1
            print(count + 1, len(rows), flush=True)
    print("saved", out, len(rows))


def save(out, columns, last, rows):
    np.savez(out, columns=np.stack(columns), last=np.stack(last),
             meta=json.dumps([{k: r[k] for k in ("episode_id", "decision", "category", "needed_turn",
                                                 "answered_turn", "goal_m", "off_route_m", "should_stop")}
                              for r in rows]))


if __name__ == "__main__":
    main()
