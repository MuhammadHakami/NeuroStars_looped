"""Targeted low-rank update of the navigator's faulty layers on catalogued faults (TRAIN split only).

  PYTHONPATH=$W/py-panovln:$W/src/PanoVLN python scripts/tune_faulty_layers.py WORK_DIR \
      --catalogue fault_catalogue.jsonl --layers 14-19 --out delta.pt

Everything stays frozen except a rank-r correction added to the linear maps of the chosen
language layers (where the per-layer analysis showed the wrong direction is formed). The
correction is taught the route-following answer on the catalogued decisions: every faulty
decision plus as many good ones (so what already works is held in place). Scans are held out
to watch teacher agreement while it runs; validation and test splits are never read.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import io

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panovln_model import PanoVLN  # noqa: E402

ON_ROUTE = ("start_direction", "leave_route", "missed_stop", "early_stop")
WORDS = {"TURN_LEFT": "left", "TURN_RIGHT": "right", "MOVE_FORWARD": "forward", "STOP": "stop"}


def answer_of(row):
    """What the correction is taught: the route-following answer on a faulty decision, and the
    navigator's own answer on a good one, so what already works (its stride, its stopping) stays."""
    if row["category"] == "ok":
        own = [WORDS[a] for a in row["answered"] if a in WORDS]
        own = own[:own.index("stop") + 1] if "stop" in own else own
        if own:
            return own
    return row["teacher"]


class LowRank(torch.nn.Module):
    """A frozen linear map plus a trainable rank-r correction (starts at exactly zero)."""

    def __init__(self, base, rank, scale):
        super().__init__()
        self.base, self.scale = base, scale
        self.down = torch.nn.Parameter(torch.randn(rank, base.in_features) / math.sqrt(base.in_features))
        self.up = torch.nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x):
        delta = (x.to(self.down.dtype) @ self.down.T) @ self.up.T
        return self.base(x) + (self.scale * delta).to(x.dtype)


def add_corrections(model, layers, rank, scale):
    blocks = model.model.language_model.layers
    added = {}
    for index in layers:
        for name, module in list(blocks[index].named_modules()):
            if isinstance(module, torch.nn.Linear) and min(module.in_features, module.out_features) >= 1024:
                parent = blocks[index]
                *path, leaf = name.split(".")
                for part in path:
                    parent = getattr(parent, part)
                wrapped = LowRank(module, rank, scale).to(module.weight.device)
                setattr(parent, leaf, wrapped)
                added[f"{index}.{name}"] = wrapped
    return added


def load_rows(path, instructions, per_good=3.0, seed=0):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    rows = [r for r in rows if Path(r["inputs"]).exists() and r["episode_id"] in instructions]
    faulty = [r for r in rows if r["category"] in ON_ROUTE]
    good = [r for r in rows if r["category"] == "ok" and r["off_route_m"] < 1.0]
    random.Random(seed).shuffle(good)
    return faulty, good[:int(len(faulty) * per_good) or len(good)]


def panoramas(path):
    with np.load(path) as packed:
        return [np.asarray(Image.open(io.BytesIO(packed[k].tobytes())).convert("RGB")) for k in packed.files]


def batch_of(navigator, rows, instructions):
    """Prompt (left padded) followed by the teacher's answer; the loss reads only the answer."""
    tokenizer = navigator.tokenizer
    inputs = navigator._inputs([(instructions[r["episode_id"]], panoramas(r["inputs"])) for r in rows])
    answers = [tokenizer.encode(" ".join(answer_of(r)), add_special_tokens=False) + [tokenizer.eos_token_id]
               for r in rows]
    width = max(map(len, answers))
    device = inputs["input_ids"].device
    extra = torch.full((len(rows), width), tokenizer.pad_token_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(rows), width), dtype=torch.long, device=device)
    labels = torch.full((len(rows), inputs["input_ids"].shape[1] + width), -100, dtype=torch.long, device=device)
    for k, answer in enumerate(answers):
        extra[k, :len(answer)] = torch.tensor(answer, device=device)
        mask[k, :len(answer)] = 1
        labels[k, inputs["input_ids"].shape[1]:inputs["input_ids"].shape[1] + len(answer)] = extra[k, :len(answer)]
    first = inputs["input_ids"].shape[1]
    for key in list(inputs.keys()):                # per-token side inputs: the answer is plain text
        value = inputs[key]
        if key not in ("input_ids", "attention_mask") and torch.is_tensor(value) \
                and value.dim() == 2 and value.shape == (len(rows), first) and value.dtype == torch.long:
            inputs[key] = torch.cat([value, torch.zeros_like(extra)], 1)
    inputs["input_ids"] = torch.cat([inputs["input_ids"], extra], 1)
    inputs["attention_mask"] = torch.cat([inputs["attention_mask"], mask], 1)
    return inputs, labels, first


def agreement(navigator, rows, instructions, size):
    """How often the first action word equals the teacher's (teacher forced, no generation)."""
    hit = 0
    with torch.no_grad():
        for start in range(0, len(rows), size):
            inputs, labels, first = batch_of(navigator, rows[start:start + size], instructions)
            logits = navigator.model(**inputs).logits[:, first - 1]
            hit += int((logits.argmax(-1) == labels[:, first]).sum())
    return hit / max(1, len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--catalogue", default="fault_catalogue.jsonl")
    parser.add_argument("--layers", default="14-19")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--rate", type=float, default=1e-4)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--held-out", type=float, default=0.15, help="share of episodes kept to watch")
    parser.add_argument("--out", default="delta.pt")
    parser.add_argument("--per-good", type=float, default=3.0, help="good decisions kept per faulty one")
    parser.add_argument("--steps", type=int, default=0, help="stop after this many updates (0: by epochs)")
    cli = parser.parse_args()
    work = cli.work
    instructions = json.loads((work / "short_train.json").read_text())
    faulty, good = load_rows(work / cli.catalogue, instructions, cli.per_good)
    episodes = sorted({r["episode_id"] for r in faulty + good})
    random.Random(1).shuffle(episodes)
    watch = set(episodes[:int(len(episodes) * cli.held_out)])
    train = [r for r in faulty + good if r["episode_id"] not in watch]
    held = {"faulty": [r for r in faulty if r["episode_id"] in watch],
            "good": [r for r in good if r["episode_id"] in watch][:60]}
    print(f"faulty {len(faulty)}  good {len(good)}  train rows {len(train)}  "
          f"held faulty {len(held['faulty'])} good {len(held['good'])}", flush=True)
    navigator = PanoVLN(work / "src/PanoVLN", work / "weights/panovln")
    low, high = (int(v) for v in cli.layers.split("-"))
    added = add_corrections(navigator.model, range(low, high + 1), cli.rank, cli.scale)
    parameters = [p for module in added.values() for p in (module.down, module.up)]
    for p in parameters:
        p.requires_grad_(True)
    print(f"corrected maps {len(added)}  trainable {sum(p.numel() for p in parameters) / 1e6:.1f}M", flush=True)
    optimiser = torch.optim.AdamW(parameters, lr=cli.rate, weight_decay=0.0)
    steps = cli.steps or int(len(train) * cli.epochs / cli.batch)
    report = max(1, steps // 4)
    order, began = [], time.time()
    for name, rows in held.items():
        print(f"step 0 held {name} first-word agreement {agreement(navigator, rows, instructions, cli.batch):.3f}",
              flush=True)
    for step in range(1, steps + 1):
        if len(order) < cli.batch:
            order = random.sample(train, len(train))
        rows, order = order[:cli.batch], order[cli.batch:]
        inputs, labels, _ = batch_of(navigator, rows, instructions)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = navigator.model(**inputs, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimiser.step()
        optimiser.zero_grad(set_to_none=True)
        if step % 10 == 0:
            print(f"step {step}/{steps} loss {loss.item():.3f} {time.time() - began:.0f}s", flush=True)
        if step % report == 0 or step == steps:
            for name, rows in held.items():
                print(f"step {step} held {name} first-word agreement "
                      f"{agreement(navigator, rows, instructions, cli.batch):.3f}", flush=True)
            torch.save({"layers": cli.layers, "rank": cli.rank, "scale": cli.scale,
                        "maps": {key: {"down": m.down.detach().cpu(), "up": m.up.detach().cpu()}
                                 for key, m in added.items()}}, work / cli.out)
    print(f"saved {work / cli.out}", flush=True)


if __name__ == "__main__":
    main()
