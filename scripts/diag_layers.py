"""DIAGNOSTIC: trace StreamVLN's start decision layer by layer (validation views only).

  python scripts/diag_layers.py VIEWS_DIR OUT.npz --source SRC --model CKPT --tokenizer TOK

For each start view, with aligned counterfactual inputs:
  lens    : action logits read from every layer at the decision token (logit lens)
  hidden  : decision-token and mean image-token states per layer, for linear probes
  patch   : effect on the left-minus-right margin of overwriting, at one layer, the image
            positions with the blank-image run or the text positions with the flipped-text run
"""
import argparse
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from streamvln_server import ACTIONS, Session, Shared  # noqa: E402

SYMBOLS = ("↑", "←", "→", "STOP")
PATCH_LAYERS = tuple(range(0, 28, 3))
SWAP = {"left": "right", "right": "left", "Left": "Right", "Right": "Left"}


def flip(text):
    return re.sub(r"\b(left|right|Left|Right)\b", lambda m: SWAP[m.group(0)], text)


class Tracer:
    def __init__(self, shared):
        self.s, self.states, self.patch = shared, [], None
        self.vision, self.layers = {}, shared.model.model.layers
        for i, layer in enumerate(self.layers):
            layer.register_forward_hook(lambda m, a, out, i=i: self._on_layer(i, out))
        shared.model.get_vision_tower().register_forward_hook(
            lambda m, a, out: self.vision.__setitem__("siglip", out))
        shared.model.model.mm_projector.register_forward_hook(
            lambda m, a, out: self.vision.__setitem__("projector", out))
        ids = [shared.tokenizer(c, add_special_tokens=False)["input_ids"] for c in SYMBOLS]
        self.symbol_ids = [i[0] for i in ids]
        # What the model writes before its first action symbol: the decision is read after it.
        session = Session(0, shared)
        session.reset("Walk straight and stop.")
        session.frames = [shared.processor.preprocess(
            images=Image.fromarray(np.full((224, 224, 3), 128, np.uint8)), return_tensors="pt")["pixel_values"][0]]
        session.time_ids = [0]
        session._generate()
        written = session.output_ids[0].tolist()
        at = next(i for i, t in enumerate(written) if t in self.symbol_ids)
        self.prefix = written[:at]
        print("generated", repr(shared.tokenizer.decode(written)), "prefix", self.prefix, flush=True)
        print("action token ids", dict(zip(SYMBOLS, ids)), flush=True)

    def _on_layer(self, i, out):
        h = out[0] if isinstance(out, tuple) else out
        if self.patch is not None and self.patch["layer"] == i and h.shape[1] > 1:
            h = h.clone()
            span = self.patch["span"]
            h[0, span] = self.patch["states"][i][span].to(h.dtype)
        self.states.append(h[0].detach())
        if self.patch is not None and self.patch["layer"] == i and h.shape[1] > 1:
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return None

    @torch.no_grad()
    def run(self, text, rgb, patch=None):
        s = self.s
        session = Session(0, s)
        session.reset(text)
        image = s.processor.preprocess(images=Image.fromarray(rgb), return_tensors="pt")["pixel_values"][0]
        ids = torch.cat([session._input_ids(True), torch.tensor([self.prefix], dtype=torch.long)], 1)
        self.states, self.patch = [], patch
        batch = image[None, None].to(s.device, torch.bfloat16)
        eye = torch.eye(4, device=s.device, dtype=torch.bfloat16).repeat(1, 1, 1, 1)
        s.model.generate(
            inputs=ids.to(s.device), images=batch,
            depths=torch.zeros(1, 1, *image.shape[-2:], 1, device=s.device, dtype=torch.bfloat16),
            poses=eye, intrinsics=eye, env_id=0, time_ids=[[0]], task_type=[0], do_sample=False,
            num_beams=1, max_new_tokens=1, use_cache=True, return_dict_in_generate=True,
            past_key_values=None)
        states = self.states[:len(self.layers)]
        length = states[0].shape[0]
        at = ids[0].tolist().index(s.image_index)
        count = length - ids.shape[1] + 1
        final = s.model.lm_head(s.model.model.norm(states[-1][-1:].to(torch.bfloat16)))[0].float()
        return {"states": states, "image": slice(at, at + count), "text": slice(0, at),
                "top": int(final.argmax()), "logits": final[self.symbol_ids].cpu().numpy()}

    @torch.no_grad()
    def lens(self, states):
        last = torch.stack([h[-1] for h in states]).to(torch.bfloat16)
        return self.s.model.lm_head(self.s.model.model.norm(last))[:, self.symbol_ids].float().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("views", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--patch-every", type=int, default=5)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    shared = Shared(SimpleNamespace(source=args.source, model=args.model, tokenizer=args.tokenizer,
                                    device="cuda:0", num_frames=32, num_history=8, sessions=1))
    tracer = Tracer(shared)
    texts = json.loads((args.views / "texts.json").read_text())
    truth = json.loads((args.views / "truth.json").read_text())
    keys = [k for k in sorted(texts, key=int) if truth[k]["turn"] is not None][:args.limit]
    out = {n: [] for n in ("lens", "last", "img", "siglip", "projector", "real", "flip", "mirror",
                           "blank", "top", "turn", "scan", "key", "has_lr", "patch")}
    blank = np.full((224, 224, 3), 128, dtype=np.uint8)
    for n, k in enumerate(keys):
        rgb = np.asarray(Image.open(args.views / f"{k}_0.jpg").convert("RGB"))
        real = tracer.run(texts[k], rgb)
        for name in ("siglip", "projector"):
            v = tracer.vision[name]
            v = v[0] if isinstance(v, (tuple, list)) else v
            out[name].append(v.reshape(-1, v.shape[-1]).float().mean(0).cpu().numpy().astype(np.float16))
        out["lens"].append(tracer.lens(real["states"]))
        out["last"].append(torch.stack([h[-1] for h in real["states"]]).float().cpu().numpy().astype(np.float32))
        out["img"].append(torch.stack([h[real["image"]].float().mean(0) for h in real["states"]]).cpu().numpy().astype(np.float32))
        out["real"].append(real["logits"])
        out["top"].append(real["top"])
        flipped = tracer.run(flip(texts[k]), rgb)
        out["flip"].append(flipped["logits"])
        out["mirror"].append(tracer.run(texts[k], np.ascontiguousarray(rgb[:, ::-1]))["logits"])
        empty = tracer.run(texts[k], blank)
        out["blank"].append(empty["logits"])
        if n % args.patch_every == 0:
            row = np.full((2, len(PATCH_LAYERS), 4), np.nan)
            for c, layer in enumerate(PATCH_LAYERS):
                row[0, c] = tracer.run(texts[k], rgb, {"layer": layer, "span": real["image"],
                                                       "states": empty["states"]})["logits"]
                if flipped["states"][0].shape == real["states"][0].shape:
                    row[1, c] = tracer.run(texts[k], rgb, {"layer": layer, "span": real["text"],
                                                           "states": flipped["states"]})["logits"]
            out["patch"].append(np.concatenate([[[[n] * 4] * len(PATCH_LAYERS)], row]))
        out["turn"].append(truth[k]["turn"])
        out["scan"].append(truth[k]["scan"])
        out["key"].append(int(k))
        out["has_lr"].append(flip(texts[k]) != texts[k])
        if n % 20 == 0:
            print(n, shared.tokenizer.decode([real["top"]]), real["logits"].round(1), flush=True)
    np.savez_compressed(args.out, **{k: np.array(v) for k, v in out.items()})
    print("saved", len(out["key"]), flush=True)


if __name__ == "__main__":
    main()
