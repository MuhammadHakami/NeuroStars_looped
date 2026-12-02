"""Targeted LoRA: undo the HA-R2R padding (long HA text -> short route instruction).

  PYTHONPATH=$W/py-panovln python scripts/train_rewriter.py train PAIRS.json BASE_DIR OUT_DIR
  PYTHONPATH=$W/py-panovln python scripts/train_rewriter.py apply DATASET.json.gz BASE_DIR OUT_DIR TEXTS.json

Fitted on HA-R2R train / R2R train text pairs only; validation and test texts are only ever
rewritten. Episodes of 10% of the trajectories are held out to choose when to stop.
"""
import argparse
import gzip
import json
import os
import random
import time
from pathlib import Path

import torch

ASK = "Rewrite this walking instruction as one short route instruction. Keep only the route.\n\n"
RANK, ALPHA, RATE, BATCH, EPOCHS, SEED = 16, 32, 1e-4, 12, 1, 7
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
MIN_WORDS = 3                  # anything shorter is a failed rewrite: keep the given text


def prompt_ids(tokenizer, text):
    return tokenizer.apply_chat_template([{"role": "user", "content": ASK + text}],
                                         add_generation_prompt=True, tokenize=True,
                                         return_dict=False)


def make_batch(tokenizer, rows):
    items = []
    for _, long, short in rows:
        prompt = prompt_ids(tokenizer, long)
        answer = tokenizer(short + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
        items.append((prompt + answer, [-100] * len(prompt) + answer))
    width = max(len(i) for i, _ in items)
    pad = tokenizer.pad_token_id
    ids = torch.tensor([i + [pad] * (width - len(i)) for i, _ in items])
    labels = torch.tensor([x + [-100] * (width - len(x)) for _, x in items])
    return {"input_ids": ids.cuda(), "labels": labels.cuda(),
            "attention_mask": (ids != pad).long().cuda()}


def load_base(base):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(base, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16).to("cuda")
    return tokenizer, model


@torch.no_grad()
def held_out_loss(model, tokenizer, rows):
    model.eval()
    losses = [model(**make_batch(tokenizer, rows[k:k + BATCH])).loss.item()
              for k in range(0, len(rows), BATCH)]
    model.train()
    return sum(losses) / len(losses)


def seed_everything(seed):
    """Fix every random choice of training (LoRA initialisation, dropout, CUDA kernels), so the
    same command gives the same adapter. Added 2026-12-02 for reproduction: the submitted adapter
    was trained before this existed (only the data order was seeded); --seed -1 restores that."""
    if seed < 0:
        return
    import numpy as np
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def train(args):
    from peft import LoraConfig, get_peft_model
    seed_everything(args.seed)
    rows = json.loads(args.pairs.read_text())
    random.Random(SEED).shuffle(rows)
    starts = sorted({r[1][:60] for r in rows})
    held = set(random.Random(SEED).sample(starts, len(starts) // 20))
    test = [r for r in rows if r[1][:60] in held][:240]
    rows = [r for r in rows if r[1][:60] not in held]
    tokenizer, model = load_base(args.base)
    model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=ALPHA, target_modules=TARGETS,
                                             lora_dropout=0.05, task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    tokenizer.padding_side = "right"
    weights = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=RATE, weight_decay=0.0)
    total = EPOCHS * (len(rows) // BATCH)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, RATE, total_steps=total, pct_start=0.05)
    print(f"{len(rows)} training pairs, {len(test)} held out, {total} steps, "
          f"held-out loss before {held_out_loss(model, tokenizer, test):.3f}", flush=True)
    model.train()
    began = time.time()
    for step in range(total):
        loss = model(**make_batch(tokenizer, rows[step * BATCH % len(rows):][:BATCH])).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if (step + 1) % 100 == 0 or step + 1 == total:
            print(f"step {step + 1}/{total} loss {loss.item():.3f} held-out "
                  f"{held_out_loss(model, tokenizer, test):.3f} ({time.time() - began:.0f} s)", flush=True)
            model.save_pretrained(args.out)


@torch.no_grad()
def apply(args):
    from peft import PeftModel
    with gzip.open(args.pairs, "rt") as handle:
        episodes = json.load(handle)["episodes"]
    texts = {str(e["episode_id"]): " ".join(e["instruction"]["instruction_text"].split())
             for e in episodes}
    done = json.loads(args.texts.read_text()) if args.texts.exists() else {}
    wanted = args.ids.split(",") if args.ids else list(texts)
    todo = sorted((i for i in wanted if i not in done), key=lambda i: len(texts[i]))
    tokenizer, model = load_base(args.base)
    model = PeftModel.from_pretrained(model, args.out).merge_and_unload().eval()
    for start in range(0, len(todo), args.batch):
        batch = todo[start:start + args.batch]
        prompts = [tokenizer.decode(prompt_ids(tokenizer, texts[i])) for i in batch]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        out = model.generate(**inputs, max_new_tokens=120, do_sample=False)
        answers = tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        done = {**done, **{i: (short if len(short.split()) >= MIN_WORDS else texts[i])
                           for i, short in zip(batch, (" ".join(a.split()) for a in answers))}}
        partial = args.texts.with_name(args.texts.name + ".partial")
        partial.write_text(json.dumps(done, indent=0) + "\n")
        os.replace(partial, args.texts)
        print(f"{min(start + args.batch, len(todo))}/{len(todo)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "apply"))
    parser.add_argument("pairs", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("texts", type=Path, nargs="?")
    parser.add_argument("--ids")
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--seed", type=int, default=SEED,
                        help="train: seed of every random choice (-1: only the data order, as for the submitted adapter)")
    args = parser.parse_args()
    train(args) if args.mode == "train" else apply(args)


if __name__ == "__main__":
    main()
