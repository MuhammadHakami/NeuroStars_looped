"""Rewrite long HA-R2R instructions into short route instructions with a frozen public LLM.

  python scripts/condense_instructions.py DATASET.json.gz MODEL_DIR OUT.json [--ids 1,2,3]

Only `instruction_text` is read: never goals, paths, or human annotations. One fixed prompt is
used for every episode; nothing is fitted. OUT maps episode id -> condensed text and is resumed.
"""
import argparse
import gzip
import json
import os
from pathlib import Path

import torch

PROMPT = """Rewrite this indoor navigation instruction as a short route instruction of at most 45 words.
Keep, in order: every movement and turn (with its direction), every room, door, stairs or object used as a landmark, and exactly where to stop.
Drop: what people are doing (unless a person is the only landmark for a turn or for stopping), politeness, safety advice, guesses and descriptions that do not affect the route.
Do not add anything that is not in the text. Use plain imperative sentences. Answer with the rewritten instruction only.

Instruction: {text}"""
MIN_WORDS = 5                 # anything shorter is a failed rewrite: keep the original


def save(path, payload):
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(payload, indent=0) + "\n")
    os.replace(partial, path)


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ids", help="comma-separated episode ids")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    with gzip.open(args.dataset, "rt") as handle:
        episodes = json.load(handle)["episodes"]
    texts = {str(e["episode_id"]): " ".join(e["instruction"]["instruction_text"].split())
             for e in episodes}
    done = json.loads(args.out.read_text()) if args.out.exists() else {}
    wanted = args.ids.split(",") if args.ids else list(texts)
    todo = [i for i in wanted if i not in done]
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to("cuda").eval()
    for start in range(0, len(todo), args.batch):
        batch = todo[start:start + args.batch]
        prompts = [tokenizer.apply_chat_template(
            [{"role": "user", "content": PROMPT.format(text=texts[i])}],
            tokenize=False, add_generation_prompt=True) for i in batch]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=120, do_sample=False)
        answers = tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for episode_id, answer in zip(batch, answers):
            short = " ".join(answer.split())
            done[episode_id] = short if len(short.split()) >= MIN_WORDS else texts[episode_id]
        save(args.out, done)
        print(f"{min(start + args.batch, len(todo))}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
