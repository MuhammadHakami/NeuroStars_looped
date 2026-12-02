"""DIAGNOSTIC: can a frozen vision-language model pick the first direction from start views?

  python scripts/diag_start_vlm.py VIEWS_DIR MODEL_DIR OUT.json

Two fixed prompts, nothing fitted. Grades by scan; the caller separates tuned from held-out scans.
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image

NAMES = ("straight ahead", "45 degrees left", "90 degrees left", "135 degrees left", "behind",
         "135 degrees right", "90 degrees right", "45 degrees right")
LETTERS = "ABCDEFGH"
CHOICE = ("You are a robot in a building, about to follow this instruction:\n\"{text}\"\n"
          "The images above show the 8 directions around your starting position, relative to the way "
          "you face now. You can first turn to any of them. Which direction should you walk to begin "
          "the route? Answer with one letter.")
YESNO = ("You are a robot in a building, about to follow this instruction:\n\"{text}\"\n"
         "This is the view {name} of you at the starting position. Should you walk in this direction "
         "to begin the route? Answer yes or no.")


def main():
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("views", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    texts = json.loads((args.views / "texts.json").read_text())
    processor = AutoProcessor.from_pretrained(args.model, min_pixels=256 * 784, max_pixels=256 * 784)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    token = lambda s: processor.tokenizer(s, add_special_tokens=False)["input_ids"][0]  # noqa: E731

    @torch.no_grad()
    def last_logits(contents, images):
        prompts = [processor.apply_chat_template([{"role": "user", "content": c}], tokenize=False,
                                                 add_generation_prompt=True) for c in contents]
        inputs = processor(text=prompts, images=images, padding=True, return_tensors="pt").to("cuda")
        return model(**inputs).logits[:, -1].float().cpu()

    processor.tokenizer.padding_side = "left"
    letters = [token(c) for c in LETTERS]
    yes, no = token("yes"), token("no")
    done = json.loads(args.out.read_text()) if args.out.exists() else {}
    for n, key in enumerate(sorted(texts, key=int)):
        if key in done:
            continue
        images = [Image.open(args.views / f"{key}_{v}.jpg").convert("RGB") for v in range(8)]
        content = []
        for letter, name in zip(LETTERS, NAMES):
            content += [{"type": "text", "text": f"{letter} ({name}):"}, {"type": "image"}]
        content.append({"type": "text", "text": CHOICE.format(text=texts[key])})
        choice = last_logits([content], images)[0][letters].softmax(-1).tolist()
        single = [[{"type": "image"}, {"type": "text", "text": YESNO.format(text=texts[key], name=name)}]
                  for name in NAMES]
        logits = last_logits(single, images)
        done[key] = {"choice": choice, "yes": (logits[:, yes] - logits[:, no]).tolist()}
        if n % 10 == 9:
            args.out.write_text(json.dumps(done))
            print(n + 1, flush=True)
    args.out.write_text(json.dumps(done))


if __name__ == "__main__":
    main()
