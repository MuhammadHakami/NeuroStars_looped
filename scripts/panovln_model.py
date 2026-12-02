"""Frozen PanoVLN policy (released checkpoint, never updated): panoramas + instruction -> actions.

Run with PYTHONPATH including $W/py-panovln (transformers 5.5) and $W/src/PanoVLN.
"""
import sys
from pathlib import Path

import torch
from PIL import Image

NAMES = ("STOP", "MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT")
PLAN_TOKENS = 12               # the agent never executes more than 10 planned actions
COLUMN_LAYER = 18              # sensory states for the direction head (see dump_view_states.py)
COLUMNS, CURRENT_TOKENS = 30, 360


class PanoVLN:
    def __init__(self, source, weights, device="cuda:0", delta=None):
        sys.path.insert(0, str(Path(source)))
        from transformers import AutoProcessor
        from src.eval import action_policy
        from src.qwen_vl import Qwen3_5ForConditionalGenerationForPanoVLN
        from src.train.data import data
        from src.train.utils import build_prompt_and_target
        self.data, self.policy, self.prompt_of = data, action_policy, build_prompt_and_target
        self.device = torch.device(device)
        self.model = Qwen3_5ForConditionalGenerationForPanoVLN.from_pretrained(
            str(weights), attn_implementation="sdpa", dtype=torch.bfloat16)
        self.model.requires_grad_(False)
        if delta:                               # targeted low-rank correction of the faulty layers
            self._merge(torch.load(delta, map_location="cpu"))
        self.model.to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(str(weights), use_fast=True)
        self.tokenizer = self.processor.tokenizer
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.lookup = action_policy.build_action_token_lookup(self.tokenizer)
        self.crop = (float(self.model.config.erp_top_crop_degrees),
                     float(self.model.config.erp_bottom_crop_degrees))

    def _merge(self, saved):
        """Fold each rank-r correction (scale * up @ down) into the linear map it corrects."""
        blocks = self.model.model.language_model.layers
        for key, pair in saved["maps"].items():
            index, name = key.split(".", 1)
            weight = blocks[int(index)].get_submodule(name).weight
            update = saved["scale"] * (pair["up"].float() @ pair["down"].float())
            weight.data += update.to(weight.dtype).to(weight.device)

    def _inputs(self, requests):
        d = self.data
        top, bottom = self.crop
        texts, images, counts, current = [], [], [], []
        for instruction, panoramas in requests:
            panoramas = [Image.fromarray(p).convert("RGB") for p in panoramas]
            images += [d.preprocess_vln_memory_image(p, top, bottom) for p in panoramas[:-1]]
            images.append(d.preprocess_vln_current_image(panoramas[-1], top, bottom))
            counts.append(len(panoramas))
            current.append(d.preprocess_panovggt_current_image(panoramas[-1]))
            messages = [
                {"role": "system", "content": [{"type": "text", "text": d.VLN_SYSTEM_PROMPT}]},
                {"role": "user", "content": d.build_vln_user_content(instruction, len(panoramas))}]
            texts.append(self.prompt_of(messages, prompt_format="chat_template",
                                        processor=self.processor, require_target=False)["prompt"])
        inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True)
        inputs["image_erp_geometry"] = d.build_vln_image_geometry_batch(
            len(images), top_crop_degrees=top, bottom_crop_degrees=bottom)
        inputs["image_num_images"] = torch.tensor(counts, dtype=torch.long)
        inputs["image_current_index"] = torch.tensor([n - 1 for n in counts], dtype=torch.long)
        inputs["panovggt_pixel_values"] = torch.stack(current)
        return inputs.to(self.device)

    @torch.inference_mode()
    def predict(self, requests):
        """requests: [(instruction, [panorama RGB arrays, oldest first, current last])]. Returns
        per request up to 18 action names (through the first STOP) and each one's -log p."""
        explain = [len(request) > 2 and bool(request[2]) for request in requests]
        inputs = self._inputs([request[:2] for request in requests])
        out = self.model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=PLAN_TOKENS,
                                  eos_token_id=self.tokenizer.eos_token_id,
                                  pad_token_id=self.tokenizer.pad_token_id,
                                  output_logits=True, return_dict_in_generate=True,
                                  output_hidden_states=any(explain))
        answers = []
        for row in range(len(requests)):
            ids = out.sequences[row, inputs["input_ids"].shape[1]:].tolist()
            logits = [step[row:row + 1] for step in out.logits]
            actions, costs = self.policy.extract_action_uncertainties(
                ids, logits, self.lookup, self.tokenizer.all_special_ids, max_actions=PLAN_TOKENS)
            answer = ([NAMES[a] for a in actions], costs)
            if explain[row]:
                extra = self._explain(out, row, ids)
                if requests[row][2] == "layers":
                    extra.update(self._layers(out, row, ids))
                if requests[row][2] == "columns":
                    extra.update(self._columns(out, row, inputs["input_ids"][row]))
                answer += (extra,)
            answers.append(answer)
        return answers

    def _layers(self, out, row, ids):
        """The state after every layer at the position the first action is read from, and what
        the output head would say there (four-way log probabilities per layer)."""
        states = torch.stack([layer[row, -1] for layer in out.hidden_states[0]])
        tokens = list(self.lookup[next(t for t in ids if t in self.lookup)][1])
        logits = self.model.lm_head(self.model.model.language_model.norm(states))[:, tokens]
        return {"layers": states.float().cpu().numpy().astype("float16"),
                "lens": [[round(v, 3) for v in r] for r in logits.float().log_softmax(-1).tolist()]}

    def _columns(self, out, row, input_ids):
        """Per-heading states of the current panorama (30 columns of 12 degrees, left of the image
        is the agent's left) and the last prompt state, at COLUMN_LAYER: the decision head's input."""
        layer = out.hidden_states[0][COLUMN_LAYER][row]
        where = (input_ids == self.model.config.image_token_id).nonzero().flatten()[-CURRENT_TOKENS:]
        grid = layer[where].float().reshape(CURRENT_TOKENS // COLUMNS, COLUMNS, -1).mean(0)
        return {"columns": grid.cpu().numpy().astype("float16"),
                "last": layer[-1].float().cpu().numpy().astype("float16")}

    def _explain(self, out, row, ids):
        """What the frozen navigator computed for one request (read only, for the decision
        head): four-way log probabilities at every action position, and the last-layer state
        from which the first action is read (prompts are left-padded, so it is the last one)."""
        four = []
        for token_id, step in zip(ids, out.logits):
            if token_id in self.lookup:
                tokens = list(self.lookup[token_id][1])
                four.append([round(v, 4) for v in step[row, tokens].float().log_softmax(-1).tolist()])
        state = out.hidden_states[0][-1][row, -1].float().cpu().numpy().astype("float16")
        return {"four": four[:PLAN_TOKENS], "state": state}
