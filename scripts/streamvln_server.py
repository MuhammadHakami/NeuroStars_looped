"""Frozen StreamVLN instruction follower served over a local socket (run in the `svln` env).

  python scripts/streamvln_server.py --source SRC/StreamVLN --model CKPT_DIR [--sessions 8]

The checkpoint is loaded as published and never updated. Each client connection is one
session: it sends ("reset", instruction) or ("step", rgb uint8 HxWx3) and receives the next
proposed action name. The loop mirrors the model's official evaluation loop; only the forward
RGB frame and the instruction are used.
"""
import argparse
import copy
import re
import sys
import threading
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ACTIONS = {"STOP": "STOP", "↑": "MOVE_FORWARD", "←": "TURN_LEFT", "→": "TURN_RIGHT"}
PROMPT = ("You are an autonomous navigation assistant. Your task is to <instruction> Devise an "
          "action sequence to follow the instruction using the four actions: TURN LEFT (←) or "
          "TURN RIGHT (→) by 15 degrees, MOVE FORWARD (↑) by 25 centimeters, or STOP.")
MEMORY_NOTE = " These are your historical observations <memory>."
CONJUNCTION = "you can see <image>"
CHAT = ("{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + "
        "message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}"
        "{{ '<|im_start|>assistant\n' }}{% endif %}")
SYSTEM = "You are a helpful assistant."


class Session:
    """One episode's streaming state for one model slot."""

    def __init__(self, slot, shared):
        self.slot, self.shared = slot, shared
        self.reset("")

    def reset(self, instruction):
        self.instruction = instruction
        self.frames, self.time_ids, self.queue = [], [], []
        self.output_ids = self.past = None
        self.step_id = 0
        self.shared.model.reset_for_env(self.slot)

    def _input_ids(self, first):
        s = self.shared
        if first:
            text = PROMPT.replace("<instruction>", self.instruction)
            if self.step_id != 0:
                text += MEMORY_NOTE
            text += f" {CONJUNCTION}."
            ids = s.tokenizer.apply_chat_template([{"role": "system", "content": SYSTEM}])
        else:
            text, ids = f"{CONJUNCTION}.", []
        ids = ids + s.tokenizer.apply_chat_template([{"role": "user", "content": text}])
        ids = ids + s.tokenizer.apply_chat_template([{"role": "assistant", "content": ""}])
        ids = [s.image_index if t == s.image_token else s.memory_index if t == s.memory_token else t
               for t in ids]
        return torch.tensor([ids], dtype=torch.long)

    def _generate(self):
        s = self.shared
        ids = self._input_ids(self.output_ids is None)
        if self.output_ids is not None:
            ids = torch.cat([self.output_ids, ids.to(self.output_ids.device)], dim=1)
        images = self.frames[-1:]
        if self.step_id != 0 and self.step_id % s.num_frames == 0:
            history = slice(0, self.time_ids[0], self.time_ids[0] // s.num_history)
            images = self.frames[history] + images
        n = len(images)
        batch = torch.stack(images).unsqueeze(0).to(s.device, torch.bfloat16)
        height, width = batch.shape[-2:]
        out = s.model.generate(
            inputs=ids.to(s.device), images=batch,
            depths=torch.zeros(1, n, height, width, 1, device=s.device, dtype=torch.bfloat16),
            poses=torch.eye(4, device=s.device, dtype=torch.bfloat16).repeat(1, n, 1, 1),
            intrinsics=torch.eye(4, device=s.device, dtype=torch.bfloat16).repeat(1, n, 1, 1),
            env_id=self.slot, time_ids=[self.time_ids], task_type=[0], do_sample=False,
            num_beams=1, max_new_tokens=10000, use_cache=True, return_dict_in_generate=True,
            past_key_values=self.past)
        self.output_ids, self.past = out.sequences, out.past_key_values
        text = s.tokenizer.batch_decode(self.output_ids, skip_special_tokens=False)[0]
        return [ACTIONS[m] for m in s.action_regex.findall(text)] or ["STOP"]

    def step(self, rgb):
        s = self.shared
        image = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("RGB")
        self.frames.append(s.processor.preprocess(images=image, return_tensors="pt")["pixel_values"][0])
        self.time_ids.append(self.step_id)
        if not self.queue:
            self.queue = self._generate()
        action = self.queue.pop(0)
        self.step_id += 1
        if self.step_id % s.num_frames == 0:
            s.model.reset_for_env(self.slot)
            self.output_ids = self.past = None
            self.time_ids = []
        return action


class Shared:
    def __init__(self, args):
        sys.path.insert(0, str(args.source))
        sys.path.insert(0, str(args.source / "streamvln"))
        import transformers
        from model.stream_video_vln import StreamVLNForCausalLM
        from utils.utils import IMAGE_TOKEN_INDEX, MEMORY_TOKEN_INDEX
        self.device = torch.device(args.device)
        self.num_frames, self.num_history = args.num_frames, args.num_history
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            args.tokenizer, model_max_length=4096, padding_side="right")
        config = transformers.AutoConfig.from_pretrained(args.model)
        self.model = StreamVLNForCausalLM.from_pretrained(
            args.model, attn_implementation="sdpa", torch_dtype=torch.bfloat16, config=config,
            low_cpu_mem_usage=False)
        self.model.model.num_history = args.num_history
        self.model.reset(args.sessions)
        self.model.requires_grad_(False)
        self.model.to(self.device).eval()
        self.processor = self.model.get_vision_tower().image_processor
        self.tokenizer.add_tokens(["<image>"], special_tokens=True)
        self.tokenizer.add_tokens(["<memory>"], special_tokens=True)
        self.tokenizer.chat_template = CHAT
        self.image_token = self.tokenizer.convert_tokens_to_ids("<image>")
        self.memory_token = self.tokenizer.convert_tokens_to_ids("<memory>")
        self.image_index, self.memory_index = IMAGE_TOKEN_INDEX, MEMORY_TOKEN_INDEX
        self.action_regex = re.compile("|".join(re.escape(a) for a in ACTIONS))
        self.lock = threading.Lock()


def serve(connection, session):
    try:
        while True:
            kind, payload = connection.recv()
            with session.shared.lock, torch.no_grad():
                reply = session.reset(payload) if kind == "reset" else session.step(payload)
            connection.send(reply)
    except EOFError:
        pass
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--socket", default="/tmp/streamvln.sock")
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--num-frames", type=int, default=32)
    parser.add_argument("--num-history", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.tokenizer = args.tokenizer or str(args.model)
    shared = Shared(args)
    Path(args.socket).unlink(missing_ok=True)
    free = list(range(args.sessions))
    with Listener(args.socket, family="AF_UNIX") as listener:
        print("ready", flush=True)
        while True:
            connection = listener.accept()
            if not free:
                connection.close()
                continue
            slot = free.pop()

            def run(connection=connection, slot=slot):
                try:
                    serve(connection, Session(slot, shared))
                finally:
                    free.append(slot)

            threading.Thread(target=run, daemon=True).start()


if __name__ == "__main__":
    main()
