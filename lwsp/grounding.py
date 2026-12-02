"""Frozen grounding primitive: the released HA-VLN-CMA checkpoint proposes the next action.

The checkpoint is loaded as published and never updated. Its recurrent state is advanced with
the action the LoopedWSP policy actually executed, not with its own proposal.
"""
import math
from unittest.mock import patch

import numpy as np
import torch

POLICY_ACTIONS = ("STOP", "MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT")
HIDDEN_SIZE = 512
VOCAB_SIZE = 5401


class CMAGrounding:
    def __init__(self, policy_class, config, observation_space, checkpoint_path, device):
        from gym import spaces
        import torchvision.models
        self.device = torch.device(device)
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)["state_dict"]
        factory = torchvision.models.resnet50
        with patch.object(torchvision.models, "resnet50",
                          side_effect=lambda *a, **k: factory(weights=None)):
            self.policy = policy_class.from_config(config, observation_space,
                                                   spaces.Discrete(len(POLICY_ACTIONS)))
        self.policy.load_state_dict(state, strict=True)
        self.policy.to(self.device).eval()
        for parameter in self.policy.parameters():
            parameter.requires_grad_(False)
        self.reset()

    def reset(self):
        layers = self.policy.net.num_recurrent_layers
        self.hidden = torch.zeros(1, layers, HIDDEN_SIZE, device=self.device)
        self.previous = torch.zeros(1, 1, dtype=torch.long, device=self.device)
        self.mask = torch.zeros(1, 1, dtype=torch.uint8, device=self.device)

    @torch.no_grad()
    def propose(self, observation, last_action):
        from habitat_baselines.utils.common import batch_obs
        from vlnce_baselines.common.utils import extract_instruction_tokens
        if last_action is not None:
            index = POLICY_ACTIONS.index(last_action) if last_action in POLICY_ACTIONS else 0
            self.previous.fill_(index)
            self.mask.fill_(1)
        tokens = observation["instruction"]["tokens"]
        if not tokens or max(tokens) >= VOCAB_SIZE or min(tokens) < 0:
            raise ValueError("CMA requires vocabulary tokens, not BERT indices")
        batch = batch_obs(extract_instruction_tokens([observation], "instruction"), self.device)
        action, self.hidden = self.policy.act(batch, self.hidden, self.previous, self.mask,
                                              deterministic=True)
        return POLICY_ACTIONS[int(action.item())]


class ScriptedGrounding:
    """Test double: replays a fixed list of proposals, then proposes STOP."""

    def __init__(self, proposals):
        self.script = list(proposals)
        self.reset()

    def reset(self):
        self.cursor = 0

    def propose(self, observation, last_action):
        proposal = self.script[self.cursor] if self.cursor < len(self.script) else "STOP"
        self.cursor += 1
        return proposal


class StreamVLNGrounding:
    """Client of scripts/streamvln_server.py: a frozen video-language navigator proposes the
    next action from the instruction text and the forward RGB frames."""

    def __init__(self, socket_path="/tmp/streamvln.sock", crop_hfov=None, camera_hfov=90.0,
                 rewrites=None):
        """crop_hfov: show the model only the central crop_hfov degrees (4:3) of the provided
        frame, approximating the view it was trained on without touching the camera."""
        from multiprocessing.connection import Client
        if crop_hfov is not None and not 0 < crop_hfov <= camera_hfov:
            raise ValueError("crop_hfov must be within the camera's field of view")
        self.crop = None if crop_hfov is None else (
            math.tan(math.radians(crop_hfov) / 2) / math.tan(math.radians(camera_hfov) / 2))
        self.rewrites = rewrites           # {original text: shorter text}, or None
        self.connection = Client(socket_path, family="AF_UNIX")
        self.started = False

    def _call(self, kind, payload):
        self.connection.send((kind, payload))
        return self.connection.recv()

    def _view(self, rgb):
        if self.crop is None:
            return rgb
        rows, cols = rgb.shape[:2]
        width = round(cols * self.crop)
        height = min(rows, round(width * 3 / 4))
        top, left = (rows - height) // 2, (cols - width) // 2
        return np.ascontiguousarray(rgb[top:top + height, left:left + width])

    def reset(self):
        self.started = False

    def propose(self, observation, last_action):
        if not self.started:
            text = observation["instruction"]["text"]
            if self.rewrites is not None:
                text = self.rewrites[" ".join(text.split())]
            self._call("reset", text)
            self.started = True
        proposal = self._call("step", self._view(observation["rgb"]))
        if proposal not in POLICY_ACTIONS:
            raise ValueError(f"unexpected proposal {proposal!r}")
        return proposal


class PanoVLNNavigator:
    """Client of scripts/panovln_server.py: a frozen panoramic navigator plans 18 actions."""

    def __init__(self, socket_path="/tmp/panovln.sock"):
        from multiprocessing.connection import Client
        self.connection = Client(socket_path, family="AF_UNIX")

    def predict(self, instruction, panoramas, explain=False):
        """With `explain`, a third value carries the navigator's own numbers for this request."""
        self.connection.send((instruction, panoramas, explain) if explain else (instruction, panoramas))
        actions, costs, *extra = self.connection.recv()
        if not actions or any(a not in POLICY_ACTIONS for a in actions):
            raise ValueError(f"unexpected plan {actions!r}")
        return (actions, costs, *extra)
