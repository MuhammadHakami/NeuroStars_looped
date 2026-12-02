"""Generic looped-transformer runner (LoopedWSP frame): embed -> same block R times -> readout.

Holds no task logic. Float64 throughout; runs on the GPU when one is available.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch


class LoopedTransformer:
    def __init__(self, network_dir, device=None, dtype=torch.float64):
        network_dir = Path(network_dir)
        self.cfg = json.loads((network_dir / "network.json").read_text())
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        with np.load(network_dir / "weights.npz") as arrays:
            w = {k: torch.as_tensor(arrays[k], dtype=dtype, device=self.device)
                 for k in arrays.files}
        self.emb = [w[f"emb.{f}"] for f in range(len(self.cfg["fields"]))]
        self.layers = []
        for index, spec in enumerate(self.cfg["layers"]):
            layer = {k: w[f"L{index}.{k}"] for k in ("W1", "b1", "W2", "b2")}
            layer["heads"] = spec["heads"]
            if spec["heads"]:
                layer.update({k: w[f"L{index}.{k}"] for k in ("Wq", "Wk", "Wv", "Wo")})
            self.layers.append(layer)
        self.out_w, self.out_b = w["out.W"], w["out.b"]
        self.alphabet = self.cfg["alphabet"]
        self.graphs = {}

    def loops(self, n_tokens):
        rule = self.cfg["loops"]
        return (rule["const"] + rule["lin"] * -(-n_tokens // rule["div"])
                + rule["log2"] * math.ceil(math.log2(max(n_tokens, 2))))

    @torch.no_grad()
    def hidden(self, tokens, loops=None):
        """tokens: (batch, n, fields) integer array -> final residual stream (batch, n, d)."""
        if not torch.is_tensor(tokens):
            tokens = torch.as_tensor(np.asarray(tokens), dtype=torch.long, device=self.device)
        if tokens.ndim == 2:
            tokens = tokens[None]
        h = sum(table[tokens[..., f]] for f, table in enumerate(self.emb))
        for _ in range(self.loops(tokens.shape[1]) if loops is None else loops):
            for layer in self.layers:
                if layer["heads"]:
                    q, k, v = h @ layer["Wq"], h @ layer["Wk"], h @ layer["Wv"]
                    outs, k0, v0 = [], 0, 0
                    for head in layer["heads"]:
                        dk, dv = head["dk"], head["dv"]
                        s = (q[..., k0:k0 + dk] / math.sqrt(dk)) @ k[..., k0:k0 + dk].transpose(-1, -2)
                        if head["mask"] == "causal":
                            n = s.shape[-1]
                            s = s.masked_fill(torch.triu(torch.ones(n, n, dtype=torch.bool,
                                                                    device=self.device), 1), -math.inf)
                        outs.append(torch.softmax(s, dim=-1) @ v[..., v0:v0 + dv])
                        k0, v0 = k0 + dk, v0 + dv
                    h = h + torch.cat(outs, dim=-1) @ layer["Wo"]
                h = h + torch.relu(h @ layer["W1"] + layer["b1"]) @ layer["W2"] + layer["b2"]
        return h

    def _picks(self, tokens, loops=None):
        return (self.hidden(tokens, loops) @ self.out_w + self.out_b).argmax(dim=-1)

    def _graph(self, shape):
        """A CUDA graph of the whole looped pass for one token shape (same arithmetic, replayed
        without per-operation launch overhead)."""
        if shape not in self.graphs:
            static = torch.zeros(shape, dtype=torch.long, device=self.device)
            stream = torch.cuda.Stream(self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._picks(static)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                picks = self._picks(static)
            self.graphs = {**self.graphs, shape: (graph, static, picks)}
        return self.graphs[shape]

    def emit(self, tokens, loops=None):
        """Return, per batch item, the concatenation of the strings written at each position."""
        tokens = np.asarray(tokens)
        tokens = tokens[None] if tokens.ndim == 2 else tokens
        if self.device.type == "cuda" and loops is None:
            graph, static, picks = self._graph(tokens.shape)
            static.copy_(torch.as_tensor(tokens, dtype=torch.long))
            graph.replay()
            picks = picks.cpu().numpy()
        else:
            picks = self._picks(tokens, loops).cpu().numpy()
        return ["".join(self.alphabet[i] for i in row) for row in picks]
