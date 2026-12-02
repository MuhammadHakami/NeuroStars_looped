"""Analytically construct every weight of the LoopedWSP navigation policy (no training).

One shared block = 9 attention heads + one ReLU MLP, run LOOPS times per simulator step.

  heads 0..7  wavefront: each cell reads REACHED (and BLOCK for straight heads) of its
              neighbour in direction j by hard attention on shifted one-hot coordinates.
  head 8      agent read: the agent token copies SRC and the parent pointer of its own cell.
  heads 9-11  corridor probes: the agent's heading one-hot is mapped (linearly, in W_Q) to the
              coordinates of the cells 1 and 2 steps ahead, and BLOCK is read from them.
  head 12     race read: the agent token reads which candidate headings have fired.
  MLP         (a) cell update: an unreached free cell latches REACHED and a parent pointer
                  toward the highest-priority reached neighbour (diagonals need both
                  adjacent straight cells free, so paths never cut corners);
              (b) action logits at the agent token from parent pointer x heading bin,
                  grounding command, and arrival at the final sub-goal;
              (c) ROUTE: a candidate heading token fires once its corridor is free and the
                  wave has reached its end. The wave spreads from the sub-goal, so the first
                  candidate to fire is the geodesically best one: the agent latches it;
              (d) erases every scratch channel so attention writes never accumulate.

Usage: python -m lwsp.build_weights [output_dir]
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

from .layout import (ACTIONS, AHEAD_CELLS, ALPHABET, CENTER, CMD_LEFT, CMD_PLAN, CMD_RIGHT, CMD_ROUTE,
                     CMD_STOP, DIRS, FIELDS, GRID, HEADINGS, LOOPS, ORTHOGONAL, PRIORITY,
                     TURN_PRIORITY, action_for, ahead_offset, make_layout)

BETA = 60.0        # attention sharpness: a full coordinate match beats a half match by e^60
BIG = 50.0         # gate strength inside the MLP
EXCLUDE = 4.0      # score penalty (in units of BETA) for keys that must never be attended
LOGIT_STOP, LOGIT_CMD, LOGIT_FREE, LOGIT_PLAN, LOGIT_SCAN = 20.0, 12.0, 6.0, 4.0, 2.0
LOGIT_LEVEL, LOGIT_LOOK = 40.0, 8.0


def build_embeddings(L):
    tables = [np.zeros((size, L.d_model)) for _, size in FIELDS]
    kind, u, v, blocked, source, heading, command, final, unseen, tilt, turn = tables
    kind[:, L.one] = 1.0
    kind[0, L.is_cell] = 1.0
    kind[1, L.is_agent] = 1.0
    kind[2, L.is_cand] = 1.0
    for k in range(HEADINGS):
        turn[k, L.turn.start + k] = 1.0
    for i in range(GRID):
        u[i, L.pu.start + i] = 1.0
        v[i, L.pv.start + i] = 1.0
    blocked[1, L.block] = 1.0
    source[1, L.reached] = 1.0
    source[1, L.src] = 1.0
    for h in range(HEADINGS):
        heading[h, L.head.start + h] = 1.0
    for c in (CMD_PLAN, CMD_LEFT, CMD_RIGHT, CMD_STOP, CMD_ROUTE):
        command[c, L.cmd.start + c - 1] = 1.0
    final[1, L.final] = 1.0
    unseen[1, L.unseen] = 1.0
    tilt[1:, L.tilt] = 1.0                      # camera not level
    tilt[1, L.tilt_down] = 1.0                  # half way down: keep pitching down
    return tables


def build_attention(L):
    dk = 2 * GRID + 1
    heads = [{"dk": dk, "dv": 2 if j in ORTHOGONAL else 1, "mask": "none"} for j in range(8)]
    heads.append({"dk": dk, "dv": 9, "mask": "none"})
    heads += [{"dk": dk, "dv": 3, "mask": "none"} for _ in AHEAD_CELLS]
    race = len(heads)
    heads.append({"dk": dk, "dv": HEADINGS, "mask": "none"})
    n_k, n_v = sum(h["dk"] for h in heads), sum(h["dv"] for h in heads)
    Wq, Wk = np.zeros((L.d_model, n_k)), np.zeros((L.d_model, n_k))
    Wv, Wo = np.zeros((L.d_model, n_v)), np.zeros((n_v, L.d_model))
    gain = BETA * math.sqrt(dk)            # the runner divides scores by sqrt(dk)
    k0 = v0 = 0
    for j, head in enumerate(heads[:race]):
        du, dv = DIRS[j] if j < 8 else (0, 0)
        for i in range(GRID):
            # Key: one-hot coordinates. Query: the coordinates of the wanted neighbour.
            Wk[L.pu.start + i, k0 + i] = 1.0
            Wk[L.pv.start + i, k0 + GRID + i] = 1.0
            if j <= 8 and 0 <= i + du < GRID:
                Wq[L.pu.start + i, k0 + i + du] = gain
            if j <= 8 and 0 <= i + dv < GRID:
                Wq[L.pv.start + i, k0 + GRID + i + dv] = gain
        if j > 8:
            # Probe head: heading bin -> coordinates of the cell ahead (agent sits at CENTER).
            for h in range(HEADINGS):
                au, av = ahead_offset(h, AHEAD_CELLS[j - 9])
                Wq[L.head.start + h, k0 + CENTER + au] = gain
                Wq[L.head.start + h, k0 + GRID + CENTER + av] = gain
        # The agent token shares its cell's coordinates; it must never be a key.
        Wq[L.one, k0 + 2 * GRID] = gain
        Wk[L.is_agent, k0 + 2 * GRID] = -EXCLUDE
        Wk[L.is_cand, k0 + 2 * GRID] = -EXCLUDE
        if j < 8:
            Wv[L.reached, v0] = 1.0
            Wo[v0, L.nb.start + j] = 1.0
            if j in ORTHOGONAL:
                Wv[L.block, v0 + 1] = 1.0
                Wo[v0 + 1, L.nbb.start + ORTHOGONAL.index(j)] = 1.0
        elif j > 8:
            Wv[L.block, v0] = 1.0
            Wo[v0, L.ahead.start + j - 9] = 1.0
            Wv[L.unseen, v0 + 1] = 1.0
            Wo[v0 + 1, L.ahead_unseen.start + j - 9] = 1.0
            if j - 9 == len(AHEAD_CELLS) - 1:
                Wv[L.reached, v0 + 2] = 1.0
                Wo[v0 + 2, L.end_reached] = 1.0
        else:
            Wv[L.src, v0] = 1.0
            Wo[v0, L.a_src] = 1.0
            for d in range(8):
                Wv[L.dir.start + d, v0 + 1 + d] = 1.0
                Wo[v0 + 1 + d, L.a_dir.start + d] = 1.0
        k0, v0 = k0 + head["dk"], v0 + head["dv"]
    # Race head: the agent attends uniformly to the HEADINGS candidates and sums their fires.
    Wq[L.is_agent, k0], Wk[L.is_cand, k0] = gain, 1.0
    for k in range(HEADINGS):
        Wv[L.fire.start + k, v0 + k] = 1.0
        Wo[v0 + k, L.win.start + k] = float(HEADINGS)
    return heads, Wq, Wk, Wv, Wo


def build_mlp(L):
    units = []                                  # (input weights, bias, output weights)

    def unit(inputs, bias, outputs):
        units.append((inputs, bias, outputs))

    # (a) wavefront update, cells only.
    for rank, j in enumerate(PRIORITY):
        inputs = {L.nb.start + j: 1.0, L.block: -BIG, L.reached: -BIG, L.is_agent: -BIG,
                  L.is_cand: -BIG}
        for earlier in PRIORITY[:rank]:
            inputs[L.nb.start + earlier] = -1.0
        if j not in ORTHOGONAL:
            for side in ((j - 1) % 8, (j + 1) % 8):
                inputs[L.nbb.start + ORTHOGONAL.index(side)] = -BIG
        unit(inputs, 0.0, {L.reached: 1.0, L.dir.start + j: 1.0})

    # (b) action logits, agent only.
    act = {name: L.act.start + i for i, name in enumerate(ACTIONS)}
    cmd = lambda c: L.cmd.start + c - 1
    unit({cmd(CMD_STOP): 1.0, L.is_cell: -BIG}, 0.0, {act["STOP"]: LOGIT_STOP})
    unit({L.a_src: 1.0, L.final: 1.0, cmd(CMD_PLAN): 1.0, L.is_cell: -BIG}, -2.0,
         {act["STOP"]: LOGIT_STOP})
    unit({cmd(CMD_LEFT): 1.0, L.is_cell: -BIG}, 0.0, {act["TURN_LEFT"]: LOGIT_CMD})
    unit({cmd(CMD_RIGHT): 1.0, L.is_cell: -BIG}, 0.0, {act["TURN_RIGHT"]: LOGIT_CMD})
    # Grounding wants to advance and the corridor ahead is free: go straight.
    probes = range(len(AHEAD_CELLS))
    free = {cmd(CMD_PLAN): 1.0, L.is_cell: -BIG}
    free.update({L.ahead.start + n: -BIG for n in probes})
    free.update({L.ahead_unseen.start + n: -BIG for n in probes})
    unit(free, 0.0, {act["MOVE_FORWARD"]: LOGIT_FREE})
    # Active scan: the corridor is not known to be blocked but part of it was never seen
    # (it lies under the camera): pitch the camera down before stepping into it.
    look = {cmd(CMD_PLAN): BIG, L.is_cell: -BIG, L.tilt: -BIG}
    look.update({L.ahead.start + n: -BIG for n in probes})
    look.update({L.ahead_unseen.start + n: 1.0 for n in probes})
    unit(look, -BIG, {act["LOOK_DOWN"]: LOGIT_LOOK})
    # A pitched camera is always levelled again before anything else happens.
    unit({L.tilt: 1.0, L.tilt_down: -BIG, L.is_cell: -BIG}, 0.0, {act["LOOK_UP"]: LOGIT_LEVEL})
    unit({L.tilt_down: 1.0, L.is_cell: -BIG}, 0.0, {act["LOOK_DOWN"]: LOGIT_LEVEL})
    # Otherwise follow the wavefront's parent pointer around the obstacle or person.
    for j in range(8):
        for h in range(HEADINGS):
            unit({L.a_dir.start + j: 1.0, L.head.start + h: 1.0, cmd(CMD_PLAN): 1.0,
                  L.is_cell: -BIG}, -2.0, {act[action_for(j, h)]: LOGIT_PLAN})
    # (c) ROUTE: the arrival race over candidate headings.
    for k in range(HEADINGS):
        fire = {L.turn.start + k: 1.0, L.end_reached: 1.0}
        fire.update({L.ahead.start + n: -BIG for n in probes})
        unit(fire, -1.0, {L.fire.start + k: 1.0})
    for rank, k in enumerate(TURN_PRIORITY):
        choose = {L.win.start + k: 1.0, L.is_agent: 1.0, L.won: -BIG}
        choose.update({L.win.start + earlier: -1.0 for earlier in TURN_PRIORITY[:rank]})
        unit(choose, -1.0, {L.chosen.start + k: 1.0, L.won: 1.0})
    route, straight = cmd(CMD_ROUTE), L.chosen.start
    go = {straight: 1.0, route: 1.0}
    go.update({L.ahead_unseen.start + n: -BIG for n in probes})
    unit(go, -1.0, {act["MOVE_FORWARD"]: LOGIT_FREE})
    look = {straight: BIG, route: BIG, L.tilt: -BIG}
    look.update({L.ahead_unseen.start + n: 1.0 for n in probes})
    unit(look, -2.0 * BIG, {act["LOOK_DOWN"]: LOGIT_LOOK})
    for k in range(1, HEADINGS):
        side = "TURN_LEFT" if k <= HEADINGS // 2 else "TURN_RIGHT"
        unit({L.chosen.start + k: 1.0, route: 1.0}, -1.0, {act[side]: LOGIT_FREE})
    # No route yet (or nothing commanded): rotate in place to scan.
    unit({L.is_agent: 1.0}, 0.0, {act["TURN_LEFT"]: LOGIT_SCAN})

    # (d) erase scratch channels and the previous loop's action logits (all are >= 0).
    scratch = list(range(L.nb.start, L.nb.stop)) + list(range(L.nbb.start, L.nbb.stop))
    scratch += [L.a_src] + list(range(L.a_dir.start, L.a_dir.stop))
    scratch += list(range(L.ahead.start, L.ahead.stop))
    scratch += list(range(L.ahead_unseen.start, L.ahead_unseen.stop))
    scratch += [L.end_reached] + list(range(L.fire.start, L.fire.stop))
    scratch += list(range(L.win.start, L.win.stop))
    scratch += list(range(L.act.start, L.act.stop))
    for channel in scratch:
        unit({channel: 1.0}, 0.0, {channel: -1.0})

    W1, b1 = np.zeros((L.d_model, len(units))), np.zeros(len(units))
    W2, b2 = np.zeros((len(units), L.d_model)), np.zeros(L.d_model)
    for n, (inputs, bias, outputs) in enumerate(units):
        for channel, weight in inputs.items():
            W1[channel, n] = weight
        b1[n] = bias
        for channel, weight in outputs.items():
            W2[n, channel] = weight
    return W1, b1, W2, b2


def build_readout(L):
    W, b = np.zeros((L.d_model, len(ALPHABET))), np.zeros(len(ALPHABET))
    W[L.is_cell, 0] = W[L.is_cand, 0] = 100.0   # only the agent token writes
    b[0] = 1.0
    for i in range(len(ACTIONS)):
        W[L.act.start + i, 1 + i] = 1.0
    return W, b


def build(output_dir):
    L = make_layout()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    arrays = {f"emb.{f}": table for f, table in enumerate(build_embeddings(L))}
    heads, Wq, Wk, Wv, Wo = build_attention(L)
    W1, b1, W2, b2 = build_mlp(L)
    out_w, out_b = build_readout(L)
    arrays.update({"L0.Wq": Wq, "L0.Wk": Wk, "L0.Wv": Wv, "L0.Wo": Wo, "L0.W1": W1,
                   "L0.b1": b1, "L0.W2": W2, "L0.b2": b2, "out.W": out_w, "out.b": out_b})
    config = {"d_model": L.d_model, "fields": [name for name, _ in FIELDS],
              "layers": [{"heads": heads, "d_ff": int(W1.shape[1])}],
              "loops": {"const": LOOPS, "lin": 0, "div": 1, "log2": 0},
              "alphabet": list(ALPHABET)}
    np.savez_compressed(output / "weights.npz", **arrays)
    (output / "network.json").write_text(json.dumps(config, indent=1) + "\n")
    return config, arrays


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("network")
    cfg, weights = build(target)
    total = sum(a.size for a in weights.values())
    print(f"wrote {target}: d_model={cfg['d_model']} d_ff={cfg['layers'][0]['d_ff']} "
          f"heads={len(cfg['layers'][0]['heads'])} loops={cfg['loops']['const']} weights={total}")
