"""Rosetta analysis: is the free-space geometry that the LoopedWSP policy computes by construction
also present, up to one linear map, in the frozen navigator's learned states?

Two frozen spaces, one linear map, few pairs (the recipe of Platonic Reasoning, github.com/galilai-group/
platonic-reasoning, applied to navigation):

  X  the navigator's layer state of each of the 30 panorama columns (12 degrees each), learned from data
  Y  the LoopedWSP policy's wave on the agent's height map, read from its residual stream: how far the
     floor is free along that column's direction, and when the wave arrives there

  build RUN_DIR OUT.npz [--split train]      one row per navigator decision (needs --explain --dump-frames runs)
  fit TRAIN.npz VAL.npz OUT.json MAP.npz     fit on TRAIN houses only; every number is measured on VAL

The map is fitted on train houses and judged on val_unseen houses; val_unseen is never fitted.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
COLUMNS, COLUMN_DEG = 30, 12.0
REACH_M, RAY_STEP_M = 1.6, 0.05
RINGS_M = (0.5, 1.0, 1.5)                    # where the wave's arrival pass is read
RIDGE = 300.0


# ------------------------------------------------------------------ the policy's wave ----
def wave(policy, layout, blocked):
    """Arrival pass of the wave at every cell (-1: never), with the agent's own cell as the source.
    Read from the `reached` channel of the residual stream after each pass of the shared block."""
    import torch
    from lwsp.layout import CENTER, CMD_ROUTE, GRID, LOOPS
    from lwsp.tokenizer import tokenize
    source = np.zeros((GRID, GRID), dtype=bool)
    source[CENTER, CENTER] = True
    tokens = torch.as_tensor(tokenize(blocked, source, 0, CMD_ROUTE, final=False), dtype=torch.long,
                             device=policy.device)[None]
    arrival = np.full((GRID, GRID), -1)
    for loops, hidden in enumerate(passes(policy, tokens, LOOPS)):
        reached = (hidden[0, :GRID * GRID, layout.reached] > 0.5).reshape(GRID, GRID).cpu().numpy()
        arrival[(arrival < 0) & reached] = loops
    return arrival


def passes(policy, tokens, loops):
    """The residual stream after 0, 1, ..., loops passes of the shared block (same arithmetic as
    LoopedTransformer.hidden, which only returns the last one)."""
    import torch
    with torch.no_grad():
        h = sum(table[tokens[..., f]] for f, table in enumerate(policy.emb))
        yield h
        for _ in range(loops):
            for layer in policy.layers:
                if layer["heads"]:
                    q, k, v = h @ layer["Wq"], h @ layer["Wk"], h @ layer["Wv"]
                    outs, k0, v0 = [], 0, 0
                    for head in layer["heads"]:
                        dk, dv = head["dk"], head["dv"]
                        score = (q[..., k0:k0 + dk] / math.sqrt(dk)) @ k[..., k0:k0 + dk].transpose(-1, -2)
                        outs.append(torch.softmax(score, dim=-1) @ v[..., v0:v0 + dv])
                        k0, v0 = k0 + dk, v0 + dv
                    h = h + torch.cat(outs, dim=-1) @ layer["Wo"]
                h = h + torch.relu(h @ layer["W1"] + layer["b1"]) @ layer["W2"] + layer["b2"]
            yield h


def reference_wave(blocked, source=None):
    """The same wave by an ordinary breadth-first search (8 moves, no corner cutting): the check."""
    from lwsp.layout import CENTER, DIRS, GRID, LOOPS
    floor = np.array(blocked, dtype=bool)
    floor[0, :] = floor[-1, :] = floor[:, 0] = floor[:, -1] = True
    floor[CENTER, CENTER] = False
    arrival = np.full((GRID, GRID), -1)
    front = [(CENTER, CENTER)] if source is None else [tuple(c) for c in np.argwhere(np.asarray(source) & ~floor)]
    for cell in front:
        arrival[cell] = 0
    for step in range(1, LOOPS + 1):
        new = []
        for u, v in front:
            for du, dv in DIRS:
                a, b = u + du, v + dv
                if floor[a, b] or arrival[a, b] >= 0:
                    continue
                if du and dv and (floor[u + du, v] or floor[u, v + dv]):
                    continue
                arrival[a, b] = step
                new.append((a, b))
        front = new
    return arrival


def column_angles(facing):
    """World heading of each panorama column (column 0 is the far left of the image)."""
    return facing + np.radians(180.0 - (np.arange(COLUMNS) + 0.5) * COLUMN_DEG)


def rose(arrival, facing):
    """Per column: free reach along its direction (m), and the wave's arrival pass at three radii."""
    from lwsp.layout import CELL_M, CENTER, LOOPS
    out = np.zeros((COLUMNS, 1 + len(RINGS_M)), np.float32)
    for c, angle in enumerate(column_angles(facing)):
        reach = 0.0
        for r in np.arange(RAY_STEP_M, REACH_M + 1e-6, RAY_STEP_M):
            u = CENTER + int(round(r * math.cos(angle) / CELL_M))
            v = CENTER + int(round(r * math.sin(angle) / CELL_M))
            if arrival[u, v] < 0:
                break
            reach = r
        out[c, 0] = reach
        for k, ring in enumerate(RINGS_M):
            a = arrival[CENTER + int(round(ring * math.cos(angle) / CELL_M)),
                        CENTER + int(round(ring * math.sin(angle) / CELL_M))]
            out[c, 1 + k] = LOOPS + 1 if a < 0 else a
    return out


def build(run_dir, out, split):
    import torch
    from lwsp.layout import make_layout
    from lwsp.runner import LoopedTransformer
    policy, layout = LoopedTransformer(ROOT / "lwsp/network", dtype=torch.float32), make_layout()
    columns, states, roses, fields, meta, exact, cells = [], [], [], [], [], 0, 0
    for partial in sorted(Path(run_dir).glob(f"*/partial/{split}-*.json")):
        part = partial.parents[1]
        for row in json.loads(partial.read_text())["rows"]:
            maps_file = part / "frames" / f"{row['episode_id']}-maps.npz"
            if not maps_file.exists():
                continue
            maps = np.load(maps_file)
            by_step = {int(s): b for s, b in zip(maps["steps"], maps["blocked"])}
            cols = np.load(part / "states" / f"{row['episode_id']}-cols.npy")
            state = np.load(part / "states" / f"{row['episode_id']}.npy")
            scan = partial.stem.split("-", 1)[1]
            for index, decision in enumerate(row["decisions"]):
                blocked = by_step.get(int(decision["step"]))
                if blocked is None:
                    continue
                arrival = wave(policy, layout, blocked)
                reference = reference_wave(blocked)
                exact += int((arrival == reference).all())
                cells += 1
                columns.append(cols[index])
                states.append(state[index])
                roses.append(rose(arrival, decision["facing"]))
                fields.append(arrival.astype(np.int8))
                meta.append((scan, row["episode_id"], int(decision["step"]), float(decision["facing"])))
    np.savez_compressed(out, columns=np.stack(columns), states=np.stack(states), roses=np.stack(roses),
                        fields=np.stack(fields), scan=np.array([m[0] for m in meta]),
                        episode=np.array([m[1] for m in meta]), step=np.array([m[2] for m in meta]),
                        facing=np.array([m[3] for m in meta]))
    print(f"wrote {out}: {len(meta)} decisions, {len({m[1] for m in meta})} episodes, {len({m[0] for m in meta})} houses")
    print(f"wave in the network == breadth-first search, all {33 * 33} cells: {exact} of {cells} maps")


# ------------------------------------------------------------------ depth of the computation ----
def depth(run_dir, out, limit=2000, seed=0):
    """On real ROUTE calls: is the wave exact, and after how many passes is the emitted action final?"""
    import torch
    from lwsp.layout import CENTER, GRID, LOOPS, make_layout
    from lwsp.runner import LoopedTransformer
    policy, layout = LoopedTransformer(ROOT / "lwsp/network", dtype=torch.float32), make_layout()
    calls = [(str(f), k) for f in sorted(Path(run_dir).glob("*/frames/*-routes.npz"))
             for k in range(len(np.load(f)["steps"]))]
    rng = np.random.default_rng(seed)
    picked = [calls[i] for i in sorted(rng.choice(len(calls), min(limit, len(calls)), replace=False))]
    rows, cache = [], {}
    for name, k in picked:
        if name not in cache:
            cache = {name: np.load(name)["tokens"]}
        tokens = cache[name][k].astype(np.int64)
        cells = tokens[:GRID * GRID]
        blocked, source = cells[:, 3].reshape(GRID, GRID) > 0, cells[:, 4].reshape(GRID, GRID) > 0
        arrival, actions = np.full((GRID, GRID), -1), []
        for loops, hidden in enumerate(passes(policy, torch.as_tensor(tokens, device=policy.device)[None], LOOPS)):
            reached = (hidden[0, :GRID * GRID, layout.reached] > 0.5).reshape(GRID, GRID).cpu().numpy()
            arrival[(arrival < 0) & reached] = loops
            actions.append(int((hidden[0, -1] @ policy.out_w + policy.out_b).argmax()))
        reference = reference_wave(blocked, source)
        settled = next(p for p in range(LOOPS + 1) if all(a == actions[-1] for a in actions[p:]))
        rows.append({"file": name, "call": int(k), "exact": bool((arrival == reference).all()),
                     "distance": int(reference[CENTER, CENTER]), "settled": int(settled),
                     "action": policy.alphabet[actions[-1]]})
    reach = [r for r in rows if r["distance"] >= 0]
    by_distance = {}
    for r in reach:
        by_distance.setdefault(r["distance"], []).append(r["settled"])
    report = {"route_calls_in_runs": len(calls), "calls_checked": len(rows),
              "wave_equals_breadth_first_search": sum(r["exact"] for r in rows),
              "sub_goal_reachable": len(reach),
              "settled_pass_by_distance": {str(d): [float(np.median(v)), int(min(v)), int(max(v)), len(v)]
                                           for d, v in sorted(by_distance.items())},
              "share_settled_by_pass": [float(np.mean([r["settled"] <= p for r in rows])) for p in range(LOOPS + 1)],
              "pearson_distance_vs_settled": pearson(np.array([r["distance"] for r in reach], float),
                                                     np.array([r["settled"] for r in reach], float)),
              "rows": rows}
    Path(out).write_text(json.dumps(report))
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))


# ------------------------------------------------------------------ the alignment ----
def standardise(train, *others):
    mean, scale = train.mean(axis=0), train.std(axis=0) + 1e-6
    return [(a - mean) / scale for a in (train, *others)]


def ridge(x, y, penalty=RIDGE):
    """One linear map (dual form: rows are fewer than the 2,560 state dimensions when pairs are few)."""
    if len(x) < x.shape[1]:
        return x.T @ np.linalg.solve(x @ x.T + penalty * np.eye(len(x)), y)
    return np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y)


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def mutual_knn(x, y, k=10):
    """Share of the k nearest neighbours that two spaces agree on (Platonic Representation Hypothesis)."""
    def neighbours(z):
        z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)
        sim = z @ z.T
        np.fill_diagonal(sim, -np.inf)
        return np.argsort(-sim, axis=1)[:, :k]
    a, b = neighbours(x), neighbours(y)
    return float(np.mean([len(set(p) & set(q)) / k for p, q in zip(a, b)]))


def pca(train, dims):
    mean = train.mean(axis=0)
    _, _, vt = np.linalg.svd(train - mean, full_matrices=False)
    return lambda z: (z - mean) @ vt[:dims].T


def rotation_retrieval(xt, yt, xv, yv, dims=16):
    """Reduce both spaces to `dims` axes (train), align them by ONE orthogonal rotation fitted on train
    pairs, then find each val decision's own LoopedWSP wave among all val waves from its navigator state."""
    px, py = pca(xt, dims), pca(yt, dims)
    a, b = px(xt), py(yt)
    scale_a, scale_b = a.std(axis=0) + 1e-6, b.std(axis=0) + 1e-6
    u, _, vt = np.linalg.svd((a / scale_a).T @ (b / scale_b))
    turn = u @ vt
    mapped, target = (px(xv) / scale_a) @ turn, py(yv) / scale_b
    mapped /= np.linalg.norm(mapped, axis=1, keepdims=True) + 1e-9
    target /= np.linalg.norm(target, axis=1, keepdims=True) + 1e-9
    sim = mapped @ target.T
    rank = (sim > np.diag(sim)[:, None]).sum(axis=1)
    return {"top1": float((rank == 0).mean()), "top5": float((rank < 5).mean()),
            "median_rank": float(np.median(rank)) + 1, "candidates": int(len(xv)),
            "chance_top1": 1.0 / len(xv), "chance_top5": 5.0 / len(xv)}


def fit(train_file, val_file, out, map_file, seed=0):
    train, val = np.load(train_file), np.load(val_file)
    if set(train["scan"]) & set(val["scan"]):
        raise SystemExit("train and val share houses")
    rng = np.random.default_rng(seed)
    flat = lambda d: (d["columns"].reshape(-1, d["columns"].shape[-1]).astype(np.float32),
                      d["roses"].reshape(-1, d["roses"].shape[-1]))
    (xt, yt), (xv, yv) = flat(train), flat(val)
    xt_s, xv_s = standardise(xt, xv)
    y_mean, y_scale = yt.mean(axis=0), yt.std(axis=0) + 1e-6
    weights = ridge(xt_s, (yt - y_mean) / y_scale)
    predicted = xv_s @ weights * y_scale + y_mean
    names = ["free reach (m)"] + [f"wave arrival at {r} m (passes)" for r in RINGS_M]
    report = {"train": {"decisions": int(len(train["step"])), "episodes": int(len(set(train["episode"]))),
                        "houses": int(len(set(train["scan"])))},
              "val": {"decisions": int(len(val["step"])), "episodes": int(len(set(val["episode"]))),
                      "houses": int(len(set(val["scan"])))},
              "column_map": {name: {"pearson": pearson(predicted[:, k], yv[:, k]),
                                    "r2": float(1 - ((predicted[:, k] - yv[:, k]) ** 2).sum()
                                                / ((yv[:, k] - yv[:, k].mean()) ** 2).sum())}
                             for k, name in enumerate(names)}}
    # control: the same fit with the pairs broken (targets of another decision)
    shuffled = ridge(xt_s, ((yt - y_mean) / y_scale)[rng.permutation(len(yt))])
    report["column_map_shuffled_pairs"] = pearson((xv_s @ shuffled * y_scale + y_mean)[:, 0], yv[:, 0])
    # how many paired decisions the one map needs (each decision gives 30 column pairs)
    decisions_of = np.repeat(np.arange(len(train["step"])), COLUMNS)
    curve = {}
    for count in (3, 10, 30, 100, 300, 1000, len(train["step"])):
        if count > len(train["step"]):
            continue
        scores = []
        for _ in range(5 if count < len(train["step"]) else 1):
            rows = np.isin(decisions_of, rng.choice(len(train["step"]), count, replace=False))
            a, b = standardise(xt[rows], xv)
            m, s = yt[rows].mean(axis=0), yt[rows].std(axis=0) + 1e-6
            scores.append(pearson((b @ ridge(a, (yt[rows] - m) / s) * s + m)[:, 0], yv[:, 0]))
        curve[count] = [float(np.mean(scores)), float(np.min(scores)), float(np.max(scores))]
    report["pairs_curve_free_reach_pearson"] = curve
    # decision level: the whole rose of a decision against the navigator's states of that decision
    dec = lambda d: (d["columns"].astype(np.float32).mean(axis=1), d["states"].astype(np.float32),
                     d["roses"].reshape(len(d["roses"]), -1))
    (ct, st, rt), (cv, sv, rv) = dec(train), dec(val)
    wide = lambda d: pca(train["columns"].reshape(-1, train["columns"].shape[-1]).astype(np.float32), 8)(
        d["columns"].reshape(-1, d["columns"].shape[-1]).astype(np.float32)).reshape(len(d["columns"]), -1)
    wt, wv = wide(train), wide(val)                     # 30 columns x 8 axes: keeps which column is where
    rt_s, rv_s = standardise(rt, rv)
    report["mutual_knn_val"] = {
        "columns_vs_wave": mutual_knn(standardise(wt, wv)[1], rv_s),
        "final_state_vs_wave": mutual_knn(standardise(st, sv)[1], rv_s),
        "shuffled_pairs": float(np.mean([mutual_knn(standardise(wt, wv)[1], rv_s[rng.permutation(len(rv_s))])
                                         for _ in range(20)]))}
    report["one_rotation_retrieval_val"] = {
        "columns": rotation_retrieval(*standardise(wt, wv)[:1], rt_s, standardise(wt, wv)[1], rv_s),
        "final_state": rotation_retrieval(standardise(st, sv)[0], rt_s, standardise(st, sv)[1], rv_s)}
    Path(out).write_text(json.dumps(report, indent=1))
    np.savez_compressed(map_file, weights=weights.astype(np.float32), x_mean=xt.mean(axis=0),
                        x_scale=xt.std(axis=0) + 1e-6, y_mean=y_mean, y_scale=y_scale)
    print(json.dumps(report, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=("build", "fit", "depth"))
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--split", default="train")
    args = parser.parse_args()
    if args.kind == "depth":
        depth(args.paths[0], args.paths[1])
    elif args.kind == "build":
        build(args.paths[0], args.paths[1], args.split)
    else:
        fit(*args.paths)


if __name__ == "__main__":
    main()
