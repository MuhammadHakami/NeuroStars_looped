"""Fit the view head (lwsp.pano_agent.ViewHead) on TRAINING-split decisions only.

  python scripts/fit_view_head.py WORK_DIR OUT.npz [--dump views_train.npz] [--rollouts DIR ...]
         [--focus ID,ID --focus-weight 20] [--decay 0.03]

Each decision gives the navigator's per-heading states (30 columns) and last prompt state at
layer 18, what the navigator answered, and from the reference route (privileged supervision,
allowed for training) the heading that follows the route and whether this is the place to stop.
Rollout folders made with `run_lwsp.py --explain` add the decisions the head itself caused, so
it learns to recover from its own mistakes (a later round of the same fit).
"""
import argparse
import glob
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalogue_faults import label  # noqa: E402
from lwsp_head_cols import CEN, pull  # noqa: E402

LAYER_IN_DUMP = 3              # dump_view_states.LAYERS.index(18)


def from_dump(path):
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    k = LAYER_IN_DUMP if z["columns"].shape[1] == 6 else 0
    return (z["columns"][:, k], z["last"][:, k],
            [(m["episode_id"], m["needed_turn"], m["answered_turn"], m["should_stop"], m["decision"]) for m in meta])


def from_rollouts(folders, episodes):
    cols, last, meta = [], [], []
    for folder in folders:
        for path in sorted(glob.glob(str(Path(folder) / "*/partial/*.json")) +
                           glob.glob(str(Path(folder) / "partial/*.json"))):
            states = Path(path).parents[1] / "states"
            try:
                rows = json.loads(Path(path).read_text())["rows"]
            except (json.JSONDecodeError, KeyError):           # being written by a running worker
                continue
            for row in rows:
                c = states / f"{row['episode_id']}-cols.npy"
                if not c.exists() or not row.get("decisions"):
                    continue
                cols.append(np.load(c))
                last.append(np.load(states / f"{row['episode_id']}-last.npy"))
                meta += [(row["episode_id"], d["needed_turn"], d["answered_turn"], d["should_stop"], d["decision"])
                         for d in label(row, episodes[row["episode_id"]])]
    if not cols:
        return None
    return np.concatenate(cols), np.concatenate(last), meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dump", default="views_train.npz")
    parser.add_argument("--rollouts", nargs="*", default=[])
    parser.add_argument("--focus", default="")
    parser.add_argument("--focus-weight", type=float, default=1.0)
    parser.add_argument("--decay", type=float, default=0.03)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--no-pull", action="store_true", help="judge from the view alone (no pull "
                        "towards the navigator's own choice)")
    parser.add_argument("--hard", type=float, default=0.0,
                        help="contrastive hard negative: on a faulty decision the navigator's own (wrong) "
                             "heading counts 1+HARD times in the softmax denominator (InfoNCE with a hard negative)")
    parser.add_argument("--hidden", type=int, default=0, help="projection head width (0: one linear map)")
    parser.add_argument("--anchor", type=float, default=1.0,
                        help="weight of decisions where the navigator was right (anchoring, ComCLIP-style)")
    parser.add_argument("--prefer", type=float, default=0.0,
                        help="decision-focused preference term (AVERT-VLN DPO / SACA contrastive correction): "
                             "softplus(-beta * (score[route heading] - score[navigator heading]))")
    parser.add_argument("--ua", type=float, default=0.0,
                        help="uncertainty-aware negatives (TPC, NeurIPS 2026): a heading whose frozen view state "
                             "is nearly the same as the route heading's gets weight sigmoid(UA*(mu - cos)) in the "
                             "softmax denominator, so aliased views are not pushed apart")
    parser.add_argument("--ua-quantile", type=float, default=0.9, help="mu: this quantile of non-neighbour cosines")
    parser.add_argument("--divergence-only", action="store_true",
                        help="apply the preference term only at the first wrong decision of each episode (SACA)")
    parser.add_argument("--only-first", action="store_true", help="start head: first decisions only")
    parser.add_argument("--bilinear", type=int, default=0,
                        help="rank of a view x prompt-state term: lets the heading score depend on the "
                             "instruction and progress carried by the last prompt state")
    parser.add_argument("--bilinear-decay", type=float, default=0.03)
    parser.add_argument("--hold", type=float, default=0.0,
                        help="leave this share of training episodes out and report the arbiter on them")
    cli = parser.parse_args()
    with gzip.open(cli.work / "data/HA-R2R/train/train.json.gz", "rt") as handle:
        episodes = {str(e["episode_id"]): e for e in json.load(handle)["episodes"]}
    parts = [from_dump(path) for name in cli.dump.split(",") if name
             for path in sorted(cli.work.glob(name))]
    extra = from_rollouts([cli.work / f for f in cli.rollouts], episodes)
    parts += [extra] if extra else []
    cols = np.concatenate([p[0] for p in parts]).astype(np.float32)
    last = np.concatenate([p[1] for p in parts]).astype(np.float32)
    meta = [m for p in parts for m in p[2]]
    if cli.only_first:
        keep = np.array([m[4] == 0 for m in meta])
        cols, last, meta = cols[keep], last[keep], [m for m, k in zip(meta, keep) if k]
    if any(e not in episodes for e, *_ in meta):
        raise SystemExit("only training-split decisions may be used")
    held = set()
    if cli.hold:
        names = sorted({e for e, *_ in meta})
        np.random.default_rng(0).shuffle(names)
        held = set(names[:int(len(names) * cli.hold)])
    out_mask = np.array([e in held for e, *_ in meta])
    focus = set(filter(None, cli.focus.split(",")))
    weight = np.array([0.0 if e in held else cli.focus_weight if e in focus else 1.0 for e, *_ in meta], np.float32)
    nav_right = np.abs((np.array([m[2] for m in meta]) - np.array([m[1] for m in meta]) + 180) % 360 - 180) <= 45
    weight = weight * np.where(nav_right, cli.anchor, 1.0).astype(np.float32)
    # divergence point: the first decision of an episode (in order) where the navigator is wrong
    first_wrong, seen = np.zeros(len(meta), bool), set()
    for k in sorted(range(len(meta)), key=lambda k: (meta[k][0], meta[k][4])):
        if not nav_right[k] and not meta[k][3] and (meta[k][0], id(meta[k]) * 0) not in seen:
            first_wrong[k] = True
            seen.add((meta[k][0], 0))
    need = np.array([m[1] for m in meta], np.float32)
    answered = np.array([m[2] for m in meta], np.float32)
    stop = np.array([float(m[3]) for m in meta], np.float32)
    print(f"decisions {len(meta)}  focus {int((weight > 1).sum())}  stop share {stop.mean():.3f}", flush=True)
    dev = "cuda"
    mu, sd = cols.mean((0, 1)), cols.std((0, 1)) + 1e-6
    mu_s, sd_s = last.mean(0), last.std(0) + 1e-6
    A = torch.tensor((cols - mu) / sd, device=dev)
    S = torch.tensor((last - mu_s) / sd_s, device=dev)
    P = torch.tensor(np.stack([pull(t) for t in answered]), device=dev)
    T = torch.tensor(np.stack([pull(t, 12.0) for t in need]), device=dev)
    T = T / T.sum(1, keepdim=True)
    Wt, St, go = torch.tensor(weight, device=dev), torch.tensor(stop, device=dev), torch.tensor(stop < 0.5, device=dev)
    nav_col = torch.tensor(np.abs(((CEN[None] - answered[:, None]) + 180) % 360 - 180).argmin(1), device=dev)
    faulty = torch.tensor(np.abs((answered - need + 180) % 360 - 180) > 45, device=dev)
    boost = torch.zeros(len(meta), 30, device=dev)
    boost[torch.arange(len(meta), device=dev), nav_col] = float(np.log1p(cli.hard))
    boost = boost * faulty[:, None]
    need_col = torch.tensor(np.abs(((CEN[None] - need[:, None]) + 180) % 360 - 180).argmin(1), device=dev)
    ua_bias = torch.zeros(len(meta), 30, device=dev)
    if cli.ua:
        with torch.no_grad():
            unit = torch.nn.functional.normalize(A, dim=-1)
            cos = torch.einsum("bkd,bd->bk", unit, unit[torch.arange(len(meta), device=dev), need_col])
            apart = torch.tensor(np.abs(((CEN[None] - need[:, None]) + 180) % 360 - 180) > 36, device=dev)
            mu_cos = torch.quantile(cos[apart & (torch.tensor(weight, device=dev) > 0)[:, None]].float()[:200000],
                                    cli.ua_quantile)
            ua_bias = torch.where(apart, torch.nn.functional.logsigmoid(cli.ua * (mu_cos - cos)), ua_bias)
            print(f"uncertainty-aware: mu {mu_cos.item():.3f}, mean weight on far headings "
                  f"{ua_bias[apart].exp().mean().item():.3f}", flush=True)
    prefer_mask = torch.tensor((first_wrong if cli.divergence_only else ~nav_right) & (stop < 0.5),
                               dtype=torch.float32, device=dev)
    torch.manual_seed(0)
    W1 = (torch.randn(A.shape[-1], cli.hidden, device=dev) / A.shape[-1] ** 0.5).requires_grad_(True) \
        if cli.hidden else None
    b1 = torch.zeros(cli.hidden, device=dev, requires_grad=True) if cli.hidden else None
    w = torch.zeros(cli.hidden or A.shape[-1], device=dev, requires_grad=True)
    b = torch.zeros(30, device=dev, requires_grad=True)
    a = torch.zeros(1, device=dev, requires_grad=True)
    v = torch.zeros(S.shape[-1], device=dev, requires_grad=True)
    c = torch.zeros(1, device=dev, requires_grad=True)
    r = cli.bilinear
    U = (torch.randn(A.shape[-1], r, device=dev) / A.shape[-1] ** 0.5).requires_grad_(True) if r else None
    V = torch.zeros(S.shape[-1], r, device=dev, requires_grad=True) if r else None
    optimiser = torch.optim.Adam([w, b, v, c] + ([] if cli.no_pull else [a]) + ([W1, b1] if cli.hidden else []) + ([U, V] if r else []),
                                 lr=2e-3)

    def score(A, P):
        features = torch.relu(A @ W1 + b1) if cli.hidden else A
        z = features @ w + b + a * P
        if r:
            z = z + torch.einsum("bkr,br->bk", A @ U, S @ V)
        return z

    for step in range(1, cli.steps + 1):
        z = score(A, P)
        direction = -(T * torch.log_softmax(z + boost + ua_bias, -1)).sum(1)
        if cli.prefer:
            gap = z.gather(1, need_col[:, None])[:, 0] - z.gather(1, nav_col[:, None])[:, 0]
            direction = direction + prefer_mask * torch.nn.functional.softplus(-cli.prefer * gap)
        stopping = torch.nn.functional.binary_cross_entropy_with_logits(S @ v + c, St, reduction="none")
        loss = ((direction * Wt)[go].sum() / Wt[go].sum() + (stopping * Wt).sum() / Wt.sum()
                + cli.decay * ((w * w).sum() + (v * v).sum() + ((W1 * W1).sum() if cli.hidden else 0)
                              + cli.bilinear_decay * ((V * V).sum() + (U * U).sum() if r else 0)))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    with torch.no_grad():
        pick = CEN[score(A, P).argmax(1).cpu().numpy()]
        right = np.abs((pick - need + 180) % 360 - 180) <= 45
        nav = np.abs((answered - need + 180) % 360 - 180) <= 45
        said = ((S @ v + c) > 0).cpu().numpy()
    g = stop < 0.5
    if held:
        confidence = torch.softmax(score(A, P), -1).max(1).values.detach().cpu().numpy()
        differs = np.abs((pick - answered + 180) % 360 - 180) > 45
        m = out_mask & g
        wrong_nav = m & ~nav
        print(f"navigator wrong {wrong_nav.sum()}: head agrees with it {(wrong_nav & ~differs).sum()}, "
              f"head right {(wrong_nav & right).sum()}")
        print(f"held-out episodes {len(held)}, go decisions {m.sum()}: head {right[m].mean():.3f} navigator {nav[m].mean():.3f}")
        for th in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
            switch = m & differs & (confidence >= th)
            final = np.where(switch, right, nav)
            print(f"  threshold {th}: switch {switch.sum()} -> {final[m].mean():.3f} "
                  f"(fixed {(switch & right & ~nav).sum()}, broken {(switch & ~right & nav).sum()})")
    for name, mask in (("all", ~out_mask), ("focus", weight > 1)):
        if mask.any():
            print(f"{name}: direction {right[mask & g].mean():.3f} (navigator {nav[mask & g].mean():.3f})  "
                  f"stop/go {(said == (stop > 0.5))[mask].mean():.3f}", flush=True)
    np.savez(cli.out, mu=mu, sd=sd, w=w.detach().cpu().numpy(), b=b.detach().cpu().numpy(),
             a=a.detach().cpu().numpy(), mu_s=mu_s, sd_s=sd_s, v=v.detach().cpu().numpy(),
             c=c.detach().cpu().numpy(), threshold=np.array(cli.threshold, np.float32),
             **({"W1": W1.detach().cpu().numpy(), "b1": b1.detach().cpu().numpy()} if cli.hidden else {}),
             **({"U": U.detach().cpu().numpy(), "V": V.detach().cpu().numpy()} if r else {}))
    print("saved", cli.out)


if __name__ == "__main__":
    main()
