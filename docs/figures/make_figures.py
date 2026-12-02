"""Charts of the README, from our own runs and logs (judging data only, nothing is fitted here).

  # 1. extract (our runtime env; reads $W): small JSON files in docs/figures/data/
  python docs/figures/make_figures.py extract
  # 2. plot (any Python with matplotlib): PNGs in docs/figures/, light and dark
  uv run --no-project --with matplotlib --with numpy python docs/figures/make_figures.py plot

Sources: the paired val_unseen runs of 2026-12-02 ($W/repro/valL_scratch, $W/repro/valL_submitted;
every 4th episode, 460 each), the HA-R2R test instructions with our rewrites (weights/rewrites_test.json)
and the two seeded training logs (repro/logs/train_seeded{1,2}_2026-12-02.log).
"""
import gzip
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "data"
OUT = Path(__file__).resolve().parent
RUNS = {"scratch": "valL_scratch", "submitted": "valL_submitted"}
STEP_KINDS = ("plan", "tight", "route", "nudge", "squeeze")   # modes of forward steps
MAX_ACTIONS = 500


# ------------------------------------------------------------------ extract (needs $W) ----
def _rows(folder):
    sys.path.insert(0, str(ROOT / "repro"))
    from score_val import rows_of
    return rows_of(str(folder))


def _episode_summary(row, allowance):
    metrics = row["metrics"]
    adjusted = max(metrics["collisions"] - allowance[row["episode_id"]], 0)
    forward = Counter(m for a, m in zip(row["actions"], row["modes"]) if a == "MOVE_FORWARD")
    bumped = Counter(m for a, m, b in zip(row["actions"], row["modes"], row["bumps"])
                     if a == "MOVE_FORWARD" and b)
    return {"id": row["episode_id"], "success": bool(metrics["success"] > 0 and adjusted == 0),
            "raw_success": bool(metrics["success"] > 0), "ne": round(metrics["distance_to_goal"], 3),
            "adjusted_collisions": adjusted, "actions": len(row["actions"]),
            "modes": dict(Counter(row["modes"])), "forward": dict(forward), "bumped": dict(bumped),
            "looks": row["actions"].count("LOOK_DOWN")}


def _reproduction(rows, allowance, resamples=2000):
    """Official-formula score of both runs on their shared episodes, with 95% bootstrap intervals
    (the same resampling as repro/score_val.py: seed 0, episodes drawn with replacement)."""
    import random
    sys.path.insert(0, str(ROOT / "scripts"))
    from score_dev import score_rows
    ids = sorted(set(rows["scratch"]) & set(rows["submitted"]))

    def score(name, sample):
        return score_rows([rows[name][e] for e in sample], allowance, "val_unseen")["score"]

    rng = random.Random(0)
    samples = {"scratch": [], "submitted": [], "difference": []}
    for _ in range(resamples):
        sample = [rng.choice(ids) for _ in ids]
        x, y = score("scratch", sample), score("submitted", sample)
        samples["scratch"].append(x)
        samples["submitted"].append(y)
        samples["difference"].append(x - y)
    point = {"scratch": score("scratch", ids), "submitted": score("submitted", ids)}
    point["difference"] = point["scratch"] - point["submitted"]
    low, high = int(0.025 * resamples), int(0.975 * resamples) - 1
    interval = {k: (sorted(v)[low], sorted(v)[high]) for k, v in samples.items()}
    return {"episodes": len(ids), "point": point, "interval": interval}


def extract():
    work = Path(os.environ.get("W", Path.home() / "Documents/challenge/havln-work"))
    DATA.mkdir(parents=True, exist_ok=True)
    allowance = json.loads((work / "data/HA-R2R-tools/collision_num_val_unseen.json").read_text())
    rows = {name: _rows(work / "repro" / folder / "parts") for name, folder in RUNS.items()}
    runs = {name: [_episode_summary(r, allowance) for r in rows[name].values()] for name in RUNS}
    (DATA / "val_runs.json").write_text(json.dumps(runs))
    (DATA / "reproduction.json").write_text(json.dumps(_reproduction(rows, allowance)))
    test = json.load(gzip.open(work / "data/HA-R2R/test/test.json.gz", "rt"))["episodes"]
    rewrites = json.loads((ROOT / "weights/rewrites_test.json").read_text())
    lengths = {"original": [len(e["instruction"]["instruction_text"].split()) for e in test],
               "rewritten": [len(rewrites[str(e["episode_id"])].split()) for e in test]}
    (DATA / "instructions.json").write_text(json.dumps(lengths))
    curves = {}
    for run in (1, 2):
        text = (ROOT / f"repro/logs/train_seeded{run}_2026-12-02.log").read_text()
        before = float(re.search(r"held-out loss before ([\d.]+)", text).group(1))
        steps = [(int(s), float(h)) for s, h in re.findall(r"step (\d+)/\d+ loss [\d.]+ held-out ([\d.]+)", text)]
        curves[run] = [(0, before)] + steps
    (DATA / "training.json").write_text(json.dumps(curves))
    print("wrote", *sorted(p.name for p in DATA.glob("*.json")))


# ------------------------------------------------------------------ plot (matplotlib) ----
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7",
              "axis": "#c2c2c2", "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"],
              "neutral": "#c2c2c2", "inside": ["#ffffff", "#ffffff", "#ffffff", "#0b0b0b", "#ffffff", "#ffffff"]},
    "dark": {"surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030",
             "axis": "#474747", "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23"],
             "neutral": "#5a5a5a", "inside": ["#ffffff"] * 6},
}


def _figure(theme, width, height):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": theme["axis"],
                         "axes.labelcolor": theme["ink2"], "xtick.color": theme["ink2"],
                         "ytick.color": theme["ink2"], "text.color": theme["ink"],
                         "axes.titlecolor": theme["ink"], "axes.titlesize": 11, "axes.titleweight": "bold",
                         "axes.titlelocation": "left"})
    fig = plt.figure(figsize=(width, height), dpi=200, facecolor=theme["surface"])
    return fig


def _style(ax, theme, grid_axis="x"):
    ax.set_facecolor(theme["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(1.0)
    ax.grid(axis=grid_axis, color=theme["grid"], linewidth=1.0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _title(fig, text, top=0.86):
    fig.suptitle(text, x=0.01, y=0.99, ha="left", va="top", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, top))


def _save(fig, name, mode):
    fig.savefig(OUT / f"{name}-{mode}.png", facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.15)


def plot_instructions(theme, mode):
    import numpy as np
    lengths = json.loads((DATA / "instructions.json").read_text())
    fig = _figure(theme, 7.2, 3.6)
    axes = fig.subplots(2, 1, sharex=True)
    bins = np.arange(0, 205, 5)
    labels = {"original": "HA-R2R test instruction (as given)", "rewritten": "after our rewriter (what PanoVLN reads)"}
    for k, (ax, key) in enumerate(zip(axes, ("original", "rewritten"))):
        values = np.clip(lengths[key], 0, 200)
        counts, edges = np.histogram(values, bins=bins)
        ax.bar(edges[:-1] + 2.5, counts, width=4.0, color=theme["series"][k], linewidth=0)
        median = int(np.median(lengths[key]))
        ax.annotate(f"median {median} words", xy=(median, counts.max()), xytext=(6, -2),
                    textcoords="offset points", color=theme["ink"], fontsize=9, va="top")
        ax.axvline(median, color=theme["ink2"], linewidth=1.0)
        ax.set_ylabel("episodes")
        ax.text(0.0, 1.04, labels[key], transform=ax.transAxes, color=theme["ink"], fontsize=9.5)
        _style(ax, theme, "y")
    axes[-1].set_xlabel("words per instruction (3,408 test episodes)")
    _title(fig, "The rewriter turns long human-aware stories into short route instructions", 0.9)
    _save(fig, "instructions", mode)


def _totals(runs, field):
    total = Counter()
    for run in runs.values():
        for episode in run:
            total.update(episode[field])
    return total


def plot_step_safety(theme, mode):
    runs = json.loads((DATA / "val_runs.json").read_text())
    forward, bumped = _totals(runs, "forward"), _totals(runs, "bumped")
    names = {"plan": "planned step, clear on our map", "tight": "planned step, tight (0.14-0.20 m)",
             "route": "detour step (LoopedWSP route)", "nudge": "nudge toward the wanted heading",
             "squeeze": "squeeze through a gap (last resort)"}
    kinds = [k for k in STEP_KINDS if forward[k]]
    rates = [100.0 * bumped[k] / forward[k] for k in kinds]
    fig = _figure(theme, 7.2, 2.9)
    ax = fig.subplots()
    y = range(len(kinds))[::-1]
    ax.barh(list(y), rates, height=0.42, color=theme["series"][0], linewidth=0)
    for yy, k, r in zip(y, kinds, rates):
        ax.text(r + 0.3, yy, f"{r:.2f}%  ({bumped[k]:,} of {forward[k]:,} steps)" if r < 0.1 else
                f"{r:.1f}%  ({bumped[k]:,} of {forward[k]:,} steps)", va="center",
                color=theme["ink"], fontsize=9)
    ax.set_yticks(list(y), [names[k] for k in kinds])
    ax.set_xlabel("forward steps that touched a wall or a person (920 val_unseen runs)")
    ax.set_xlim(0, max(rates) * 1.6)
    _style(ax, theme, "x")
    _title(fig, "Collisions come from forced moves, almost never from planned steps on the map", 0.93)
    _save(fig, "step_safety", mode)


def plot_action_budget(theme, mode):
    runs = json.loads((DATA / "val_runs.json").read_text())
    modes = _totals(runs, "modes")
    episodes = sum(len(r) for r in runs.values())
    groups = [("look around (18-turn scan)", ["scan"]), ("turn to the plan", ["align"]),
              ("planned steps", ["plan", "tight"]), ("detours", ["route"]),
              ("nudges", ["nudge"]), ("squeezes", ["squeeze"])]
    values = [sum(modes[m] for m in members) / episodes for _, members in groups]
    total = sum(values)
    fig = _figure(theme, 7.2, 1.9)
    ax = fig.subplots()
    left = 0.0
    for k, ((name, _), value) in enumerate(zip(groups, values)):
        ax.barh(0, value - 0.25, left=left, height=0.5, color=theme["series"][k], linewidth=0)
        share = 100 * value / total
        if share >= 6:
            ax.text(left + 1.0, 0, f"{share:.0f}%", va="center", ha="left", color=theme["inside"][k],
                    fontsize=9, fontweight="bold")
        left += value
    ax.set_xlim(0, total)
    ax.set_ylim(-0.5, 0.9)
    ax.set_yticks([])
    ax.set_xlabel(f"actions in an average episode ({total:.0f} of the 500 allowed)")
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_facecolor(theme["surface"])
    handles = [__import__("matplotlib").patches.Patch(color=theme["series"][k]) for k in range(len(groups))]
    labels = [f"{name} ({100 * v / total:.0f}%)" if 100 * v / total < 6 else name
              for (name, _), v in zip(groups, values)]
    ax.legend(handles, labels, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.02), frameon=False,
              fontsize=8.5, labelcolor=theme["ink2"], handlelength=1.0, columnspacing=1.2)
    _title(fig, "Where the actions go: over a quarter of every episode is spent looking around", 0.88)
    _save(fig, "action_budget", mode)


def plot_outcomes(theme, mode):
    runs = json.loads((DATA / "val_runs.json").read_text())
    episodes = runs["submitted"]
    classes = Counter()
    for e in episodes:
        if e["success"]:
            classes["success"] += 1
        elif e["raw_success"]:
            classes["reached the goal area, but bumped on the way"] += 1
        elif e["actions"] >= MAX_ACTIONS:
            classes["still searching at the 500-action limit"] += 1
        elif e["ne"] <= 5.0:
            classes["stopped 3-5 m from the goal"] += 1
        else:
            classes["stopped more than 5 m away (wrong route)"] += 1
    order = ["success", "stopped more than 5 m away (wrong route)", "stopped 3-5 m from the goal",
             "reached the goal area, but bumped on the way", "still searching at the 500-action limit"]
    shares = [100.0 * classes[c] / len(episodes) for c in order]
    fig = _figure(theme, 7.2, 2.7)
    ax = fig.subplots()
    y = list(range(len(order)))[::-1]
    colours = [theme["series"][0]] + [theme["neutral"]] * (len(order) - 1)
    ax.barh(y, shares, height=0.42, color=colours, linewidth=0)
    for yy, c, s in zip(y, order, shares):
        ax.text(s + 0.8, yy, f"{s:.1f}%  ({classes[c]})", va="center", color=theme["ink"], fontsize=9)
    ax.set_yticks(y, order)
    ax.set_xlim(0, 75)
    ax.set_xlabel(f"share of {len(episodes)} val_unseen episodes (submitted weights, official success rule)")
    _style(ax, theme, "x")
    _title(fig, "Where the remaining points are: mostly route following, rarely safety", 0.93)
    _save(fig, "outcomes", mode)


def plot_reproduction(theme, mode):
    result = json.loads((DATA / "reproduction.json").read_text())
    point, bounds, n = result["point"], result["interval"], result["episodes"]
    curves = json.loads((DATA / "training.json").read_text())
    fig = _figure(theme, 7.6, 2.9)
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.15, 1]})
    rows = [("trained from scratch\n(README commands)", "scratch"), ("submitted weights\n(entry 1072524)", "submitted")]
    for yy, (label, key) in zip((1, 0), rows):
        low, high = bounds[key]
        left.plot([low, high], [yy, yy], color=theme["series"][0], linewidth=2, solid_capstyle="round")
        left.scatter([point[key]], [yy], s=60, color=theme["series"][0], edgecolors=theme["surface"],
                     linewidths=2, zorder=3)
        left.text(point[key], yy + 0.22, f"{point[key]:.2f}", ha="center", color=theme["ink"], fontsize=9.5,
                  fontweight="bold")
    left.set_yticks([1, 0], [r[0] for r in rows])
    left.set_ylim(-0.6, 1.6)
    left.set_xlabel(f"score on the same {n} val_unseen episodes (95% bootstrap)")
    low, high = bounds["difference"]
    left.text(0.0, 1.0, f"difference {point['difference']:+.2f}, paired 95% interval {low:+.2f} to {high:+.2f}",
              transform=left.transAxes, color=theme["ink2"], fontsize=8.5, va="bottom")
    _style(left, theme, "x")
    left.set_title("Same score from scratch", pad=18)
    first = curves["1"][1:]                 # step 0 (loss 2.99 before training) is off this scale
    second = curves["2"][1:]
    right.plot([s for s, _ in first], [h for _, h in first], color=theme["series"][0], linewidth=2,
               label="training run 1")
    right.scatter([s for s, _ in second], [h for _, h in second], s=34, color=theme["series"][1],
                  edgecolors=theme["surface"], linewidths=1.5, zorder=3, label="training run 2")
    right.set_xlabel("training step (batch 12)")
    right.set_ylabel("held-out loss")
    right.set_ylim(0.6, 1.0)
    right.text(1.0, 1.0, f"before training: {curves['1'][0][1]:.2f}", transform=right.transAxes, ha="right",
               va="bottom", color=theme["ink2"], fontsize=8.5)
    right.set_xlim(0, 900)
    right.legend(frameon=False, fontsize=8.5, labelcolor=theme["ink2"], loc="upper right")
    _style(right, theme, "y")
    right.set_title("Same adapter, byte for byte", pad=18)
    fig.tight_layout()
    _save(fig, "reproduction", mode)


def plot():
    for mode, theme in THEMES.items():
        for chart in (plot_instructions, plot_step_safety, plot_action_budget, plot_outcomes, plot_reproduction):
            chart(theme, mode)
    print("wrote", *sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    {"extract": extract, "plot": plot}[sys.argv[1] if len(sys.argv) > 1 else "plot"]()
