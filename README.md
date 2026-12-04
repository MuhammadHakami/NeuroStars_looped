<h1 align="center">NeuroStars · Read short, look around, step only where the floor is known</h1>

<p align="center">
<b>Our solution to <a href="https://roboworld2026.github.io/track2">RoboWorld 2026 Track 2: Human-Aware Vision-and-Language Navigation (HA-VLN 2.0)</a></b><br>
One forward RGB-D camera · a frozen pretrained navigator · one small LoRA · a looped transformer built by Looped Weight-Space Programming (LoopedWSP) that emits every action
</p>

<p align="center">
<img src="https://img.shields.io/badge/final%20entry-CodaBench%201072524-6a4ce2" alt="final entry">
<img src="https://img.shields.io/badge/Phase%202%20score-48.51-257de0" alt="score 48.51">
<img src="https://img.shields.io/badge/trained%20weights-one%20LoRA%20(29%20MB)-00b894" alt="one LoRA">
<img src="https://img.shields.io/badge/LoopedWSP%20weights%20(closed%20form)-667%2C506-f2a600" alt="LoopedWSP weights, written in closed form">
<img src="https://img.shields.io/badge/reproduced%20from%20scratch-51.38%20vs%2050.13-008a17" alt="reproduced">
</p>

<p align="center">
<img src="docs/figures/gif/episode_1149.gif" alt="Animated run of val_unseen episode 1149: the camera view on the left, the agent's own top-down point memory growing on the right, with the path it walks to the island table" width="100%">
</p>

<p align="center"><sub>
A real run, action by action (val_unseen episode 1149, judging data; rerun 2026-12-04: 162 actions, stopped
0.46 m from the goal, no collision). Left: the single forward camera. Right: the agent's own coloured point
memory seen from above, growing as it looks around. Green: steps of the navigator's plan. Orange: detours found
by the LoopedWSP policy. The star and the 3 m circle are the goal, drawn for the reader; the agent never gets them.
The 117-word instruction is rewritten to <i>"Walk around the sofa and stop at the island table."</i>
(<a href="docs/figures/render_gif.py">render_gif.py</a>)
</sub></p>

| Final Phase 2 entry | Score | SR | NE | CR | TCR |
|---|---|---|---|---|---|
| **CodaBench submission 1072524** (2026-11-28 09:59 UTC), team **NeuroStars** | **48.51** | 0.528 | 4.23 m | 0.115 | 0.238 |

---

## What is new

| | Strategy | Measured effect |
|---|---|---|
| **1** | **Looped Weight-Space Programming (LoopedWSP) policy.** Every action comes from a looped transformer whose 667,506 weights are written in closed form by weight-space programming: a wavefront route search in 32 passes of one shared block. No training data, rebuilt bit for bit. | official score **34.3 → 46.2–47.3** on 115 paired episodes; 6–10× fewer colliding steps |
| **2** | **Training placed by measured information flow.** With identical images the frozen navigator loses its stop decision in the text channel, so the single trained component is a small LoRA that rewrites the instruction. | stops at the goal **33 % → 53 %** |
| **3** | **One camera, panoramic navigator.** RGB-D frames become a coloured point memory that is re-rendered as a 360° panorama, so a public panoramic navigator runs frozen on the single permitted camera. | 62 % vs 35 % success against our earlier agent on the same scans |
| **4** | **People as geometry.** A height-layered map blocks cells occupied by people and frees them once they are seen through. No detector, no human annotation. | 0.04 % of planned steps touch a wall or a person |

## The idea in one picture

```mermaid
flowchart LR
    I["HA-R2R instruction<br/>median 110 words"] --> RW["Rewriter<br/>Qwen2.5-3B-Instruct + our LoRA"]
    RW --> T["short route text<br/>median 25 words"]
    C["single forward RGB-D<br/>+ agent pose"] --> PM["coloured point memory"]
    C --> HM["height-layered map<br/>5 cm cells"]
    PM --> P["360° panorama<br/>18 turns, re-rendered"]
    T --> N["PanoVLN, frozen<br/>plan of ≤ 12 actions"]
    P --> N
    N --> L["LoopedWSP policy<br/>weights programmed in closed form<br/>33×33 grid · 32 loops"]
    HM --> L
    L --> A["every action<br/>FORWARD · TURN · LOOK · STOP"]
```

Only the rewriter's LoRA is trained (on HA-R2R **train** only). PanoVLN and Qwen are public checkpoints used
unchanged. The LoopedWSP policy is *programmed in weight space*, not trained: `python -m lwsp.build_weights` derives its
667,506 weights in closed form from the algorithm they implement and reproduces the shipped file bit for bit.

## The story in four moves

### 1 · Read: say it shorter

HA-R2R instructions are long, human-aware paraphrases of short R2R route instructions. We measured what the
padding does to a strong pretrained navigator. With identical images, PanoVLN reached the goal area just as
often, but **stopped there far less often: 33 % with the HA-R2R text vs 53 % with the original R2R text** (15 paired
episodes). The extra sentences about people are a story; what the navigator needs is the route.

So we taught a small model to recover the route. A LoRA on Qwen2.5-3B-Instruct is trained on
**10,819 pairs from the train split only**: an HA-R2R train text paired with the R2R-CE train text that it
was written from (same episode, same trajectory, start within 0.3 m).

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/instructions-dark.png">
  <img src="docs/figures/instructions-light.png" alt="Word counts of the 3,408 test instructions: median 110 words as given, median 25 after rewriting" width="80%">
</picture>
</p>

| | Episode 1149 (val_unseen) |
|---|---|
| **given (117 words)** | *Starting in the lounge, you will notice someone resting on the couch, taking a nap. Carefully navigate around the sofa, ensuring not to disturb the person sleeping. As you continue, you will pass by a group of friends who are focused on watching a sports game … Conclude your path by stopping at the island table, ensuring you are positioned without obstructing the ongoing activities.* |
| **rewritten (10 words)** | *Walk around the sofa and stop at the island table.* |

People are not dropped from the task. They are handled where they matter: in the geometry of move 4.

### 2 · Look: turn one camera into a panorama

The navigator was trained on panoramas; the challenge gives one 90° forward camera. The agent turns in place
18 × 15°, keeps every RGB-D frame as coloured 3-D points, and re-renders a 360° panorama from that memory at
every later position. It turns again only when more than 8 % of the panorama band is unseen and it is at least
0.75 m from the last full turn.

<p align="center"><img src="docs/figures/gif/scan_1149.gif" alt="Animation: the 18 scan frames of episode 1149 arrive one by one and fill the 360 degree panorama the navigator reads; at the end its plan is drawn: turn 150 degrees left, then walk" width="100%"></p>

### 3 · Decide: ask a navigator that already knows houses

[PanoVLN](https://huggingface.co/wangzhen-w/PanoVLN), frozen, reads the short instruction, the current
panorama and up to 10 earlier ones, and proposes a plan of up to 12 actions with their −log p. We execute the
prefix whose cumulative −log p stays within 1.2 and ask again after 4–8 actions. A STOP predicted within the
next 10 actions is executed. Under near-ideal conditions PanoVLN succeeded on 62 % of 40 development episodes,
against 35 % for our earlier StreamVLN + planner agent on the same scans, so we built around it.

<p align="center">
<img src="docs/figures/gif/decisions_1649.gif" alt="Animation of val_unseen episode 1649, action by action. Left: the camera. Centre: the area seen from above, with the path coloured by the navigator decision each step follows: blue forward, orange turn left, green turn right, red stop. Right: the navigator's state at 1,998 decisions on its two main axes, where the three colours form three clusters, with the decisions of this episode joined by a line. Bottom: a colour band of the decision in force at every action, and the navigator's probability of each first action" width="100%">
</p>

<p align="center"><sub>
The navigator's decisions, synced to the actions of one episode. <b>Centre:</b> the area, with the path coloured
by the decision each step follows. <b>Right:</b> the navigator's last-layer state at all 1,998 val_unseen
decisions on its own two main axes (22 % and 15 % of the variance, axes fitted on train houses): forward, left
and right form three clusters, and the large dot is the current decision. <b>Bottom:</b> the decision in force at
every action and the probability the navigator gave each first action
(<a href="docs/figures/render_gif.py">render_gif.py decisions</a>).
</sub></p>

### 4 · Step: walk only where the floor is known

Every action, including the turns of a scan, is emitted by a **LoopedWSP policy**: a looped transformer whose
weights are written by weight-space programming
([LoopedWSP](https://github.com/mbzuai-oryx/LoopedWSP) frame: embed → the same block R times → read-out).

**The method.** Instead of fitting weights to data by gradient descent, each weight matrix is derived in closed
form from the algorithm the network must run. The network is an ordinary transformer and runs as one
(`lwsp/runner.py` holds no task logic); only the way its weights are obtained differs.

| | |
|---|---|
| **Input** | 1,114 tokens: 33 × 33 map cells of 10 cm around the agent, 24 candidate headings (15° apart), 1 agent token |
| **Network** | one shared block (13 attention heads + one ReLU MLP, d_model 245, 667,506 weights), applied 32 times |
| **Attention** | each cell reads its 8 neighbours by matching one-hot coordinates shifted by one cell; a sharpness of 60 makes the soft-max select, in effect, exactly one key |
| **MLP** | gates that latch "reached" and a parent pointer in a free cell once a neighbour is reached; diagonal moves need both adjacent straight cells free, so a route never cuts a corner |
| **Loop** | one pass moves a wavefront one cell outward from the sub-goal, so 32 passes reach every cell within 32 moves of the sub-goal, with a shortest route stored as parent pointers |
| **Read-out** | the agent token reads the parent pointer of its own cell, three corridor probes ahead and the camera tilt, and emits one of the six actions |

Three properties follow from writing the weights instead of training them. There is **no training data**, so
nothing can leak from validation or test and nothing can overfit. The construction is **exact and
reproducible**: the build script regenerates the shipped weights bit for bit, and 30 unit tests check the
behaviour. Every channel of the residual stream has a **named meaning** (`lwsp/layout.py`), so any decision can
be read back, as in the animation below.

<p align="center">
<img src="docs/figures/gif/loops_1149.gif" alt="Animation of the 32 passes of the shared block on a real route call of episode 1149: a wave spreads from the sub-goal cell around the blocked cells until it covers the free floor, then the route is read back along the parent pointers and the action is emitted" width="62%">
</p>

<p align="center"><sub>
The 32 passes of the shared block on one real call (episode 1149, action 73). The wave starts at the sub-goal
and spreads one cell per pass around the cells the height map marks as blocked. After the last pass the route is
read back along the parent pointers and the agent token emits the action. Drawn from the network's own residual
stream (<a href="docs/figures/render_gif.py">render_gif.py loops</a>).
</sub></p>

#### Evidence from the residual stream

Because every channel has a meaning, the claims above can be checked on real calls instead of being taken
from the construction. We read the residual stream after each pass on calls recorded in train houses.

<p align="center">
<img src="docs/figures/gif/loops_depth.gif" alt="Animation of four real route calls side by side, with sub-goals 4, 10, 17 and 29 moves away. The wave spreads one cell per pass; each call's read-out turns green and final in the pass in which the wave reaches the agent" width="100%">
</p>

| Check on real calls | Result |
|---|---|
| Wave in the residual stream vs an ordinary breadth-first search, every one of the 1,089 cells, 2,000 route calls | identical in **2,000 of 2,000** |
| The same check on the maps of 4,039 navigator decisions (train and val_unseen houses) | identical in **4,032**; in the cases we inspected, one cell arrives one pass late where two diagonal parents tie and one would cut a corner |
| Pass in which the emitted action becomes final, against the distance of the sub-goal | grows with distance (r = 0.61); for most distances the median equals the distance |
| Is 32 passes enough? | the action is final by pass 31 in every one of the 2,000 calls; 43 % are final after one pass, 90 % by pass 10 |

So the loop is the algorithm's iteration count: the same weights solve a near sub-goal in a few passes and a
far one in many, and the depth is used only when the map needs it
([rosetta_wsp.py depth](scripts/rosetta_wsp.py)).

The policy's map comes from a height-layered occupancy grid (5 cm cells, one bit per 5 cm of height), so a
climbable step differs from a wall and a lintel from the floor under it.

#### Before and after the LoopedWSP policy

To measure what the policy contributes, we ran the same frozen navigator, rewriter and panoramas with the
policy's map logic switched off: every step of the navigator's plan is executed directly, with no clearance
test, no route search and no floor check (`--direct-plan --no-active-scan`). Same 115 val_unseen episodes
(every 16th, judging only), simulator measurements, official formula.

<p align="center">
<img src="docs/figures/gif/before_after_1649.gif" alt="Episode 1649, two runs. Top: the navigator's plan executed directly reaches the goal area but collides 10 times, shown as red dots. Bottom: with the LoopedWSP policy the agent takes two short detours, shown in orange, and stops 0.6 m from the goal with no collision" width="78%">
</p>

<p align="center"><sub>
val_unseen episode 1649, same navigator and instruction. <b>Top, before:</b> the plan executed directly reaches
the goal area but hits furniture and walls 10 times (red dots); this episode allows none, so it is not a success
under the official rule. <b>Bottom, after:</b> the LoopedWSP policy refuses the tight steps, routes around
them (orange) and stops 0.6 m from the goal with no collision.
</sub></p>

| 115 paired val_unseen episodes | Before: plan executed directly | After: with the LoopedWSP policy (submitted weights) | After (from-scratch weights) |
|---|---|---|---|
| **official score** | 34.3 | **46.2** | **47.3** |
| success (official rule, with the collision allowance) | 40.9 % | 51.3 % | 51.3 % |
| stopped within 3 m of the goal | 54.8 % | 53.0 % | 53.9 % |
| forward steps that collided | 386 of 6,183 (6.2 %) | 59 of 6,226 (0.9 %) | 39 of 5,952 (0.7 %) |
| episodes over their collision allowance | 45 | 12 | 10 |
| CR / TCR | 0.452 / 3.33 | 0.120 / 0.50 | 0.100 / 0.33 |
| actions per episode | 151 | 191 | 183 |

The policy does not change *where* the agent ends up: the goal area is reached equally often with and without it,
because route following is the navigator's job. It changes *how* it gets there: six to ten times fewer
colliding steps, which is worth 12 to 13 points of the official score. The price is 30 to 40 more actions per
episode, spent on floor checks and detours.

<details>
<summary><b>A second pair: episode 241</b></summary>
<p align="center">
<img src="docs/figures/gif/before_after_241.gif" alt="Episode 241, two runs. Top: the plan executed directly reaches the goal with 6 collisions. Bottom: with the LoopedWSP policy the agent reaches it with none" width="78%">
</p>
</details>

<details>
<summary><b>Commands for the ablation and the animations</b></summary>

```bash
# navigator server on a socket, then the ablation on every 16th val_unseen episode (judging only)
repro/serve_navigator.sh /tmp/panovln.sock &
python scripts/run_lwsp.py --split val_unseen --output-dir $W/ablation/parts/0 --grounding panovln \
    --socket /tmp/panovln.sock --instructions $W/repro/valL_submitted/rewrites_val_unseen.json \
    --explain --no-view-head --direct-plan --no-active-scan --dump-frames --episode-stride 16 \
    --runtime-config "$RUNTIME_CONFIG" --data-root "$DATA_ROOT" --source-root "$HAVLN_SRC" \
    --network lwsp/network --measurements DISTANCE_TO_GOAL SUCCESS COLLISIONS
# the same command without --direct-plan --no-active-scan (and with --only 1649) gives the "after" run
python docs/figures/render_gif.py compare 1649 BEFORE_DIR AFTER_DIR before_after_1649.gif --labels "BEFORE" "AFTER"
python docs/figures/render_gif.py episode 1149 RUN_DIR episode_1149.gif
python docs/figures/render_gif.py loops 1149 RUN_DIR 13 loops_1149.gif      # 13 = index of a route call
```
</details>

The rules the policy applies:

- **A planned step is taken only when the map shows ≥ 0.20 m side clearance** (agent radius 0.10 m plus a cell).
- **Blocked? Detour.** The policy routes to the plan's remaining waypoints (up to 40 steps); after 3 refused
  plans it may squeeze through a gap of ≥ 0.12 m.
- **Unseen floor is inspected first.** The level camera cannot see the floor within about 1.25 m, so before
  entering unseen cells the agent looks down and up again (10,314 LOOK_DOWN/LOOK_UP pairs in the submission).
- **People are geometry.** No person detector and no human annotations at inference. A person blocks cells
  like furniture does; cells that are later *seen through* are erased, so someone who walked away stops
  blocking the route.

| Forward step kind (920 val_unseen runs, judging only) | Steps | Touched a wall or a person |
|---|---|---|
| planned step, clear on our map | 35,568 | 15 (0.04 %) |
| planned step, tight (0.14–0.20 m) | 241 | 3 (1.2 %) |
| detour step (LoopedWSP route) | 8,018 | 133 (1.7 %) |
| nudge toward the wanted heading | 2,405 | 24 (1.0 %) |
| squeeze through a gap (last resort) | 143 | 11 (7.7 %) |

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/action_budget-dark.png">
  <img src="docs/figures/action_budget-light.png" alt="Average episode of 184 actions: 28 percent scanning, 18 percent turning to the plan, 24 percent planned steps, 18 percent detours, 8 percent nudges, 3 percent squeezes" width="80%">
</picture>
</p>

## Rosetta: the programmed policy and the learned navigator share one geometry

The agent holds two very different networks. The LoopedWSP policy's free-space geometry is *written* into its
weights. The navigator's was *learned* from data and never saw our map. Do they agree? We adapt the recipe of
[Platonic Reasoning](https://github.com/galilai-group/platonic-reasoning) (two frozen spaces, one linear map,
a few pairs) to navigation:

| | |
|---|---|
| **Space X (learned)** | the navigator's layer-18 state of each of the 30 panorama columns (12° each), 2,560 numbers |
| **Space Y (programmed)** | the LoopedWSP wave on the agent's height map, read from the residual stream: how far the floor is free along that column's direction, and in which pass the wave arrives at 0.5, 1.0 and 1.5 m |
| **The map** | one linear map X → Y (ridge), fitted on **train houses only** (2,041 decisions, 51 houses) |
| **The test** | every number below is measured in **val_unseen houses** (1,998 decisions, 115 episodes, 11 houses); nothing is fitted there |

<p align="center">
<img src="docs/figures/gif/rosetta_1649.gif" alt="Animation of val_unseen episode 1649 with three panels: the camera, the agent's map with its path, and a polar plot of the free floor around the agent. At every navigator decision the filled shape, computed by the LoopedWSP wave, and the blue outline, read from the navigator's states through one linear map, are redrawn and largely overlap" width="100%">
</p>

<p align="center"><sub>
Active navigation in a house neither network was fitted on. Right: free floor around the agent at each
decision. <b>Filled:</b> what the LoopedWSP wave computes on the height map. <b>Blue line:</b> the same
quantity read from the navigator's column states through the one linear map from train houses
(<a href="docs/figures/render_gif.py">render_gif.py rosetta</a>).
</sub></p>

| Measured in val_unseen houses | Result | Control |
|---|---|---|
| free reach per direction, navigator → LoopedWSP through the one linear map | **r = 0.80** (R² 0.64) | 0.03 with the train pairs shuffled |
| wave arrival pass at 0.5 / 1.0 / 1.5 m | r = 0.71 / 0.72 / 0.70 | |
| the same map fitted on only 3 / 10 / 100 train decisions | r = 0.63 / 0.67 / 0.73 | mean of 5 draws |
| neighbours shared by the two spaces (mutual 10-nearest-neighbour) | 0.112 | 0.005 with pairs shuffled |
| one rotation of 16 axes, then find a decision's own wave among 1,998 | top-1 2.8 %, top-5 7.8 % | chance 0.05 %, 0.25 % |

#### Inside the navigator

<p align="center">
<img src="docs/figures/gif/inside_1649.gif" alt="Animated four-panel figure for val_unseen episode 1649. Top left: the camera frame. Top right: 9,000 navigator column states on the two main axes of the linear map, coloured by the free floor the LoopedWSP wave computes, with the 30 columns of the current decision as white dots. Middle: two heat maps over the 30 panorama columns and the 24 decisions, the programmed field and the one read from the navigator, which show the same pattern. Bottom: free floor straight ahead from both, as two lines that follow each other" width="100%">
</p>

<p align="center"><sub>
The same episode from inside the navigator. <b>Top right:</b> its column states on the two main axes of the
linear map, coloured by the free floor the LoopedWSP wave assigns to each column; white dots are the 30 columns
of the current decision. <b>Middle:</b> the programmed field and the one read from the navigator, column by
column, decision by decision. <b>Bottom:</b> free floor straight ahead, from both
(<a href="docs/figures/render_gif.py">render_gif.py inside</a>).
</sub></p>

Where the geometry sits is itself a finding. The two largest axes of the navigator's column states (12 % and
8 % of their variance) barely carry it (r = −0.11 and 0.03 with the LoopedWSP free reach), while axes 3 to 6
do (r = −0.43, −0.25, −0.38, −0.26) and the first axis of the linear map reaches r = −0.78. Free space is
a consistent but secondary direction of the learned state, which fits the next point.

What this says, and what it does not. The free-space geometry that LoopedWSP computes by construction is
linearly present in the navigator's learned states, in unseen houses, and three paired decisions already
recover most of it. The two spaces are far from identical: a pure rotation finds the exact matching decision
only 3 % of the time, though that is over 50 times chance. And presence is not use: the navigator's states carry
this geometry, yet 6 % of its directly executed steps collide (the before/after table above), which is why the
policy, not the navigator, decides each step ([rosetta_wsp.py](scripts/rosetta_wsp.py)).

## What the numbers say

On every 4th val_unseen episode (460 episodes, judging only) the submitted weights succeed in 54.6 %.
Safety is rarely what fails: 2.2 % reached the goal area but bumped on the way. Most lost episodes are route
following, usually a wrong turn early on.

| Outcome (460 val_unseen episodes, submitted weights) | Episodes | Share |
|---|---|---|
| success (official rule: within 3 m, no collision beyond the per-episode allowance) | 251 | 54.6 % |
| stopped more than 5 m from the goal | 125 | 27.2 % |
| stopped 3–5 m from the goal | 63 | 13.7 % |
| reached the goal area, but bumped on the way | 10 | 2.2 % |
| still searching at the 500-action limit | 11 | 2.4 % |

An earlier diagnosis on 139 val_unseen episodes found the same picture: 13 % started in the wrong direction
and 13 % left the route within its first 60 %. The navigator's first turn was right in 84 % of train starts
but 76 % of val_unseen starts: the gap is new instructions and paths, which no head on the frozen navigator's
state fixed (below).

### How we got here

| Date (2026) | Step | Evidence |
|---|---|---|
| Nov 24 | Native aarch64 runtime: Habitat-Sim 0.1.7 built for Python 3.13 / CUDA 13 | the challenge image is amd64-only |
| Nov 25 | StreamVLN + LoopedWSP planner | 45.9 on a tuned 43-episode fold, but 32.9 on 187 untuned episodes |
| Nov 25 | Switch to frozen PanoVLN with re-rendered panoramas | 62 % vs 35 % success on the same 4 scans |
| Nov 25 | Rewriter LoRA (train pairs only) | stops at the goal 53 % vs 33 % with identical images |
| Nov 25 | Height-layered map replaces the coarse planner map | old map marked 19–24 % of free steps as blocked |
| Nov 26–28 | Full test run, 12 workers, about 30 h | **entry 1072524: 48.51** |

### Tried, measured, dropped

Each idea was judged on val_unseen, never fitted to it.

| Idea | Result |
|---|---|
| Show real photographs instead of re-rendered points | 50.4 → 46.4 on the same 52 episodes |
| 4 remembered panoramas instead of 10 | SR 0.61 → 0.52 (31 episodes) |
| Wider clearance (0.20 m) for detours and squeezes | collided episodes 0.11 → 0.04, but reach 0.68 → 0.46 |
| System-1 temporal stop head with CMM-style memory (`lwsp/decision_head.py`) | no gain; the best possible cut lifts success only 0.50 → 0.56 |
| Heads on the navigator's hidden states for the first turn | the wrong direction is already in the backbone: right in 9 % of the navigator's wrong starts |
| Low-rank corrections of the navigator (train-house fault catalogue) | no transfer to unseen houses (SR 0.71 → 0.57 on 7 episodes) |
| Rotation voting at the first decision | +5 of 193 starts, under 1 point |
| Closed-form edits of the navigator's output rows for STOP and for left/right (Dec 3, after the final entry) | 48.5 and 49.0 vs 50.1 / 51.4 on the same 460 episodes: fewer of the targeted faults, more of the others |
| View head on layer-18 image tokens (Nov 29–30, after the final entry) | 55.9 vs 49.0 on 45 episodes; **not part of entry 1072524** |

---

## Reproduce it

These are the commands we ran on 2026-12-02, in this order. All pretrained weights and data come from the
public sources we used, pinned by revision and checked by sha256; nothing large is re-uploaded.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/reproduction-dark.png">
  <img src="docs/figures/reproduction-light.png" alt="Left: from-scratch weights score 51.38 and submitted weights 50.13 on the same 460 val_unseen episodes. Right: two seeded training runs give identical held-out loss curves" width="85%">
</picture>
</p>

### 0 · Setup

`repro/config.sh` holds every setting; each one can be overridden from the environment.

```bash
git clone <this repository> track2 && cd track2
export W=$HOME/Documents/challenge/havln-work     # work folder; challenge data under $W/data (layout below)
export ENV_SETUP=$PWD/repro/env/env.sh           # our native runtime paths (see Environment)
```

`$W/data` follows the challenge layout: `HA-R2R/{train,val_unseen,test}`, `HA-R2R-tools`, `HAPS2_0`,
`Multi-Human-Annotations` and `scene_datasets/mp3d` (not redistributed here).

### 1 · Build the LoopedWSP policy from scratch (seconds, no data)

```bash
repro/build_policy.sh
```

Writes `$W/repro/trained/network` and checks that it is bit-identical to the shipped `lwsp/network`.

### 2 · Collect the pretrained weights and the training data

```bash
repro/collect_data.sh
```

Downloads the pinned PanoVLN and Qwen2.5-3B-Instruct checkpoints, HA-R2R train and R2R-CE train, the PanoVLN
and HA-VLN source, and builds `$W/repro/pairs_train.json`. Expected: the line ends in `pairs 10819`, and
the file's sha256 is checked against `a7c1a080…d4d369c4`, the exact file that trained the submitted adapter.
About 2 min.

### 3 · Train the rewriter (about 35 min, 30 GB GPU memory)

```bash
repro/train.sh $W/repro/trained
repro/train.sh $W/repro/trained2      # optional: a second run, to check determinism
cmp $W/repro/trained/rewriter/adapter_model.safetensors $W/repro/trained2/rewriter/adapter_model.safetensors \
  && echo identical
```

Expected log line: `step 858/858 loss 0.756 held-out 0.740`. Our two runs gave byte-identical adapters
(sha256 `1343433d…2180`).

### 4 · Score check on val_unseen (judging only)

We ran the two evaluations side by side on one navigator server, 5 workers each; both finished in about 6 h.
Run one after the other, each starts its own server.

```bash
repro/eval_val.sh "" $W/repro/valL_submitted 5 "" 4
repro/eval_val.sh $W/repro/trained/rewriter $W/repro/valL_scratch 5 $W/repro/trained/network 4
(source repro/config.sh; $PY repro/score_val.py $W/repro/valL_scratch/parts $W/repro/valL_submitted/parts)
```

Arguments: adapter (empty = the shipped `weights/rewriter`), output folder, workers, policy folder (empty =
`lwsp/network`), and stride (every 4th episode = 460). Our result (`repro/logs/paired_val_2026-12-02.log`):

| Weights, same 460 val_unseen episodes, same day | Score | SR | NE | CR | TCR |
|---|---|---|---|---|---|
| trained from scratch with steps 1–3 | **51.38** | 0.552 | 3.80 | 0.088 | 0.17 |
| submitted (entry 1072524) | **50.13** | 0.546 | 4.13 | 0.105 | 0.22 |
| difference (paired bootstrap, 95 %) | +1.25 (−1.91 … +4.55) | | | | |

The two cannot be told apart: run-to-run noise of the same agent is a few points on samples this size.

### 5 · Test inference (about 30 h with 12 workers)

```bash
repro/infer_test.sh $W/repro/test $W/repro/trained/rewriter $W/repro/trained/network   # from-scratch weights
repro/infer_test.sh                                                                    # exact submitted weights
```

Each call rewrites the 3,408 test instructions, starts the navigator server, runs 12 resumable workers and
writes `submission.zip` after the official validator passes (it does not upload). With the shipped adapter the
rewrites equal `weights/rewrites_test.json`, the texts of the submission (3,408 / 3,408, greedy decoding).

The submitted file itself was produced by the same agent command, launched as 12 parts on 2026-11-26:

```bash
python scripts/run_lwsp.py --split test --output-dir $W/out-test/$part --episode-part $part/12 \
    --grounding panovln --instructions $W/rewrites_test.json --explain        # part = 0 … 11
python scripts/make_submission.py $W/out-test $W                              # merge + validate + zip
```

`run_agent.sh` adds `--no-view-head`: the view head was added on 2026-11-29, after the final entry, and is
loaded by default when its weight file exists; that file (`lwsp/network/view_head.npz`) is not in this
repository, so the agent here is the submitted one either way. Merging the saved parts reproduces the submitted `test.json`
exactly (sha256 `b670d1a5…a3f`, 3,408 / 3,408 episodes).

### What is checked, and what is not bit-exact

| Check (2026-12-02, [`repro/logs/CHECKS.md`](repro/logs/CHECKS.md)) | Result |
|---|---|
| training pairs rebuilt from public data | byte-identical (sha256 `a7c1a080…`) |
| LoopedWSP policy rebuilt by `lwsp.build_weights` | bit-identical to `lwsp/network` |
| pinned PanoVLN / Qwen downloads | every weight file matches its sha256 |
| seeded rewriter training, run twice | byte-identical adapters |
| test rewrites from the shipped adapter | 3,408 / 3,408 identical to `weights/rewrites_test.json` |
| merge of the saved test parts | equals the submitted `test.json` |
| unit tests of `lwsp/` (`pytest tests/test_lwsp_*.py`) | 30 passed |

- **The submitted adapter is not bit-reproducible.** It was trained when only the data order was seeded, so its
  LoRA initialisation and dropout were random. `train.sh` now seeds everything (`--seed 7`, deterministic
  kernels); a retrain gives paraphrase-level differences in the rewrites and the same score (table above).
- **Agent rollouts are not bit-reproducible.** PanoVLN runs in bf16 and the server batches requests from all
  workers, so numerics depend on which requests share a batch. Two runs of the same agent differed by about 4
  points on 53–115 val episodes; expect a test rerun within about ±2 points of 48.51.
- **One mid-run code change.** On 2026-11-27 19:07 UTC, during the test run, a squeeze step that is no longer
  clear became a left turn instead of a step (`lwsp/pano_agent.py`, "too tight to step"). Scans covering 1,309
  of the 3,408 episodes had finished before it. The shipped code includes it. Every other later edit adds a
  diagnostic or an option that is off by default.

## Competition rules

- **Training data:** HA-R2R **train** and R2R-CE **train** only. Nothing was trained or fitted on HA-R2R
  val_seen, val_unseen or test; val_unseen was used to judge alternatives only.
- **Inputs at inference:** the instruction, the agent pose and the single forward RGB-D camera of the challenge
  configuration. The task sensors are set to `INSTRUCTION_SENSOR` only (`scripts/run_lwsp.py`).
  `human_motion.json` goes to the simulator, which needs it to render people; the agent never reads it, never
  reads ground-truth human positions, goals or reference paths, and adds no camera.
- **External models:** public checkpoints only (table below); no commercial API.

## Details

<details>
<summary><b>Data and splits</b></summary>

| Data | Used for |
|---|---|
| HA-R2R **train** (challenge release) | rewriter training inputs (long texts) |
| R2R-CE **train**, `Datawhale/VLNCE_data` @ `658bee8`, `datasets/R2R_VLNCE_v1-2_preprocessed/train/train.json.gz` | rewriter training targets |
| HA-R2R **val_unseen** | judging only (development comparisons and the score check), never training or fitting |
| HA-R2R **test** | inference only |

Pairing (`scripts/collect_rewriter_pairs.py`): same episode id, same trajectory id, start within 0.3 m;
10,819 pairs. 5 % of the start texts are held out to monitor training. val_seen is not used.
</details>

<details>
<summary><b>Pretrained models and external data</b></summary>

| Model / data | Version | Link | Role |
|---|---|---|---|
| PanoVLN checkpoint | HF rev `b750c4b797b49e0adb38a0af4cf687410de50688` (`model.safetensors` sha256 `995b7c82…`) | https://huggingface.co/wangzhen-w/PanoVLN | frozen navigator (bf16, 12 GB) |
| PanoVLN source | git `6b974ca638999231dc3bf480509a6cc35ed0cf09` | https://github.com/wangzhen-w/PanoVLN | model classes and prompts used by `scripts/panovln_model.py` |
| Qwen2.5-3B-Instruct | HF rev `aa8e72537993ba99e69dfaafa59ed015b17504d1` | https://huggingface.co/Qwen/Qwen2.5-3B-Instruct | frozen base of the rewriter |
| R2R-CE train episodes | HF dataset rev `658bee81c49c97c669716e06aa95f3609cc9c10d` | https://huggingface.co/datasets/Datawhale/VLNCE_data | rewriter targets (train split only) |
| HA-R2R train | HF dataset `fly1113/HA-VLN` rev `c5f1cec167964bda3ba343acc3a18e7aef8540dd` (sha256 `568f966e…`) | https://huggingface.co/datasets/fly1113/HA-VLN | rewriter inputs (train split only) |
| HA-VLN source | git `f46f93642d7ab96cc49611f8cfea09cecf2fa7f9` | https://github.com/UWMILab/HA-VLN | VLN-CE modules the runner imports |
| HA-VLN 2.0 runtime | `ghcr.io/jostarxiong/havln-challenge-2026@sha256:e1a0544f…` (Habitat-Sim/Lab 0.1.7) | challenge | simulator only |

PanoVLN was pretrained by its authors on public VLN data (R2R, RxR and others); we use it unchanged.
</details>

<details>
<summary><b>Hyperparameters</b></summary>

- **Rewriter:** LoRA r 16, α 32, dropout 0.05 on the q/k/v/o projections of Qwen2.5-3B-Instruct (bf16,
  gradient checkpointing). AdamW, lr 1e-4, one-cycle schedule with 5 % warm-up, weight decay 0, gradient clip
  1.0, batch 12, 1 epoch (858 steps), seed 7. Prompt: "Rewrite this walking instruction as one short route
  instruction. Keep only the route." Inference: greedy, ≤ 120 new tokens, batch 24; a rewrite under 3 words
  falls back to the given text.
- **Navigator:** PanoVLN in bf16, server batch 12, plan ≤ 12 tokens, 10 remembered panoramas at 448 × 224.
- **Agent (`lwsp/pano_agent.py`):** re-plan after 4–8 actions; −log p budget 1.2; a STOP within 10 actions is
  executed; 18 turns of 15° per rotation; rotate again when > 8 % of the panorama band is unseen and ≥ 0.75 m
  from the last rotation; clearance ≥ 0.20 m for planned steps, 0.15 / 0.11 m fallback maps; detours up to 40
  steps; squeeze gap and route clearance 0.12 m; after 6 turn-only plans a step is forced; 10 actions kept in
  reserve before the 500-action limit.
- **Map (`lwsp/heightmap.py`):** 5 cm cells; heights from 1.5 m below to 2.5 m above the floor in 5 cm bins; a
  rise of more than 0.20 m is an obstacle; seen-through surfaces erased up to 3.5 m away.
- **Policy (`lwsp/build_weights.py`):** 33 × 33 grid of 10 cm cells, 24 heading bins, 32 loops, d_model 245,
  13 heads, 667,506 weights.
</details>

<details>
<summary><b>Environment, GPU memory and runtime</b></summary>

We ran natively on one NVIDIA DGX Spark (GB10, aarch64, 128 GB unified memory, driver 580.178.04), because the
challenge image is amd64-only.

- **Simulator environment** (`repro/env/hav313.environment.yml`, `repro/env/hav313.pip-freeze.txt`): Python
  3.13.18, CUDA 13.0, torch 2.14.1+cu130, numpy 2.5.4. Habitat-Sim **v0.1.7** (`856d4b0`) built from source,
  headless, with pybind11 2.13.6 and a one-line NumPy 2 fix (`repro/env/habitat-sim-0.1.7.patch`,
  `repro/env/build_habitat_sim.sh`). The challenge runtime (Habitat-Lab 0.1.7, VLN-CE, `havln_scoring`) is
  copied from the image and patched for NumPy 2 (`repro/env/patch_runtime_numpy2.py`). Paths:
  `repro/env/env.sh`.
- **Navigator and rewriter** (`repro/env/py-panovln.requirements.txt`): transformers 5.5.0, peft 0.18.1,
  accelerate 1.13.0, timm 1.0.31, in a folder put first on `PYTHONPATH` for these two programs only (`PYPANO`).
- **Docker:** `repro/Dockerfile` builds on the challenge image with a separate Python 3.12 environment for the
  navigator. **We could not build or test it** on aarch64; the environment files above are what we ran.

| Job | GPU memory | Time on one GB10 |
|---|---|---|
| navigator server (PanoVLN, bf16) | about 21 GB | — |
| one simulator worker (incl. rendering) | about 4.7 GB | — |
| test run: server + 12 workers | about 80 GB total | about 30 h (1.9 episodes/min, navigator-bound) |
| rewriter training | about 30 GB | about 35 min |
| rewriting the 3,408 test texts | — | about 25 min |
</details>

<details>
<summary><b>Repository map</b></summary>

```
lwsp/                       the agent: perception, height map, point memory, panorama, LoopedWSP policy
  network/                  the policy weights (weights.npz, network.json), rebuilt by lwsp/build_weights.py
scripts/run_lwsp.py         simulator loop / episode runner
scripts/panovln_server.py   navigator server   (scripts/panovln_model.py: PanoVLN wrapper)
scripts/train_rewriter.py   rewriter training and inference
scripts/collect_rewriter_pairs.py   training-pair builder
scripts/make_submission.py  merge + official validator + ZIP
scripts/score_dev.py        official-formula scorer for validation runs
scripts/*.py (others)       development diagnostics and explored ideas, not in the scored path
weights/rewriter/           submitted LoRA adapter (sha256 3fe9b6b3…)
weights/rewrites_test.json  rewritten test instructions used by the submission (sha256 9c6e30e9…)
repro/                      the commands above, environment files, logs of our checks
docs/figures/               the figures of this README and the scripts that draw them
docs/figures/gif/           the animations (docs/figures/render_gif.py: episode, scan, decisions, before/after, loops, depth, rosetta, inside)
scripts/rosetta_wsp.py      LoopedWSP checks on real calls and the one-linear-map alignment with the navigator
tests/                      unit tests of lwsp/
cma/, examples/, assets/    from the official challenge toolkit
```

`weights/rewriter/adapter_config.json` names `/dev/shm/qwen3b`, our local copy of Qwen at training time; that
path is not read, because `repro/rewrite.sh` passes the base model path.
</details>

<details>
<summary><b>Regenerating the figures</b></summary>

```bash
# episode figures: rerun episode 1149 with frame and panorama dumps (navigator server running), then draw
repro/run_agent.sh val_unseen $W/repro/figs/parts $W/repro/valL_scratch/rewrites_val_unseen.json 1 \
    --only 1149 --network $W/repro/trained/network \
    --measurements DISTANCE_TO_GOAL SUCCESS COLLISIONS --dump-frames --keep-inputs
(source repro/config.sh; $PY docs/figures/render_episode.py extract 1149 $W/repro/figs/parts/0)
uv run --no-project --with matplotlib --with numpy python docs/figures/render_episode.py plot 1149
# charts: from the step-4 val runs, the test rewrites and the training logs
(source repro/config.sh; $PY docs/figures/make_figures.py extract)
uv run --no-project --with matplotlib --with numpy python docs/figures/make_figures.py plot
```

The extracted numbers are kept in `docs/figures/data/`, so `plot` works without the runs.
</details>

---

<sub>Built on the official [RoboWorld 2026 Track 2 toolkit](https://github.com/roboworld2026/track2) and the
[HA-VLN 2.0](https://arxiv.org/abs/2503.14229) runtime. Our thanks to the organisers and to the authors of PanoVLN,
Qwen2.5, LoopedWSP, VLN-CE and Habitat.</sub>
