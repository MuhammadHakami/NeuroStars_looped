"""Fault catalogue for a later targeted update (TRAINING split only).

  python scripts/catalogue_faults.py WORK_DIR [ROLLOUT_DIR ...] --out catalogue.jsonl

Reads rollouts made with `run_lwsp.py --split train --explain --keep-inputs --measurements ...`
and labels every navigator decision against the reference route (privileged supervision, which
the rules allow for training only). Each row names the module at fault, the saved inputs the
navigator saw, what it answered and what the route needed, so the rows are ready to be used as
correction pairs for exactly the faulty part.

Categories of a navigator decision:
  start_direction  first decision heads more than 45 degrees off the route
  leave_route      on the route, heads more than 60 degrees off it
  no_recovery      off the route, does not head back to it
  missed_stop      at the goal (under 1.5 m), keeps going
  early_stop       stops more than 3 m from the goal
  ok               none of the above
Own-code faults are counted per executed step: a collision in a detour/squeeze/plan step.
"""
import argparse
import glob
import gzip
import json
import math
from collections import Counter
from pathlib import Path

AHEAD_M, ON_ROUTE_M, AT_GOAL_M, FAR_M = 2.0, 1.5, 1.5, 3.0
START_DEG, TURN_DEG = 45, 60


def wrap(a):
    return (a + 180) % 360 - 180


def yaw(dx, dz):
    """Heading in the agent's own convention: forward is (cos h, -sin h) in (x, z), left positive."""
    return math.degrees(math.atan2(-dz, dx))


def densify(path, step=0.1):
    points = [path[0]]
    for a, b in zip(path, path[1:]):
        n = max(1, int(math.dist(a, b) / step))
        points += [[a[i] + (b[i] - a[i]) * k / n for i in range(3)] for k in range(1, n + 1)]
    return points


def planned(actions):
    """(net opening turn in degrees left, whether the plan stops before any forward step, stops at all)."""
    turn = 0
    for action in actions:
        if action == "TURN_LEFT":
            turn += 15
        elif action == "TURN_RIGHT":
            turn -= 15
        else:
            return turn, action == "STOP", "STOP" in actions
    return turn, False, False


TEACHER_STOP_M, TEACHER_AHEAD_M, TEACHER_BAND_DEG = 1.0, 2.0, 10.0


def teacher(x, z, facing_deg, route, near, length=12):
    """The action words that follow the reference route from this pose (15 degree turns, 0.25 m
    steps), ending in stop near the route's end. It aims well ahead and tolerates a small heading
    error, so its answers open with a step as often as the navigator's own do: a teacher that
    turns first on every decision taught the navigator to turn in place and never stop."""
    words, heading, index = [], facing_deg, near
    while len(words) < length:
        end = route[-1]
        if math.hypot(end[0] - x, end[2] - z) < TEACHER_STOP_M:
            words.append("stop")
            break
        while index < len(route) - 1 and math.hypot(route[index][0] - x, route[index][2] - z) < TEACHER_AHEAD_M:
            index += 1
        error = wrap(yaw(route[index][0] - x, route[index][2] - z) - heading)
        if abs(error) > TEACHER_BAND_DEG:
            words.append("left" if error > 0 else "right")
            heading += 15 if error > 0 else -15
        else:
            words.append("forward")
            x += 0.25 * math.cos(math.radians(heading))
            z -= 0.25 * math.sin(math.radians(heading))
    return words


def label(row, episode):
    route = densify(episode["reference_path"])
    progress, out = 0, []
    for index, decision in enumerate(row["decisions"]):
        x, y, z = decision["position"]
        near = min(range(max(0, progress - 20), len(route)),
                   key=lambda k: (route[k][0] - x) ** 2 + (route[k][2] - z) ** 2 + (route[k][1] - y) ** 2)
        progress = max(progress, near)
        off = math.hypot(route[near][0] - x, route[near][2] - z)
        target = route[min(len(route) - 1, near + int(AHEAD_M / 0.1))]
        need = wrap(yaw(target[0] - x, target[2] - z) - math.degrees(decision["facing"]))
        goal = row["places"][min(decision["step"], len(row["places"]) - 1)][3]
        by = "head" if decision.get("head") else "navigator"      # which module made this decision
        turn, stops_now, stops = planned(decision.get("head") or decision["actions"])
        error = abs(wrap(turn - need))
        if goal < AT_GOAL_M:
            category = "ok" if stops else "missed_stop"
        elif stops_now and goal > FAR_M:
            category = "early_stop"
        elif index == 0 and error > START_DEG:
            category = "start_direction"
        elif off < ON_ROUTE_M and error > TURN_DEG and not stops_now:
            category = "leave_route"
        elif off >= ON_ROUTE_M and error > TURN_DEG:
            category = "no_recovery"
        else:
            category = "ok"
        out.append({"decision": index, "category": category, "step": decision["step"], "by": by,
                    "answered": decision["actions"], "answered_turn": planned(decision["actions"])[0],
                    "executed_turn": turn,
                    "needed_turn": round(need),
                    "teacher": teacher(x, z, math.degrees(decision["facing"]), route, near), "should_stop": goal < AT_GOAL_M,
                    "off_route_m": round(off, 2), "goal_m": round(goal, 2),
                    "stairs": abs(target[1] - y) > 0.5, "progress": round(near / max(1, len(route) - 1), 2)})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("rollouts", nargs="*", default=["out-faults"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--split", default="train", help="a validation split is labelled for judging only")
    cli = parser.parse_args()
    with gzip.open(cli.work / f"data/HA-R2R/{cli.split}/{cli.split}.json.gz", "rt") as handle:
        episodes = {str(e["episode_id"]): e for e in json.load(handle)["episodes"]}
    decisions, roots, steps, bumps, done, rows = Counter(), Counter(), Counter(), Counter(), 0, []
    seen = set()
    for folder in cli.rollouts:
        for path in sorted(glob.glob(str(cli.work / folder / "*/partial/*.json"))):
            part = Path(path).parents[1]
            for row in json.loads(Path(path).read_text())["rows"]:
                if not row.get("decisions") or "position" not in row["decisions"][0] or row["episode_id"] in seen:
                    continue
                seen.add(row["episode_id"])
                done += 1
                labels = label(row, episodes[row["episode_id"]])
                success = row["metrics"]["success"] > 0
                faults = [item for item in labels if item["category"] != "ok"]
                root = None if success else (f'{faults[0]["category"]} ({faults[0]["by"]})' if faults
                                             else "unexplained")
                if not success and row["metrics"]["distance_to_goal"] < FAR_M:
                    root = "collided_at_goal"       # reached, but a collision voided the success
                if not success and len(row["actions"]) >= 500 and root != "collided_at_goal":
                    root = f"action_limit, first fault {root}"
                roots[root or "success"] += 1
                for item in labels:
                    decisions[f'{item["category"]} ({item["by"]})'] += 1
                    rows.append({"episode_id": row["episode_id"], **item,
                                 "root_cause": bool(faults) and item is faults[0] and not success,
                                 "episode_success": success,
                                 "inputs": str(part / "inputs" / row["episode_id"] / f"{item['decision']:03d}.npz")})
                for mode, bump in zip(row["modes"], row["bumps"]):
                    steps[mode] += 1
                    bumps[mode] += bump
    print(f"{done} {cli.split} episodes, {sum(decisions.values())} navigator decisions")
    print("\nepisode outcome by first fault (root cause):")
    for name, count in roots.most_common():
        print(f"  {name:18s} {count:5d}  {count / max(1, done):.1%}")
    print("\nnavigator decisions by category:")
    for name, count in decisions.most_common():
        print(f"  {name:18s} {count:5d}  {count / max(1, sum(decisions.values())):.1%}")
    print("\nown-code collisions by step mode (collisions / steps):")
    for mode, count in steps.most_common():
        print(f"  {mode:18s} {bumps[mode]:5d} / {count}")
    if cli.out:
        cli.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"\nwrote {cli.out}: {len(rows)} rows, {sum(r['category'] != 'ok' for r in rows)} faulty")


if __name__ == "__main__":
    main()
