"""DIAGNOSTIC (val splits only, never used for inference): what changes the navigator's FIRST plan?

  python scripts/diag_first_decision.py val_unseen OUT.json --scans A,B --rewrites R.json --originals O.json

One navigator call per variant at the start pose, no rollout. Variants change one input at a
time: the text (HA-R2R, rewritten, original R2R) and the panorama (level ring as the agent
sees it, or the full sphere with rings 55 degrees up and down). The first turn is compared with
the turn the reference route needs.
"""
import argparse
import gzip
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_lwsp  # noqa: E402
from diag_pano_ideal import rotated  # noqa: E402
from lwsp.grounding import PanoVLNNavigator  # noqa: E402
from lwsp.panorama import Stitcher  # noqa: E402

YAWS = 8
TILT = math.radians(55)


def pitched(q, down):
    """Habitat quaternion [x, y, z, w] pitched down about the camera's own right axis."""
    x, y, z, w = q
    s, c = math.sin(-down / 2), math.cos(-down / 2)
    return [w * s + x * c, y * c + z * s, z * c - y * s, w * c - x * s]


def panoramas(sim, stitch):
    state = sim.get_agent_state()
    rings = {}
    for down in (0.0, TILT, -TILT):
        rings[down] = []
        for k in range(YAWS):
            yaw = 2 * math.pi * k / YAWS
            q = pitched(rotated(state.rotation, yaw), down)
            rings[down].append((sim.get_observations_at(state.position, q, False)["rgb"], yaw, down))
    return {"level": stitch(rings[0.0]), "sphere": stitch(rings[0.0] + rings[TILT] + rings[-TILT])}


def first_turn(actions):
    turn = 0
    for action in actions:
        if action == "TURN_LEFT":
            turn += 15
        elif action == "TURN_RIGHT":
            turn -= 15
        else:
            break
    return turn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("train", "val_seen", "val_unseen"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--scans", required=True)
    parser.add_argument("--episode-stride", type=int, default=8)
    parser.add_argument("--rewrites", type=Path, required=True)
    parser.add_argument("--originals", type=Path)
    parser.add_argument("--variants", default="rewritten/level,original/level,ha/level,rewritten/sphere,original/sphere")
    parser.add_argument("--mask-chosen", action="store_true",
                        help="also ask again with the 90 degrees around the chosen direction blacked out")
    parser.add_argument("--rolls", default="", help="degrees: ask again with the panorama recentred on each")
    parser.add_argument("--states", type=Path, help="folder for the navigator state of each call")
    parser.add_argument("--socket", default="/tmp/panovln.sock")
    cli = parser.parse_args()
    work = ROOT.parent / "havln-work"
    args = SimpleNamespace(
        data_root=work / "data", source_root=work / "src/HA-VLN",
        runtime_config=work / "rt/app/config/challenge_submission.yaml", gpu=0, steps_per_frame=20,
        camera=None, measurements=("DISTANCE_TO_GOAL", "SUCCESS", "COLLISIONS"))
    texts = {"rewritten": json.loads(cli.rewrites.read_text()),
             "original": json.loads(cli.originals.read_text()) if cli.originals else {}}
    with gzip.open(args.data_root / f"HA-R2R/{cli.split}/{cli.split}.json.gz", "rt") as handle:
        episodes = sorted(json.load(handle)["episodes"], key=lambda e: int(e["episode_id"]))
    episodes = episodes[::cli.episode_stride]
    import habitat_extensions  # noqa: F401
    from vlnce_baselines.common.environments import HAVLNCEDaggerEnv
    from HASimulator.environments import HAVLNCE
    HAVLNCE._signal_sender = lambda self: None
    navigator, stitch, rows = PanoVLNNavigator(cli.socket), Stitcher(), []
    for scan in cli.scans.split(","):
        ids = [str(e["episode_id"]) for e in episodes if Path(e["scene_id"]).parent.name == scan]
        with HAVLNCEDaggerEnv(config=run_lwsp.build_config(args, cli.split, ids)) as env:
            ordered = sorted(env.episodes, key=lambda e: int(e.episode_id))
            env.habitat_env.episode_iterator = iter(ordered)
            for _ in ordered:
                observation = env.reset()
                key = str(env.current_episode.episode_id)
                views = panoramas(env.habitat_env.sim, stitch)
                wording = {"ha": observation["instruction"]["text"],
                           "rewritten": texts["rewritten"].get(key), "original": texts["original"].get(key)}
                swap = {"left": "right", "right": "left", "Left": "Right", "Right": "Left"}
                wording["swapped"] = " ".join(swap.get(w.strip(".,"), w.strip(".,")) + w[len(w.rstrip(".,")):]
                                              for w in (wording["rewritten"] or "").split())
                wording["blank"] = "Follow the route."
                row = {"episode_id": key}
                for text, view in (v.split("/") for v in cli.variants.split(",")):
                    actions, costs, extra = navigator.predict(wording[text], [views[view]],
                                                              "layers" if cli.states else True)
                    if cli.states:
                        import numpy
                        cli.states.mkdir(parents=True, exist_ok=True)
                        numpy.save(cli.states / f"{key}-{text}-{view}.npy", extra["layers"])
                        row[f"{text}/{view}/lens"] = extra["lens"]
                    row[f"{text}/{view}"] = {"turn": first_turn(actions), "actions": actions,
                                             "four": extra["four"][0]}
                for roll in (int(r) for r in cli.rolls.split(",") if r):   # same scene, other heading
                    from lwsp.panorama import recentre
                    rolled = recentre(views["level"], math.radians(roll))
                    actions, costs, extra = navigator.predict(wording["rewritten"], [rolled], True)
                    row[f"roll{roll}"] = {"turn": first_turn(actions), "actions": actions,
                                          "four": extra["four"][0]}
                if cli.mask_chosen:                 # hide the chosen direction and ask again
                    import math as _m
                    from lwsp.panorama import recentre
                    turn = row["rewritten/level"]["turn"]
                    hidden = recentre(views["level"], _m.radians(turn)).copy()
                    width = hidden.shape[1]
                    hidden[:, width // 2 - width // 8: width // 2 + width // 8] = 0
                    hidden = recentre(hidden, -_m.radians(turn))
                    actions, costs, extra = navigator.predict(wording["rewritten"], [hidden],
                                                              "layers" if cli.states else True)
                    row["masked"] = {"turn": first_turn(actions), "actions": actions, "four": extra["four"][0],
                                     "costs": costs}
                    if cli.states:
                        import numpy
                        numpy.save(cli.states / f"{key}-masked.npy", extra["layers"])
                rows.append(row)
                run_lwsp.atomic_json(cli.out, {"rows": rows})
    print(f"wrote {cli.out}: {len(rows)}")


if __name__ == "__main__":
    main()
