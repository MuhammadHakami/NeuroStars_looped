"""Run the LoopedWSP agent in the HA-VLN runtime and export executed action sequences.

  python scripts/run_lwsp.py --split val_unseen --output-dir OUT [--episode-limit N]

Inference inputs are the instruction, the agent pose and the forward RGB-D frame. The human
annotation file is read only by the simulator to render people; the agent never sees it.
Completed scans are kept as shards, so the same command resumes an interrupted run.
"""
import argparse
import gzip
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ACTIONS = ("STOP", "MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "LOOK_UP", "LOOK_DOWN")
MAX_ACTIONS = 500


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(payload, allow_nan=False) + "\n")
    os.replace(partial, path)


def check_actions(actions):
    if not 1 <= len(actions) <= MAX_ACTIONS or any(a not in ACTIONS for a in actions):
        raise ValueError("action sequence violates the task contract")
    if "STOP" in actions[:-1] or (len(actions) < MAX_ACTIONS and actions[-1] != "STOP"):
        raise ValueError("STOP must be last, and is required below 500 actions")


def pace_humans(env, step, steps_per_frame):
    """Advance the human animation by executed steps instead of wall-clock time, so a run does
    not depend on how long inference takes (the official replay runs no model and is fast)."""
    tool = getattr(env, "havlnce_tool", None)
    if tool is None or step == 0 or step % steps_per_frame:
        return
    tool.total_signals_sent = step // steps_per_frame + 1
    tool.signal_queue.put_nowait("REFRESH_HUMAN_MODEL")


def build_config(args, split, episode_ids):
    import yaml
    from habitat import Config
    from vlnce_baselines.config.default import get_config
    config = get_config(str(args.runtime_config))
    config.defrost()
    config.MODEL = Config(yaml.safe_load((ROOT / "cma/inference.yaml").read_text())["MODEL"])
    config.EVAL.SPLIT = split
    task = config.TASK_CONFIG
    task.DATASET.SPLIT = split
    task.DATASET.DATA_PATH = str(args.data_root / "HA-R2R/{split}/{split}.json.gz")
    task.DATASET.SCENES_DIR = str(args.data_root / "scene_datasets")
    task.DATASET.EPISODES_ALLOWED = episode_ids
    task.SIMULATOR.HABITAT_SIM_V0.GPU_DEVICE_ID = args.gpu
    task.SIMULATOR.HUMAN_GLB_PATH = str(args.data_root / "HAPS2_0")
    task.SIMULATOR.HUMAN_INFO_PATH = str(args.data_root / "Multi-Human-Annotations/human_motion.json")
    task.SIMULATOR.RECOMPUTE_NAVMESH_PATH = str(args.data_root / "recompute_navmesh")
    if args.camera:                              # same single forward RGB-D camera, other intrinsics
        width, height, hfov = (int(x) for x in args.camera.split("x"))
        for sensor in (task.SIMULATOR.RGB_SENSOR, task.SIMULATOR.DEPTH_SENSOR):
            sensor.WIDTH, sensor.HEIGHT, sensor.HFOV = width, height, hfov
    task.TASK.SENSORS = ["INSTRUCTION_SENSOR"]
    task.TASK.MEASUREMENTS = list(args.measurements)
    task.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE = False
    task.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS = -1
    config.freeze()
    if list(task.TASK.POSSIBLE_ACTIONS) != list(ACTIONS):
        raise ValueError("runtime six-action vocabulary differs")
    return config


def load_rewrites(args):
    """Condensed instructions keyed by the original text (see condense_instructions.py)."""
    if args.instructions is None:
        return None
    short = json.loads(args.instructions.read_text())
    dataset = args.data_root / f"HA-R2R/{args.split}/{args.split}.json.gz"
    with gzip.open(dataset, "rt") as handle:
        episodes = json.load(handle)["episodes"]
    return {" ".join(e["instruction"]["instruction_text"].split()): short[str(e["episode_id"])]
            for e in episodes if str(e["episode_id"]) in short}


def run_scan(args, split, scan, episode_ids, state):
    import torch
    import habitat_extensions  # noqa: F401  (registers the VLN-CE task)
    import vlnce_baselines
    import vlnce_baselines.common
    baseline = args.source_root / "agent/VLN-CE/vlnce_baselines"
    for package, extra in ((vlnce_baselines, baseline), (vlnce_baselines.common, baseline / "common")):
        if str(extra) not in package.__path__:
            package.__path__.append(str(extra))
    from vlnce_baselines.common.environments import HAVLNCEDaggerEnv
    from vlnce_baselines.models.cma_policy import CMAPolicy
    from lwsp.agent import LoopedWSPAgent
    from lwsp.grounding import CMAGrounding, PanoVLNNavigator, StreamVLNGrounding
    from lwsp.pano_agent import PanoAgent

    if args.steps_per_frame:
        from HASimulator.environments import HAVLNCE
        HAVLNCE._signal_sender = lambda self: None       # no wall-clock animation thread
    config = build_config(args, split, episode_ids)
    sim_cfg = config.TASK_CONFIG.SIMULATOR
    rows = []
    with HAVLNCEDaggerEnv(config=config) as env:
        episodes = sorted(env.episodes, key=lambda e: int(e.episode_id))
        if {str(e.episode_id) for e in episodes} != set(episode_ids):
            raise ValueError("runtime dataset coverage differs")
        folder = getattr(args, "output_dir", None)       # diagnostics run without one
        saved = folder / "partial" / f"{split}-{scan}.json" if folder else None
        if saved and saved.exists():                              # resume an interrupted scan
            rows = json.loads(saved.read_text())["rows"]
            finished = {row["episode_id"] for row in rows}
            episodes = [e for e in episodes if str(e.episode_id) not in finished]
        if getattr(args, "only", None):                           # diagnostic: named episodes only
            episodes = [e for e in episodes if str(e.episode_id) in set(args.only.split(","))]
        env.habitat_env.episode_iterator = iter(episodes)
        if "agent" not in state and args.grounding == "panovln":
            state["agent"] = PanoAgent(args.network, PanoVLNNavigator(args.socket),
                                       camera_height=sim_cfg.DEPTH_SENSOR.POSITION[1],
                                       hfov_deg=sim_cfg.DEPTH_SENSOR.HFOV,
                                       max_depth=sim_cfg.DEPTH_SENSOR.MAX_DEPTH,
                                       active_scan=not args.no_active_scan, rings=args.rings,
                                       unseen_limit=args.unseen_limit, rewrites=load_rewrites(args))
        if "agent" not in state:
            if args.grounding == "streamvln":
                grounding = StreamVLNGrounding(args.socket, args.crop_hfov,
                                               rewrites=load_rewrites(args))
            else:
                grounding = CMAGrounding(CMAPolicy, config, env.observation_space,
                                         args.checkpoint, torch.device("cuda", args.gpu))
            state["agent"] = LoopedWSPAgent(args.network, grounding,
                                            camera_height=sim_cfg.DEPTH_SENSOR.POSITION[1],
                                            hfov_deg=sim_cfg.DEPTH_SENSOR.HFOV,
                                            max_depth=sim_cfg.DEPTH_SENSOR.MAX_DEPTH,
                                            passthrough=args.passthrough,
                                            active_scan=not args.no_active_scan, detour=args.detour)
        if getattr(args, "route_clear", None) is not None:        # experiment: safer detour steps
            import lwsp.pano_agent
            lwsp.pano_agent.ROUTE_CLEAR_M = args.route_clear
        if getattr(args, "memory_images", None) is not None:      # experiment: fewer remembered views
            import lwsp.pano_agent
            lwsp.pano_agent.MEMORY_IMAGES = args.memory_images
        agent = state["agent"]
        agent.explain = bool(getattr(args, "explain", False))
        agent.photo_ring = bool(getattr(args, "photo_ring", False))
        agent.decision_history = bool(getattr(args, "decision_history", False))
        if getattr(args, "view_head", None) and not getattr(args, "no_view_head", False) \
                and args.grounding == "panovln":
            from lwsp.pano_agent import ViewHead
            agent.view_head, agent.head_mode = ViewHead(args.view_head), args.head_mode
            start = args.view_head.with_name("view_head_start.npz")
            agent.start_head = ViewHead(start) if start.exists() and not args.no_start_head else None
        sim = env.habitat_env.sim
        for episode in episodes:
            observation = env.reset()
            if str(env.current_episode.episode_id) != str(episode.episode_id):
                raise ValueError("reset resolved the wrong episode")
            pose = sim.get_agent_state()
            agent.reset(pose.position)
            agent.input_dir = (args.output_dir / "inputs" / str(episode.episode_id)
                               if getattr(args, "keep_inputs", False) else None)
            agent.direct = bool(getattr(args, "direct_plan", False))
            if getattr(args, "dump_frames", False):
                agent.route_trace = []           # diagnostic: the token grids of every ROUTE call
                agent.map_trace = []             # diagnostic: the policy's local map at every decision
            trace, done, info, bumps, places = [], False, {}, [], []
            frames = []                          # diagnostic: what the camera saw before each action
            while not done and len(trace) < MAX_ACTIONS:
                pose = sim.get_agent_state()
                rotation = pose.rotation
                action = agent.act(observation, pose.position,
                                   (rotation.x, rotation.y, rotation.z, rotation.w))
                if getattr(args, "max_decisions", 0) and len(getattr(agent, "decisions", [])) >= args.max_decisions:
                    action = "STOP"              # training data: only the first decisions are wanted
                if args.steps_per_frame:
                    pace_humans(env, len(trace), args.steps_per_frame)
                trace.append(action)
                if getattr(args, "dump_frames", False):
                    import numpy
                    frames.append((numpy.asarray(observation["rgb"])[::2, ::2].copy(),
                                   numpy.asarray(observation["depth"]).astype(numpy.float16).squeeze()))
                observation, _, done, info = env.step(action)
                places.append([round(float(v), 3) for v in pose.position])   # before the action
                if args.measurements:
                    places[-1].append(round(float(info.get("distance_to_goal", -1.0)), 3))
                    bumps.append(int(bool(info.get("collisions", {}).get("is_collision", False))))
            if not done:
                raise ValueError("runtime did not reach STOP or the step limit")
            check_actions(trace)
            row = {"episode_id": str(episode.episode_id), "actions": trace}
            if args.measurements:
                row["proposals"] = list(agent.proposals)
                row["log"] = list(getattr(agent, "log", []))
                row["modes"] = list(getattr(agent, "modes", []))
                row["scans"] = getattr(agent, "scans", 0)
                row["bumps"] = bumps
                collisions = info.get("collisions", {})
                row["metrics"] = {"success": float(info.get("success", 0.0)),
                                  "distance_to_goal": float(info.get("distance_to_goal", -1.0)),
                                  "collisions": int(collisions.get("count", 0))}
            if agent.explain:                    # the navigator's numbers, for the decision head
                import numpy
                folder = args.output_dir / "states"
                folder.mkdir(parents=True, exist_ok=True)
                numpy.save(folder / f"{episode.episode_id}.npy",
                           numpy.stack([d.pop("state") for d in agent.decisions]))
                numpy.save(folder / f"{episode.episode_id}-cols.npy",
                           numpy.stack([d.pop("columns") for d in agent.decisions]))
                numpy.save(folder / f"{episode.episode_id}-last.npy",
                           numpy.stack([d.pop("last") for d in agent.decisions]))
                row["decisions"], row["places"] = agent.decisions, places
                row["gaps"] = list(getattr(agent, "gaps", []))
            if frames:
                import numpy
                (args.output_dir / "frames").mkdir(parents=True, exist_ok=True)
                numpy.savez_compressed(args.output_dir / "frames" / f"{episode.episode_id}.npz",
                                       rgb=numpy.stack([f[0] for f in frames]),
                                       depth=numpy.stack([f[1] for f in frames]))
                maps = getattr(agent, "map_trace", None)
                if maps:
                    numpy.savez_compressed(args.output_dir / "frames" / f"{episode.episode_id}-maps.npz",
                                           steps=numpy.array([m[0] for m in maps]),
                                           facing=numpy.array([m[1] for m in maps]),
                                           blocked=numpy.stack([m[2] for m in maps]))
                routes = getattr(agent, "route_trace", None)
                if routes:
                    numpy.savez_compressed(args.output_dir / "frames" / f"{episode.episode_id}-routes.npz",
                                           steps=numpy.array([r[0] for r in routes]),
                                           tokens=numpy.stack([r[1] for r in routes]))
            rows.append(row)
            if saved:
                saved.parent.mkdir(parents=True, exist_ok=True)
                atomic_json(saved, {"rows": rows})
    return rows


def main():
    work = Path(os.environ.get("W", Path.home() / "Documents/challenge/havln-work"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=work / "data")
    parser.add_argument("--source-root", type=Path, default=work / "src/HA-VLN")
    parser.add_argument("--runtime-config", type=Path, default=work / "rt/app/config/challenge_submission.yaml")
    parser.add_argument("--checkpoint", type=Path, default=work / "data/checkpoints/HA-VLN-CMA/ckpt.39.pth")
    parser.add_argument("--network", type=Path, default=ROOT / "lwsp/network")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--episode-limit", type=int)
    parser.add_argument("--episode-stride", type=int, default=1, help="development subset")
    parser.add_argument("--scans", help="comma-separated scan ids: run only these (one dev fold)")
    parser.add_argument("--episode-part", default="0/1",
                        help="i/n: run only every n-th episode from the i-th (with its own output dir)")
    parser.add_argument("--worker", default="0/1", help="i/n: run only scans with index %% n == i")
    parser.add_argument("--steps-per-frame", type=int, default=20,
                        help="executed steps per human animation frame; 0 = wall-clock thread")
    parser.add_argument("--grounding", choices=("cma", "streamvln", "panovln"), default="cma")
    parser.add_argument("--socket", help="navigator socket (default depends on --grounding)")
    parser.add_argument("--rings", choices=("level", "down", "full"), default="level",
                        help="panovln: camera pitches used to build each panorama")
    parser.add_argument("--unseen-limit", type=float, default=0.08, help="panovln: rotate again "
                        "when this share of the panorama band was never seen")
    parser.add_argument("--camera", help="DIAGNOSTIC ONLY, not for submissions: "
                        "WIDTHxHEIGHTxHFOV replaces the provided camera, e.g. 640x480x79")
    parser.add_argument("--crop-hfov", type=float, help="show StreamVLN only this central field "
                        "of view of the provided frame, e.g. 79 (software crop, same camera)")
    parser.add_argument("--instructions", type=Path,
                        help="JSON from condense_instructions.py shown to StreamVLN instead")
    parser.add_argument("--route-clear", type=float,
                        help="panovln experiment: side clearance of detour and squeeze steps (0.12)")
    parser.add_argument("--memory-images", type=int,
                        help="panovln experiment: remembered panoramas per request (released: 10)")
    parser.add_argument("--decision-history", action="store_true",
                        help="panovln experiment: remember only the views shown at decisions")
    parser.add_argument("--photo-ring", action="store_true",
                        help="panovln experiment: show the photographs of a scan made at this place")
    parser.add_argument("--only", help="DIAGNOSTIC: comma-separated episode ids to run")
    parser.add_argument("--dump-frames", action="store_true",
                        help="DIAGNOSTIC: save the camera frames seen before every action")
    parser.add_argument("--keep-inputs", action="store_true",
                        help="with --explain: save the panoramas of every navigator call (fault catalogue)")
    parser.add_argument("--max-decisions", type=int, default=0,
                        help="TRAINING DATA ONLY: end the episode after this many navigator decisions")
    parser.add_argument("--view-head", type=Path, default=ROOT / "lwsp/network/view_head.npz",
                        help="decision head from fit_view_head.py (part of the model)")
    parser.add_argument("--no-view-head", action="store_true", help="DIAGNOSTIC: navigator alone")
    parser.add_argument("--no-start-head", action="store_true", help="DIAGNOSTIC: no separate first-decision head")
    parser.add_argument("--head-mode", choices=("arbiter", "steer", "control"), default="arbiter")
    parser.add_argument("--explain", action="store_true",
                        help="development: record the navigator's numbers at every decision")
    parser.add_argument("--detour", action="store_true",
                        help="route around blocked advances to a world-fixed sub-goal (ROUTE)")
    parser.add_argument("--no-active-scan", action="store_true",
                        help="never pitch the camera down to inspect unseen floor")
    parser.add_argument("--direct-plan", action="store_true",
                        help="ABLATION (panovln): execute the navigator's plan step by step without the "
                             "map: no clearance test, no route search (use with --no-active-scan)")
    parser.add_argument("--passthrough", action="store_true",
                        help="baseline: execute the grounding proposals unchanged")
    parser.add_argument("--measurements", nargs="*", default=[],
                        help="development only, e.g. DISTANCE_TO_GOAL SUCCESS COLLISIONS (needs goals)")
    args = parser.parse_args()
    if args.socket is None:
        args.socket = "/tmp/panovln.sock" if args.grounding == "panovln" else "/tmp/streamvln.sock"
    if args.camera and args.grounding != "streamvln":
        raise SystemExit("--camera changes the image size, which the CMA encoders cannot take")

    dataset = args.data_root / f"HA-R2R/{args.split}/{args.split}.json.gz"
    episodes = json.load(gzip.open(dataset, "rt"))["episodes"]
    episodes.sort(key=lambda e: int(e["episode_id"]))
    episodes = episodes[::args.episode_stride]
    if args.episode_limit:
        episodes = episodes[:args.episode_limit]
    part, parts = (int(x) for x in args.episode_part.split("/"))
    episodes = episodes[part::parts]
    worker, workers = (int(x) for x in args.worker.split("/"))
    scans = {}
    for episode in episodes:
        scan = Path(episode["scene_id"]).parent.name
        scene = args.data_root / "scene_datasets/mp3d" / scan / (scan + ".glb")
        if not scene.is_file():
            raise SystemExit(f"Missing licensed Matterport3D scene: {scene}")
        scans.setdefault(scan, []).append(str(episode["episode_id"]))

    if args.scans:
        wanted = set(args.scans.split(","))
        if not wanted <= set(scans):
            raise SystemExit(f"unknown scans: {sorted(wanted - set(scans))}")
        scans = {scan: ids for scan, ids in scans.items() if scan in wanted}
    state, rows = {}, []
    for index, (scan, ids) in enumerate(sorted(scans.items(), key=lambda kv: (-len(kv[1]), kv[0]))):
        if index % workers != worker:
            continue
        shard = args.output_dir / "shards" / f"{args.split}-{scan}.json"
        if shard.exists():
            scan_rows = json.loads(shard.read_text())["rows"]
        else:
            scan_rows = run_scan(args, args.split, scan, ids, state)
            atomic_json(shard, {"rows": scan_rows})
            print(f"completed {args.split}-{scan}: {len(scan_rows)} episodes", flush=True)
        rows += scan_rows
    if workers > 1:
        return
    rows.sort(key=lambda r: int(r["episode_id"]))
    partial = args.episode_limit or args.episode_stride > 1 or args.episode_part != "0/1"
    name = args.split + (".diagnostic.json" if partial else ".json")
    atomic_json(args.output_dir / name, {
        "format_version": 1, "split": args.split,
        "episodes": [{"episode_id": r["episode_id"], "actions": r["actions"]} for r in rows]})
    print(f"wrote {args.output_dir / name}: {len(rows)} episodes")


if __name__ == "__main__":
    main()
