"""Merge the test parts, validate with the official validator, zip, and optionally submit.

  python scripts/make_submission.py OUT_TEST_DIR WORK_DIR [--submit]

OUT_TEST_DIR holds <part>/partial/test-<scan>.json files from run_lwsp.py. Nothing is written
unless every one of the 3,408 test episodes is present exactly once. --submit uploads the ZIP to
CodaBench Phase 2 with CODABENCH_TOKEN from the environment.
"""
import argparse
import gzip
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

API = "https://www.codabench.org/api"
PHASE = 31178
KEYS = ["score_val_unseen", "val_unseen_sr", "val_unseen_ne", "val_unseen_cr", "val_unseen_tcr"]


def runs_in(folder, wanted):
    found = {}
    for path in sorted(folder.glob("*/partial/test-*.json")):
        for row in json.loads(path.read_text())["rows"]:
            if row["episode_id"] in wanted:
                found[row["episode_id"]] = row["actions"]
    return found


def voted(actions, folders, wanted):
    """Every episode regenerated in at least one folder: choose among its runs (vote_runs.choose)."""
    from vote_runs import choose
    extra = [runs_in(folder, wanted) for folder in folders]
    counts = {}
    for key in actions:
        runs = [actions[key]] + [found[key] for found in extra if key in found]
        pick = choose(runs)
        counts[(len(runs), pick)] = counts.get((len(runs), pick), 0) + 1
        actions[key] = runs[pick]
    for (n, pick), count in sorted(counts.items()):
        print(f"  {count} episodes with {n} runs took run {pick}")
    return actions


def merged(folder, wanted, fill=False, override=None):
    actions = {}
    for path in sorted(folder.glob("*/partial/test-*.json")):
        for row in json.loads(path.read_text())["rows"]:
            if row["episode_id"] in actions and actions[row["episode_id"]] != row["actions"]:
                raise SystemExit(f"episode {row['episode_id']} appears twice with different actions")
            actions[row["episode_id"]] = row["actions"]
    replaced = 0
    for path in sorted(override.glob("*/partial/test-*.json")) if override else []:
        for row in json.loads(path.read_text())["rows"]:     # regenerated with the fixed model
            if row["episode_id"] in wanted:
                actions[row["episode_id"]] = row["actions"]
                replaced += 1
    if override:
        print(f"{replaced} episodes taken from {override}")
    missing = sorted(wanted - set(actions), key=int)
    if fill and not set(actions) - wanted:      # interim submission: unfinished episodes just stop
        print(f"INTERIM: {len(missing)} of {len(wanted)} episodes are placeholders (STOP only)")
        actions.update({key: ["STOP"] for key in missing})
        missing = []
    if missing or set(actions) - wanted:
        raise SystemExit(f"{len(actions)} episodes present, {len(missing)} missing (first: {missing[:5]})")
    return [{"episode_id": key, "actions": actions[key]} for key in sorted(actions, key=int)]


def curl(*arguments):
    token = os.environ["CODABENCH_TOKEN"]
    done = subprocess.run(["curl", "-sS", "-m", "600", "-H", f"Authorization: Token {token}", *arguments],
                          capture_output=True, text=True, check=True)
    return done.stdout


def submit(archive):
    made = json.loads(curl("-X", "POST", f"{API}/datasets/", "-H", "Content-Type: application/json", "-d",
                           json.dumps({"type": "submission", "request_sassy_file_name": archive.name,
                                       "file_size": archive.stat().st_size})))
    subprocess.run(["curl", "-sS", "-m", "600", "-X", "PUT", "-H", "Content-Type: application/zip",
                    "--data-binary", f"@{archive}", made["sassy_url"]], check=True)
    curl("-X", "PUT", f"{API}/datasets/completed/{made['key']}/")
    answer = curl("-X", "POST", f"{API}/submissions/", "-H", "Content-Type: application/json", "-d",
                  json.dumps({"phase": PHASE, "data": made["key"], "tasks": []}))
    print("submitted:", answer[:300])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--override", type=Path, help="folder of regenerated episodes that replace the parts' rows")
    parser.add_argument("--vote", type=Path, nargs="*", default=[],
                        help="folders of regenerated runs; each episode takes the voted run (scripts/vote_runs.py)")
    parser.add_argument("--fill-missing", action="store_true",
                        help="interim file: episodes not generated yet get a single STOP")
    args = parser.parse_args()
    with gzip.open(args.work / "data/HA-R2R/test/test.json.gz", "rt") as handle:
        wanted = {str(e["episode_id"]) for e in json.load(handle)["episodes"]}
    episodes = merged(args.parts, wanted, args.fill_missing, args.override)
    if args.vote:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        chosen = voted({e["episode_id"]: e["actions"] for e in episodes}, args.vote, wanted)
        episodes = [{"episode_id": key, "actions": chosen[key]} for key in sorted(chosen, key=int)]
    out = args.work / "submission"
    out.mkdir(exist_ok=True)
    (out / "test.json").write_text(json.dumps({"format_version": 1, "split": "test", "episodes": episodes}))
    (out / "manifest.json").write_text(json.dumps({
        "format_version": 1, "phase": "phase2", "leaderboard_keys": KEYS,
        "splits": [{"filename": "test.json", "split": "test", "episode_ids": sorted(wanted, key=int)}]}))
    archive = out / "submission.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(out / "test.json", "test.json")
    validator = args.work / "rt/havln-challenge/scoring"
    subprocess.run([sys.executable, "-m", "havln_scoring.validate_submission", "validate",
                    "--archive", str(archive), "--manifest", str(out / "manifest.json")],
                   check=True, cwd=validator)
    lengths = [len(e["actions"]) for e in episodes]
    print(f"{archive}: {len(episodes)} episodes, mean {sum(lengths) / len(lengths):.0f} actions")
    if args.submit:
        submit(archive)


if __name__ == "__main__":
    main()
