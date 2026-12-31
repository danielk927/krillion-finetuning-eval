"""Play every model in configs/benchmark.json on one split and print the leaderboard.

A finished model is not played again, and an interrupted one continues where it stopped.
Delete a model's folder under runs/bench/ to play it again from the start.
"""

import argparse
import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from krillion.cli_policy import CallFailed, CLIPolicy
from krillion.leaderboard import leaderboard
from krillion.play import play
from krillion.records import dump_records, load_records
from krillion.splits import ROOT, load_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--only", nargs="+", metavar="MODEL", help="model ids to play")
    parser.add_argument("--limit", type=int, help="first N validation prompts, for a quick check")
    parser.add_argument("--workers", type=int, default=4, help="calls at a time per model")
    args = parser.parse_args()
    if args.limit and args.split == "test":
        parser.error("--limit is only for validation")

    config = json.loads((ROOT / "configs" / "benchmark.json").read_text())
    prompts, answer_sets = load_split(args.split, unseal=args.split == "test")
    if args.limit:
        prompts = prompts.head(args.limit)
    out = ROOT / "runs" / "bench" / (f"{args.split}{args.limit or ''}_{config['effort']}")

    def run(model: dict) -> bool:
        folder = out / model["model"]
        if (folder / "records.jsonl").exists():
            return True
        policy = CLIPolicy(
            model["cli"], model["model"], config["effort"], folder / "calls.jsonl", args.workers
        )

        def log(line: str) -> None:
            print(f"{model['name']}: {line}", flush=True)

        try:
            records = play(policy, prompts, answer_sets, log=log)
        except CallFailed as err:
            log(f"stopped, run again to continue: {err}")
            return False
        dump_records(records, folder / "records.jsonl")
        log("finished")
        return True

    models = [m for m in config["models"] if not args.only or m["model"] in args.only]
    with ThreadPoolExecutor(len(models)) as pool:
        finished = list(pool.map(run, models))

    runs, seconds = {}, {}
    for local in config["local"]:
        records = load_records(ROOT / local[args.split])
        runs[local["name"]] = records[: args.limit]
    for model in config["models"]:
        folder: Path = out / model["model"]
        if (folder / "records.jsonl").exists():
            runs[model["name"]] = load_records(folder / "records.jsonl")
            with (folder / "calls.jsonl").open(encoding="utf-8") as f:
                seconds[model["name"]] = statistics.median(json.loads(x)["seconds"] for x in f)
    print(leaderboard(runs, seconds, config["local"][0]["name"]))
    if not all(finished):
        raise SystemExit("some models are not finished")


if __name__ == "__main__":
    main()
