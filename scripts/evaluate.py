"""Play one split with an MLX model, write the episode records and print the metrics."""

import argparse
import json
import time

from krillion.metrics import summarize
from krillion.play import play
from krillion.policy import MLXPolicy, NoRepeatPolicy
from krillion.records import dump_records
from krillion.splits import load_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="local path or Hugging Face repo")
    parser.add_argument("--adapter", help="LoRA adapter directory")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--temp", type=float, default=0.0)
    parser.add_argument(
        "--no-repeat", action="store_true", help="resample answers the game already rejected"
    )
    parser.add_argument("--out", required=True, help="JSONL file for the episode records")
    args = parser.parse_args()

    start = time.time()
    prompts, answer_sets = load_split(args.split, unseal=args.split == "test")
    policy = MLXPolicy(args.model, adapter=args.adapter, temp=args.temp)
    if args.no_repeat:
        sampler = MLXPolicy.from_loaded(policy.model, policy.tokenizer, temp=1.0)
        policy = NoRepeatPolicy(policy, sampler)
    records = play(policy, prompts, answer_sets, log=print)
    dump_records(records, args.out)
    print(json.dumps(summarize(records), indent=1))
    print(f"elapsed: {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
