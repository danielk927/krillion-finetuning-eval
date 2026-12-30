"""Sample the training split in deterministic, resumable shards."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pandas as pd

from krillion.checkpoint import check_settings
from krillion.game import FUZZY_CUTOFF, AnswerSet
from krillion.metrics import summarize
from krillion.play import play
from krillion.policy import MLXPolicy
from krillion.records import EpisodeRecord, dump_records, load_records
from krillion.splits import load_split

CHUNK_SIZE = 32


def shard_paths(out: Path, n_prompts: int) -> list[Path]:
    return [out / f"chunk-{i:05d}.jsonl" for i in range((n_prompts + CHUNK_SIZE - 1) // CHUNK_SIZE)]


def sample_episodes(
    model: str,
    adapter: str | None,
    temp: float,
    prompts: pd.DataFrame,
    answer_sets: dict[str, AnswerSet],
    episodes: int,
    seed: int,
    round_no: int,
    out: Path,
) -> list[EpisodeRecord]:
    settings = {
        "model": model,
        # Resolved, because worktrees reach the same runs directory through symlinks.
        "adapter": str(Path(adapter).resolve()) if adapter else None,
        "temp": temp,
        "episodes": episodes,
        "seed": seed,
        "round": round_no,
        "fuzzy_cutoff": FUZZY_CUTOFF,
    }
    check_settings(out, settings)
    policy = None
    records = []
    for i, path in enumerate(shard_paths(out, len(prompts))):
        if path.exists():
            records.extend(load_records(path))
            continue
        if policy is None:
            policy = MLXPolicy(model, adapter=adapter, temp=temp)
        chunk_seed = np.random.SeedSequence([seed, round_no, i]).generate_state(1)[0]
        mx.random.seed(int(chunk_seed))
        print(f"sampling shard {i + 1}: {path}", flush=True)
        chunk = prompts.iloc[i * CHUNK_SIZE : (i + 1) * CHUNK_SIZE]
        sampled = play(policy, chunk, answer_sets, n_episodes=episodes)
        dump_records(sampled, path)
        records.extend(sampled)
    return records


def print_sampling_summary(records: list[EpisodeRecord], episodes: int) -> None:
    best = {}
    for record in records:
        best[record.prompt_id] = max(best.get(record.prompt_id, 0), record.points)
    print(json.dumps(summarize(records), indent=1))
    print(
        f"Mean best-of-{episodes} episode points per prompt: {sum(best.values()) / len(best):.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--temp", type=float, default=1.0)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    prompts, answer_sets = load_split("train")
    records = sample_episodes(
        args.model,
        args.adapter,
        args.temp,
        prompts,
        answer_sets,
        args.episodes,
        args.seed,
        args.round,
        args.out,
    )
    print_sampling_summary(records, args.episodes)


if __name__ == "__main__":
    main()
