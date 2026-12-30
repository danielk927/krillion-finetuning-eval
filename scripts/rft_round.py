"""Sample, train and validate one rejection-sampling fine-tuning round."""

import argparse
import json
import os
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn, optimizers
from mlx_lm import load
from sample_episodes import print_sampling_summary, sample_episodes, shard_paths

from krillion.checkpoint import (
    CHECKPOINT_FILE,
    check_settings,
    load_checkpoint,
    restore_mlx_rng,
    save_checkpoint,
    write_atomic,
)
from krillion.game import FUZZY_CUTOFF
from krillion.lora import accumulate_gradients, answer_loss, attach_lora, build_batch, save_adapter
from krillion.metrics import paired_bootstrap, per_prompt_points, summarize
from krillion.play import play
from krillion.policy import MLXPolicy, encode_state
from krillion.records import dump_records, load_records
from krillion.rft import rft_examples_by_prompt
from krillion.splits import ROOT, load_split

EPISODES = 16
BATCH = 16
MICRO_BATCH = 4
EPOCHS = 2
CHECKPOINT_EVERY = 25


def make_training_data(model: str, round_no: int, seed: int, out: Path) -> None:
    prompts, answer_sets = load_split("train")
    previous = out.parent / f"rft_s{seed}_r{round_no - 1}" / "adapter"
    adapter = str(previous) if round_no > 1 else None
    records = sample_episodes(
        model,
        adapter,
        1.0,
        prompts,
        answer_sets,
        EPISODES,
        seed,
        round_no,
        out / "samples",
    )
    mx.clear_cache()
    print_sampling_summary(records, EPISODES)
    for i in range(1, round_no):
        for path in shard_paths(out.parent / f"rft_s{seed}_r{i}" / "samples", len(prompts)):
            records.extend(load_records(path))
    if any(record.prompt_id not in answer_sets for record in records):
        raise ValueError("RFT samples contain a prompt outside the training split.")

    counts = {"first_try": 0, "retry": 0, "prompts": 0}
    lines = []
    for first, examples in rft_examples_by_prompt(records, seed=seed):
        first_tries = sum(e["messages"][0]["content"] == first for e in examples)
        counts["first_try"] += first_tries
        counts["retry"] += len(examples) - first_tries
        counts["prompts"] += 1
        lines.extend(json.dumps(e, ensure_ascii=False) + "\n" for e in examples)
    if not lines:
        raise ValueError("No sampled answers qualified for RFT.")
    write_atomic(out / "train_counts.json", json.dumps(counts) + "\n")
    write_atomic(out / "train.jsonl", "".join(lines))
    print(f"training examples: {counts}", flush=True)


def training_batches(pairs, seed: int):
    """Group similar lengths within shuffled windows and shuffle the resulting batches."""
    rng = np.random.default_rng(seed)
    batches = []
    lengths = [len(prompt) + len(answer) for prompt, answer in pairs]
    window = 8 * BATCH
    for _ in range(EPOCHS):
        order = rng.permutation(len(pairs)).tolist()
        epoch = []
        for i in range(0, len(order), window):
            group = sorted(order[i : i + window], key=lengths.__getitem__)
            epoch.extend(group[j : j + BATCH] for j in range(0, len(group), BATCH))
        rng.shuffle(epoch)
        batches.extend(epoch)
    return batches


def train_adapter(model_id: str, seed: int, out: Path) -> None:
    mx.random.seed(seed)
    model, tokenizer = load(model_id)
    attach_lora(model)
    model.train()
    optimizer = optimizers.Adam(learning_rate=1e-5)
    loss_and_grad = nn.value_and_grad(model, answer_loss)
    stop = tokenizer.convert_tokens_to_ids("<|im_end|>")
    pairs = []
    with (out / "train.jsonl").open(encoding="utf-8") as f:
        for line in f:
            prompt, answer = json.loads(line)["messages"]
            pairs.append(
                (
                    encode_state(tokenizer, prompt["content"]),
                    tokenizer.encode(answer["content"], add_special_tokens=False) + [stop],
                )
            )
    batches = training_batches(pairs, seed)
    completed = 0
    checkpoint = out / "checkpoint"
    if (checkpoint / CHECKPOINT_FILE).exists():
        completed, adapter, optimizer.state, rng = load_checkpoint(checkpoint)
        model.update(adapter)
        restore_mlx_rng(rng["mlx"])
        print(f"resuming from checkpoint at step {completed}/{len(batches)}", flush=True)

    mx.clear_cache()
    mx.reset_peak_memory()
    with (out / "log.jsonl").open("a+", encoding="utf-8") as log:
        log.seek(0)
        for _ in range(completed):
            log.readline()
        # Remove steps logged after the last checkpoint before replaying them.
        log.truncate(log.tell())

        for step, indices in enumerate(batches[completed:], start=completed + 1):
            start = time.perf_counter()
            batch_pairs = [pairs[i] for i in indices]
            micro_batches = [
                build_batch(batch_pairs[i : i + MICRO_BATCH])
                for i in range(0, len(batch_pairs), MICRO_BATCH)
            ]
            n_tokens = sum(batch.rows.size for batch in micro_batches)
            weighted = [((batch,), batch.rows.size / n_tokens) for batch in micro_batches]
            loss, grads = accumulate_gradients(loss_and_grad, model, weighted)
            optimizer.update(model, grads)
            mx.eval(model.trainable_parameters(), optimizer.state)
            row = {
                "step": step,
                "loss": loss.item(),
                "seconds": round(time.perf_counter() - start, 2),
                "peak_gb": round(mx.get_peak_memory() / 1e9, 2),
            }
            line = json.dumps(row)
            log.write(line + "\n")
            log.flush()
            if step % CHECKPOINT_EVERY == 0 or step == len(batches):
                os.fsync(log.fileno())
                save_checkpoint(
                    checkpoint,
                    step,
                    model.trainable_parameters(),
                    optimizer.state,
                    {"mlx": mx.random.state[0]},
                )
            print(line, flush=True)

    save_adapter(model, out / "adapter.tmp")
    (out / "adapter.tmp").replace(out / "adapter")


def evaluate_val(model: str, path: Path, adapter: Path | None = None):
    if not path.exists():
        prompts, answer_sets = load_split("val")
        policy = MLXPolicy(model, adapter=str(adapter) if adapter else None, temp=0.0)
        records = play(policy, prompts, answer_sets, log=print)
        dump_records(records, path)
        return records
    return load_records(path)


def run_round(model: str, round_no: int, seed: int, runs: Path) -> dict:
    out = runs / f"rft_s{seed}_r{round_no}"
    settings = {"model": model, "fuzzy_cutoff": FUZZY_CUTOFF}
    # The earlier rounds too: this round trains on their samples.
    for i in range(1, round_no):
        if (earlier := runs / f"rft_s{seed}_r{i}").exists():
            check_settings(earlier, settings)
    check_settings(out, settings)
    summary_path = out / "summary.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text())
    if not (out / "train.jsonl").exists():
        make_training_data(model, round_no, seed, out)
    if not (out / "adapter").exists():
        train_adapter(model, seed, out)
        mx.clear_cache()
    val = evaluate_val(model, out / "val.jsonl", out / "adapter")
    mx.clear_cache()
    base = evaluate_val(model, runs / f"base_{Path(model).name}" / "val.jsonl")
    base_points, val_points = per_prompt_points(base), per_prompt_points(val)
    if base_points.keys() != val_points.keys():
        raise ValueError("Base and RFT validation records have different prompt IDs.")
    ids = sorted(base_points)
    delta, lo, hi = paired_bootstrap(
        np.array([7 * base_points[pid] for pid in ids]),
        np.array([7 * val_points[pid] for pid in ids]),
        seed=seed,
    )
    summary = {
        "val": summarize(val),
        "examples": json.loads((out / "train_counts.json").read_text()),
        "bootstrap_vs_base": {"difference": delta, "ci95": [lo, hi]},
    }
    write_atomic(summary_path, json.dumps(summary, indent=1) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if args.round < 1 or args.seed < 0:
        parser.error("round must be positive and seed must be nonnegative")

    model = (ROOT / "configs" / "base_model.txt").read_text().strip()
    summary = run_round(model, args.round, args.seed, ROOT / "runs")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
