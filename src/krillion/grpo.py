"""GRPO on whole multi-try episodes: the reward is the points an episode locks in."""

import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import mlx.core as mx
import numpy as np
import pandas as pd
from mlx import nn, optimizers
from mlx_lm.tuner.lora import LoRALinear

from krillion.checkpoint import CHECKPOINT_FILE, load_checkpoint, restore_mlx_rng, save_checkpoint
from krillion.game import AnswerSet, K
from krillion.lora import (
    Batch,
    accumulate_gradients,
    answer_logprobs,
    attach_lora,
    build_batch,
    save_adapter,
)
from krillion.metrics import summarize
from krillion.play import play
from krillion.policy import Generation, MLXPolicy, encode_state
from krillion.records import EpisodeRecord
from krillion.text import normalize

PROMPTS = 8
EPISODES = 8
BETA = 0.04
MAX_GRAD_NORM = 1.0
MICRO_BATCH = 4
EVAL_EVERY = 25
PATIENCE = 3  # evals in a row without a new best
DIVERSITY_WINDOW = 25  # steps
MIN_DISTINCT = 2


class RecordingPolicy:
    """Plays with an MLXPolicy and keeps every generation, in the order `play` asked for them."""

    def __init__(self, policy: MLXPolicy):
        self.policy = policy
        self.generations: list[Generation] = []

    def answer(self, states: list[str]) -> list[str]:
        generations = self.policy.generate(states)
        self.generations.extend(generations)
        return [g.text for g in generations]


def align_generations(
    records: list[EpisodeRecord], generations: list[Generation]
) -> list[list[Generation]]:
    """The generations of each record, one per try.

    In each round `play` sends the episodes that are not finished yet, in record order.
    """
    in_order = iter(generations)
    aligned = [[] for _ in records]
    for round_no in range(K):
        for record, own in zip(records, aligned, strict=True):
            if len(record.tries) > round_no:
                own.append(next(in_order))
    return aligned


def episode_sequences(record: EpisodeRecord) -> list[tuple[str, str]]:
    """(state, raw answer) for every try."""
    return [(state, t.raw) for state, t in zip(record.states, record.tries, strict=True)]


def group_advantages(rewards: np.ndarray) -> np.ndarray:
    """Rewards of shape [prompts, episodes], normalized per prompt. Zero where all are equal."""
    centered = rewards - rewards.mean(axis=1, keepdims=True)
    advantages = centered / (rewards.std(axis=1, keepdims=True) + 1e-4)
    # Compared directly because the std of equal floats can come out slightly above zero.
    varied = rewards.max(axis=1, keepdims=True) > rewards.min(axis=1, keepdims=True)
    return np.where(varied, advantages, 0.0)


def distinct_first_tries(records: list[EpisodeRecord], group_size: int) -> float:
    """Mean number of different first answers per group."""
    first = [normalize(r.tries[0].cleaned) for r in records]
    groups = [first[i : i + group_size] for i in range(0, len(first), group_size)]
    return sum(len(set(group)) for group in groups) / len(groups)


class Sequence(NamedTuple):
    prompt_ids: list[int]
    answer_ids: list[int]
    advantage: float  # summed over the merged tries
    count: int  # how many tries were merged


def merge_sequences(
    tokenizer,
    records: list[EpisodeRecord],
    generations: list[list[Generation]],
    advantages: np.ndarray,
) -> list[Sequence]:
    """Training sequences of the groups whose rewards vary, with identical ones merged.

    A try is trained on the exact tokens that were sampled. Merging does not change the loss.
    """
    merged = {}
    varied = np.repeat(advantages.any(axis=1), advantages.shape[1])
    for record, own, advantage, keep in zip(
        records, generations, advantages.flat, varied, strict=True
    ):
        if not keep:
            continue
        for (state, _), generation in zip(episode_sequences(record), own, strict=True):
            key = tuple(encode_state(tokenizer, state)), tuple(generation.token_ids)
            total, count = merged.get(key, (0.0, 0))
            merged[key] = total + float(advantage), count + 1
    return [Sequence(list(p), list(a), *weights) for (p, a), weights in merged.items()]


@contextmanager
def adapter_disabled(model: nn.Module):
    """Turn the model into the reference: the weights it started from, without the adapter."""
    layers = [m for _, m in model.named_modules() if isinstance(m, LoRALinear)]
    scales = [layer.scale for layer in layers]
    for layer in layers:
        layer.scale = 0.0
    try:
        yield
    finally:
        for layer, scale in zip(layers, scales, strict=True):
            layer.scale = scale


def reference_logprobs(model: nn.Module, batch: Batch) -> mx.array:
    """Answer log-probs with the adapter off, computed the way the gradient pass computes them.

    MLX runs other kernels while it traces a gradient, which in bf16 moves log-probs by a few
    hundredths. So this traces a gradient too, but drops it before anything is evaluated.
    """

    def total(model):
        logprobs = answer_logprobs(model, batch)
        return logprobs.sum(), logprobs

    with adapter_disabled(model):
        reference = nn.value_and_grad(model, total)(model)[0][1]
        mx.eval(reference)
    return reference


def grpo_loss(
    model: nn.Module, batch: Batch, reference: mx.array, advantages: mx.array, counts: mx.array
) -> tuple[mx.array, mx.array]:
    """Loss summed over answer tokens, and its [policy-gradient, KL] parts."""
    logprobs = answer_logprobs(model, batch)
    d = reference - logprobs
    pg = -(advantages[batch.rows] * logprobs).sum()
    kl = (counts[batch.rows] * (mx.expm1(d) - d)).sum()
    return pg + BETA * kl, mx.stack([pg, kl])


def loss_and_gradients(model: nn.Module, sequences: list[Sequence]) -> tuple[mx.array, dict]:
    """[policy-gradient loss, KL] per answer token, and the gradient of their weighted sum."""
    value_and_grad = nn.value_and_grad(model, grpo_loss)

    def parts_and_grad(model, *args):
        (_, parts), grads = value_and_grad(model, *args)
        return parts, grads

    n_tokens = sum(s.count * len(s.answer_ids) for s in sequences)
    ordered = sorted(sequences, key=lambda s: len(s.prompt_ids) + len(s.answer_ids))

    def micro_batches():
        for i in range(0, len(ordered), MICRO_BATCH):
            chunk = ordered[i : i + MICRO_BATCH]
            batch = build_batch([(s.prompt_ids, s.answer_ids) for s in chunk])
            # On the policy's own batch, so that rounding which depends on it is not seen as KL.
            reference = reference_logprobs(model, batch)
            advantages = mx.array([s.advantage for s in chunk])
            counts = mx.array([s.count for s in chunk])
            yield (batch, reference, advantages, counts), 1 / n_tokens

    return accumulate_gradients(parts_and_grad, model, micro_batches())


def stop_reason(
    step: int, max_steps: int, evals_without_best: int, diversity: list[float]
) -> str | None:
    """The rule that ends training after this step, if any. `diversity` has a value per step."""
    recent = diversity[-DIVERSITY_WINDOW:]
    if len(recent) == DIVERSITY_WINDOW and sum(recent) / len(recent) < MIN_DISTINCT:
        return "diversity_collapse"
    if evals_without_best >= PATIENCE:
        return "no_improvement"
    if step >= max_steps:
        return "max_steps"
    return None


def train_step(
    model: nn.Module,
    policy: MLXPolicy,
    optimizer: optimizers.Optimizer,
    prompts: pd.DataFrame,
    answer_sets: dict[str, AnswerSet],
) -> dict:
    """Sample one batch of episodes, update the adapter on it and return the step's metrics."""
    start = time.perf_counter()
    model.eval()
    recorder = RecordingPolicy(policy)
    records = play(recorder, prompts, answer_sets, n_episodes=EPISODES)
    mx.clear_cache()
    sampled = time.perf_counter()

    rewards = np.array([r.points / 100 for r in records]).reshape(-1, EPISODES)
    advantages = group_advantages(rewards)
    generations = align_generations(records, recorder.generations)
    sequences = merge_sequences(policy.tokenizer, records, generations, advantages)
    pg_loss = kl = grad_norm = None
    if sequences:
        model.train()
        losses, grads = loss_and_gradients(model, sequences)
        grads, norm = optimizers.clip_grad_norm(grads, MAX_GRAD_NORM)
        optimizer.update(model, grads)
        mx.eval(model.trainable_parameters(), optimizer.state)
        (pg_loss, kl), grad_norm = losses.tolist(), norm.item()

    summary = summarize(records)
    return {
        "mean_reward": float(rewards.mean()),
        "mean_points": summary["mean_points"],
        "none_accepted_rate": summary["none_accepted_rate"],
        "mean_tries": summary["mean_tries"],
        "distinct_first_tries": distinct_first_tries(records, EPISODES),
        "skipped_groups": int((~advantages.any(axis=1)).sum()),
        "sequences": sum(s.count for s in sequences),
        "merged_sequences": len(sequences),
        "kl": kl,
        "pg_loss": pg_loss,
        "grad_norm": grad_norm,
        "sample_seconds": round(sampled - start, 2),
        "train_seconds": round(time.perf_counter() - sampled, 2),
        "peak_gb": round(mx.get_peak_memory() / 1e9, 2),
    }


def train(
    model: nn.Module,
    tokenizer,
    train_split: tuple[pd.DataFrame, dict[str, AnswerSet]],
    val_split: tuple[pd.DataFrame, dict[str, AnswerSet]],
    out: Path,
    seed: int,
    lr: float,
    max_steps: int,
) -> None:
    """Train a fresh adapter on the model, or continue from the checkpoint in `out`."""
    out.mkdir(parents=True, exist_ok=True)
    checkpoint, log_path = out / "checkpoint", out / "log.jsonl"
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    attach_lora(model)
    optimizer = optimizers.Adam(learning_rate=lr)
    policy = MLXPolicy.from_loaded(model, tokenizer, temp=1.0)
    greedy = MLXPolicy.from_loaded(model, tokenizer)
    prompts, answer_sets = train_split
    best_val, best_step, evals_without_best, diversity = -math.inf, 0, 0, []

    def write(row: dict) -> None:
        line = json.dumps(row)
        log.write(line + "\n")
        log.flush()
        print(line, flush=True)

    def evaluate_and_save(step: int) -> None:
        nonlocal best_val, best_step, evals_without_best
        model.eval()
        val = summarize(play(greedy, *val_split))
        mx.clear_cache()
        write({"step": step, "val": val})
        if val["dive_score"] > best_val:
            best_val, best_step, evals_without_best = val["dive_score"], step, 0
        else:
            evals_without_best += 1
        os.fsync(log.fileno())
        state = {
            "mlx": mx.random.state[0],
            "numpy": rng.bit_generator.state,
            "best_val": best_val,
            "best_step": best_step,
            "evals_without_best": evals_without_best,
            "diversity": diversity,
            "log_bytes": log_path.stat().st_size,
        }
        save_checkpoint(checkpoint, step, model.trainable_parameters(), optimizer.state, state)
        # Only after the checkpoint: resuming can then repair a missing or partial write.
        if step == best_step:
            save_adapter(model, out / "best_adapter")

    resuming = (checkpoint / CHECKPOINT_FILE).exists()
    if resuming:
        step, adapter, optimizer.state, state = load_checkpoint(checkpoint)
        model.update(adapter)
        restore_mlx_rng(state["mlx"])
        rng.bit_generator.state = state["numpy"]
        best_val, best_step = state["best_val"], state["best_step"]
        evals_without_best, diversity = state["evals_without_best"], state["diversity"]
        if step == best_step:
            save_adapter(model, out / "best_adapter")
        # Remove lines logged after the checkpoint before replaying those steps.
        os.truncate(log_path, state["log_bytes"])
        print(f"resuming from checkpoint at step {step}", flush=True)

    with log_path.open("a" if resuming else "w", encoding="utf-8") as log:
        if not resuming:
            step = 0
            evaluate_and_save(step)
        while not (reason := stop_reason(step, max_steps, evals_without_best, diversity)):
            step += 1
            chosen = prompts.iloc[rng.choice(len(prompts), PROMPTS, replace=False)]
            metrics = train_step(model, policy, optimizer, chosen, answer_sets)
            diversity.append(metrics["distinct_first_tries"])
            write({"step": step, **metrics})
            stopping = stop_reason(step, max_steps, evals_without_best, diversity)
            if step % EVAL_EVERY == 0 or stopping:
                evaluate_and_save(step)
        write({"step": step, "stopped": reason})
