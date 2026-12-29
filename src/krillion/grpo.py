"""GRPO on whole multi-try episodes: the reward is the points an episode locks in."""

from contextlib import contextmanager
from typing import NamedTuple

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx_lm.tuner.lora import LoRALinear

from krillion.game import K
from krillion.lora import Batch, accumulate_gradients, answer_logprobs, build_batch
from krillion.policy import Generation, MLXPolicy, encode_state
from krillion.records import EpisodeRecord
from krillion.text import normalize

BETA = 0.04
MICRO_BATCH = 4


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


def grpo_loss(
    model: nn.Module, batch: Batch, reference: mx.array, advantages: mx.array, counts: mx.array
) -> tuple[mx.array, mx.array]:
    """Loss summed over answer tokens, and its [policy-gradient, KL] parts."""
    logprobs = answer_logprobs(model, batch)
    d = reference - logprobs
    pg = -(advantages[batch.rows] * logprobs).sum()
    kl = (counts[batch.rows] * (mx.exp(d) - d - 1)).sum()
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
            # Same batch and mode as the policy's own pass, so that rounding which depends on
            # the batch does not show up as KL.
            with adapter_disabled(model):
                reference = answer_logprobs(model, batch)
                mx.eval(reference)
            advantages = mx.array([s.advantage for s in chunk])
            counts = mx.array([s.count for s in chunk])
            yield (batch, reference, advantages, counts), 1 / n_tokens

    return accumulate_gradients(parts_and_grad, model, micro_batches())
