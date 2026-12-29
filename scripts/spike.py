"""Check that a model trains with LoRA on this machine, and print its memory and step time.

Uses real validation states with the model's own answers as targets. No dataset answers are
used, and the trained weights are discarded.
"""

import argparse
import time

import mlx.core as mx
from mlx import nn, optimizers
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load

from krillion.game import K
from krillion.lora import answer_logprobs, answer_loss, attach_lora, build_batch
from krillion.policy import MLXPolicy, encode_state
from krillion.prompts import render_state
from krillion.splits import load_split

BATCH = 16
# Gradients are summed over micro-batches: all 16 at once peaks above 20 GB and swaps, and the
# time per sequence is the same.
MICRO_BATCH = 4
STEPS = 5


def peak_gb() -> float:
    return mx.get_peak_memory() / 1e9


def check_gradients(step: int, loss: mx.array, grads: dict) -> dict[str, float]:
    """Largest absolute gradient per attention type. Raises if training is broken."""
    if not mx.isfinite(loss).item():
        raise RuntimeError(f"step {step}: loss is {loss.item()}")
    flat = tree_flatten(grads)
    for name, g in flat:
        if not mx.isfinite(g).all().item():
            raise RuntimeError(f"step {step}: nonfinite gradient in {name}")
    largest = {}
    for kind in ("linear_attn", "self_attn"):
        largest[kind] = max(mx.abs(g).max().item() for name, g in flat if kind in name)
        if largest[kind] == 0:
            raise RuntimeError(f"step {step}: every {kind} gradient is zero")
    return largest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="local path or Hugging Face repo")
    args = parser.parse_args()
    mx.random.seed(0)

    prompts, _ = load_split("val")
    states = [render_state(text, [], K) for text in prompts["text"][:BATCH]]
    model, tokenizer = load(args.model)
    generations = MLXPolicy.from_loaded(model, tokenizer).generate(states)
    print(f"model: {args.model}")
    print(f"first answer: {generations[0].text!r}")
    print(f"peak memory, load and generate: {peak_gb():.1f} GB")

    stop = tokenizer.convert_tokens_to_ids("<|im_end|>")
    pairs = []
    for state, g in zip(states, generations, strict=True):
        answer = g.token_ids[:-1] if g.finish_reason == "stop" else g.token_ids
        pairs.append((encode_state(tokenizer, state), answer + [stop]))
    batches = [build_batch(pairs[i : i + MICRO_BATCH]) for i in range(0, BATCH, MICRO_BATCH)]
    longest = max(len(prompt) + len(answer) for prompt, answer in pairs)
    n_tokens = sum(len(answer) for _, answer in pairs)
    print(f"batch: {BATCH} sequences of up to {longest} tokens, {n_tokens} answer tokens")

    attach_lora(model)
    evaluated = [answer_logprobs(model, batch) for batch in batches]
    mx.eval(evaluated)
    model.train()
    difference = max(
        mx.abs(answer_logprobs(model, batch) - e).max().item()
        for batch, e in zip(batches, evaluated, strict=True)
    )
    print(f"max log-prob difference, training vs eval mode: {difference:.4f}")

    mx.clear_cache()
    mx.reset_peak_memory()
    optimizer = optimizers.Adam(learning_rate=1e-5)
    loss_and_grad = nn.value_and_grad(model, answer_loss)
    seconds = []
    for step in range(1, STEPS + 1):
        start = time.perf_counter()
        loss, grads = 0.0, None
        for batch in batches:
            share = batch.mask.sum() / n_tokens
            part = tree_map(lambda x, share=share: x * share, loss_and_grad(model, batch))
            loss += part[0]
            grads = part[1] if grads is None else tree_map(mx.add, grads, part[1])
            mx.eval(loss, grads)
            # Micro-batches differ in length, so MLX cannot reuse the freed buffers. Kept, they
            # grow until the machine swaps.
            mx.clear_cache()
        elapsed = time.perf_counter() - start
        largest = check_gradients(step, loss, grads)
        start = time.perf_counter()
        optimizer.update(model, grads)
        mx.eval(model.trainable_parameters(), optimizer.state)
        seconds.append(elapsed + time.perf_counter() - start)
        print(
            f"step {step}: loss {loss.item():.4f}, {seconds[-1]:.2f}s, "
            + ", ".join(f"max {kind} gradient {g:.1e}" for kind, g in largest.items())
        )
    print(f"peak memory, training: {peak_gb():.1f} GB")
    print(f"first step: {seconds[0]:.2f}s, mean of the rest: {sum(seconds[1:]) / (STEPS - 1):.2f}s")


if __name__ == "__main__":
    main()
