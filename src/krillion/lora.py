"""LoRA setup, batching and answer log-probs shared by the training spike, RFT and GRPO."""

import json
from pathlib import Path
from typing import NamedTuple

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten, tree_map
from mlx_lm.models import gated_delta
from mlx_lm.tuner.utils import linear_to_lora_layers

# In training mode mlx-lm runs Qwen3.5's linear attention as a Python loop over tokens, because
# its own Metal kernel has no gradient. The loop needs about 2 GB per sequence and layer. MLX's
# built-in version of the same recurrence has a fast gradient. Inference on the GPU keeps using
# mlx-lm's kernel. Inference on the CPU also goes through this function, and there the outputs at
# masked (padding) positions differ: zero here, not zero in mlx-lm's loop.
gated_delta.gated_delta_ops = mx.fast.gated_delta_update

# The large projections of both attention types and the MLP. The linear-attention decay and
# write gates (in_proj_a, in_proj_b) stay frozen: they have only one output per head.
ADAPTER_CONFIG = {
    "fine_tune_type": "lora",
    "num_layers": 16,
    "lora_parameters": {
        "rank": 16,
        "scale": 20.0,
        "dropout": 0.0,
        "keys": [
            "linear_attn.in_proj_qkv",
            "linear_attn.in_proj_z",
            "linear_attn.out_proj",
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ],
    },
}


def attach_lora(model: nn.Module) -> None:
    """Freeze the model and add fresh trainable LoRA layers, which do not change its output yet."""
    model.freeze()
    linear_to_lora_layers(model, ADAPTER_CONFIG["num_layers"], ADAPTER_CONFIG["lora_parameters"])


def save_adapter(model: nn.Module, path: str | Path) -> None:
    """Write an adapter directory that `mlx_lm.load(..., adapter_path=path)` accepts."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    weights = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(path / "adapters.safetensors"), weights)
    (path / "adapter_config.json").write_text(json.dumps(ADAPTER_CONFIG, indent=1) + "\n")


class Batch(NamedTuple):
    """Right-padded sequences, plus where their answer tokens are.

    `rows` and `positions` list the answer tokens sequence by sequence, in order: token i is
    predicted at inputs[rows[i], positions[i]]. A value per sequence, such as an advantage,
    becomes a value per answer token with `values[batch.rows]`.
    """

    inputs: mx.array
    targets: mx.array  # inputs shifted by one
    mask: mx.array  # 1 where the target is an answer token
    rows: mx.array
    positions: mx.array


def build_batch(pairs: list[tuple[list[int], list[int]]]) -> Batch:
    """Batch of (prompt_ids, answer_ids).

    prompt_ids come from `encode_state` and answer_ids end with the stop token. Both attention
    types only look back, so the padding does not affect the real tokens.
    """
    length = max(len(prompt) + len(answer) for prompt, answer in pairs)
    tokens = np.zeros((len(pairs), length), dtype=np.int32)
    mask = np.zeros((len(pairs), length - 1), dtype=np.float32)
    for i, (prompt, answer) in enumerate(pairs):
        end = len(prompt) + len(answer)
        tokens[i, :end] = prompt + answer
        mask[i, len(prompt) - 1 : end - 1] = 1
    rows, positions = np.nonzero(mask)
    return Batch(*map(mx.array, (tokens[:, :-1], tokens[:, 1:], mask, rows, positions)))


def answer_logprobs(model: nn.Module, batch: Batch) -> mx.array:
    """Log-prob of every answer token, as a flat vector in the order of `batch.rows`.

    Only the hidden states that predict an answer token reach the vocabulary head: logits take
    about 1 MB per position.
    """
    lm = getattr(model, "language_model", model)
    hidden = lm.model(batch.inputs)[batch.rows, batch.positions]
    head = lm.lm_head if "lm_head" in lm else lm.model.embed_tokens.as_linear
    logits = head(hidden).astype(mx.float32)
    return -mx.fast.cross_entropy(logits, batch.targets[batch.rows, batch.positions])


def answer_loss(model: nn.Module, batch: Batch) -> mx.array:
    """Mean negative log-likelihood per answer token."""
    return -answer_logprobs(model, batch).mean()


def accumulate_gradients(loss_and_grad, model, micro_batches) -> tuple[mx.array, dict]:
    """Sum weighted losses and gradients over (loss arguments, weight) pairs."""
    loss, grads = 0.0, None
    for args, weight in micro_batches:
        part_loss, part_grads = loss_and_grad(model, *args)
        loss += part_loss * weight
        weighted = tree_map(lambda grad, weight=weight: grad * weight, part_grads)
        grads = weighted if grads is None else tree_map(mx.add, grads, weighted)
        mx.eval(loss, grads)
        # Differently sized micro-batches cannot reuse many of each other's freed buffers.
        mx.clear_cache()
    return loss, grads
