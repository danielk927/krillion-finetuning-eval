"""LoRA setup, batching and answer log-probs shared by the training spike, RFT and GRPO."""

import json
from pathlib import Path
from typing import NamedTuple

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm.models import gated_delta
from mlx_lm.tuner.utils import linear_to_lora_layers

# In training mode mlx-lm runs Qwen3.5's linear attention as a Python loop over tokens, because
# its own Metal kernel has no gradient. The loop needs about 2 GB per sequence and layer. MLX's
# built-in version of the same recurrence has a fast gradient. Inference is not affected.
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
    inputs: mx.array
    targets: mx.array  # inputs shifted by one
    mask: mx.array  # 1 where the target is an answer token
    start: int  # first position where any answer token is predicted


def build_batch(pairs: list[tuple[list[int], list[int]]]) -> Batch:
    """Right-padded batch of (prompt_ids, answer_ids).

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
    start = min(len(prompt) for prompt, _ in pairs) - 1
    return Batch(mx.array(tokens[:, :-1]), mx.array(tokens[:, 1:]), mx.array(mask), start)


def answer_logprobs(
    model: nn.Module, inputs: mx.array, targets: mx.array, mask: mx.array, start: int
) -> mx.array:
    """Log-prob of each target token from `start` on, shape [batch, length - start].

    Zero outside the answers. Vocabulary logits are computed only from `start` on: over whole
    sequences they would take about 1 MB per token.
    """
    lm = getattr(model, "language_model", model)
    hidden = lm.model(inputs)[:, start:]
    head = lm.lm_head if "lm_head" in lm else lm.model.embed_tokens.as_linear
    logits = head(hidden).astype(mx.float32)
    return -mx.fast.cross_entropy(logits, targets[:, start:]) * mask[:, start:]


def answer_loss(
    model: nn.Module, inputs: mx.array, targets: mx.array, mask: mx.array, start: int
) -> mx.array:
    """Mean negative log-likelihood per answer token."""
    return -answer_logprobs(model, inputs, targets, mask, start).sum() / mask.sum()
