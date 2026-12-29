import json
import os

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm.models import gated_delta, qwen3_5
from mlx_lm.tuner.utils import load_adapters

from krillion.lora import (
    accumulate_gradients,
    answer_logprobs,
    answer_loss,
    attach_lora,
    build_batch,
    save_adapter,
)

PAIRS = [([5, 6, 7, 8, 9], [10, 11, 2]), ([5, 6, 7], [12, 2]), ([5, 6, 7, 3], [13, 14, 15, 16, 2])]
# M5 GPUs multiply float32 matrices at reduced precision by default, which hides small errors.
# MLX reads this on first use, so setting it after the import is early enough.
os.environ["MLX_ENABLE_TF32"] = "0"


def tiny_model(tied=True):
    """Random Qwen3.5 text model: 4 layers, linear attention and full attention alternating."""
    mx.random.seed(0)
    config = {
        "model_type": "qwen3_5_text",
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "vocab_size": 50,
        "linear_num_value_heads": 4,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "full_attention_interval": 2,
        "tie_word_embeddings": tied,
    }
    model = qwen3_5.Model(qwen3_5.ModelArgs.from_dict(config))
    model.eval()
    mx.eval(model.parameters())
    return model


def lora_model():
    """Tiny model whose adapter already changes the output (a fresh one has lora_b = 0)."""
    model = tiny_model()
    attach_lora(model)
    model.load_weights(
        [
            (n, mx.random.normal(p.shape) * 0.02)
            for n, p in tree_flatten(model.trainable_parameters())
        ],
        strict=False,
    )
    return model


def test_batch_shifts_targets_and_locates_answers():
    batch = build_batch([([5, 6, 7], [8, 2]), ([5, 6], [9, 10, 11, 2])])
    assert batch.inputs.tolist() == [[5, 6, 7, 8, 2], [5, 6, 9, 10, 11]]
    assert batch.targets.tolist() == [[6, 7, 8, 2, 0], [6, 9, 10, 11, 2]]
    assert batch.mask.tolist() == [[0, 0, 1, 1, 0], [0, 1, 1, 1, 1]]
    assert batch.rows.tolist() == [0, 0, 1, 1, 1, 1]
    assert batch.positions.tolist() == [2, 3, 1, 2, 3, 4]


@pytest.mark.parametrize("tied", [True, False])
def test_logprobs_equal_full_logits(tied):
    model = tiny_model(tied)
    batch = build_batch(PAIRS)
    got = answer_logprobs(model, batch)
    full = nn.log_softmax(model(batch.inputs).astype(mx.float32), axis=-1)
    full = mx.take_along_axis(full, batch.targets[..., None], axis=-1).squeeze(-1)
    expected = np.array(full)[np.array(batch.mask) == 1]
    assert got.dtype == mx.float32
    np.testing.assert_allclose(got, expected, atol=1e-4)
    np.testing.assert_allclose(answer_loss(model, batch), -expected.mean(), rtol=1e-4)


@pytest.mark.parametrize("tied", [True, False])
def test_head_gets_only_answer_positions(tied, monkeypatch):
    model = tiny_model(tied)
    # A first try next to a long retry: the first try's answer ends before the retry's begins.
    batch = build_batch([([5, 6], [7, 2]), ([5] * 20, [8, 9, 2])])
    shapes = []

    def record(cls, name):
        original = getattr(cls, name)

        def wrapper(self, x):
            shapes.append(x.shape)
            return original(self, x)

        monkeypatch.setattr(cls, name, wrapper)

    if tied:
        record(nn.Embedding, "as_linear")
    else:

        class Head(nn.Linear):
            pass

        record(Head, "__call__")
        head = Head(64, 50, bias=False)
        head.weight = model.language_model.lm_head.weight
        model.language_model.lm_head = head

    attach_lora(model)
    model.train()
    nn.value_and_grad(model, answer_loss)(model, batch)
    assert shapes == [(int(batch.mask.sum()), 64)] == [(5, 64)]


def test_rows_weight_tokens_by_sequence():
    """The way GRPO applies one advantage per sequence, inside value_and_grad."""
    model = lora_model()
    model.train()
    batch = build_batch(PAIRS)
    advantages = mx.array([1.0, 0.0, 0.0])

    def loss(model, batch):
        return -(advantages[batch.rows] * answer_logprobs(model, batch)).sum()

    value, grads = nn.value_and_grad(model, loss)(model, batch)
    alone = build_batch(PAIRS[:1])
    expected, expected_grads = nn.value_and_grad(
        model, lambda model, batch: -answer_logprobs(model, batch).sum()
    )(model, alone)
    np.testing.assert_allclose(value, expected, rtol=1e-4)
    for (name, grad), (_, other) in zip(
        tree_flatten(grads), tree_flatten(expected_grads), strict=True
    ):
        scale = mx.abs(other).max().item()
        np.testing.assert_allclose(grad, other, atol=1e-3 * scale, err_msg=name)


def test_padding_does_not_change_logprobs():
    model = tiny_model()
    batch = build_batch(PAIRS)
    together = np.array(answer_logprobs(model, batch))
    for i, pair in enumerate(PAIRS):
        alone = answer_logprobs(model, build_batch([pair]))
        np.testing.assert_allclose(together[np.array(batch.rows) == i], alone, atol=1e-4)


def test_micro_batch_gradients_use_answer_token_weights():
    model = nn.Linear(1, 1)
    loss_and_grad = nn.value_and_grad(model, lambda model, x: (model(x) ** 2).mean())
    x = mx.array([[1.0], [2.0], [3.0], [4.0]])
    expected_loss, expected_grads = loss_and_grad(model, x)
    loss, grads = accumulate_gradients(
        loss_and_grad, model, [((x[:1],), 0.25), ((x[1:],), 0.75)]
    )
    np.testing.assert_allclose(loss, expected_loss, rtol=1e-6)
    for name in grads:
        np.testing.assert_allclose(grads[name], expected_grads[name], rtol=1e-6)


def test_training_mode_matches_eval_mode_and_reference_gradients(monkeypatch):
    model = lora_model()
    batch = build_batch(PAIRS)
    evaluated = answer_logprobs(model, batch)
    model.train()
    np.testing.assert_allclose(answer_logprobs(model, batch), evaluated, atol=1e-4)

    grads = dict(tree_flatten(nn.value_and_grad(model, answer_loss)(model, batch)[1]))
    mx.eval(grads)

    def reference(q, k, v, g, beta, state, mask):
        """The recurrence written out one token at a time."""
        q, k = (mx.repeat(x, v.shape[2] // x.shape[2], axis=2) for x in (q, k))
        ys = []
        for t in range(q.shape[1]):
            state = state * g[:, t, :, None, None]
            delta = (v[:, t] - (state @ k[:, t, ..., None]).squeeze(-1)) * beta[:, t, :, None]
            state = state + delta[..., None] * k[:, t, :, None, :]
            ys.append((state @ q[:, t, ..., None]).squeeze(-1))
        return mx.stack(ys, axis=1), state

    monkeypatch.setattr(gated_delta, "gated_delta_ops", reference)
    expected = dict(tree_flatten(nn.value_and_grad(model, answer_loss)(model, batch)[1]))
    assert grads.keys() == expected.keys()
    for name, grad in grads.items():
        scale = mx.abs(expected[name]).max().item()
        assert scale > 0, name
        np.testing.assert_allclose(grad, expected[name], atol=1e-3 * scale, err_msg=name)


def test_adapter_round_trip(tmp_path):
    model = lora_model()
    batch = build_batch(PAIRS)
    base = answer_logprobs(tiny_model(), batch)
    tuned = answer_logprobs(model, batch)
    assert mx.abs(tuned - base).max() > 1e-3

    save_adapter(model, tmp_path / "adapter")
    assert sorted(p.name for p in (tmp_path / "adapter").iterdir()) == [
        "adapter_config.json",
        "adapters.safetensors",
    ]
    config = json.loads((tmp_path / "adapter" / "adapter_config.json").read_text())
    assert config["num_layers"] == 16
    assert "linear_attn.in_proj_qkv" in config["lora_parameters"]["keys"]
    # The function mlx_lm.load(adapter_path=...) uses.
    loaded = load_adapters(tiny_model(), str(tmp_path / "adapter"))
    assert mx.array_equal(answer_logprobs(loaded, batch), tuned)


def test_only_lora_weights_are_trainable():
    model = tiny_model()
    attach_lora(model)
    names = [n for n, _ in tree_flatten(model.trainable_parameters())]
    assert names and all(n.endswith(("lora_a", "lora_b")) for n in names)
