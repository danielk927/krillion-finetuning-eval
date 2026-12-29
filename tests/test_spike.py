import runpy
from pathlib import Path

import mlx.core as mx
import pytest

check = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "spike.py"))["check_gradients"]


def grads(linear=1.0, full=-2.0):
    return {
        "layers": [
            {"linear_attn": {"out_proj": {"lora_a": mx.zeros(2), "lora_b": mx.array([0, linear])}}},
            {"self_attn": {"q_proj": {"lora_b": mx.array([0, full])}}},
        ]
    }


def test_valid_gradients_return_the_largest_per_attention_type():
    assert check(1, mx.array(0.5), grads()) == {"linear_attn": 1.0, "self_attn": 2.0}


@pytest.mark.parametrize(
    ("loss", "gradients", "message"),
    [
        (float("nan"), grads(), "step 3: loss is nan"),
        (0.5, grads(linear=float("inf")), "step 3: nonfinite gradient in .*linear_attn.*lora_b"),
        (0.5, grads(full=float("nan")), "step 3: nonfinite gradient in .*self_attn.*lora_b"),
        (0.5, grads(linear=0.0), "step 3: every linear_attn gradient is zero"),
        (0.5, grads(full=0.0), "step 3: every self_attn gradient is zero"),
    ],
)
def test_invalid_gradients_raise(loss, gradients, message):
    with pytest.raises(RuntimeError, match=message):
        check(3, mx.array(loss), gradients)
