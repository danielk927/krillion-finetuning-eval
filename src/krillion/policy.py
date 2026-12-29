"""The model side of play: the policy interface and the MLX implementation."""

from dataclasses import dataclass
from typing import Protocol

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import BatchGenerator
from mlx_lm.sample_utils import make_sampler


class Policy(Protocol):
    def answer(self, states: list[str]) -> list[str]:
        """Raw answer text for each state, in the same order."""


def encode_state(tokenizer, state: str) -> list[int]:
    """Prompt tokens for one state. Training and inference must both go through here."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": state}],
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )


@dataclass(frozen=True)
class Generation:
    text: str
    # Every sampled token. When finish_reason is "stop" the last one is the stop token,
    # which `text` does not contain.
    token_ids: list[int]
    finish_reason: str  # "stop" or "length"


class MLXPolicy:
    """Batched generation with an MLX model. Greedy when temp is 0, else plain temperature."""

    def __init__(
        self,
        model: str,
        adapter: str | None = None,
        temp: float = 0.0,
        max_tokens: int = 32,
        seed: int = 0,
    ):
        mx.random.seed(seed)
        self._setup(*load(model, adapter_path=adapter), temp, max_tokens)

    @classmethod
    def from_loaded(cls, model, tokenizer, temp: float = 0.0, max_tokens: int = 32) -> "MLXPolicy":
        """Wrap a model and tokenizer already in memory. The global RNG is not reseeded.

        A model in training mode must be switched to eval mode by the caller.
        """
        policy = cls.__new__(cls)
        policy._setup(model, tokenizer, temp, max_tokens)
        return policy

    def _setup(self, model, tokenizer, temp: float, max_tokens: int) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self._sampler = make_sampler(temp=temp)

    def generate(self, states: list[str]) -> list[Generation]:
        if not states:
            return []
        generator = BatchGenerator(
            self.model,
            max_tokens=self.max_tokens,
            stop_tokens=[[t] for t in self.tokenizer.eos_token_ids],
            sampler=self._sampler,
        )
        uids = generator.insert([encode_state(self.tokenizer, s) for s in states])
        tokens = {uid: [] for uid in uids}
        reasons = {}
        while responses := generator.next_generated():
            for r in responses:
                tokens[r.uid].append(r.token)
                if r.finish_reason is not None:
                    reasons[r.uid] = r.finish_reason
        generator.close()
        return [self._generation(tokens[uid], reasons[uid]) for uid in uids]

    def _generation(self, token_ids: list[int], finish_reason: str) -> Generation:
        answer_ids = token_ids[:-1] if finish_reason == "stop" else token_ids
        return Generation(self.tokenizer.decode(answer_ids), token_ids, finish_reason)

    def answer(self, states: list[str]) -> list[str]:
        return [g.text for g in self.generate(states)]
