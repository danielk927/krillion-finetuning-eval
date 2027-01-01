"""The model side of play: the policy interface and the MLX implementation."""

import re
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from os.path import commonprefix
from typing import Protocol

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler

from krillion.text import clean_output, normalize

REPEAT_SAMPLES = 8
_REJECTED = re.compile(r'^Try \d+: "(.*)" - no echo\.$', re.MULTILINE)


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

        Switch a training model to eval mode first: in training mode Qwen3.5 skips its Metal
        kernel and runs much slower.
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
        prompts = [encode_state(self.tokenizer, s) for s in states]
        # Every state opens with the same rules text, so prefill that once. Each sequence keeps
        # at least one token of its own to start generating from. Built on every call, so it
        # always matches the current weights.
        shared = min(len(commonprefix(prompts)), min(map(len, prompts)) - 1)
        cache = make_prompt_cache(self.model)
        self.model(mx.array([prompts[0][:shared]]), cache=cache)
        mx.eval([c.state for c in cache])
        # mlx_lm's default batch sizes: larger ones gained little and used much more memory.
        with closing(
            BatchGenerator(
                self.model,
                max_tokens=self.max_tokens,
                stop_tokens=[[t] for t in self.tokenizer.eos_token_ids],
                sampler=self._sampler,
            )
        ) as generator:
            # Merging a batch copies the cache, so every sequence can share this one.
            uids = generator.insert([p[shared:] for p in prompts], caches=[cache] * len(prompts))
            tokens = {uid: [] for uid in uids}
            reasons = {}
            while responses := generator.next_generated():
                for r in responses:
                    tokens[r.uid].append(r.token)
                    if r.finish_reason is not None:
                        reasons[r.uid] = r.finish_reason
        return [self._generation(tokens[uid], reasons[uid]) for uid in uids]

    def _generation(self, token_ids: list[int], finish_reason: str) -> Generation:
        answer_ids = token_ids[:-1] if finish_reason == "stop" else token_ids
        return Generation(self.tokenizer.decode(answer_ids), token_ids, finish_reason)

    def answer(self, states: list[str]) -> list[str]:
        return [g.text for g in self.generate(states)]


class NoRepeatPolicy:
    """Replaces an answer the game already rejected with the most common untried sample.

    For evaluation only: training must see what the model itself answers.
    """

    def __init__(self, policy: Policy, sampler: Policy):
        self.policy = policy
        self.sampler = sampler

    def answer(self, states: list[str]) -> list[str]:
        answers = self.policy.answer(states)
        rejected = [{normalize(a) for a in _REJECTED.findall(s)} for s in states]
        repeats = [i for i, a in enumerate(answers) if normalize(clean_output(a)) in rejected[i]]
        again = [states[i] for i in repeats for _ in range(REPEAT_SAMPLES)]
        samples = iter(self.sampler.answer(again))
        for i in repeats:
            own = [clean_output(next(samples)) for _ in range(REPEAT_SAMPLES)]
            untried = [a for a in own if normalize(a) and normalize(a) not in rejected[i]]
            if untried:
                [(best, _)] = Counter(map(normalize, untried)).most_common(1)
                answers[i] = next(a for a in untried if normalize(a) == best)
        return answers
