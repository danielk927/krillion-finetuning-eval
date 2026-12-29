import zlib

import mlx.core as mx
import numpy as np
import pandas as pd
import pytest
from mlx import nn
from mlx.utils import tree_flatten
from test_lora import lora_model, tiny_model

from krillion import grpo
from krillion.game import AnswerSet, Try
from krillion.lora import answer_logprobs, attach_lora, build_batch
from krillion.play import play
from krillion.policy import Generation
from krillion.records import EpisodeRecord

WORDS = ["Green", "Blue", "Zzz", "Qqq"]
ANSWERS = AnswerSet.from_rows([("Green", "rare"), ("Blue", "plankton")])


class WordTokenizer:
    """Hashes prompt words into the tiny vocabulary. The first answer token picks the answer."""

    eos_token_ids = (2,)

    def apply_chat_template(self, messages, **kwargs):
        return [3 + zlib.crc32(w.encode()) % 47 for w in messages[0]["content"].split()]

    def decode(self, ids):
        return WORDS[ids[0] % 4] if ids else ""


def split(*ids):
    return pd.DataFrame({"prompt_id": ids, "text": ids}), dict.fromkeys(ids, ANSWERS)


def record(prompt_id, episode, points, *answers):
    tries = [Try(a, a, "miss", "", None, "none") for a in answers]
    states = [f"{prompt_id} after {i} tries" for i in range(len(answers))]
    return EpisodeRecord(prompt_id, episode, points, tries, states)


def generation(*token_ids, reason="stop"):
    return Generation("", list(token_ids), reason)


def test_group_advantages():
    advantages = grpo.group_advantages(np.array([[1, 0, 0, 1], [0.5, 0.5, 0.5, 0.5]]))
    np.testing.assert_allclose(advantages[0], [1, -1, -1, 1], atol=1e-3)
    assert advantages[1].tolist() == [0, 0, 0, 0]
    # The mean of three equal floats is not exact, so their computed std is not zero.
    assert np.std([0.1, 0.1, 0.1]) > 0
    assert grpo.group_advantages(np.array([[0.1, 0.1, 0.1]])).tolist() == [[0, 0, 0]]


def test_episode_sequences_has_one_pair_per_try():
    r = record("p", 0, 60, "Zzz", "Qqq", "Green")
    assert grpo.episode_sequences(r) == [
        ("p after 0 tries", "Zzz"),
        ("p after 1 tries", "Qqq"),
        ("p after 2 tries", "Green"),
    ]


def test_recorded_generations_line_up_with_episodes_of_different_lengths():
    class Scripted:
        """Numbers its generations and always ends the episodes at different tries."""

        def __init__(self):
            rounds = ["Zzz Green Zzz Zzz", "Zzz Blue Qqq", "Qqq Zzz", "Zzz Green", "Zzz"]
            self.rounds = [r.split() for r in rounds]
            self.sent = 0

        def generate(self, states):
            texts = self.rounds.pop(0)
            assert len(texts) == len(states)
            self.sent += len(texts)
            first = self.sent - len(texts)
            return [Generation(t, [first + i], "stop") for i, t in enumerate(texts)]

    recorder = grpo.RecordingPolicy(Scripted())
    records = play(recorder, *split("p", "q"), n_episodes=2)
    aligned = grpo.align_generations(records, recorder.generations)
    assert [len(r.tries) for r in records] == [5, 1, 2, 4]
    assert [[g.token_ids[0] for g in own] for own in aligned] == [
        [0, 4, 7, 9, 11],
        [1],
        [2, 5],
        [3, 6, 8, 10],
    ]
    for r, own in zip(records, aligned, strict=True):
        assert [g.text for g in own] == [t.raw for t in r.tries]


def test_merge_sums_advantages_and_skips_groups_without_variation():
    records = [
        record("p", 0, 60, "a"),
        record("p", 1, 60, "a"),
        record("p", 2, 0, "a", "b"),
        record("q", 0, 10, "a"),
        record("q", 1, 10, "b"),
        record("q", 2, 10, "c"),
    ]
    a, b = generation(5, 2), generation(6, 7, 8, reason="length")
    generations = [[a], [a], [a, b], [a], [b], [b]]
    advantages = np.array([[0.5, 0.75, -2.0], [0.0, 0.0, 0.0]])
    first, retry = grpo.merge_sequences(WordTokenizer(), records, generations, advantages)
    prompt = WordTokenizer().apply_chat_template([{"content": "p after 0 tries"}])
    # The sampled tokens as they are: no stop token is added to a truncated answer.
    assert first == grpo.Sequence(prompt, [5, 2], advantage=-0.75, count=3)
    assert (retry.answer_ids, retry.advantage, retry.count) == ([6, 7, 8], -2.0, 1)


def test_merge_keeps_an_average_episode_for_the_kl():
    records = [record("p", i, points, str(i)) for i, points in enumerate([0, 30, 60])]
    generations = [[generation(5 + i, 2)] for i in range(3)]
    advantages = grpo.group_advantages(np.array([[0.0, 0.3, 0.6]]))
    merged = grpo.merge_sequences(WordTokenizer(), records, generations, advantages)
    assert [(s.advantage == 0, s.count) for s in merged] == [(False, 1), (True, 1), (False, 1)]


SEQUENCES = [
    grpo.Sequence([5, 6, 7], [8, 2], 1.5, 1),
    grpo.Sequence([5, 6, 7], [8, 2], -0.5, 1),
    grpo.Sequence([5, 6, 7], [9, 10, 2], -1.0, 1),
    grpo.Sequence([5, 6, 7, 3, 4, 11], [12, 13], 0.7, 1),
    grpo.Sequence([5, 6, 7], [8, 2], 0.0, 1),
    grpo.Sequence([5, 6], [14, 15, 16, 2], -0.7, 1),
]
MERGED = [grpo.Sequence([5, 6, 7], [8, 2], 1.0, 3), *SEQUENCES[2:4], SEQUENCES[5]]


def assert_same_gradients(actual, expected):
    for (name, a), (_, b) in zip(tree_flatten(actual), tree_flatten(expected), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-3 * mx.abs(b).max().item(), err_msg=name)


def test_merged_and_unmerged_match_the_written_out_loss():
    model, base = lora_model(), tiny_model()
    model.train()

    def written_out(model):
        """One sequence at a time, straight from the formula."""
        pg = kl = 0
        for s in SEQUENCES:
            batch = build_batch([(s.prompt_ids, s.answer_ids)])
            logp = answer_logprobs(model, batch)
            d = answer_logprobs(base, batch) - logp
            pg += (-s.advantage * logp).sum()
            kl += (mx.exp(d) - d - 1).sum()
        n_tokens = 2 + 2 + 3 + 2 + 2 + 4
        return (pg + 0.04 * kl) / n_tokens, (pg / n_tokens, kl / n_tokens)

    (_, expected), expected_grads = nn.value_and_grad(model, written_out)(model)
    assert expected[1].item() > 1e-4
    for sequences in (SEQUENCES, MERGED):
        losses, grads = grpo.loss_and_gradients(model, sequences)
        np.testing.assert_allclose(losses, mx.stack(expected), rtol=1e-3)
        assert_same_gradients(grads, expected_grads)


def test_kl_is_zero_before_the_first_update():
    model = tiny_model()
    attach_lora(model)
    model.train()
    (_, kl), grads = grpo.loss_and_gradients(model, MERGED)
    assert kl.item() == 0
    assert max(mx.abs(g).max().item() for _, g in tree_flatten(grads)) > 0


def test_adapter_is_off_only_inside_the_reference_pass():
    model = lora_model()
    batch = build_batch([(s.prompt_ids, s.answer_ids) for s in MERGED])
    tuned = answer_logprobs(model, batch)
    with grpo.adapter_disabled(model):
        reference = answer_logprobs(model, batch)
    assert mx.array_equal(reference, answer_logprobs(tiny_model(), batch))
    assert mx.array_equal(answer_logprobs(model, batch), tuned)
    assert not mx.array_equal(reference, tuned)

    with pytest.raises(InterruptedError), grpo.adapter_disabled(model):
        raise InterruptedError
    assert mx.array_equal(answer_logprobs(model, batch), tuned)


def test_distinct_first_tries_uses_normalized_text():
    records = [
        record("p", 0, 0, "The Café", "x"),
        record("p", 1, 0, "cafe", "y"),
        record("p", 2, 0, "Tea"),
        record("q", 0, 0, "Tea"),
        record("q", 1, 0, "tea"),
        record("q", 2, 0, "TEA"),
    ]
    assert grpo.distinct_first_tries(records, group_size=3) == 1.5
