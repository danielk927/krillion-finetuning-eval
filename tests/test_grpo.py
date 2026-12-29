import json
import zlib

import mlx.core as mx
import numpy as np
import pandas as pd
import pytest
from mlx import nn
from mlx.utils import tree_flatten
from test_lora import lora_model, tiny_model

from krillion import grpo
from krillion.checkpoint import load_checkpoint
from krillion.game import AnswerSet, Try
from krillion.lora import answer_logprobs, attach_lora, build_batch
from krillion.play import play
from krillion.policy import Generation, MLXPolicy
from krillion.records import EpisodeRecord

WORDS = ["Green", "Blue", "Red", "Zzz"]
ANSWERS = AnswerSet.from_rows([("Green", "rare"), ("Blue", "plankton"), ("Red", "deepcut")])


class WordTokenizer:
    """Hashes prompt words into the tiny vocabulary. The first answer token picks the answer."""

    eos_token_ids = range(0, 50, 5)  # many, so that the random model stops early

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
    # As long as real prompts: with short ones the rounding differences can be too small to see.
    sequences = [s._replace(prompt_ids=s.prompt_ids * 50) for s in MERGED]
    (_, kl), grads = grpo.loss_and_gradients(model, sequences)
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


@pytest.mark.parametrize(
    ("step", "evals_without_best", "diversity", "reason"),
    [
        (299, 2, [2.0] * 25, None),
        (300, 0, [8.0] * 25, "max_steps"),
        (75, 3, [8.0] * 25, "no_improvement"),
        (24, 0, [1.0] * 24, None),
        (25, 0, [1.9] * 25, "diversity_collapse"),
        (50, 0, [8.0] * 25 + [1.9] * 25, "diversity_collapse"),
        (50, 0, [1.0] * 25 + [2.1] * 25, None),
    ],
)
def test_stopping_rules(step, evals_without_best, diversity, reason):
    assert grpo.stop_reason(step, 300, evals_without_best, diversity) == reason


TIMINGS = {"sample_seconds", "train_seconds", "peak_gb"}


def train(out, model=None, max_steps=4):
    """Train on tiny splits. Returns the log lines without their timings."""
    train_split, val_split = split("p", "q", "r", "s", "t"), split("v", "w")
    grpo.train(
        model or tiny_model(), WordTokenizer(), train_split, val_split, out, 7, 1e-2, max_steps
    )
    return read_log(out)


def read_log(out):
    lines = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    return [{k: v for k, v in line.items() if k not in TIMINGS} for line in lines]


@pytest.fixture
def small_batches(monkeypatch):
    monkeypatch.setattr(grpo, "PROMPTS", 2)
    monkeypatch.setattr(grpo, "EPISODES", 3)
    monkeypatch.setattr(grpo, "EVAL_EVERY", 2)


def test_resumed_run_equals_an_uninterrupted_one(small_batches, monkeypatch, tmp_path):
    sampled = []

    def spy(policy, prompts, answer_sets, n_episodes=1):
        records = play(policy, prompts, answer_sets, n_episodes)
        if n_episodes > 1:
            sampled.append(records)
        return records

    monkeypatch.setattr(grpo, "play", spy)
    full = tiny_model()
    log = train(tmp_path / "full", full)
    assert [line["step"] for line in log] == [0, 1, 2, 2, 3, 4, 4, 4]
    assert log[-1] == {"step": 4, "stopped": "max_steps"}
    expected = sampled.copy()
    assert expected[2] != expected[3]
    sampled.clear()

    # Interrupted in step 4: step 3 is logged but not in the checkpoint, so it is replayed.
    train_step = grpo.train_step

    def interrupted(*args):
        if len(sampled) == 3:
            raise InterruptedError
        return train_step(*args)

    monkeypatch.setattr(grpo, "train_step", interrupted)
    with pytest.raises(InterruptedError):
        train(tmp_path / "partial")
    assert read_log(tmp_path / "partial") == log[:5]
    monkeypatch.setattr(grpo, "train_step", train_step)
    sampled.clear()
    mx.random.seed(99)
    resumed = tiny_model()
    assert train(tmp_path / "partial", resumed) == log
    assert sampled == expected[2:]
    parameters = tree_flatten(full.trainable_parameters())
    for (name, a), (_, b) in zip(
        tree_flatten(resumed.trainable_parameters()), parameters, strict=True
    ):
        assert mx.array_equal(a, b), name
    assert any(mx.any(p).item() for name, p in parameters if name.endswith("lora_b"))

    first, second = log[1], log[2]
    assert set(first) == {
        "step",
        "mean_reward",
        "mean_points",
        "none_accepted_rate",
        "mean_tries",
        "distinct_first_tries",
        "skipped_groups",
        "sequences",
        "merged_sequences",
        "kl",
        "pg_loss",
        "grad_norm",
    }
    assert first["kl"] == 0
    assert second["kl"] > 1e-3
    assert first["mean_points"] == np.mean([r.points for r in expected[0]])
    assert first["mean_reward"] == pytest.approx(first["mean_points"] / 100)


def test_batch_without_variation_makes_no_update(small_batches, monkeypatch, tmp_path):
    monkeypatch.setattr(WordTokenizer, "decode", lambda self, ids: "Green")
    model = tiny_model()
    step = train(tmp_path, model, max_steps=1)[1]
    assert (step["skipped_groups"], step["sequences"], step["merged_sequences"]) == (2, 0, 0)
    assert step["kl"] is step["pg_loss"] is step["grad_norm"] is None
    parameters = tree_flatten(model.trainable_parameters())
    assert not any(mx.any(p).item() for name, p in parameters if name.endswith("lora_b"))


def test_validation_leaves_the_random_state_alone():
    policy = MLXPolicy.from_loaded(tiny_model(), WordTokenizer())
    before = mx.random.state[0].tolist()
    play(policy, *split("v", "w"))
    assert mx.random.state[0].tolist() == before


@pytest.fixture
def scripted(small_batches, monkeypatch):
    """Runs the training loop with scripted validation scores and no model work.

    Every step adds 1 to the adapter's lora_b weights, which start at zero.
    """

    def script(scores, distinct=8.0):
        scores = iter(scores)

        def train_step(model, *args):
            weights = tree_flatten(model.trainable_parameters())
            model.load_weights([(n, p + 1) for n, p in weights if "lora_b" in n], strict=False)
            return {"distinct_first_tries": distinct}

        monkeypatch.setattr(grpo, "play", lambda *args: [])
        monkeypatch.setattr(grpo, "summarize", lambda records: {"dive_score": next(scores)})
        monkeypatch.setattr(grpo, "train_step", train_step)

    return script


def test_keeps_the_best_adapter_and_stops_without_improvement(scripted, monkeypatch, tmp_path):
    scripted([10, 30, 20, 30, 5])
    saved = []
    monkeypatch.setattr(grpo, "save_adapter", lambda model, path: saved.append(path))
    log = train(tmp_path, max_steps=100)
    assert [line["step"] for line in log if "val" in line] == [0, 2, 4, 6, 8]
    assert saved == [tmp_path / "best_adapter"] * 2  # steps 0 and 2
    assert log[-1] == {"step": 8, "stopped": "no_improvement"}


@pytest.mark.parametrize(
    ("save", "new_limit", "best_step"),
    [("save_checkpoint", 1, 0), ("save_adapter", 4, 3)],
)
def test_best_adapter_matches_the_checkpoint_after_an_interruption(
    scripted, monkeypatch, tmp_path, save, new_limit, best_step
):
    """Step 3 is a new best, and the run stops while saving it. It resumes with another limit."""
    scripted([10, 5, 20])
    original = getattr(grpo, save)

    def interrupted(*args):
        if save == "save_adapter":
            (tmp_path / "best_adapter" / "adapters.safetensors").write_bytes(b"partial")
        raise InterruptedError

    train(tmp_path, max_steps=2)
    monkeypatch.setattr(grpo, save, interrupted)
    with pytest.raises(InterruptedError):
        train(tmp_path, max_steps=3)

    monkeypatch.setattr(grpo, save, original)
    scripted([5, 5])
    train(tmp_path, max_steps=new_limit)
    best = mx.load(str(tmp_path / "best_adapter" / "adapters.safetensors"))
    assert all(mx.all(p == best_step).item() for name, p in best.items() if "lora_b" in name)
    *_, state = load_checkpoint(tmp_path / "checkpoint")
    assert state["best_step"] == best_step


def test_resuming_keeps_what_the_stopping_rules_need(scripted, tmp_path):
    scripted([10, 9, 8, 7])
    log = train(tmp_path, max_steps=4)
    # A finished run has nothing left to do, and a higher limit continues it.
    assert train(tmp_path, max_steps=4) == log
    longer = train(tmp_path, max_steps=100)
    assert longer[:-4] == log[:-1]
    assert longer[-1] == {"step": 6, "stopped": "no_improvement"}


def test_collapsed_diversity_stops_between_evals(scripted, monkeypatch, tmp_path):
    monkeypatch.setattr(grpo, "DIVERSITY_WINDOW", 3)
    scripted([10, 20, 30], distinct=1.0)
    log = train(tmp_path)
    assert [line["step"] for line in log if "val" in line] == [0, 2, 3]
    assert log[-1] == {"step": 3, "stopped": "diversity_collapse"}
