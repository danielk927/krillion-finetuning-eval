import pandas as pd

from krillion.game import AnswerSet, K, Try
from krillion.play import play
from krillion.prompts import render_state
from krillion.records import EpisodeRecord, dump_records, load_records


def prompts(*ids):
    return pd.DataFrame({"prompt_id": list(ids), "text": [f"Name a {i}" for i in ids]})


def answer_sets(*ids):
    return {i: AnswerSet.from_rows([("Selters", "rare")]) for i in ids}


class ScriptedPolicy:
    """Answers each prompt from its own script, indexed by the number of tries already used."""

    def __init__(self, scripts):
        self.scripts = scripts
        self.batches = []

    def answer(self, states):
        self.batches.append(states)
        out = []
        for state in states:
            prompt_id = state.split("Prompt: Name a ")[1].split("\n")[0]
            left = int(state.split("Tries left: ")[1].split("\n")[0])
            out.append(self.scripts[prompt_id][K - left])
        return out


class QueuePolicy:
    """Hands out answers in the order states arrive."""

    def __init__(self, answers):
        self.answers = iter(answers)

    def answer(self, states):
        return [next(self.answers) for _ in states]


def test_two_misses_then_rare():
    policy = ScriptedPolicy({"soda": ["Zzz", "Qqq", "Selters"]})
    [r] = play(policy, prompts("soda"), answer_sets("soda"))
    assert (r.prompt_id, r.episode, r.points) == ("soda", 0, 60)
    assert [t.cleaned for t in r.tries] == ["Zzz", "Qqq", "Selters"]
    assert len(r.states) == 3
    assert r.states[0] == render_state("Name a soda", [], 5)
    assert r.states[2] == render_state("Name a soda", r.tries[:2], 3)
    assert "Tries left: 3" in r.states[-1]


def test_finished_episodes_are_not_sent_again():
    policy = ScriptedPolicy({"soda": ["Selters"], "tea": ["Zzz"] * K})
    soda, tea = play(policy, prompts("soda", "tea"), answer_sets("soda", "tea"))
    assert [len(b) for b in policy.batches] == [2, 1, 1, 1, 1]
    assert all("Name a tea" in b[0] for b in policy.batches[1:])
    assert (soda.points, len(soda.tries)) == (60, 1)
    assert (tea.points, len(tea.tries), len(tea.states)) == (0, K, K)


def test_episodes_are_independent_and_ordered_by_prompt_then_episode():
    first_round = ["Selters", "Zzz", "Selters", "Zzz", "Zzz", "Selters", "Zzz", "Selters"]
    policy = QueuePolicy(first_round + ["Selters"] * 4)
    records = play(policy, prompts("soda", "tea"), answer_sets("soda", "tea"), n_episodes=4)
    assert [(r.prompt_id, r.episode) for r in records] == [
        (p, e) for p in ("soda", "tea") for e in range(4)
    ]
    assert [len(r.tries) for r in records] == [1, 2, 1, 2, 2, 1, 2, 1]
    assert all(r.points == 60 and len(r.states) == len(r.tries) for r in records)


def test_log_gets_one_line_per_round():
    lines = []
    policy = ScriptedPolicy({"soda": ["Zzz", "Selters"]})
    play(policy, prompts("soda"), answer_sets("soda"), log=lines.append)
    assert lines == ["round 1: 1 states", "round 2: 1 states"]


def test_records_round_trip(tmp_path):
    tries = [
        Try(
            "Cafe\u0301 \u2028 x",
            "Café",
            "miss",
            'Try 1: "Café" - no echo.',
            None,
            "none",
        ),
        Try("サイダー\n", "サイダー", "accept", "ok", "サイダー", "exact"),
    ]
    records = [
        EpisodeRecord("p1", 0, 60, tries, ["état\n\none", "two"]),
        EpisodeRecord("p2", 3, 0, [], []),
    ]
    path = tmp_path / "runs" / "x" / "val.jsonl"
    dump_records(records, path)
    assert load_records(path) == records
    dump_records(records[1:], path)
    assert load_records(path) == records[1:]
    assert [p.name for p in path.parent.iterdir()] == ["val.jsonl"]
