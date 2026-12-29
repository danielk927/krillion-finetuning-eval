import runpy
from pathlib import Path

import mlx.core as mx
import pandas as pd
import pytest

from krillion.game import AnswerSet
from krillion.records import load_records

sample_episodes = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "sample_episodes.py"))[
    "sample_episodes"
]


def test_sampling_resume_is_identical_and_skips_finished_shards(tmp_path):
    ids = [f"p{i}" for i in range(33)]
    prompts = pd.DataFrame({"prompt_id": ids, "text": ids})
    answers = AnswerSet.from_rows([("Green", "rare"), ("Blue", "deepcut")])
    answer_sets = dict.fromkeys(ids, answers)
    call_sizes = []

    class ScriptedPolicy:
        def __init__(self, fail=False):
            self.fail = fail

        def answer(self, states):
            call_sizes.append(len(states))
            if self.fail and len(states) == 2:
                raise InterruptedError
            choices = mx.random.randint(0, 2, shape=(len(states),)).tolist()
            return [["Green", "Blue"][i] for i in choices]

    def run(name, policy=ScriptedPolicy):
        return sample_episodes(policy, prompts, answer_sets, 2, 17, 1, tmp_path / name)

    expected = run("full")
    assert call_sizes == [64, 2]
    call_sizes.clear()
    with pytest.raises(InterruptedError):
        run("partial", lambda: ScriptedPolicy(fail=True))
    out = tmp_path / "partial"
    (first,) = out.glob("*.jsonl")
    assert load_records(first) == expected[:64]
    (out / "chunk-00001.jsonl.tmp").write_text("partial data")

    call_sizes.clear()
    assert run("partial") == expected
    assert call_sizes == [2]
    assert run("partial", lambda: pytest.fail("loaded a policy for finished shards")) == expected
    assert call_sizes == [2]
