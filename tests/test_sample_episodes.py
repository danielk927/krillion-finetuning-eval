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


def test_sampling_resume_is_identical_and_skips_finished_shards(tmp_path, monkeypatch):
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

    def run(name, policy=ScriptedPolicy, model="m", adapter=None, temp=1.0, seed=17):
        monkeypatch.setitem(
            sample_episodes.__globals__, "MLXPolicy", lambda model, adapter, temp: policy()
        )
        out = tmp_path / name
        return sample_episodes(model, adapter, temp, prompts, answer_sets, 2, seed, 1, out)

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

    for changed in ({"model": "n"}, {"adapter": "a"}, {"temp": 0.5}, {"seed": 18}):
        with pytest.raises(ValueError, match=f"{next(iter(changed))}: "):
            run("partial", **changed)
    monkeypatch.setitem(sample_episodes.__globals__, "FUZZY_CUTOFF", 80)
    with pytest.raises(ValueError, match="fuzzy_cutoff: 95 -> 80"):
        run("partial")
