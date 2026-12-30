import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"


def test_grpo_resume_refuses_another_init_but_not_another_limit(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(SCRIPTS)
    import grpo_train

    limits = []
    monkeypatch.setattr(grpo_train, "ROOT", tmp_path)
    monkeypatch.setattr(grpo_train, "load", lambda init: (None, None))
    monkeypatch.setattr(grpo_train, "load_split", lambda name: None)
    monkeypatch.setattr(grpo_train, "train", lambda *args: limits.append(args[-1]))

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["grpo_train.py", "--seed", "0", *args])
        grpo_train.main()

    run("--init", "a", "--max-steps", "5")
    run("--init", "a", "--max-steps", "9", "--resume")
    with pytest.raises(ValueError, match="init: 'a' -> 'b'"):
        run("--init", "b", "--resume")
    assert limits == [5, 9]


def test_grpo_resume_compares_the_init_directory_not_how_it_was_typed(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(SCRIPTS)
    import grpo_train

    monkeypatch.setattr(grpo_train, "ROOT", tmp_path)
    monkeypatch.setattr(grpo_train, "load", lambda init: (None, None))
    monkeypatch.setattr(grpo_train, "load_split", lambda name: None)
    monkeypatch.setattr(grpo_train, "train", lambda *args: None)
    for parent in ("x", "y"):
        (tmp_path / parent / "fused").mkdir(parents=True)

    def run(cwd, init, *args):
        monkeypatch.chdir(tmp_path / cwd)
        monkeypatch.setattr(sys, "argv", ["grpo_train.py", "--seed", "0", "--init", init, *args])
        grpo_train.main()

    run("x", "fused")
    run("y", str(tmp_path / "x" / "fused"), "--resume")
    with pytest.raises(ValueError, match="init: "):
        run("y", "fused", "--resume")


def test_finished_rft_round_is_not_returned_for_other_settings(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(SCRIPTS)
    import rft_round

    old = tmp_path / "rft_s0_r1"
    old.mkdir()
    (old / "summary.json").write_text('{"round": 1}')
    assert rft_round.run_round("m", 1, 0, tmp_path) == {"round": 1}  # finished without a record

    def interrupted(*args):
        raise InterruptedError

    monkeypatch.setattr(rft_round, "make_training_data", interrupted)
    with pytest.raises(InterruptedError):
        rft_round.run_round("m", 1, 1, tmp_path)
    (tmp_path / "rft_s1_r1" / "summary.json").write_text(json.dumps({"round": 1}))
    assert rft_round.run_round("m", 1, 1, tmp_path) == {"round": 1}
    with pytest.raises(ValueError, match="model: 'm' -> 'n'"):
        rft_round.run_round("n", 1, 1, tmp_path)
    monkeypatch.setattr(rft_round, "FUZZY_CUTOFF", 80)
    with pytest.raises(ValueError, match="fuzzy_cutoff: 95 -> 80"):
        rft_round.run_round("m", 1, 1, tmp_path)
    # A later round trains on the samples of the earlier ones, so it refuses them too.
    with pytest.raises(ValueError, match="rft_s1_r1.*fuzzy_cutoff: 95 -> 80"):
        rft_round.run_round("m", 2, 1, tmp_path)


def test_later_rft_round_leaves_no_record_for_a_missing_earlier_round(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(SCRIPTS)
    import rft_round

    def missing(*args):
        raise FileNotFoundError

    monkeypatch.setattr(rft_round, "make_training_data", missing)
    with pytest.raises(FileNotFoundError):
        rft_round.run_round("m", 2, 0, tmp_path)
    assert not (tmp_path / "rft_s0_r1").exists()
