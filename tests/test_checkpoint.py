import mlx.core as mx
import numpy as np
import pytest
from mlx import nn, optimizers

from krillion.checkpoint import (
    check_settings,
    load_checkpoint,
    restore_mlx_rng,
    save_checkpoint,
)


def test_checkpoint_round_trip_and_interrupted_write(tmp_path, monkeypatch):
    numpy_rng = np.random.Generator(np.random.MT19937(42))
    rng = {"mlx": mx.random.state[0], "numpy": numpy_rng.bit_generator.state}
    adapter = {"layers.0.weight": mx.array([1.25, 2.5], dtype=mx.bfloat16)}
    opt = {"layers": [{"weight": {"v": mx.array([3.0, 4.0])}}, {}], "step": mx.array(7)}
    save_checkpoint(tmp_path, 7, adapter, opt, rng)

    def interrupted(file, *args, **kwargs):
        with open(file, "wb") as f:
            f.write(b"partial checkpoint")
        raise OSError("interrupted")

    monkeypatch.setattr(mx, "save_safetensors", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        save_checkpoint(tmp_path, 8, {}, {}, {})

    step, restored, state, rng_state = load_checkpoint(tmp_path)
    assert step == 7
    weight = restored["layers.0.weight"]
    assert weight.dtype == mx.bfloat16
    assert mx.array_equal(weight, adapter["layers.0.weight"])
    assert state["step"].item() == 7
    assert mx.array_equal(state["layers"][0]["weight"]["v"], opt["layers"][0]["weight"]["v"])
    assert state["layers"][1] == {}
    assert mx.array_equal(rng_state["mlx"], rng["mlx"])
    restored_numpy = np.random.Generator(np.random.MT19937())
    restored_numpy.bit_generator.state = rng_state["numpy"]
    np.testing.assert_array_equal(restored_numpy.random(10), numpy_rng.random(10))


def test_check_settings_records_a_new_run_and_refuses_other_settings(tmp_path):
    out = tmp_path / "run"
    check_settings(out, {"init": "a", "seed": 0, "adapter": None})
    (out / "log.jsonl").write_text("")
    check_settings(out, {"init": "a", "seed": 0, "adapter": None})
    with pytest.raises(ValueError, match=r"adapter: None -> 'x', init: 'a' -> 'b'$"):
        check_settings(out, {"init": "b", "seed": 0, "adapter": "x"})


def test_check_settings_accepts_a_run_without_a_record_and_adds_none(tmp_path, capsys):
    (tmp_path / "summary.json").write_text("{}")
    check_settings(tmp_path, {"init": "a"})
    assert "not checked" in capsys.readouterr().out
    assert [p.name for p in tmp_path.iterdir()] == ["summary.json"]


def test_resumed_parameters_equal_uninterrupted_parameters(tmp_path):
    def run(start, stop):
        mx.random.seed(13)
        rng = np.random.default_rng(42)
        model = nn.Linear(2, 1)
        optimizer = optimizers.Adam(0.01)
        if start:
            step, adapter, optimizer.state, state = load_checkpoint(tmp_path)
            assert step == start
            model.update(adapter)
            restore_mlx_rng(state["mlx"])
            rng.bit_generator.state = state["numpy"]

        grad = nn.value_and_grad(model, lambda model, x, y: ((model(x) - y) ** 2).mean())
        for step in range(start + 1, stop + 1):
            _, grads = grad(model, mx.random.uniform(shape=(2,)), rng.random())
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)
        if stop == 3:
            state = {"mlx": mx.random.state[0], "numpy": rng.bit_generator.state}
            save_checkpoint(tmp_path, stop, model.trainable_parameters(), optimizer.state, state)
        return model.parameters()

    expected = run(0, 6)
    run(0, 3)
    resumed = run(3, 6)
    assert all(mx.array_equal(expected[k], resumed[k]) for k in expected)
