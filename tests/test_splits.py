import json

import pandas as pd
import pyarrow.parquet as pq
import pytest

from krillion import splits


def build(tmp_path, prompts, answers):
    """prompts: (date, text, answers); answers are lists of strings, tier is always rare."""
    p_rows, a_rows = [], []
    counts: dict[str, int] = {}
    for date, text, ans in prompts:
        counts[date] = counts.get(date, 0) + 1
        pid = f"{date}_p{counts[date]}"
        p_rows.append((pid, date, int(date[-2:]), counts[date], text, len(ans), "kag"))
        a_rows += [(pid, a, "rare", 60) for a in ans]
    data = tmp_path / "data"
    data.mkdir()
    cols = ["prompt_id", "date", "dive", "position", "text", "n_answers", "source"]
    pd.DataFrame(p_rows, columns=cols).to_parquet(data / "prompts.parquet")
    pd.DataFrame(a_rows, columns=["prompt_id", "answer", "tier", "points"]).to_parquet(
        data / "answers.parquet"
    )
    return data, tmp_path / "results"


def words(prefix, n):
    return [f"{prefix}word{chr(97 + i)}" for i in range(n)]


def run(tmp_path, prompts):
    data, results = build(tmp_path, prompts, None)
    summary = splits.make_splits(data, results)
    return data, results, summary, json.loads((data / "splits.json").read_text())


def test_date_boundaries(tmp_path):
    dates = ["2026-11-15", "2026-11-16", "2026-11-30", "2026-12-01", "2026-12-25", "2026-12-26"]
    texts = [
        "red fish",
        "volcano names",
        "pizza toppings",
        "moon craters",
        "tax forms",
        "bird calls",
    ]
    prompts = [(d, texts[i], words(f"q{i}", 3)) for i, d in enumerate(dates)]
    _, _, _, s = run(tmp_path, prompts)
    assert s["train"] == ["2026-11-15_p1"]
    assert s["val"] == ["2026-11-16_p1", "2026-11-30_p1"]
    assert s["test"] == ["2026-12-01_p1", "2026-12-25_p1"]
    assert s["live"] == ["2026-12-26_p1"]


def test_wording_duplicate_of_test_dropped(tmp_path):
    prompts = [
        ("2026-10-01", "Things you find at a crowded beach", words("a", 3)),
        ("2026-12-02", "things you find at a crowded beach", words("b", 3)),
        ("2026-10-02", "Famous volcano names", words("c", 3)),
    ]
    _, _, summary, s = run(tmp_path, prompts)
    assert s["train"] == ["2026-10-02_p1"]
    assert s["test"] == ["2026-12-02_p1"]
    assert s["dropped_leakage"][0]["prompt_id"] == "2026-10-01_p1"
    assert s["dropped_leakage"][0]["matched"] == "2026-12-02_p1"
    assert s["dropped_leakage"][0]["reason"] == "wording"
    assert summary["dropped_by_reason"] == {"wording": 1, "jaccard": 0}


def test_jaccard_threshold(tmp_path):
    val = words("v", 10)
    prompts = [
        ("2026-11-20", "alpha gamma", val),
        ("2026-10-01", "zebra stripes", val[:6]),  # 6 / 10 = 0.6
        ("2026-10-02", "quartz mineral", val[:4]),  # 4 / 10 = 0.4, kept
        ("2026-10-03", "piano keys", val[:5] + words("z", 5)),  # 5 / 15, kept
    ]
    _, _, summary, s = run(tmp_path, prompts)
    assert [d["prompt_id"] for d in s["dropped_leakage"]] == ["2026-10-01_p1"]
    assert s["dropped_leakage"][0]["reason"] == "jaccard"
    assert s["dropped_leakage"][0]["score"] == pytest.approx(0.6)
    assert s["train"] == ["2026-10-02_p1", "2026-10-03_p1"]
    assert summary["dropped_by_reason"] == {"wording": 0, "jaccard": 1}


def test_jaccard_exactly_half_is_dropped_and_size_prune_is_exact(tmp_path):
    base = words("v", 4)
    prompts = [
        ("2026-12-05", "alpha gamma", base),
        ("2026-10-01", "zebra stripes", base[:2]),  # 2/4 = 0.5, size ratio 0.5: dropped
        ("2026-10-02", "piano keys", base[:1] + words("x", 0)),  # ratio 0.25: kept
    ]
    _, _, _, s = run(tmp_path, prompts)
    assert [d["prompt_id"] for d in s["dropped_leakage"]] == ["2026-10-01_p1"]


def test_val_and_test_never_dropped(tmp_path):
    shared = words("s", 5)
    prompts = [
        ("2026-11-20", "same text here", shared),
        ("2026-12-10", "same text here", shared),
    ]
    _, _, _, s = run(tmp_path, prompts)
    assert s["val"] == ["2026-11-20_p1"]
    assert s["test"] == ["2026-12-10_p1"]
    assert s["dropped_leakage"] == []


def test_empty_prompts_excluded(tmp_path):
    prompts = [
        ("2026-10-01", "has answers", words("a", 2)),
        ("2026-10-02", "no answers at all", []),
    ]
    _, _, summary, s = run(tmp_path, prompts)
    assert s["excluded_empty"] == ["2026-10-02_p1"]
    assert s["train"] == ["2026-10-01_p1"]
    assert summary["excluded_empty"] == 1


def test_summary_has_counts_only(tmp_path):
    prompts = [
        ("2026-10-01", "secret prompt text", words("a", 2)),
        ("2026-11-20", "another prompt", words("b", 2)),
    ]
    _, results, summary, _ = run(tmp_path, prompts)
    text = (results / "splits_summary.json").read_text()
    assert json.loads(text) == summary
    assert "secret" not in text and "worda" not in text
    assert summary["prompts"] == {"train": 1, "val": 1, "test": 0, "live": 0}
    assert summary["dives"]["train"] == 1


@pytest.mark.parametrize("name", ["test", "live"])
def test_sealed_splits_raise_before_touching_files(tmp_path, name):
    with pytest.raises(PermissionError):
        splits.load_split(name, tmp_path / "missing")


@pytest.mark.parametrize("sealed", ["2026-12-01_p1", "2026-12-26_p1"])
def test_sealed_ids_listed_as_train_raise_before_reading_parquet(tmp_path, sealed):
    ids = {"train": ["2026-10-01_p1", sealed]}
    (tmp_path / "splits.json").write_text(json.dumps(ids))
    with pytest.raises(PermissionError, match=sealed):
        splits.load_split("train", tmp_path)


def test_load_split_returns_only_requested_answers(tmp_path, monkeypatch):
    prompts = [
        ("2026-10-01", "train question", ["Apple Pie", "Cake"]),
        ("2026-11-20", "val question", ["Dog", "Cat"]),
        ("2026-12-10", "test question", ["Secret", "Hidden"]),
    ]
    data, _, _, _ = run(tmp_path, prompts)
    seen = []
    real = pq.read_table

    def spy(*args, **kwargs):
        seen.append(kwargs.get("filters"))
        return real(*args, **kwargs)

    monkeypatch.setattr(splits.pq, "read_table", spy)
    frame, sets = splits.load_split("val", data)
    assert list(frame["prompt_id"]) == ["2026-11-20_p1"]
    assert list(sets) == ["2026-11-20_p1"]
    assert sets["2026-11-20_p1"].match("dog").kind == "accept"
    assert seen[-1] == [("prompt_id", "in", ["2026-11-20_p1"])]
    frame, sets = splits.load_split("train", data)
    assert list(sets) == ["2026-10-01_p1"]


def test_test_split_loads_only_when_unsealed(tmp_path):
    prompts = [
        ("2026-11-20", "val question", ["Dog", "Cat"]),
        ("2026-12-10", "test question", ["Secret", "Hidden"]),
        ("2026-12-26", "live question", ["Later", "Soon"]),
    ]
    data, _, _, _ = run(tmp_path, prompts)
    with pytest.raises(PermissionError):
        splits.load_split("test", data)
    with pytest.raises(PermissionError):
        splits.load_split("live", data, unseal=True)
    frame, sets = splits.load_split("test", data, unseal=True)
    assert list(frame["prompt_id"]) == list(sets) == ["2026-12-10_p1"]
