"""Date splits with a leakage filter, and the sealed loader.

Only `load_split` hands out prompts. It always refuses live, and refuses test unless the caller
unseals it, which only `--split test` in `scripts/evaluate.py` and `scripts/benchmark.py` does.
`make_splits` is the one place that reads test prompts and answers, to filter train leakage.
"""

import json
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

import pandas as pd
import pyarrow.parquet as pq
from rapidfuzz import fuzz, process

from krillion.game import AnswerSet
from krillion.text import normalize

ROOT = Path(__file__).resolve().parents[2]
TRAIN_END = "2026-11-15"
VAL_END = "2026-11-30"
TEST_END = "2026-12-25"
WORDING_CUTOFF = 85
JACCARD_CUTOFF = 0.5


def split_of(date: str) -> str:
    if date <= TRAIN_END:
        return "train"
    if date <= VAL_END:
        return "val"
    if date <= TEST_END:
        return "test"
    return "live"


def _answer_keys(answers: pd.DataFrame) -> dict[str, set[str]]:
    """Non-empty normalized answer keys per prompt id."""
    cache: dict[str, str] = {}
    keys: dict[str, set[str]] = {}
    for pid, answer in zip(answers["prompt_id"], answers["answer"], strict=True):
        key = cache.get(answer)
        if key is None:
            key = cache[answer] = normalize(answer)
        if key:
            keys.setdefault(pid, set()).add(key)
    return keys


def _wording_match(train: pd.DataFrame, other: pd.DataFrame) -> dict[str, tuple[str, float]]:
    """Best (prompt id, score) at or above the cutoff for each train prompt."""
    if train.empty or other.empty:
        return {}
    a = [normalize(t) for t in train["text"]]
    b = [normalize(t) for t in other["text"]]
    scores = process.cdist(
        a, b, scorer=fuzz.token_set_ratio, score_cutoff=WORDING_CUTOFF, workers=-1
    )
    out = {}
    for i, pid in enumerate(train["prompt_id"]):
        j = int(scores[i].argmax())
        if scores[i][j] >= WORDING_CUTOFF:
            out[pid] = (other["prompt_id"].iloc[j], float(scores[i][j]))
    return out


def _jaccard_match(
    train_ids: Iterable[str], other_ids: list[str], keys: dict[str, set[str]]
) -> dict[str, tuple[str, float]]:
    """Best (prompt id, Jaccard) at or above the cutoff for each train prompt.

    A pair is skipped when min/max of the set sizes is below the cutoff, since the Jaccard
    can never reach it then.
    """
    train_ids = list(train_ids)
    out = {}
    start = time.time()
    for n, pid in enumerate(train_ids, 1):
        a = keys[pid]
        best: tuple[str, float] | None = None
        for oid in other_ids:
            b = keys[oid]
            small, large = sorted((len(a), len(b)))
            if small / large < JACCARD_CUTOFF:
                continue
            inter = len(a & b)
            score = inter / (len(a) + len(b) - inter)
            if score >= JACCARD_CUTOFF and (best is None or score > best[1]):
                best = (oid, score)
        if best:
            out[pid] = best
        if n % 100 == 0 or n == len(train_ids):
            print(f"jaccard: {n}/{len(train_ids)} train prompts ({time.time() - start:.0f}s)")
    return out


def make_splits(data_dir: Path | None = None, results_dir: Path | None = None) -> dict:
    """Write splits.json under data_dir and splits_summary.json under results_dir."""
    data_dir = data_dir or ROOT / "data"
    results_dir = results_dir or ROOT / "results"
    prompts = pd.read_parquet(data_dir / "prompts.parquet")
    answers = pd.read_parquet(data_dir / "answers.parquet", columns=["prompt_id", "answer"])
    keys = _answer_keys(answers)
    del answers

    empty = ~prompts["prompt_id"].isin(keys)
    excluded_empty = sorted(prompts.loc[empty, "prompt_id"])
    prompts = prompts[~empty].copy()
    prompts["split"] = prompts["date"].map(split_of)
    by_split = {s: prompts[prompts["split"] == s] for s in ("train", "val", "test", "live")}

    train = by_split["train"]
    others = pd.concat([by_split["val"], by_split["test"]])
    print(f"wording: {len(train)} train vs {len(others)} val/test prompts")
    wording = _wording_match(train, others)
    rest = [p for p in train["prompt_id"] if p not in wording]
    jaccard = _jaccard_match(rest, list(others["prompt_id"]), keys)

    dropped = [
        {"prompt_id": pid, "matched": m, "reason": "wording", "score": s}
        for pid, (m, s) in wording.items()
    ] + [
        {"prompt_id": pid, "matched": m, "reason": "jaccard", "score": s}
        for pid, (m, s) in jaccard.items()
    ]
    dropped.sort(key=lambda d: d["prompt_id"])
    dropped_ids = {d["prompt_id"] for d in dropped}

    ids = {s: list(df["prompt_id"]) for s, df in by_split.items()}
    ids["train"] = [p for p in ids["train"] if p not in dropped_ids]
    splits = {**ids, "dropped_leakage": dropped, "excluded_empty": excluded_empty}
    summary = {
        "prompts": {s: len(ids[s]) for s in ids},
        "dives": {
            s: int(by_split[s].loc[by_split[s]["prompt_id"].isin(ids[s]), "dive"].nunique())
            for s in ids
        },
        "dropped_by_reason": {
            r: sum(d["reason"] == r for d in dropped) for r in ("wording", "jaccard")
        },
        "excluded_empty": len(excluded_empty),
    }
    data_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "splits.json").write_text(json.dumps(splits, indent=1) + "\n")
    (results_dir / "splits_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def load_split(
    name: Literal["train", "val", "test"], data_dir: Path | None = None, unseal: bool = False
) -> tuple[pd.DataFrame, dict[str, AnswerSet]]:
    """Prompts and answer sets of one split. Live is refused, and so is test unless unsealed.

    A prompt id that splits.json lists under the wrong split is refused too.
    """
    if name not in ("train", "val") and not (name == "test" and unseal):
        raise PermissionError(f"split {name!r} is sealed")
    data_dir = data_dir or ROOT / "data"
    ids = json.loads((data_dir / "splits.json").read_text())[name]
    wrong = [pid for pid in ids if split_of(pid.split("_")[0]) != name]
    if wrong:
        raise PermissionError(f"splits.json lists other prompts under {name!r}: {wrong[:5]}")
    prompts = pd.read_parquet(data_dir / "prompts.parquet", filters=[("prompt_id", "in", ids)])
    prompts = prompts.set_index("prompt_id").loc[ids].reset_index()
    table = pq.read_table(
        data_dir / "answers.parquet",
        columns=["prompt_id", "answer", "tier"],
        filters=[("prompt_id", "in", ids)],
    )
    rows: dict[str, list[tuple[str, str]]] = {pid: [] for pid in ids}
    cols = table.to_pydict()
    for pid, answer, tier in zip(cols["prompt_id"], cols["answer"], cols["tier"], strict=True):
        rows[pid].append((answer, tier))
    return prompts, {pid: AnswerSet.from_rows(r) for pid, r in rows.items()}
