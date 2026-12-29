"""Assemble the prompt and answer tables, validate them and cross-check the two sources."""

import json
import shutil
from collections import Counter
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

from krillion.data import kag, wordanswer
from krillion.game import TIER_POINTS
from krillion.splits import split_of
from krillion.text import normalize

KAG_START = "2026-10-10"
TEXT_MATCH_CUTOFF = 90
N_EXAMPLES = 10
PROMPT_COLUMNS = ["prompt_id", "date", "dive", "position", "text", "n_answers", "source"]
ANSWER_COLUMNS = ["prompt_id", "answer", "tier", "points"]
PROMPT_ID = r"\d{4}-\d{2}-\d{2}_p[1-9]\d*"


def frames(records: list[dict], source: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Turn prompt records into the `prompts` and `answers` tables (every listed row kept)."""
    prompts, answers = [], []
    for r in sorted(records, key=lambda r: (r["date"], r["position"])):
        pid = f"{r['date']}_p{r['position']}"
        prompts.append(
            (pid, r["date"], r["dive"], r["position"], r["text"], len(r["rows"]), source)
        )
        answers += [(pid, answer, tier, TIER_POINTS[tier]) for answer, tier in r["rows"]]
    return (
        pd.DataFrame(prompts, columns=PROMPT_COLUMNS),
        pd.DataFrame(answers, columns=ANSWER_COLUMNS),
    )


def check_dives(records: list[dict]) -> None:
    """One dive number per date across both sources, strictly increasing with the date."""
    by_date: dict[str, set[int]] = {}
    for r in records:
        by_date.setdefault(r["date"], set()).add(r["dive"])
    split = {date: sorted(dives) for date, dives in by_date.items() if len(dives) > 1}
    if split:
        raise ValueError(f"dates with more than one dive number: {split}")
    seq = [(date, dives.pop()) for date, dives in sorted(by_date.items())]
    bad = [(a, b) for a, b in pairwise(seq) if b[1] <= a[1]]
    if bad:
        raise ValueError(f"dive numbers do not increase with the date: {bad[:5]}")


def check_prompt_ids(prompts: pd.DataFrame) -> None:
    ids = prompts["prompt_id"]
    if not ids.is_unique:
        raise ValueError(f"duplicate prompt_id values: {ids[ids.duplicated()].tolist()[:5]}")
    if not ids.str.fullmatch(PROMPT_ID).all():
        raise ValueError(f"malformed prompt_id values: {ids[~ids.str.fullmatch(PROMPT_ID)]}")


def assemble(kag_records: list[dict], wa_records: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """KAG for every date it has; complete wordanswer prompts only before KAG_START."""
    check_dives(kag_records + wa_records)
    early = [r for r in wa_records if r["date"] < KAG_START and r["complete"]]
    wa_prompts, wa_answers = frames(early, "wordanswer")
    kag_prompts, kag_answers = frames(kag_records, "kag")
    prompts = pd.concat([wa_prompts, kag_prompts], ignore_index=True)
    check_prompt_ids(prompts)
    prompts = prompts.sort_values(["date", "position"], ignore_index=True)
    answers = pd.concat([wa_answers, kag_answers], ignore_index=True)
    rank = answers["prompt_id"].map({pid: i for i, pid in enumerate(prompts["prompt_id"])})
    answers = answers.iloc[rank.argsort(kind="stable")].reset_index(drop=True)
    return prompts, answers


def _match_prompts(kag_prompts: pd.DataFrame, wa_prompts: pd.DataFrame):
    """Pair prompts on the same date by normalized-text similarity, best pairs first."""
    pairs = []
    for date, wa_day in wa_prompts.groupby("date"):
        kag_day = kag_prompts[kag_prompts["date"] == date]
        candidates = sorted(
            (
                (
                    fuzz.token_set_ratio(normalize(w.text), normalize(k.text)),
                    w.position == k.position,
                    w,
                    k,
                )
                for w in wa_day.itertuples()
                for k in kag_day.itertuples()
            ),
            key=lambda c: (c[0], c[1]),
            reverse=True,
        )
        used_wa, used_kag = set(), set()
        for score, _, w, k in candidates:
            if score < TEXT_MATCH_CUTOFF:
                break
            if w.prompt_id not in used_wa and k.prompt_id not in used_kag:
                pairs.append((w, k, score))
                used_wa.add(w.prompt_id)
                used_kag.add(k.prompt_id)
    matched_wa = {w.prompt_id for w, _, _ in pairs}
    matched_kag = {k.prompt_id for _, k, _ in pairs}

    def unmatched(prompts, matched):
        rows = prompts[~prompts["prompt_id"].isin(matched)]
        return [{"prompt_id": p.prompt_id, "text": p.text} for p in rows.itertuples()]

    return pairs, unmatched(wa_prompts, matched_wa), unmatched(kag_prompts, matched_kag)


def crosscheck(
    kag_answers: pd.DataFrame,
    wa_answers: pd.DataFrame,
    kag_prompts: pd.DataFrame,
    wa_prompts: pd.DataFrame,
) -> dict:
    """Check every answer wordanswer lists against KAG, by normalized key and exact tier."""
    dates = sorted(set(kag_prompts["date"]) & set(wa_prompts["date"]))
    kag_prompts = kag_prompts[kag_prompts["date"].isin(dates)]
    wa_prompts = wa_prompts[wa_prompts["date"].isin(dates)]
    pairs, unmatched_wa, unmatched_kag = _match_prompts(kag_prompts, wa_prompts)

    kag_ids = {k.prompt_id for _, k, _ in pairs}
    kag_index: dict[str, dict[str, set[str]]] = {}
    sub = kag_answers[kag_answers["prompt_id"].isin(kag_ids)]
    for pid, answer, tier in zip(sub["prompt_id"], sub["answer"], sub["tier"]):
        kag_index.setdefault(pid, {}).setdefault(normalize(answer), set()).add(tier)
    wa_ids = {w.prompt_id for w, _, _ in pairs}
    wa_rows: dict[str, dict[tuple[str, str], str]] = {}
    sub = wa_answers[wa_answers["prompt_id"].isin(wa_ids)]
    for pid, answer, tier in zip(sub["prompt_id"], sub["answer"], sub["tier"]):
        wa_rows.setdefault(pid, {}).setdefault((normalize(answer), tier), answer)

    compared = agreeing = 0
    missing, disagree, text_mismatch, per_prompt = [], [], [], []
    tier_pairs: Counter[str] = Counter()
    by_date: dict[str, list[int]] = {}  # date -> [compared, agreeing]
    by_split: dict[str, list[int]] = {}  # split -> [compared, agreeing, missing, disagreements]
    position_mismatches = 0
    for w, k, score in pairs:
        position_mismatches += w.position != k.position
        if normalize(w.text) != normalize(k.text):
            text_mismatch.append(
                {
                    "wordanswer_prompt_id": w.prompt_id,
                    "kag_prompt_id": k.prompt_id,
                    "wordanswer_text": w.text,
                    "kag_text": k.text,
                    "similarity": float(score),
                }
            )
        index = kag_index.get(k.prompt_id, {})
        n_missing = n_disagree = 0
        day = by_date.setdefault(k.date, [0, 0])
        split = by_split.setdefault(split_of(k.date), [0, 0, 0, 0])
        for (key, tier), answer in wa_rows.get(w.prompt_id, {}).items():
            compared += 1
            day[0] += 1
            split[0] += 1
            ref = {"prompt_id": k.prompt_id, "answer": answer, "wordanswer_tier": tier}
            if key not in index:
                n_missing += 1
                split[2] += 1
                missing.append(ref)
            elif tier not in index[key]:
                n_disagree += 1
                split[3] += 1
                kag_tiers = sorted(index[key])
                disagree.append({**ref, "kag_tiers": kag_tiers})
                tier_pairs[f"{tier} -> {'/'.join(kag_tiers)}"] += 1
            else:
                agreeing += 1
                day[1] += 1
                split[1] += 1
        if n_missing or n_disagree:
            per_prompt.append(
                {
                    "prompt_id": k.prompt_id,
                    "text": k.text,
                    "missing_from_kag": n_missing,
                    "tier_disagreements": n_disagree,
                }
            )
    per_prompt.sort(key=lambda p: p["missing_from_kag"] + p["tier_disagreements"], reverse=True)
    return {
        "overlap_dates": len(dates),
        "first_overlap_date": dates[0] if dates else None,
        "last_overlap_date": dates[-1] if dates else None,
        "kag_prompts": len(kag_prompts),
        "wordanswer_prompts": len(wa_prompts),
        "matched_prompts": len(pairs),
        "unmatched_wordanswer": unmatched_wa,
        "unmatched_kag": unmatched_kag,
        "position_mismatches": int(position_mismatches),
        "prompt_text_mismatches": len(text_mismatch),
        "answers_compared": compared,
        "answers_agreeing": agreeing,
        "answer_agreement": agreeing / compared if compared else None,
        "missing_from_kag": len(missing),
        "tier_disagreements": len(disagree),
        "tier_disagreement_pairs": dict(tier_pairs.most_common()),
        "agreement_by_date": {d: a / c for d, (c, a) in sorted(by_date.items()) if c},
        "agreement_by_split": {
            split: {
                "answers_compared": counts[0],
                "tier_disagreements": counts[3],
                "missing_from_kag": counts[2],
                "answer_agreement": counts[1] / counts[0] if counts[0] else 0.0,
            }
            for split, counts in sorted(by_split.items())
        },
        "worst_prompts": per_prompt[:N_EXAMPLES],
        "examples": {
            "missing_from_kag": missing[:N_EXAMPLES],
            "tier_disagreements": disagree[:N_EXAMPLES],
            "prompt_text_mismatches": text_mismatch[:N_EXAMPLES],
        },
    }


def copy_wordanswer(src: Path, dest: Path) -> int:
    """Copy cached wordanswer pages that are not in `dest` yet (no network)."""
    dest.mkdir(parents=True, exist_ok=True)
    copied = 0
    for page in sorted(Path(src).glob("krillion-answers__*.html.gz")):
        if not (dest / page.name).exists():
            shutil.copy2(page, dest / page.name)
            copied += 1
    return copied


def build(
    root: Path, wordanswer_src: Path, fetcher: kag.Getter, log: Callable[..., None] = print
) -> dict:
    """Write the dataset and public and full cross-check reports."""
    root = Path(root)
    wa_dir = root / "data" / "raw" / "wordanswer"
    copied = copy_wordanswer(wordanswer_src, wa_dir)
    wa_records = wordanswer.load(wa_dir)
    if not wa_records:
        raise FileNotFoundError(f"no cached wordanswer dives in {wa_dir} or {wordanswer_src}")
    n_complete = sum(r["complete"] for r in wa_records)
    log(
        f"wordanswer: copied {copied} new pages; {len(wa_records)} prompts, {n_complete} complete",
        flush=True,
    )
    kag_records = kag.crawl(fetcher, log=log)
    prompts, answers = assemble(kag_records, wa_records)
    (root / "data").mkdir(parents=True, exist_ok=True)
    prompts.to_parquet(root / "data" / "prompts.parquet", index=False)
    answers.to_parquet(root / "data" / "answers.parquet", index=False)

    kag_prompts, kag_answers = frames(kag_records, "kag")
    wa_prompts, wa_answers = frames(wa_records, "wordanswer")
    report = crosscheck(kag_answers, wa_answers, kag_prompts, wa_prompts)
    by_source = prompts["source"].value_counts()
    report["dataset"] = {
        "prompts": len(prompts),
        "kag_prompts": int(by_source.get("kag", 0)),
        "wordanswer_prompts": int(by_source.get("wordanswer", 0)),
        "answers": len(answers),
        "first_date": prompts["date"].min(),
        "last_date": prompts["date"].max(),
        "kag_unscored_answers_dropped": sum(r["unscored"] for r in kag_records),
        "kag_prompts_with_unscored": {
            f"{r['date']}_p{r['position']}": r["unscored"] for r in kag_records if r["unscored"]
        },
    }
    (root / "data" / "crosscheck_full.json").write_text(json.dumps(report, indent=2) + "\n")
    public_report = {key: value for key, value in report.items() if key != "examples"}
    for key in ("unmatched_wordanswer", "unmatched_kag", "worst_prompts"):
        public_report[key] = [
            {field: value for field, value in row.items() if field != "text"}
            for row in report[key]
        ]
    (root / "results").mkdir(parents=True, exist_ok=True)
    (root / "results" / "crosscheck.json").write_text(json.dumps(public_report, indent=2) + "\n")
    log(f"dataset: {json.dumps(report['dataset'])}", flush=True)
    log(
        f"crosscheck: {report['matched_prompts']} matched prompts, "
        f"{report['answers_compared']:,} answers compared, "
        f"agreement {report['answer_agreement']}, "
        f"{report['missing_from_kag']} missing from KAG, "
        f"{report['tier_disagreements']} tier disagreements",
        flush=True,
    )
    return report
