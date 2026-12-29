"""Validation metrics and paired bootstrap used for every stage decision."""

from collections import defaultdict

import numpy as np

from krillion.game import TIER_POINTS
from krillion.records import EpisodeRecord

_POINTS_TO_TIER = {points: tier for tier, points in TIER_POINTS.items()}
_LOW_TIERS = {"plankton", "tooclever", "schooler"}


def _accepted(record: EpisodeRecord) -> bool:
    return bool(record.tries) and record.tries[-1].kind == "accept"


def _tier(record: EpisodeRecord) -> str:
    return _POINTS_TO_TIER[record.points] if _accepted(record) else "none"


def summarize(records: list[EpisodeRecord]) -> dict:
    if not records:
        raise ValueError("cannot summarize an empty record list")
    n = len(records)
    total_points = sum(r.points for r in records)
    mean_points = total_points / n

    tier_counts = dict.fromkeys([*TIER_POINTS, "none"], 0)
    for r in records:
        tier_counts[_tier(r)] += 1

    accepted = [r for r in records if _accepted(r)]
    fuzzy_points = sum(r.points for r in accepted if r.tries[-1].how == "fuzzy")
    variant = sum(1 for r in accepted if r.tries[-1].how == "variant")
    indirect = sum(1 for r in accepted if r.tries[-1].how in ("fuzzy", "variant"))

    return {
        "n_records": n,
        "dive_score": 7 * mean_points,
        "mean_points": mean_points,
        "score_at_1": sum(r.points for r in records if r.tries[0].kind == "accept") / n,
        "tier_dist": {k: c / n for k, c in tier_counts.items()},
        "none_accepted_rate": tier_counts["none"] / n,
        "mean_tries": sum(len(r.tries) for r in records) / n,
        "low_tier_rate": sum(tier_counts[t] for t in _LOW_TIERS) / n,
        "correction_point_share": fuzzy_points / total_points if total_points else 0.0,
        "variant_accept_share": variant / len(accepted) if accepted else 0.0,
        "indirect_accept_share": indirect / len(accepted) if accepted else 0.0,
    }


def per_prompt_points(records: list[EpisodeRecord]) -> dict[str, float]:
    by_prompt: dict[str, list[int]] = defaultdict(list)
    for r in records:
        by_prompt[r.prompt_id].append(r.points)
    return {pid: sum(p) / len(p) for pid, p in by_prompt.items()}


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of b - a with a 95% percentile interval, resampling prompts."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("a and b must be 1-D arrays of equal length")
    if a.size == 0:
        raise ValueError("a and b must be non-empty")
    diff = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n, diff.size))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)
