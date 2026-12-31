"""One table that compares models on the same prompts."""

import numpy as np

from krillion.metrics import paired_bootstrap, summarize
from krillion.records import EpisodeRecord

_HEADER = """| Model | Dive score (95% interval) | Against {reference} (95% interval) | Exact only | \
60+ points | Nothing accepted | Mean tries | Seconds per try |
|---|---|---|---|---|---|---|---|"""


def _dive_points(records: list[EpisodeRecord]) -> np.ndarray:
    """Points per prompt times 7, so that a mean is a dive score."""
    return 7 * np.array([r.points for r in records], dtype=float)


def leaderboard(
    runs: dict[str, list[EpisodeRecord]], seconds: dict[str, float], reference: str
) -> str:
    """Markdown table, best model first. Every run must hold the same prompts in the same order."""
    ids = [r.prompt_id for r in runs[reference]]
    base = _dive_points(runs[reference])
    rows = []
    for name, records in runs.items():
        if [r.prompt_id for r in records] != ids:
            raise ValueError(f"{name} was not played on the same prompts as {reference}")
        points = _dive_points(records)
        mean, lo, hi = paired_bootstrap(np.zeros_like(points), points)
        gain, gain_lo, gain_hi = paired_bootstrap(base, points)
        exact = np.array([r.tries[-1].how == "exact" for r in records])
        summary = summarize(records)
        cells = [
            name,
            f"{mean:.1f} ({lo:.1f} to {hi:.1f})",
            "" if name == reference else f"{gain:+.1f} ({gain_lo:+.1f} to {gain_hi:+.1f})",
            f"{(points * exact).mean():.1f}",
            f"{np.mean(points >= 7 * 60):.1%}",
            f"{summary['none_accepted_rate']:.1%}",
            f"{summary['mean_tries']:.2f}",
            f"{seconds[name]:.1f}" if name in seconds else "",
        ]
        rows.append((mean, "| " + " | ".join(cells) + " |"))
    rows.sort(key=lambda row: -row[0])
    return "\n".join([_HEADER.format(reference=reference), *(line for _, line in rows)])
