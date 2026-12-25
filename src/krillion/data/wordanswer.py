"""Parsers for the cached wordanswer.today Krillion pages (no network access)."""

import gzip
import re
from pathlib import Path

from bs4 import BeautifulSoup

from krillion.game import TIER_POINTS

_COUNT = re.compile(r"([\d,]+)")
_STATED_TOTAL = re.compile(r"([\d,]+) accepted answers? across \d+ rarity tiers?")


def _int(text: str) -> int:
    return int(text.replace(",", ""))


def dive_number(html: str) -> int:
    """The dive number the page states; every mention must agree."""
    found = {int(n) for n in re.findall(r"Dive #(\d+)", html)}
    if len(found) != 1:
        raise ValueError(f"expected one dive number, found {sorted(found)}")
    return found.pop()


def prompt_paths(date: str, html: str) -> list[str]:
    paths = re.findall(rf'href="(/krillion-answers/{date}/[^"#?]+)"', html)
    return list(dict.fromkeys(paths))  # dedupe, keep order


def parse_prompt(html: str) -> tuple[dict, list[dict]]:
    """Parse one prompt page into metadata and answer rows.

    A tier list is cut off when the page marks it `data-truncated`, or when the count the page
    states for it (or the page's stated total) differs from the answers actually listed.
    """
    soup = BeautifulSoup(html, "lxml")
    card = soup.find(attrs={"data-krillion-prompt-id": True})
    title = soup.find("h1").get_text(" ", strip=True)
    meta = {
        "prompt": title,
        "site_prompt_id": card.get("data-krillion-prompt-id") if card else None,
    }
    rows = []
    complete = True
    for det in soup.find_all("details", attrs={"data-tier": True}):
        tier = det["data-tier"]
        lis = det.find_all("li", attrs={"data-answer": True})
        count = det.find(attrs={"data-answer-count": True})
        stated = det.get("data-total-count") or (
            _COUNT.match(count.get_text(" ", strip=True)).group(1) if count else None
        )
        meta[f"n_{tier}_shown"] = len(lis)
        meta[f"n_{tier}_total"] = _int(stated) if stated else len(lis)
        meta[f"{tier}_truncated"] = det.get("data-truncated") == "true"
        complete &= not meta[f"{tier}_truncated"] and meta[f"n_{tier}_total"] == len(lis)
        for li in lis:
            txt = li.find(attrs={"data-answer-text": True})
            rows.append(
                {
                    "tier": tier,
                    "points": int(li.get("data-score") or TIER_POINTS[tier]),
                    "answer": (txt or li).get_text(" ", strip=True),
                }
            )
    total = _STATED_TOTAL.search(soup.get_text(" ", strip=True))
    meta["stated_total"] = _int(total.group(1)) if total else None
    meta["complete"] = complete and meta["stated_total"] in (None, len(rows))
    return meta, rows


def _read(path: Path) -> str:
    return gzip.decompress(path.read_bytes()).decode("utf-8")


def load(raw_dir: Path) -> list[dict]:
    """Read every cached dive (`krillion-answers__<date>.html.gz`) and its prompt pages."""
    raw_dir = Path(raw_dir)
    records = []
    for dive_file in sorted(raw_dir.glob("krillion-answers__????-??-??.html.gz")):
        date = dive_file.name.removeprefix("krillion-answers__").removesuffix(".html.gz")
        html = _read(dive_file)
        dive = dive_number(html)
        for position, path in enumerate(prompt_paths(date, html), start=1):
            page = raw_dir / (path.strip("/").replace("/", "__") + ".html.gz")
            meta, rows = parse_prompt(_read(page))
            records.append(
                {
                    "date": date,
                    "dive": dive,
                    "position": position,
                    "text": meta["prompt"],
                    "rows": [(r["answer"], r["tier"]) for r in rows],
                    "complete": meta["complete"],
                }
            )
    return records
