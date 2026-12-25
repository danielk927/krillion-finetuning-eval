"""Polite, cached crawler and parsers for krillionanswersguide.com (KAG)."""

import gzip
import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol
from urllib.parse import quote, unquote, urlsplit
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

from krillion.game import TIER_POINTS

HOST = "krillionanswersguide.com"
BASE = f"https://{HOST}"
USER_AGENT = "research-crawler/1.0 (low rate)"
DELAY_S = 1.0
ATTEMPTS = 5  # one try plus 4 retries
BACKOFF_S = 5.0
TIMEOUT_S = 30.0


class RefusedURL(ValueError):
    """The crawler will not request this URL."""


class FetchError(RuntimeError):
    """A URL kept failing after every retry."""


def check_url(url: str) -> None:
    """Refuse anything that is not an https page on KAG or that touches an `/api/` path."""
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname != HOST or parts.port is not None:
        raise RefusedURL(f"not a {HOST} https URL: {url}")
    if "/api/" in parts.path + "/" or parts.query or parts.fragment:
        raise RefusedURL(f"refusing URL: {url}")


def cache_path(cache_dir: Path, url: str) -> Path:
    """Map a URL to its gzip cache file, mirroring the URL path."""
    path = urlsplit(url).path
    rel = path.strip("/") or "index.html"
    if path.endswith("/") and path != "/":
        rel += "/index.html"
    if ".." in Path(rel).parts:
        raise RefusedURL(f"refusing path: {url}")
    return cache_dir / f"{rel}.gz"


def robots_allows(parser: RobotFileParser, url: str) -> bool:
    """Apply RFC 9309 precedence to the rules urllib.robotparser parsed.

    The longest matching rule wins and Allow wins a tie. `RobotFileParser.can_fetch` takes the
    first matching rule instead, so the "Allow: /" that opens KAG's robots.txt would override
    every Disallow after it.
    """
    entry = next((e for e in parser.entries if e.applies_to(USER_AGENT)), parser.default_entry)
    if entry is None:
        return True
    path = quote(unquote(urlsplit(url).path)) or "/"
    rules = [rule for rule in entry.rulelines if rule.applies_to(path)]
    if not rules:
        return True
    return max(rules, key=lambda rule: (len(rule.path), rule.allowance)).allowance


class Fetcher:
    """GET KAG URLs through a gzip cache, obeying robots.txt and a fixed delay."""

    def __init__(
        self,
        cache_dir: Path,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.cache_dir = Path(cache_dir)
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.sleep = sleep
        self.network_requests = 0
        self._robots: RobotFileParser | None = None

    def get(self, url: str) -> str:
        check_url(url)
        if not robots_allows(self.robots(), url):
            raise RefusedURL(f"robots.txt disallows {url}")
        return self._get(url)

    def robots(self) -> RobotFileParser:
        if self._robots is None:
            parser = RobotFileParser()
            parser.parse(self._get(f"{BASE}/robots.txt").splitlines())
            self._robots = parser
        return self._robots

    def _get(self, url: str) -> str:
        cached = cache_path(self.cache_dir, url)
        if cached.exists():
            return gzip.decompress(cached.read_bytes()).decode("utf-8")
        for attempt in range(ATTEMPTS):
            status = None
            try:
                response = self.session.get(url, timeout=TIMEOUT_S)
                status = response.status_code
            except requests.RequestException:
                pass
            self.network_requests += 1
            self.sleep(DELAY_S)
            if status == 200:
                cached.parent.mkdir(parents=True, exist_ok=True)
                tmp = cached.with_suffix(".tmp")
                tmp.write_bytes(gzip.compress(response.content))
                tmp.replace(cached)
                return response.content.decode("utf-8")
            if attempt + 1 < ATTEMPTS:
                self.sleep(BACKOFF_S * (attempt + 1))
        raise FetchError(f"{url}: no 200 after {ATTEMPTS} attempts (last status {status})")


# Every tier the site's own client accepts; "unscored" answers carry no score.
SCORES: dict[str, int | None] = {**TIER_POINTS, "unscored": None}
_VERSION = re.compile(r"\d{4}-\d{2}-\d{2}:[0-9a-f]{16}")
_PROMPT_ID = re.compile(r"p([1-9])")
_DATA_URL = re.compile(r"/answer-data/\d{4}-\d{2}-\d{2}/[0-9a-f]{16}/p[1-9]\.json")


def _check_header(obj: dict) -> None:
    if obj.get("schema") not in (1, 2):
        raise ValueError(f"unknown answer data schema: {obj.get('schema')!r}")
    if not _VERSION.fullmatch(str(obj.get("version"))) or obj["version"][:10] != obj.get("date"):
        raise ValueError(f"bad answer data version: {obj.get('version')!r}")
    prompt = obj.get("prompt") or {}
    if not _PROMPT_ID.fullmatch(str(prompt.get("id"))) or not isinstance(prompt.get("text"), str):
        raise ValueError(f"bad prompt in answer data: {prompt!r}")
    if not isinstance(obj.get("count"), int) or obj["count"] < 1:
        raise ValueError(f"bad answer count: {obj.get('count')!r}")


def parse_index(obj: dict) -> tuple[str, list[str]]:
    """Return the prompt text and its chunk URLs (empty when the answers are inline)."""
    _check_header(obj)
    if obj["schema"] == 1:
        return obj["prompt"]["text"], []
    prefix = f"/answer-data/{obj['version'].replace(':', '/')}/{obj['prompt']['id']}"
    chunks = obj.get("chunks") or []
    if not chunks or sum(c["count"] for c in chunks) != obj["count"]:
        raise ValueError(f"chunk counts do not add up to {obj['count']}")
    urls = [c["url"] for c in chunks]
    if urls != [f"{prefix}/{i}.json" for i in range(len(chunks))]:
        raise ValueError(f"unexpected chunk URLs under {prefix}")
    return obj["prompt"]["text"], urls


def parse_chunk(obj: dict) -> list[tuple[str, str, int | None]]:
    """Return (answer, tier, score) rows from an inline index or a chunk file."""
    _check_header(obj)
    answers = obj.get("answers")
    if obj["schema"] != 1 or not isinstance(answers, list) or len(answers) != obj["count"]:
        raise ValueError("answer list missing or its length differs from count")
    rows = []
    for a in answers:
        answer, tier, score = a.get("answer"), a.get("tier"), a.get("score")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"empty answer: {a!r}")
        if tier not in SCORES or SCORES[tier] != score:
            raise ValueError(f"tier and score disagree: {a!r}")
        rows.append((answer, tier, score))
    return rows


def archive_dates(html: str) -> list[str]:
    return sorted(set(re.findall(r'href="/answers/(\d{4}-\d{2}-\d{2})/"', html)))


def dive_number(html: str) -> int:
    """The dive number the page states; every mention must agree."""
    found = {int(n) for n in re.findall(r"dive #(\d+)", html, flags=re.IGNORECASE)}
    if len(found) != 1:
        raise ValueError(f"expected one dive number, found {sorted(found)}")
    return found.pop()


def prompt_paths(date: str, html: str) -> list[str]:
    """Prompt page paths in position order (`/answers/<date>/pN/` or `/pN-<slug>/`)."""
    found = re.findall(rf'href="(/answers/{date}/p([1-9])(?:-[^"/]*)?/)"', html)
    by_position: dict[int, set[str]] = {}
    for path, n in found:
        by_position.setdefault(int(n), set()).add(path)
    if sorted(by_position) != list(range(1, len(by_position) + 1)) or any(
        len(paths) != 1 for paths in by_position.values()
    ):
        raise ValueError(f"{date}: unexpected prompt links {sorted(set(found))}")
    return [by_position[n].pop() for n in sorted(by_position)]


def answer_data_url(html: str) -> str:
    nodes = BeautifulSoup(html, "lxml").find_all(attrs={"data-answer-data": True})
    if len(nodes) != 1 or not _DATA_URL.fullmatch(nodes[0]["data-answer-data"]):
        raise ValueError("expected exactly one valid data-answer-data attribute")
    return nodes[0]["data-answer-data"]


class Getter(Protocol):
    def get(self, url: str) -> str: ...


def crawl_prompt(fetcher: Getter, date: str, position: int, path: str) -> dict:
    """Fetch one prompt's answer data: prompt page, index JSON, then any chunks."""
    index = json.loads(fetcher.get(BASE + answer_data_url(fetcher.get(BASE + path))))
    text, chunk_urls = parse_index(index)
    if index["date"] != date or index["prompt"]["id"] != f"p{position}":
        raise ValueError(f"{path}: answer data is for {index['date']} {index['prompt']['id']}")
    parts = [index] if not chunk_urls else [json.loads(fetcher.get(BASE + u)) for u in chunk_urls]
    rows: list[tuple[str, str]] = []
    unscored = 0
    for part in parts:
        if (part["version"], part["prompt"]) != (index["version"], index["prompt"]):
            raise ValueError(f"{path}: chunk belongs to a different prompt or version")
        for answer, tier, _ in parse_chunk(part):
            if tier in TIER_POINTS:
                rows.append((answer, tier))
            else:
                unscored += 1
    if len(rows) + unscored != index["count"]:
        raise ValueError(f"{path}: {len(rows) + unscored} answers, index says {index['count']}")
    return {"date": date, "position": position, "text": text, "rows": rows, "unscored": unscored}


def crawl(fetcher: Getter, log: Callable[..., None] = print) -> list[dict]:
    """Crawl every dive in the archive into prompt records."""
    dates = archive_dates(fetcher.get(f"{BASE}/archive/"))
    records = []
    for i, date in enumerate(dates, start=1):
        dive_html = fetcher.get(f"{BASE}/answers/{date}/")
        dive = dive_number(dive_html)
        day = []
        for position, path in enumerate(prompt_paths(date, dive_html), start=1):
            day.append({**crawl_prompt(fetcher, date, position, path), "dive": dive})
        records += day
        n_rows = sum(len(r["rows"]) for r in day)
        unscored = sum(r["unscored"] for r in day)
        requests_so_far = getattr(fetcher, "network_requests", 0)
        log(
            f"[kag {i}/{len(dates)}] {date} dive #{dive}: {len(day)} prompts, {n_rows:,} answers"
            + (f", {unscored} unscored dropped" if unscored else "")
            + f" (network requests so far: {requests_so_far})",
            flush=True,
        )
    return records
