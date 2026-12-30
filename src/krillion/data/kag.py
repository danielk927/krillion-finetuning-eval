"""Polite, cached crawler and parsers for krillionanswersguide.com (KAG)."""

import gzip
import json
import re
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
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
    """A URL kept failing after every retry, or answered with a redirect."""


class ParseError(RuntimeError):
    """A fetched document does not have the expected structure."""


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
    """GET KAG URLs through a gzip cache, obeying robots.txt and a fixed delay.

    robots.txt is never cached: each Fetcher requests it before its first uncached URL.
    """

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
        cached = cache_path(self.cache_dir, url)
        if cached.exists():
            return gzip.decompress(cached.read_bytes()).decode("utf-8")
        if not robots_allows(self.robots(), url):
            raise RefusedURL(f"robots.txt disallows {url}")
        content = self._request(url)
        cached.parent.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(content))
        tmp.replace(cached)
        return content.decode("utf-8")

    def robots(self) -> RobotFileParser:
        if self._robots is None:
            parser = RobotFileParser()
            parser.parse(self._request(f"{BASE}/robots.txt").decode("utf-8").splitlines())
            self._robots = parser
        return self._robots

    def _request(self, url: str) -> bytes:
        for attempt in range(ATTEMPTS):
            status = None
            try:
                # Never follow a redirect: its target would skip every check in `get`.
                response = self.session.get(url, timeout=TIMEOUT_S, allow_redirects=False)
                status = response.status_code
            except requests.RequestException:
                pass
            self.network_requests += 1
            self.sleep(DELAY_S)
            if status is not None and 300 <= status < 400:
                location = response.headers.get("Location")
                raise FetchError(f"{url}: refusing to follow a {status} redirect to {location}")
            if status == 200:
                return response.content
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


def _row(answer: object, tier: object, score: object) -> tuple[str, str, int | None]:
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError(f"empty answer: {answer!r}")
    if tier not in SCORES or SCORES[tier] != score:
        raise ValueError(f"tier {tier!r} and score {score!r} disagree for {answer!r}")
    return answer, tier, score


def parse_chunk(obj: dict) -> list[tuple[str, str, int | None]]:
    """Return (answer, tier, score) rows from an inline index or a chunk file."""
    _check_header(obj)
    answers = obj.get("answers")
    if obj["schema"] != 1 or not isinstance(answers, list) or len(answers) != obj["count"]:
        raise ValueError("answer list missing or its length differs from count")
    return [_row(a.get("answer"), a.get("tier"), a.get("score")) for a in answers]


def archive_dates(html: str) -> list[str]:
    dates = sorted(set(re.findall(r'href="/answers/(\d{4}-\d{2}-\d{2})/"', html)))
    if not dates:
        raise ValueError("no dive dates in the archive")
    return dates


def dive_number(html: str) -> int:
    """The dive number the page states; every mention must agree."""
    found = {int(n) for n in re.findall(r"dive #(\d+)", html, flags=re.IGNORECASE)}
    if len(found) != 1:
        raise ValueError(f"expected one dive number, found {sorted(found)}")
    return found.pop()


def prompt_paths(date: str, html: str) -> list[str]:
    """The 7 prompt page paths in position order (`/answers/<date>/pN/` or `/pN-<slug>/`)."""
    found = re.findall(rf'href="(/answers/{date}/p([1-9])(?:-[^"/]*)?/)"', html)
    by_position: dict[int, set[str]] = {}
    for path, n in found:
        by_position.setdefault(int(n), set()).add(path)
    if sorted(by_position) != list(range(1, 8)) or any(
        len(paths) != 1 for paths in by_position.values()
    ):
        raise ValueError(f"{date}: unexpected prompt links {sorted(set(found))}")
    return [by_position[n].pop() for n in sorted(by_position)]


def parse_prompt_page(html: str) -> dict:
    """Read a prompt page's answer browser.

    Most pages point at static answer data (`data-answer-data`). Pages with few answers list
    every answer inline instead (`data-inline-answers="true"`); those rows are read the way the
    site's own client reads them, and the prompt text comes from the page heading.
    """
    soup = BeautifulSoup(html, "lxml")
    browsers = soup.select(".answer-browser")
    if len(browsers) != 1:
        raise ValueError(f"expected one answer browser, found {len(browsers)}")
    browser = browsers[0]
    page = {"date": browser.get("data-date"), "prompt": browser.get("data-prompt")}
    if browser.get("data-inline-answers") != "true":
        url = browser.get("data-answer-data", "")
        if not _DATA_URL.fullmatch(url):
            raise ValueError(f"neither inline answers nor a valid data-answer-data ({url!r})")
        return {**page, "data_url": url, "text": None, "rows": None}
    if browser.get("data-next-offset") != "":
        raise ValueError("inline answers continue beyond this page")
    rows = []
    for row in browser.select("#answer-rows .answer-row"):
        score = row.select_one(".score").get_text().strip()
        rows.append(
            _row(
                row.select_one(".answer-name strong").get_text(),
                row.get("data-tier") or "unscored",
                int(score) if re.fullmatch(r"\d+", score) else None,
            )
        )
    if str(len(rows)) != browser.get("data-total"):
        raise ValueError(f"{len(rows)} inline answers, page says {browser.get('data-total')}")
    heading = soup.h1
    for span in heading.select("span.coral"):
        span.decompose()
    return {**page, "data_url": None, "text": heading.get_text().strip(), "rows": rows}


class Getter(Protocol):
    def get(self, url: str) -> str: ...


@contextmanager
def _naming(fetcher: Getter, url: str) -> Iterator[None]:
    """Re-raise structure errors with the URL and its cache file, for a diagnosable log."""
    try:
        yield
    except (ValueError, KeyError, TypeError, AttributeError) as err:
        cache_dir = getattr(fetcher, "cache_dir", None)
        where = f"{url} (cache file {cache_path(cache_dir, url)})" if cache_dir else url
        raise ParseError(f"{where}: {type(err).__name__}: {err}") from err


def crawl_prompt(fetcher: Getter, date: str, position: int, path: str) -> dict:
    """Fetch one prompt's answers: the prompt page, then its index JSON and chunks if any."""
    page_url = BASE + path
    html = fetcher.get(page_url)
    with _naming(fetcher, page_url):
        page = parse_prompt_page(html)
        if (page["date"], page["prompt"]) != (date, f"p{position}"):
            raise ValueError(f"page is for {page['date']} {page['prompt']}")
    if page["data_url"] is None:
        text, parsed, count, count_url = page["text"], page["rows"], len(page["rows"]), page_url
    else:
        count_url = BASE + page["data_url"]
        body = fetcher.get(count_url)
        with _naming(fetcher, count_url):
            index = json.loads(body)
            text, chunk_urls = parse_index(index)
            if index["date"] != date or index["prompt"]["id"] != f"p{position}":
                raise ValueError(f"answer data is for {index['date']} {index['prompt']['id']}")
            count = index["count"]
            parsed = [] if chunk_urls else parse_chunk(index)
        for chunk_path in chunk_urls:
            chunk_url = BASE + chunk_path
            body = fetcher.get(chunk_url)
            with _naming(fetcher, chunk_url):
                part = json.loads(body)
                if (part["version"], part["prompt"]) != (index["version"], index["prompt"]):
                    raise ValueError("chunk belongs to a different prompt or version")
                parsed += parse_chunk(part)
    with _naming(fetcher, count_url):
        if len(parsed) != count:
            raise ValueError(f"{len(parsed)} answers read, {count} stated")
    rows = [(answer, tier) for answer, tier, _ in parsed if tier in TIER_POINTS]
    unscored = len(parsed) - len(rows)
    return {"date": date, "position": position, "text": text, "rows": rows, "unscored": unscored}


def crawl(fetcher: Getter, log: Callable[..., None] = print) -> list[dict]:
    """Crawl every dive in the archive into prompt records."""
    archive_url = f"{BASE}/archive/"
    archive = fetcher.get(archive_url)
    with _naming(fetcher, archive_url):
        dates = archive_dates(archive)
    records = []
    for i, date in enumerate(dates, start=1):
        dive_url = f"{BASE}/answers/{date}/"
        dive_html = fetcher.get(dive_url)
        with _naming(fetcher, dive_url):
            dive = dive_number(dive_html)
            paths = prompt_paths(date, dive_html)
        day = []
        for position, path in enumerate(paths, start=1):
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
