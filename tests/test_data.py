import gzip
import json
from pathlib import Path

import pandas as pd
import pytest

from krillion.data import build, kag, wordanswer
from krillion.game import TIER_POINTS

# Same shape as the real KAG robots.txt: a blanket Allow first, then narrower rules.
ROBOTS = "User-agent: *\nAllow: /\nDisallow: /private/\nAllow: /private/open/\n"


class FakeResponse:
    def __init__(self, status: int, body: bytes = b"", headers: dict[str, str] | None = None):
        self.status_code = status
        self.content = body
        self.headers = headers or {}


class FakeSession:
    """Serves canned responses per URL and records every request."""

    def __init__(self, responses: dict[str, list[FakeResponse]]):
        self.responses = responses
        self.calls: list[str] = []
        self.headers: dict[str, str] = {}

    def get(self, url: str, timeout: float, allow_redirects: bool = True) -> FakeResponse:
        self.calls.append(url)
        response = self.responses[url].pop(0)
        if allow_redirects and 300 <= response.status_code < 400:
            return self.get(response.headers["Location"], timeout)  # what requests would do
        return response


class NoNetwork:
    def __init__(self):
        self.headers: dict[str, str] = {}

    def get(self, url: str, timeout: float, allow_redirects: bool = True):
        raise AssertionError(f"network request attempted: {url}")


def make_fetcher(tmp_path, session, sleeps=None):
    sleeps = [] if sleeps is None else sleeps
    return kag.Fetcher(tmp_path, session=session, sleep=sleeps.append)


@pytest.mark.parametrize(
    "url",
    [
        "https://krillion.io/",
        "https://krillion.io/api/answers",
        "https://example.com/answers/2026-10-10/",
        "https://www.krillionanswersguide.com/archive/",
        "https://krillionanswersguide.com.evil.net/archive/",
        "http://krillionanswersguide.com/archive/",
        "https://krillionanswersguide.com/api/answers",
        "https://krillionanswersguide.com/answers/api/x.json",
    ],
)
def test_fetcher_refuses_foreign_hosts_and_api_paths(tmp_path, url):
    fetcher = make_fetcher(tmp_path, NoNetwork())
    with pytest.raises(kag.RefusedURL):
        fetcher.get(url)


def test_fetcher_applies_longest_robots_rule(tmp_path):
    open_url = f"{kag.BASE}/private/open/x.json"
    session = FakeSession(
        {
            f"{kag.BASE}/robots.txt": [FakeResponse(200, ROBOTS.encode())],
            open_url: [FakeResponse(200, b"{}")],
        }
    )
    fetcher = make_fetcher(tmp_path, session)
    with pytest.raises(kag.RefusedURL):
        fetcher.get(f"{kag.BASE}/private/page/")
    assert fetcher.get(open_url) == "{}"
    assert session.calls == [f"{kag.BASE}/robots.txt", open_url]


def test_fetcher_caches_gzip_and_sleeps_after_each_request(tmp_path):
    page = f"{kag.BASE}/answers/2026-10-10/"
    session = FakeSession(
        {
            f"{kag.BASE}/robots.txt": [FakeResponse(200, ROBOTS.encode())],
            page: [FakeResponse(200, b"<html>ok</html>")],
        }
    )
    sleeps: list[float] = []
    fetcher = make_fetcher(tmp_path, session, sleeps)
    assert fetcher.get(page) == "<html>ok</html>"
    assert sleeps == [kag.DELAY_S, kag.DELAY_S]
    cached = kag.cache_path(tmp_path, page)
    assert cached.is_relative_to(tmp_path)
    assert gzip.decompress(cached.read_bytes()) == b"<html>ok</html>"

    again = make_fetcher(tmp_path, NoNetwork())
    assert again.get(page) == "<html>ok</html>"


def test_fetcher_requests_robots_once_per_session(tmp_path):
    robots, pages = f"{kag.BASE}/robots.txt", [f"{kag.BASE}/answers/{n}/" for n in "abc"]

    def session(rules, *urls):
        bodies = {robots: rules.encode()} | dict.fromkeys(urls, b"page")
        return FakeSession({url: [FakeResponse(200, body)] for url, body in bodies.items()})

    first = session(ROBOTS, *pages[:2])
    fetcher = make_fetcher(tmp_path, first)
    for url in pages[:2]:
        fetcher.get(url)
    assert first.calls == [robots, *pages[:2]]

    second = session("User-agent: *\nDisallow: /answers/\n")
    fetcher = make_fetcher(tmp_path, second)
    assert fetcher.get(pages[0]) == "page"
    assert second.calls == []
    with pytest.raises(kag.RefusedURL):
        fetcher.get(pages[2])
    assert second.calls == [robots]


def test_fetcher_retries_non_200_then_gives_up(tmp_path):
    good = f"{kag.BASE}/answers/2026-10-11/"
    bad = f"{kag.BASE}/answers/2026-10-12/"
    session = FakeSession(
        {
            f"{kag.BASE}/robots.txt": [FakeResponse(200, ROBOTS.encode())],
            good: [FakeResponse(503), FakeResponse(200, b"fine")],
            bad: [FakeResponse(500)] * kag.ATTEMPTS,
        }
    )
    sleeps: list[float] = []
    fetcher = make_fetcher(tmp_path, session, sleeps)
    assert fetcher.get(good) == "fine"
    with pytest.raises(kag.FetchError):
        fetcher.get(bad)
    assert session.calls.count(bad) == kag.ATTEMPTS
    assert not kag.cache_path(tmp_path, bad).exists()
    assert all(s >= kag.DELAY_S for s in sleeps)
    assert len(sleeps) >= len(session.calls)


def test_fetcher_never_follows_redirects(tmp_path):
    page = f"{kag.BASE}/answers/2026-10-13/"
    target = "https://krillion.io/api/reveal"
    session = FakeSession(
        {
            f"{kag.BASE}/robots.txt": [FakeResponse(200, ROBOTS.encode())],
            page: [FakeResponse(301, headers={"Location": target})] * kag.ATTEMPTS,
            target: [FakeResponse(200, b"must never be requested")],
        }
    )
    fetcher = make_fetcher(tmp_path, session)
    with pytest.raises(kag.FetchError, match="krillion.io"):
        fetcher.get(page)
    assert target not in session.calls
    assert not kag.cache_path(tmp_path, page).exists()


def test_cache_path_mirrors_url_path(tmp_path):
    assert kag.cache_path(tmp_path, f"{kag.BASE}/answers/2026-10-10/") == (
        tmp_path / "answers" / "2026-10-10" / "index.html.gz"
    )
    assert kag.cache_path(tmp_path, f"{kag.BASE}/answer-data/2026-10-10/v1/p1.json") == (
        tmp_path / "answer-data" / "2026-10-10" / "v1" / "p1.json.gz"
    )


def test_user_agent_is_generic():
    assert kag.USER_AGENT == "research-crawler/1.0 (low rate)"


# --- KAG parsers and crawl ---------------------------------------------------

FIXTURES = Path(__file__).parent / "fixtures"
VERSION_PATH = "/answer-data/2026-11-02/0123456789abcdef"


def fixture_json(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


def test_parse_index_inline_has_no_chunks():
    text, chunks = kag.parse_index(fixture_json("kag_index_inline.json"))
    assert text == "Name a moon of the planet Zorb"
    assert chunks == []


def test_parse_index_chunked_lists_chunk_urls():
    text, chunks = kag.parse_index(fixture_json("kag_index_chunked.json"))
    assert text == "Name a dessert served on Glimmer Station"
    assert chunks == [f"{VERSION_PATH}/p2/0.json", f"{VERSION_PATH}/p2/1.json"]


def test_parse_index_rejects_bad_chunk_counts():
    obj = fixture_json("kag_index_chunked.json")
    obj["count"] = 7
    with pytest.raises(ValueError):
        kag.parse_index(obj)


def test_parse_chunk_returns_answer_tier_score():
    assert kag.parse_chunk(fixture_json("kag_chunk_0.json")) == [
        ("Frostwhip Torte", "deepcut", 85),
        ("Nebula Flan", "rare", 60),
        ("Comet Crumble", "schooler", 30),
    ]
    assert kag.parse_chunk(fixture_json("kag_index_inline.json"))[0] == ("Quillon", "krillion", 100)
    assert kag.parse_chunk(fixture_json("kag_chunk_1.json"))[1] == ("Zorblet", "unscored", None)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda o: o.update(count=4),
        lambda o: o["answers"][0].update(score=60),
        lambda o: o["answers"][0].update(tier="legendary"),
        lambda o: o["answers"][0].update(answer="  "),
    ],
)
def test_parse_chunk_rejects_inconsistent_data(mutate):
    obj = fixture_json("kag_chunk_0.json")
    mutate(obj)
    with pytest.raises(ValueError):
        kag.parse_chunk(obj)


def kag_prompt_page(date: str, n: int) -> str:
    return (
        f'<html><body><main><h1>Prompt<span class="coral">.</span></h1>'
        f'<div class="answer-browser" data-answer-version="{date}:0123456789abcdef" '
        f'data-answer-data="{VERSION_PATH}/p{n}.json" data-date="{date}" '
        f'data-prompt="p{n}" data-total="6" data-page-size="50"></div></main></body></html>'
    )


INLINE_PAGE = (FIXTURES / "kag_prompt_inline.html").read_text()


def test_parse_prompt_page_points_at_answer_data():
    page = kag.parse_prompt_page(kag_prompt_page("2026-11-02", 1))
    assert page["data_url"] == f"{VERSION_PATH}/p1.json"
    assert (page["date"], page["prompt"], page["rows"]) == ("2026-11-02", "p1", None)


def test_parse_prompt_page_reads_inline_answers():
    page = kag.parse_prompt_page(INLINE_PAGE)
    assert (page["date"], page["prompt"], page["data_url"]) == ("2026-11-02", "p3", None)
    assert page["text"] == "Name a canal on Planet Zorb"
    assert page["rows"] == [
        ("Glimmer Cut", "deepcut", 85),
        ("Old Zorb Ditch", "rare", 60),
        ("Drainy", "unscored", None),
        ("Big Canal", "plankton", 10),
    ]


@pytest.mark.parametrize(
    "old, new",
    [
        ('data-total="4"', 'data-total="5"'),  # stated total disagrees with the rows
        ('data-next-offset=""', 'data-next-offset="50"'),  # answers continue elsewhere
        ('data-inline-answers="true" ', ""),  # neither inline answers nor a data URL
        ('<span class="score score-rare">60', '<span class="score score-rare">85'),
    ],
)
def test_parse_prompt_page_rejects_inconsistent_pages(old, new):
    assert old in INLINE_PAGE
    with pytest.raises(ValueError):
        kag.parse_prompt_page(INLINE_PAGE.replace(old, new))


def test_crawl_errors_name_url_and_cache_file(tmp_path):
    path = "/answers/2026-11-02/p3/"
    broken = INLINE_PAGE.replace('data-total="4"', 'data-total="5"')
    session = FakeSession(
        {
            f"{kag.BASE}/robots.txt": [FakeResponse(200, ROBOTS.encode())],
            kag.BASE + path: [FakeResponse(200, broken.encode())],
        }
    )
    fetcher = make_fetcher(tmp_path, session)
    with pytest.raises(kag.ParseError) as err:
        kag.crawl_prompt(fetcher, "2026-11-02", 3, path)
    assert kag.BASE + path in str(err.value)
    assert str(kag.cache_path(tmp_path, kag.BASE + path)) in str(err.value)


class FakeFetcher:
    def __init__(self, pages: dict[str, str]):
        self.pages = pages
        self.requested: list[str] = []

    def get(self, url: str) -> str:
        self.requested.append(url)
        return self.pages[url]


def kag_site() -> dict[str, str]:
    date = "2026-11-02"
    p1 = f"/answers/{date}/p1-name-a-moon-of-the-planet-zorb/"
    p2 = f"/answers/{date}/p2/"
    p3 = f"/answers/{date}/p3-name-a-canal-on-planet-zorb/"
    rest = {n: f"/answers/{date}/p{n}/" for n in range(4, 8)}
    archive = (
        f'<p class="archive-yesterday"><a href="/answers/{date}/">Yesterday</a></p>'
        f'<a class="archive-card" href="/answers/{date}/"><span class="eyebrow">DIVE #110</span>'
        "<h3>November 2, 2026</h3></a>"
    )
    dive = (
        f'<nav><a href="/archive/">Archive</a><span aria-current="page">Dive #110</span></nav>'
        f'<article class="prompt-card" id="p2"><h2><a href="{p2}">Dessert</a></h2>'
        f'<a class="all-answers" href="{p2}">View all</a></article>'
        f'<article class="prompt-card" id="p1"><h2><a href="{p1}">Moon</a></h2>'
        f'<a class="all-answers" href="{p1}">View all</a></article>'
        f'<article class="prompt-card" id="p3"><h2><a href="{p3}">Canal</a></h2></article>'
        + "".join(f'<a href="{path}">Canal</a>' for path in rest.values())
        +         f'<a href="https://krillion.io/api/reveal?date={date}">official reveal</a>'
    )
    base = kag.BASE
    return {
        f"{base}/archive/": archive,
        f"{base}/answers/{date}/": dive,
        f"{base}{p1}": kag_prompt_page(date, 1),
        f"{base}{p2}": kag_prompt_page(date, 2),
        f"{base}{p3}": INLINE_PAGE,
        **{
            base + path: INLINE_PAGE.replace('data-prompt="p3"', f'data-prompt="p{n}"')
            for n, path in rest.items()
        },
        f"{base}{VERSION_PATH}/p1.json": (FIXTURES / "kag_index_inline.json").read_text(),
        f"{base}{VERSION_PATH}/p2.json": (FIXTURES / "kag_index_chunked.json").read_text(),
        f"{base}{VERSION_PATH}/p2/0.json": (FIXTURES / "kag_chunk_0.json").read_text(),
        f"{base}{VERSION_PATH}/p2/1.json": (FIXTURES / "kag_chunk_1.json").read_text(),
    }


def test_crawl_walks_archive_to_chunks():
    fetcher = FakeFetcher(kag_site())
    records = kag.crawl(fetcher, log=lambda *a, **k: None)
    assert [(r["date"], r["dive"], r["position"]) for r in records] == [
        ("2026-11-02", 110, n) for n in range(1, 8)
    ]
    assert records[0]["text"] == "Name a moon of the planet Zorb"
    assert records[0]["rows"] == [
        ("Quillon", "krillion"),
        ("Brask", "deepcut"),
        ("Velmora", "rare"),
        ("Tump", "plankton"),
    ]
    assert records[0]["unscored"] == 0
    assert records[1]["rows"] == [
        ("Frostwhip Torte", "deepcut"),
        ("Nebula Flan", "rare"),
        ("Comet Crumble", "schooler"),
        ("Orbit Pie", "tooclever"),
        ("Star Cake", "plankton"),
    ]
    assert records[1]["unscored"] == 1
    assert records[2]["text"] == "Name a canal on Planet Zorb"
    assert records[2]["rows"] == [
        ("Glimmer Cut", "deepcut"),
        ("Old Zorb Ditch", "rare"),
        ("Big Canal", "plankton"),
    ]
    assert records[2]["unscored"] == 1
    assert not any("krillion.io" in url for url in fetcher.requested)


@pytest.mark.parametrize("positions", [[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 7], range(1, 9)])
def test_prompt_paths_requires_positions_1_to_7(positions):
    links = "".join(f'<a href="/answers/2026-11-02/p{n}/">x</a>' for n in positions)
    with pytest.raises(ValueError, match="unexpected prompt links"):
        kag.prompt_paths("2026-11-02", links)


def test_crawl_rejects_an_archive_without_dates():
    fetcher = FakeFetcher({f"{kag.BASE}/archive/": "<html></html>"})
    with pytest.raises(kag.ParseError, match="/archive/.*no dive dates"):
        kag.crawl(fetcher, log=lambda *a, **k: None)


# --- wordanswer --------------------------------------------------------------

WA_HTML = (FIXTURES / "wordanswer_prompt.html").read_text()
WA_COMPLETE = (
    WA_HTML.replace(' data-total-count="4" data-truncated="true"', "")
    .replace("4<!-- --> <!-- -->answers", "2<!-- --> <!-- -->answers")
    .replace("7<!-- --> accepted answers", "5<!-- --> accepted answers")
)


def test_wordanswer_parse_prompt_marks_truncated_tier():
    meta, rows = wordanswer.parse_prompt(WA_HTML)
    assert meta["prompt"] == "Name a moon of the planet Zorb"
    assert meta["deepcut_truncated"] is True
    assert meta["plankton_truncated"] is False
    assert (meta["n_deepcut_shown"], meta["n_deepcut_total"]) == (2, 4)
    assert (meta["n_plankton_shown"], meta["n_plankton_total"]) == (3, 3)
    assert meta["complete"] is False
    assert rows == [
        {"tier": "deepcut", "points": 85, "answer": "Brask"},
        {"tier": "deepcut", "points": 85, "answer": "Orrin Minor"},
        {"tier": "plankton", "points": 10, "answer": "Tump"},
        {"tier": "plankton", "points": 10, "answer": "Glorp"},
        {"tier": "plankton", "points": 10, "answer": "Zorb Prime"},
    ]


def test_wordanswer_complete_when_no_tier_truncated():
    meta, rows = wordanswer.parse_prompt(WA_COMPLETE)
    assert meta["complete"] is True
    assert len(rows) == 5


def test_wordanswer_stated_total_disagreeing_with_rows_is_incomplete():
    meta, _ = wordanswer.parse_prompt(
        WA_COMPLETE.replace("5<!-- --> accepted answers", "9<!-- --> accepted answers")
    )
    assert meta["complete"] is False
    meta, _ = wordanswer.parse_prompt(
        WA_COMPLETE.replace("3<!-- --> <!-- -->answers", "8<!-- --> <!-- -->answers")
    )
    assert meta["complete"] is False


def write_gz(path: Path, text: str) -> None:
    path.write_bytes(gzip.compress(text.encode()))


def test_wordanswer_load_reads_cached_dive(tmp_path):
    date = "2026-08-03"
    slugs = ["name-a-moon-of-the-planet-zorb", "name-a-zorb-moon-again"]
    links = "".join(f'<a href="/krillion-answers/{date}/{s}">x</a>' * 2 for s in slugs)
    write_gz(tmp_path / f"krillion-answers__{date}.html.gz", f"<h1>Dive #19</h1>{links}")
    write_gz(tmp_path / f"krillion-answers__{date}__{slugs[0]}.html.gz", WA_HTML)
    write_gz(tmp_path / f"krillion-answers__{date}__{slugs[1]}.html.gz", WA_COMPLETE)
    write_gz(tmp_path / "krillion-answers__archive_page=1.html.gz", "<html></html>")
    records = wordanswer.load(tmp_path)
    assert [(r["date"], r["dive"], r["position"], r["complete"]) for r in records] == [
        (date, 19, 1, False),
        (date, 19, 2, True),
    ]
    assert records[1]["rows"][0] == ("Brask", "deepcut")
    assert records[1]["text"] == "Name a moon of the planet Zorb"


# --- build ---------------------------------------------------------------------


def rec(date, dive, position, rows, text="Name a thing", **extra):
    return {"date": date, "dive": dive, "position": position, "text": text, "rows": rows, **extra}


ROWS = [("Coke", "plankton"), ("coke", "rare"), ("Selters", "krillion")]


def test_assemble_keeps_complete_wordanswer_before_kag_start():
    wa = [
        rec("2026-10-08", 85, 1, ROWS, complete=True),
        rec("2026-10-08", 85, 2, ROWS, complete=False),
        rec("2026-10-09", 86, 1, ROWS[:1], complete=True),
        rec("2026-10-10", 87, 1, ROWS, complete=True),
    ]
    kag_records = [rec("2026-10-10", 87, 1, ROWS[:2], unscored=0)]
    prompts, answers = build.assemble(kag_records, wa)
    assert list(prompts.columns) == [
        "prompt_id",
        "date",
        "dive",
        "position",
        "text",
        "n_answers",
        "source",
    ]
    assert list(answers.columns) == ["prompt_id", "answer", "tier", "points"]
    assert prompts["prompt_id"].tolist() == ["2026-10-08_p1", "2026-10-09_p1", "2026-10-10_p1"]
    assert prompts["source"].tolist() == ["wordanswer", "wordanswer", "kag"]
    assert prompts["n_answers"].tolist() == [3, 1, 2]
    assert prompts["prompt_id"].str.fullmatch(r"\d{4}-\d{2}-\d{2}_p[1-9]\d*").all()
    assert prompts["prompt_id"].is_unique
    first = answers[answers["prompt_id"] == "2026-10-08_p1"]
    assert first[["answer", "tier", "points"]].values.tolist() == [
        ["Coke", "plankton", 10],
        ["coke", "rare", 60],
        ["Selters", "krillion", 100],
    ]


def test_assemble_rejects_duplicate_prompt_ids():
    kag_records = [rec("2026-10-10", 87, 1, ROWS, unscored=0)] * 2
    with pytest.raises(ValueError, match="prompt_id"):
        build.assemble(kag_records, [])


@pytest.mark.parametrize(
    "wa_dives",
    [
        {"2026-10-08": 85, "2026-10-10": 88},  # the sources disagree on 2026-10-10 (KAG: 87)
        {"2026-10-08": 86, "2026-10-09": 85},  # dive numbers go backwards
        {"2026-10-08": 86, "2026-10-09": 86},  # two dates share a dive number
    ],
)
def test_assemble_rejects_inconsistent_dive_numbers(wa_dives):
    wa = [rec(date, dive, 1, ROWS, complete=True) for date, dive in wa_dives.items()]
    kag_records = [rec("2026-10-10", 87, 1, ROWS, unscored=0)]
    with pytest.raises(ValueError, match="dive"):
        build.assemble(kag_records, wa)


def toy_answers(n: int) -> list[tuple[str, str]]:
    tiers = list(TIER_POINTS)
    return [(f"Answer {i}", tiers[i % len(tiers)]) for i in range(n)]


def test_crosscheck_reports_agreement_and_text_mismatch():
    kag_rows = toy_answers(100)
    wa_rows = list(kag_rows)
    wa_rows[7] = (wa_rows[7][0], "krillion" if wa_rows[7][1] != "krillion" else "rare")
    kag_p, kag_a = build.frames(
        [rec("2026-11-02", 110, 1, kag_rows, text="Name a moon of the planet Zorb")], "kag"
    )
    wa_p, wa_a = build.frames(
        [rec("2026-11-02", 110, 1, wa_rows, text="Name a moon of Zorb")], "wordanswer"
    )
    report = build.crosscheck(kag_a, wa_a, kag_p, wa_p)
    assert report["answer_agreement"] == 0.99
    assert report["matched_prompts"] == 1
    assert report["answers_compared"] == 100
    assert report["tier_disagreements"] == 1
    assert report["missing_from_kag"] == 0
    assert report["prompt_text_mismatches"] == 1
    example = report["examples"]["prompt_text_mismatches"][0]
    assert (example["kag_text"], example["wordanswer_text"]) == (
        "Name a moon of the planet Zorb",
        "Name a moon of Zorb",
    )
    assert report["examples"]["tier_disagreements"][0]["answer"] == "Answer 7"
    assert report["agreement_by_date"] == {"2026-11-02": 0.99}
    assert report["agreement_by_split"] == {
        "train": {
            "answers_compared": 100,
            "tier_disagreements": 1,
            "missing_from_kag": 0,
            "answer_agreement": 0.99,
        }
    }


def test_crosscheck_agreement_by_split_counts_each_split():
    kag_records = [
        rec("2026-11-02", 110, 1, [("Train A", "rare"), ("Train B", "rare")], text="Train prompt"),
        rec("2026-11-20", 128, 1, [("Val A", "rare"), ("Val B", "rare")], text="Val prompt"),
    ]
    wa_records = [
        rec("2026-11-02", 110, 1, [("Train A", "rare"), ("Train B", "schooler")], text="Train prompt"),
        rec("2026-11-20", 128, 1, [("Val A", "rare"), ("Val B", "rare")], text="Val prompt"),
    ]
    kag_p, kag_a = build.frames(kag_records, "kag")
    wa_p, wa_a = build.frames(wa_records, "wordanswer")

    report = build.crosscheck(kag_a, wa_a, kag_p, wa_p)

    assert report["agreement_by_split"] == {
        "train": {
            "answers_compared": 2,
            "tier_disagreements": 1,
            "missing_from_kag": 0,
            "answer_agreement": 0.5,
        },
        "val": {
            "answers_compared": 2,
            "tier_disagreements": 0,
            "missing_from_kag": 0,
            "answer_agreement": 1.0,
        },
    }
    assert sum(s["answers_compared"] for s in report["agreement_by_split"].values()) == report["answers_compared"]
    assert sum(s["tier_disagreements"] for s in report["agreement_by_split"].values()) == report["tier_disagreements"]
    assert sum(s["missing_from_kag"] for s in report["agreement_by_split"].values()) == report["missing_from_kag"]


def test_crosscheck_counts_missing_answers_and_unmatched_prompts():
    kag_records = [
        rec("2026-11-02", 110, 1, [("Coke", "plankton"), ("coke", "rare")], text="Name a soda"),
        rec("2026-11-02", 110, 2, [("Orbit Pie", "rare")], text="Name a dessert"),
    ]
    wa_records = [
        # same prompt listed at a different position
        rec("2026-11-02", 110, 2, [("COKE", "rare"), ("Pepsi", "schooler")], text="Name a soda"),
        rec("2026-11-02", 110, 1, [("Mars", "rare")], text="Name a planet with rings"),
        rec("2026-10-01", 78, 1, [("Ignored", "rare")], text="Outside the overlap"),
    ]
    kag_p, kag_a = build.frames(kag_records, "kag")
    wa_p, wa_a = build.frames(wa_records, "wordanswer")
    report = build.crosscheck(kag_a, wa_a, kag_p, wa_p)
    assert report["overlap_dates"] == 1
    assert report["matched_prompts"] == 1
    assert report["answers_compared"] == 2
    assert report["missing_from_kag"] == 1
    assert report["tier_disagreements"] == 0
    assert report["answer_agreement"] == 0.5
    assert report["position_mismatches"] == 1
    assert report["examples"]["missing_from_kag"][0]["answer"] == "Pepsi"
    assert [p["prompt_id"] for p in report["unmatched_wordanswer"]] == ["2026-11-02_p1"]
    assert [p["prompt_id"] for p in report["unmatched_kag"]] == ["2026-11-02_p2"]


def test_build_writes_dataset_and_crosscheck(tmp_path):
    src = tmp_path / "wa_src"
    src.mkdir()
    date = "2026-08-03"
    write_gz(
        src / f"krillion-answers__{date}.html.gz", f'Dive #19<a href="/krillion-answers/{date}/m">'
    )
    write_gz(src / f"krillion-answers__{date}__m.html.gz", WA_COMPLETE)
    root = tmp_path / "repo"
    report = build.build(root, src, FakeFetcher(kag_site()), log=lambda *a, **k: None)
    prompts = pd.read_parquet(root / "data" / "prompts.parquet")
    answers = pd.read_parquet(root / "data" / "answers.parquet")
    assert prompts["prompt_id"].tolist() == [
        "2026-08-03_p1",
        *(f"2026-11-02_p{n}" for n in range(1, 8)),
    ]
    assert prompts["source"].tolist() == ["wordanswer"] + ["kag"] * 7
    assert len(answers) == prompts["n_answers"].sum() == 5 + 4 + 5 + 5 * 3
    assert (root / "data" / "raw" / "wordanswer" / f"krillion-answers__{date}__m.html.gz").exists()
    public_text = (root / "results" / "crosscheck.json").read_text()
    full_text = (root / "data" / "crosscheck_full.json").read_text()
    public_report = json.loads(public_text)
    assert "examples" not in public_report
    for key in ("unmatched_wordanswer", "unmatched_kag", "worst_prompts"):
        assert all("text" not in row for row in public_report[key])
    assert "Name a moon of the planet Zorb" not in public_text
    assert json.loads(full_text) == report
    assert report["dataset"]["kag_unscored_answers_dropped"] == 6
    assert report["dataset"]["kag_prompts_with_unscored"] == {
        f"2026-11-02_p{n}": 1 for n in range(2, 8)
    }


def test_build_keeps_text_only_in_full_crosscheck(tmp_path, monkeypatch):
    date = "2026-11-02"
    kag_records = [rec(date, 110, 1, [("SecretKagAnswer", "rare")], text="Secret prompt", unscored=0)]
    wa_records = [
        rec(
            date,
            110,
            1,
            [("SecretWaAnswer", "schooler")],
            text="Secret prompt",
            complete=True,
        )
    ]
    monkeypatch.setattr(wordanswer, "load", lambda _path: wa_records)
    monkeypatch.setattr(kag, "crawl", lambda *_args, **_kwargs: kag_records)
    root = tmp_path / "repo"

    report = build.build(root, tmp_path / "empty", NoNetwork(), log=lambda *a, **k: None)

    public_text = (root / "results" / "crosscheck.json").read_text()
    full_text = (root / "data" / "crosscheck_full.json").read_text()
    assert all(
        secret not in public_text
        for secret in ("Secret prompt", "SecretKagAnswer", "SecretWaAnswer")
    )
    assert all(secret in full_text for secret in ("Secret prompt", "SecretWaAnswer"))
    assert json.loads(full_text) == report
