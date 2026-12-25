"""Build data/prompts.parquet, data/answers.parquet and results/crosscheck.json.

Crawls krillionanswersguide.com politely (one request per second, robots.txt obeyed, every
response cached gzip-compressed under data/raw/kag/, so a rerun only fetches what is missing)
and reads the cached wordanswer.today pages without any network access.
"""

import argparse
from pathlib import Path

from krillion.data import build, kag

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORDANSWER = Path.home() / "Documents" / "krillion-model" / "data" / "raw"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wordanswer-src",
        type=Path,
        default=DEFAULT_WORDANSWER,
        help="directory holding the cached krillion-answers__*.html.gz pages",
    )
    args = parser.parse_args()
    build.build(ROOT, args.wordanswer_src, kag.Fetcher(ROOT / "data" / "raw" / "kag"))


if __name__ == "__main__":
    main()
