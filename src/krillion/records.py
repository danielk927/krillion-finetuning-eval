import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from krillion.game import Try


@dataclass
class EpisodeRecord:
    prompt_id: str
    episode: int
    points: int
    tries: list[Try]
    states: list[str]


def dump_records(records: list[EpisodeRecord], path: Path | str) -> None:
    """Write one JSON object per line. The file is replaced atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def load_records(path: Path | str) -> list[EpisodeRecord]:
    records = []
    # Iterating the file splits on newlines only; str.splitlines would also split on U+2028.
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            row["tries"] = [Try(**t) for t in row["tries"]]
            records.append(EpisodeRecord(**row))
    return records
