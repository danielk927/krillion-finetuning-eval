from dataclasses import dataclass

from krillion.game import Try


@dataclass
class EpisodeRecord:
    prompt_id: str
    episode: int
    points: int
    tries: list[Try]
    states: list[str]
