"""Answer normalization, singular/plural variants and raw model output cleaning."""

import re
import unicodedata

MAX_ANSWER_CHARS = 256

_APOSTROPHES = str.maketrans("", "", "'’‘ʻ")
_LETTER_FOLDS = str.maketrans(
    {"ł": "l", "ø": "o", "ß": "ss", "æ": "ae", "œ": "oe", "đ": "d", "ð": "d", "þ": "th"}
)
_NON_ALNUM = re.compile(r"[^0-9a-z]+")
_ARTICLE = re.compile(r"^(?:the|a|an) (?=\S)")

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
_ANSWER_PREFIX = re.compile(r"^(?:final answer|answer)\s*:\s*", re.IGNORECASE)
_WRAPPERS = "*_`\"'“”"
_TRAILING = ".!"


def normalize(text: str) -> str:
    """Fold accents and case, turn punctuation into spaces and drop a leading article."""
    decomposed = unicodedata.normalize("NFKD", text)
    folded = "".join(c for c in decomposed if not unicodedata.combining(c)).lower()
    folded = folded.translate(_LETTER_FOLDS).translate(_APOSTROPHES).replace("&", " and ")
    collapsed = _NON_ALNUM.sub(" ", folded).strip()
    return _ARTICLE.sub("", collapsed)


def variants(norm: str) -> list[str]:
    """Return `norm` followed by its singular and plural forms (last word only)."""
    head, _, last = norm.rpartition(" ")
    prefix = f"{head} " if head else ""
    forms = [last]
    if last.endswith("ies") and len(last) > 3:
        forms.append(last[:-3] + "y")
    if last.endswith(("ses", "xes", "zes", "ches", "shes", "oes")):
        forms.append(last[:-2])
    if last.endswith("s") and not last.endswith("ss") and len(last) > 1:
        forms.append(last[:-1])
    if last.endswith("y") and len(last) > 1 and last[-2] not in "aeiou":
        forms.append(last[:-1] + "ies")
    if last.endswith(("s", "x", "z", "ch", "sh")):
        forms.append(last + "es")
    forms.append(last + "s")
    out: list[str] = []
    for form in forms:
        candidate = prefix + form
        if form and candidate not in out:
            out.append(candidate)
    return out or [norm]


def clean_output(raw: str) -> str:
    """Reduce raw model output to a single answer string."""
    text = _THINK_BLOCK.sub("", raw)
    text = text.split("<think>", 1)[0]
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    while True:
        stripped = _ANSWER_PREFIX.sub("", line).strip(_WRAPPERS + _TRAILING + " \t").strip()
        if stripped == line:
            break
        line = stripped
    return line[:MAX_ANSWER_CHARS]
