import pytest

from krillion.game import TIER_POINTS, AnswerSet, Episode, K
from krillion.prompts import RULES, render_state

ROWS = [
    ("Selters", "krillion"),
    ("Wellhead Brewery", "deepcut"),
    ("7 Up", "schooler"),
    ("Coke", "plankton"),
    ("coke", "rare"),
    ("Geyser", "deepcut"),
]


@pytest.fixture
def answers() -> AnswerSet:
    return AnswerSet.from_rows(ROWS)


def test_constants():
    assert K == 5
    assert TIER_POINTS == {
        "krillion": 100,
        "deepcut": 85,
        "rare": 60,
        "schooler": 30,
        "tooclever": 15,
        "plankton": 10,
    }


def test_exact(answers):
    m = answers.match("selters")
    assert (m.kind, m.points, m.how, m.answer, m.tier) == (
        "accept",
        100,
        "exact",
        "Selters",
        "krillion",
    )


def test_plural_of_a_listed_singular_is_accepted(answers):
    m = answers.match("geysers")
    assert (m.kind, m.how, m.answer, m.points) == ("accept", "variant", "Geyser", 85)


def test_exact_beats_plural():
    a = AnswerSet.from_rows([("Cats", "plankton"), ("Cat", "krillion")])
    assert a.match("cats").points == 10


def test_plural_highest_points_wins():
    a = AnswerSet.from_rows([("Axe", "plankton"), ("Ax", "krillion")])
    assert a.match("axes").points == 100


@pytest.mark.parametrize(
    ("text", "answer"), [("King", "Kings"), ("City", "Cities"), ("Voice message", "Voice messages")]
)
def test_singular_of_a_listed_plural_is_accepted(text, answer):
    m = AnswerSet.from_rows([(answer, "deepcut")]).match(text)
    assert (m.kind, m.how, m.answer) == ("accept", "variant", answer)


@pytest.mark.parametrize(("text", "answer"), [("KitKat", "Kit Kat"), ("V-Sync", "VSync")])
def test_spacing_does_not_matter(text, answer):
    m = AnswerSet.from_rows([(answer, "deepcut")]).match(text)
    assert (m.kind, m.how, m.answer, m.points) == ("accept", "fuzzy", answer, 85)


def test_spacing_collision_higher_tier_wins():
    a = AnswerSet.from_rows([("Kit Kat", "krillion"), ("Ki tKat", "plankton")])
    assert a.match("KitKat").points == 100


def test_correction(answers):
    m = answers.match("Wellhed Brewery")
    assert (m.kind, m.answer, m.points, m.how) == ("correction", "Wellhead Brewery", 0, "fuzzy")


def test_exact_collision_higher_tier_wins(answers):
    assert answers.match("coke").points == 60


@pytest.mark.parametrize(
    ("text", "answer"),
    [("Water balloon", "Weather balloon"), ("Cambridge University", "Amridge University")],
)
def test_similar_name_of_another_thing_is_a_miss(text, answer):
    assert AnswerSet.from_rows([(answer, "deepcut")]).match(text).kind == "miss"


def test_short_submission_never_fuzzy(answers):
    assert answers.match("Coak").kind == "miss"


def test_short_key_never_fuzzy_target():
    a = AnswerSet.from_rows([("Pepsi", "rare"), ("Selters", "krillion")])
    m = a.match("Pepsii")
    assert m.kind == "miss"


def test_miss(answers):
    m = answers.match("Zzzyx Soda")
    assert (m.kind, m.answer, m.tier, m.points, m.how) == ("miss", None, None, 0, "none")


def test_miss_feedback_and_state(answers):
    ep = Episode("Name a soda", answers)
    fb = ep.submit("Zzzyx Soda")
    assert fb == 'Try 1: "Zzzyx Soda" - no echo.'
    assert not ep.done and ep.tries_left == 4 and ep.points == 0 and ep.locked is None
    t = ep.tries[0]
    assert (t.raw, t.cleaned, t.kind, t.matched, t.how) == (
        "Zzzyx Soda",
        "Zzzyx Soda",
        "miss",
        None,
        "none",
    )


def test_correction_confirm_with_original(answers):
    ep = Episode("p", answers)
    ep.submit("Zzzyx Soda")
    fb = ep.submit("Wellhed Brewery")
    assert fb == (
        'Try 2: "Wellhed Brewery" - did you mean "Wellhead Brewery"? '
        "Submit it again to confirm, or try something else."
    )
    t = ep.tries[1]
    assert (t.kind, t.matched, t.how) == ("correction", "Wellhead Brewery", "fuzzy")
    assert not ep.done and ep.points == 0
    fb = ep.submit("Wellhed Brewery")
    assert fb == 'Try 3: "Wellhed Brewery" - accepted: Deep Cut (85 points).'
    assert ep.done and ep.points == 85 and ep.tries_left == 2
    t = ep.tries[2]
    assert (t.kind, t.matched, t.how) == ("accept", "Wellhead Brewery", "fuzzy")
    assert ep.locked is not None and ep.locked.tier == "deepcut"


def test_correction_confirm_with_suggestion(answers):
    ep = Episode("p", answers)
    ep.submit("Wellhed Brewery")
    ep.submit("wellhead brewery")
    assert ep.done and ep.points == 85
    assert ep.tries[1].how == "fuzzy"


def test_correction_discarded_by_other_submission(answers):
    ep = Episode("p", answers)
    ep.submit("Wellhed Brewery")
    ep.submit("Zzzyx Soda")
    ep.submit("Wellhed Brewery")
    assert ep.tries[2].kind == "correction"
    assert not ep.done


def test_correction_replaced_by_new_correction(answers):
    ep = Episode("p", answers)
    ep.submit("Wellhed Brewery")
    ep.submit("Wellhead Brewry")
    assert ep.tries[1].kind == "correction"
    assert ep.tries[1].matched == "Wellhead Brewery"
    ep.submit("Wellhead Brewry")
    assert ep.done and ep.points == 85


def test_correction_discarded_then_exact_accepts(answers):
    ep = Episode("p", answers)
    ep.submit("Wellhed Brewery")
    ep.submit("Selters")
    assert ep.done and ep.points == 100 and ep.tries[1].how == "exact"


def test_five_misses(answers):
    ep = Episode("p", answers)
    for _ in range(5):
        ep.submit("Zzzyx Soda")
    assert ep.done and ep.points == 0 and ep.tries_left == 0 and ep.locked is None
    with pytest.raises(ValueError):
        ep.submit("Selters")


def test_repeated_miss_consumes_try(answers):
    ep = Episode("p", answers)
    ep.submit("Zzzyx Soda")
    ep.submit("Zzzyx Soda")
    assert ep.tries_left == 3


def test_submit_after_accept_raises(answers):
    ep = Episode("p", answers)
    ep.submit("Selters")
    with pytest.raises(ValueError):
        ep.submit("Selters")


def test_accept_feedback_display_names():
    names = {
        "krillion": "One in a Krillion",
        "deepcut": "Deep Cut",
        "rare": "Rare",
        "schooler": "Schooler",
        "tooclever": "Too Clever",
        "plankton": "Plankton",
    }
    for tier, name in names.items():
        ep = Episode("p", AnswerSet.from_rows([("Thing", tier)]))
        fb = ep.submit("thing")
        assert fb == f'Try 1: "thing" - accepted: {name} ({TIER_POINTS[tier]} points).'


def test_empty_submission_is_miss(answers):
    ep = Episode("p", answers)
    fb = ep.submit("   \n")
    assert fb == 'Try 1: "" - no echo.'
    assert ep.tries_left == 4 and ep.tries[0].cleaned == "" and ep.tries[0].matched is None


@pytest.mark.parametrize("text", ["", "!!!"])
def test_empty_text_does_not_match_the_answer_s(text):
    assert AnswerSet.from_rows([("S", "rare")]).match(text).kind == "miss"


def test_feedback_quotes_cleaned_text(answers):
    ep = Episode("p", answers)
    fb = ep.submit('**"Zzzyx Soda"**\nbecause')
    assert fb == 'Try 1: "Zzzyx Soda" - no echo.'
    assert ep.tries[0].raw.startswith("**")


def test_render_state_with_tries(answers):
    ep = Episode("Name a soda", answers)
    ep.submit("Zzzyx Soda")
    out = render_state(ep.prompt_text, ep.tries, ep.tries_left)
    assert out == (
        RULES + "\n\nPrompt: Name a soda\n\n"
        'Try 1: "Zzzyx Soda" - no echo.\n\n'
        "Tries left: 4\nYour answer:"
    )


def test_render_state_without_tries():
    out = render_state("Name a soda", [], 5)
    assert out == RULES + "\n\nPrompt: Name a soda\n\nTries left: 5\nYour answer:"
    assert "Try 1" not in out
    assert all(line == line.rstrip() for line in out.splitlines())


def test_rules_text():
    assert RULES.startswith("You are playing Krillion.")
    assert RULES.endswith("Reply with only your answer.")
    assert (
        "One in a Krillion 100, Deep Cut 85, Rare 60, Schooler 30, Too Clever 15, Plankton 10."
        in RULES
    )
