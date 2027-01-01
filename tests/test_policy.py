from krillion.game import AnswerSet, Episode
from krillion.policy import NoRepeatPolicy
from krillion.prompts import render_state


class Fixed:
    """Returns the given answers in order and keeps the states it was asked for."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.asked = []

    def answer(self, states):
        self.asked += states
        return [self.answers.pop(0) for _ in states]


def state(*tries):
    episode = Episode("Name a soda", AnswerSet.from_rows([("Mountain Dew", "rare")]))
    for answer in tries:
        episode.submit(answer)
    return render_state(episode.prompt_text, episode.tries, episode.tries_left)


def test_new_answers_are_not_sampled_again():
    sampler = Fixed()
    policy = NoRepeatPolicy(Fixed("Fanta", "Sprite"), sampler)
    assert policy.answer([state(), state("Fanta")]) == ["Fanta", "Sprite"]
    assert sampler.asked == []


def test_a_repeat_becomes_the_most_common_untried_sample():
    sampler = Fixed("Fanta", "fanta!", "The Fanta", "Crush", "Sprite", "sprite", "", "Pepsi")
    policy = NoRepeatPolicy(Fixed("Coke", "FANTA"), sampler)
    repeat = state("Pepsi", "Fanta")
    assert policy.answer([state("Fanta"), repeat]) == ["Coke", "Sprite"]
    assert sampler.asked == [repeat] * 8


def test_a_repeat_stays_when_every_sample_was_tried():
    policy = NoRepeatPolicy(Fixed("Fanta"), Fixed(*["Fanta"] * 8))
    assert policy.answer([state("Fanta")]) == ["Fanta"]


def test_confirming_a_correction_is_not_a_repeat():
    asked_back = state("Mountain Deww")
    assert "did you mean" in asked_back
    policy = NoRepeatPolicy(Fixed("Mountain Deww"), Fixed())
    assert policy.answer([asked_back]) == ["Mountain Deww"]
