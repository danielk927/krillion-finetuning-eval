"""Rendering of the single user message every model backend sees before each try."""

from krillion.game import Try

RULES = """You are playing Krillion. Each prompt asks you to name something.
Your answer only counts if it is in the game's answer list. Rarer accepted answers score more:
One in a Krillion 100, Deep Cut 85, Rare 60, Schooler 30, Too Clever 15, Plankton 10.
You get 5 tries per prompt. The first accepted answer locks in its points and ends the prompt, even if it is common.
An answer that is not in the list ("no echo") costs a try but no points. If nothing is accepted after 5 tries, you score 0.
Reply with only your answer."""


def render_state(prompt_text: str, tries: list[Try], tries_left: int) -> str:
    parts = [RULES, f"Prompt: {prompt_text}"]
    if tries:
        parts.append("\n".join(t.feedback for t in tries))
    parts.append(f"Tries left: {tries_left}\nYour answer:")
    return "\n\n".join(parts)
