import json

import pytest

from krillion import cli_policy
from krillion.cli_policy import CLIPolicy, Reply, parse_agy, parse_claude, parse_codex


def lines(*events):
    return "\n".join(["a warning that is not JSON", *map(json.dumps, events)])


def test_parse_claude_reads_text_and_tokens():
    out = lines(
        {
            "is_error": False,
            "result": "Selters",
            "num_turns": 1,
            "usage": {
                "input_tokens": 2,
                "cache_creation_input_tokens": 700,
                "cache_read_input_tokens": 10,
                "output_tokens": 5,
            },
        }
    )
    assert parse_claude(out) == Reply("Selters", 712, 5, used_tool=False)


def test_parse_claude_flags_tools_and_errors():
    usage = {"input_tokens": 1, "output_tokens": 1}
    ok = {"is_error": False, "result": "x", "num_turns": 2, "usage": usage}
    assert parse_claude(lines(ok)).used_tool
    searched = usage | {"server_tool_use": {"web_search_requests": 1}}
    assert parse_claude(lines(ok | {"num_turns": 1, "usage": searched})).used_tool
    with pytest.raises(cli_policy.CallFailed, match="limit reached"):
        parse_claude(lines({"is_error": True, "result": "limit reached", "usage": usage}))


def message(text, phase="final_answer"):
    return {"type": "item.completed", "item": {"type": "agent_message", "text": text, "phase": phase}}


DONE = {"type": "turn.completed", "usage": {"input_tokens": 9, "output_tokens": 3}}


def test_parse_codex_takes_the_final_answer():
    warning = {"type": "item.completed", "item": {"type": "error", "message": "no code mode"}}
    out = lines(warning, message("thinking about it", "commentary"), message("Selters"), DONE)
    assert parse_codex(out) == Reply("Selters", 9, 3, used_tool=False)


def test_parse_codex_flags_tools_and_unfinished_turns():
    tool = {"type": "item.completed", "item": {"type": "command_execution"}}
    assert parse_codex(lines(tool, message("Selters"), DONE)).used_tool
    started = {"type": "item.started", "item": {"type": "web_search"}}
    assert parse_codex(lines(started, message("Selters"), DONE)).used_tool
    with pytest.raises(cli_policy.CallFailed):
        parse_codex(lines({"type": "turn.failed", "error": {"message": "limit reached"}}))


def step(kind):
    return {"event": "step_update", "step_update": {"step_type": kind, "state": "DONE"}}


def test_parse_agy():
    usage = {"input_tokens": 9, "output_tokens": 3, "cache_read_tokens": 2}
    ok = {"event": "result", "result": {"status": "SUCCESS", "response": "Mars\n", "usage": usage}}
    steps = [step("user_input"), step("agent_response")]
    assert parse_agy(lines(*steps, ok)) == Reply("Mars", 11, 3, used_tool=False)
    assert parse_agy(lines(*steps, step("tool"), ok)).used_tool
    with pytest.raises(cli_policy.CallFailed, match="limit reached"):
        parse_agy(lines({"event": "result", "result": {"status": "ERROR", "error": "limit reached"}}))


def policy(tmp_path, monkeypatch, replies):
    replies = iter(replies)
    asked = []

    def ask(self, state):
        asked.append(state)
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(CLIPolicy, "_ask", ask)
    monkeypatch.setattr(cli_policy.time, "sleep", lambda s: None)
    made = CLIPolicy("claude", "m", "medium", tmp_path / "calls.jsonl", workers=1)
    return made, asked


def test_saved_answers_are_not_asked_again(tmp_path, monkeypatch):
    first, _ = policy(tmp_path, monkeypatch, [Reply("a", 1, 1, False), Reply("b", 1, 1, False)])
    assert first.answer(["s1", "s2"]) == ["a", "b"]
    second, asked = policy(tmp_path, monkeypatch, [Reply("c", 1, 1, False)])
    assert second.answer(["s2", "s3", "s1"]) == ["b", "c", "a"]
    assert asked == ["s3"]


def test_failed_calls_and_tool_use_are_asked_again(tmp_path, monkeypatch):
    replies = [cli_policy.CallFailed("busy"), Reply("x", 1, 1, True), Reply("a", 1, 1, False)]
    made, asked = policy(tmp_path, monkeypatch, replies)
    assert made.answer(["s"]) == ["a"]
    assert asked == ["s"] * 3


def test_three_failures_stop_the_run_but_keep_finished_answers(tmp_path, monkeypatch):
    replies = [Reply("a", 1, 1, False), *[cli_policy.CallFailed("limit reached")] * 3]
    made, _ = policy(tmp_path, monkeypatch, replies)
    with pytest.raises(cli_policy.CallFailed, match="limit reached"):
        made.answer(["s1", "s2"])
    again, asked = policy(tmp_path, monkeypatch, [Reply("b", 1, 1, False)])
    assert again.answer(["s1", "s2"]) == ["a", "b"]
    assert asked == ["s2"]


def test_half_a_line_from_a_killed_run_is_asked_again(tmp_path, monkeypatch):
    first, _ = policy(tmp_path, monkeypatch, [Reply("a", 1, 1, False)])
    first.answer(["s1"])
    with first.calls.open("a") as f:
        f.write('{"state": "s2", "te')
    second, _ = policy(tmp_path, monkeypatch, [Reply("b", 1, 1, False)])
    assert second.answer(["s1", "s2"]) == ["a", "b"]
    third, asked = policy(tmp_path, monkeypatch, [])
    assert third.answer(["s1", "s2"]) == ["a", "b"]
    assert asked == []
