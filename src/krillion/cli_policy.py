"""Frontier models as a policy, through the command-line app of each company.

Every try is one new process and one new conversation, with tools, web search and the user's
personal instructions switched off. Answers are saved as they arrive, so a run that stops (for
example at a usage limit) continues where it left off.
"""

import json
import os
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

ATTEMPTS = 3
BACKOFF_S = 20.0
TIMEOUT_S = 300.0
SYSTEM_PROMPT = "You are a helpful assistant."

# With the code-mode host off, any tool call Codex still makes fails instead of running.
_CODEX_OFF = [
    "shell_tool",
    "unified_exec",
    "sleep_tool",
    "tool_suggest",
    "apps",
    "browser_use",
    "browser_use_external",
    "browser_use_full_cdp_access",
    "in_app_browser",
    "computer_use",
    "code_mode_host",
    "image_generation",
    "multi_agent",
    "plugins",
    "goals",
    "hooks",
    "skill_mcp_dependency_install",
    "shell_snapshot",
    "defer_async_user_messaging",
    "model_catalog_in_context",
]


class CallFailed(RuntimeError):
    """The app gave no usable answer."""


@dataclass(frozen=True)
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    used_tool: bool


def _events(stdout: str) -> list[dict]:
    return [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]


def parse_claude(stdout: str) -> Reply:
    events = _events(stdout)
    if not events or events[-1].get("is_error", True):
        raise CallFailed(str(events[-1].get("result") if events else stdout)[-500:])
    event = events[-1]
    usage = event["usage"]
    read = sum(
        usage.get(k, 0)
        for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    )
    return Reply(event["result"], read, usage["output_tokens"], event["num_turns"] > 1)


def parse_codex(stdout: str) -> Reply:
    events = _events(stdout)
    items = [e["item"] for e in events if e["type"] == "item.completed"]
    answers = [
        i["text"]
        for i in items
        if i["type"] == "agent_message" and i.get("phase") != "commentary"
    ]
    done = [e for e in events if e["type"] == "turn.completed"]
    if not answers or not done:
        raise CallFailed(stdout[-500:])
    usage = done[-1]["usage"]
    used_tool = any(i["type"] not in ("agent_message", "reasoning", "error") for i in items)
    return Reply(answers[-1], usage["input_tokens"], usage["output_tokens"], used_tool)


def _claude_command(model: str, effort: str, home: Path) -> tuple[list[str], dict[str, str]]:
    command = ["claude", "-p", "--model", model, "--effort", effort, "--safe-mode", "--no-chrome"]
    command += ["--tools", "", "--strict-mcp-config", "--disable-slash-commands"]
    command += ["--no-session-persistence", "--system-prompt", SYSTEM_PROMPT]
    command += ["--output-format", "json"]
    return command, {"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_AUTOUPDATER": "1"}


def _codex_command(model: str, effort: str, home: Path) -> tuple[list[str], dict[str, str]]:
    # A home of its own hides the user's AGENTS.md, skills and config. Only the login is shared.
    (home / ".codex").mkdir(parents=True, exist_ok=True)
    login = home / ".codex" / "auth.json"
    if not login.is_symlink():
        login.symlink_to(Path.home() / ".codex" / "auth.json")
    instructions = home / "instructions.md"
    instructions.write_text(SYSTEM_PROMPT)
    command = ["codex", "exec", "-m", model, "--effort", effort, "--json", "--ephemeral"]
    command += ["-c", f"model_instructions_file={json.dumps(str(instructions))}"]
    command += ["--ignore-rules", "--skip-git-repo-check", "-s", "read-only"]
    command += ["--web-search", "disabled", "--no-subagents", "--no-read-memories"]
    command += [arg for feature in _CODEX_OFF for arg in ("--disable", feature)]
    return [*command, "-"], {"HOME": str(home)}


CLIS: dict[str, tuple[Callable, Callable[[str], Reply]]] = {
    "claude": (_claude_command, parse_claude),
    "codex": (_codex_command, parse_codex),
}


class CLIPolicy:
    """Answers states with one model. Every accepted reply is appended to `calls`."""

    def __init__(self, cli: str, model: str, effort: str, calls: Path, workers: int = 4):
        self.calls = Path(calls)
        self.calls.parent.mkdir(parents=True, exist_ok=True)
        self.workers = workers
        build, self._parse = CLIS[cli]
        home = (self.calls.parent / f"home_{cli}").resolve()
        self._command, extra = build(model, effort, home)
        self._env = {k: os.environ[k] for k in ("HOME", "PATH", "USER")} | {"TERM": "dumb"} | extra
        self._lock = threading.Lock()
        self._saved: dict[str, str] = {}
        if self.calls.exists():
            for line in self.calls.read_text(encoding="utf-8").split("\n"):
                if line:
                    row = json.loads(line)
                    self._saved[row["state"]] = row["text"]

    def answer(self, states: list[str]) -> list[str]:
        with ThreadPoolExecutor(self.workers) as pool:
            futures = [pool.submit(self._answer_one, state) for state in states]
            try:
                return [future.result() for future in futures]
            except CallFailed:
                pool.shutdown(cancel_futures=True)
                raise

    def _answer_one(self, state: str) -> str:
        if state in self._saved:
            return self._saved[state]
        for attempt in range(1, ATTEMPTS + 1):
            start = time.time()
            try:
                reply = self._ask(state)
                if reply.used_tool:
                    raise CallFailed("the model used a tool")
                break
            except CallFailed:
                if attempt == ATTEMPTS:
                    raise
                time.sleep(BACKOFF_S * attempt)
        row = {"state": state, "seconds": round(time.time() - start, 2), **asdict(reply)}
        with self._lock, self.calls.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            self._saved[state] = reply.text
        return reply.text

    def _ask(self, state: str) -> Reply:
        with tempfile.TemporaryDirectory() as empty:
            try:
                done = subprocess.run(
                    self._command,
                    input=state,
                    capture_output=True,
                    encoding="utf-8",
                    env=self._env,
                    cwd=empty,
                    timeout=TIMEOUT_S,
                    check=False,
                )
            except subprocess.TimeoutExpired as err:
                raise CallFailed(f"no answer after {TIMEOUT_S:.0f} s") from err
        try:
            return self._parse(done.stdout)
        except CallFailed as err:
            raise CallFailed(f"{err} {done.stderr[-500:]}") from err
