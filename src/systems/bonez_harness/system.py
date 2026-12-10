"""Bonez harness system: the shipping `bonez` CLI, with Bonez memory through the gateway.

Every `respond()` runs one `bonez run --format json` turn. One Bonez session serves one benchmark instance:
the first turn of an instance starts a session and later turns continue it with `--session`. The harness
runs with its normal System Model plugin against a real Bonez gateway, so whatever the product learns from
a session (the session learner behind `/memory/capture`, `memory_save`, skills, rules) is what this system
learns, and whatever the product recalls (the seed, on-touch, the System Model tools) is what it recalls.

The agent acts ONLY through the benchmark: the harness's own shell, file, browser and web tools are removed
from the session, so every command runs in the task's container and is counted. What stays is the reply
channel and, in the memory arm, the Bonez memory and System Model tools.

`reset()` starts a new run: a new memory scope from `scope_cmd` (a command printing a JSON scope: gateway
URL, conductor URL, bearer, org), a fresh local profile, and a fresh recording proxy. `memory=False` is the
matched no-memory arm: same CLI, same model, same prompt, but the proxy shows no memories and drops every
capture, and the memory-writing and System Model tools are removed.

Response parsing and the one-shot repair turn follow the `claude` system.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from ...interface import (
    ContinualLearningSystem,
    Observation,
    Query,
    Response,
    observation_marks_instance_complete,
)
from ...registry import register_system
from ...usage import build_usage_event
from ..claude.system import _parse_action_text
from ..utils.structured_output import schema_to_prompt_instruction
from .proxy import GatewayProxy

logger = logging.getLogger(__name__)

#: The harness's local tools. Removed in both arms: the benchmark's container is the only place a command runs.
LOCAL_TOOLS = (
    "bash",
    "read",
    "write",
    "edit",
    "grep",
    "find",
    "glob",
    "ls",
    "list",
    "task",
    "git_diff",
    "git_commit",
    "checkout_repository",
    "webfetch",
    "websearch",
    "browser_*",
    "monitor_*",
    "Agent",
    "get_subagent_result",
    "steer_subagent",
    "share_image",
    "show",
    "publish",
    "vendor_file",
    "vendor_operation_status",
    "setup_config",
    "tool_search",
    "todowrite",
    "vault",
)
#: Bonez memory and System Model tools. Kept in the memory arm, removed in the no-memory arm.
MEMORY_TOOLS = (
    "memory_save",
    "system_model_schema",
    "system_model_query",
    "system_model_search",
    "system_model_fetch",
    "system_model_history",
    "skill",
    "skill_save",
    "rule_create",
    "rule_write",
)
#: Env a local harness would otherwise use to reach a model or an org around the gateway.
_SCRUBBED_ENV_PREFIXES = ("BONEZ_", "OPENCODE_", "XDG_", "AWS_")
_SCRUBBED_ENV_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET")

_REPO_RE = re.compile(r"^Repository:\s*(\S+)\s*$", re.M)
_CITATION_RE = re.compile(r"\[([^\]\n]+)\]\((~[0-9a-f]{8,32})\)", re.I)

_DEFAULT_OUTCOME_PROMPT = (
    "This issue is closed; no more commands will run for it. Outcome: {outcome}\n"
    'Reply with the JSON object {{"thought": "<one line>", "command": "true"}}.'
)


class BudgetExceeded(RuntimeError):
    """The shared spend ledger is over its cap: stop rather than spend more."""


def _events(stdout: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue  # the harness prints a few plain lines (e.g. "[substrate] ...") on stdout
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            logger.warning("skipping malformed event line: %.120s", line)
    return events


def _reply_text(events: list[dict[str, Any]]) -> str:
    """The agent's reply: its text parts and anything it sent with `send_message`, in order."""
    parts: list[str] = []
    for event in events:
        part = event.get("part") or {}
        if event.get("type") == "text" and isinstance(part.get("text"), str):
            parts.append(part["text"])
        elif event.get("type") == "tool_use" and part.get("tool") == "send_message":
            text = ((part.get("state") or {}).get("input") or {}).get("text")
            if isinstance(text, str):
                parts.append(text)
    return "\n".join(p for p in parts if p.strip())


def _tool_calls(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    calls = []
    for event in events:
        part = event.get("part") or {}
        if event.get("type") == "tool_use":
            state = part.get("state") or {}
            calls.append(
                {
                    "tool": part.get("tool"),
                    "status": state.get("status"),
                    "input": state.get("input"),
                    "output": str(state.get("output") or "")[:20000],
                }
            )
    return calls


def _usage(events: list[dict[str, Any]]) -> dict[str, Any]:
    out = {
        "input": 0,
        "output": 0,
        "reasoning": 0,
        "cache_read": 0,
        "cache_write": 0,
        "cost_usd": 0.0,
    }
    for event in events:
        part = event.get("part") or {}
        if event.get("type") != "step_finish":
            continue
        tokens = part.get("tokens") or {}
        cache = tokens.get("cache") or {}
        out["input"] += int(tokens.get("input") or 0)
        out["output"] += int(tokens.get("output") or 0)
        out["reasoning"] += int(tokens.get("reasoning") or 0)
        out["cache_read"] += int(cache.get("read") or 0)
        out["cache_write"] += int(cache.get("write") or 0)
        out["cost_usd"] += float(part.get("cost") or 0.0)
    return out


def _errors(events: list[dict[str, Any]]) -> list[str]:
    return [str(e.get("error")) for e in events if e.get("type") == "error"]


class _Ledger:
    """Spend shared by every run process of a pilot, in one locked JSON file.

    `{"agent_usd": <the harness turns' own cost>, "server_usd": {<run_key>: <that run's server-side cost>},
    "total_usd": ..., "updated_at": ...}`. Agent spend is added turn by turn; a run's server spend (capture review,
    session learner: what the product spends on the run's sessions after the turn) is SET from `server_cost_cmd`,
    which reads it after the fact. The cap applies to the total, less a reserve for server spend not yet reported.
    """

    def __init__(
        self, path: Optional[str], cap: Optional[float], reserve: float = 0.0
    ) -> None:
        self.path = Path(path) if path else None
        self.cap = cap
        self.reserve = reserve

    def _update(
        self, *, agent_delta: float = 0.0, server: tuple[str, float] | None = None
    ) -> dict:
        if self.path is None:
            return {"agent_usd": 0.0, "server_usd": {}, "total_usd": 0.0}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a+", encoding="utf-8") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            fh.seek(0)
            raw = fh.read().strip()
            state = json.loads(raw) if raw else {}
            state.setdefault("agent_usd", 0.0)
            state.setdefault("server_usd", {})
            if agent_delta or server is not None:
                state["agent_usd"] = round(float(state["agent_usd"]) + agent_delta, 6)
                if server is not None:
                    state["server_usd"][server[0]] = round(server[1], 6)
                state["total_usd"] = round(
                    state["agent_usd"] + sum(state["server_usd"].values()), 6
                )
                state["updated_at"] = time.time()
                fh.seek(0)
                fh.truncate()
                fh.write(json.dumps(state))
            state["total_usd"] = round(
                float(state["agent_usd"]) + sum(state["server_usd"].values()), 6
            )
            fcntl.flock(fh, fcntl.LOCK_UN)
        return state

    def total(self) -> float:
        return float(self._update()["total_usd"])

    def check(self) -> None:
        if self.cap is None:
            return
        total = self.total()
        if total + self.reserve >= self.cap:
            raise BudgetExceeded(
                f"pilot spend ledger {self.path}: ${total:.2f} spent (agent + server) plus a "
                f"${self.reserve:.2f} reserve reaches the ${self.cap:.2f} cap"
            )

    def add(self, usd: float) -> float:
        return float(self._update(agent_delta=usd)["total_usd"])

    def set_server(self, run_key: str, usd: float) -> float:
        return float(self._update(server=(run_key, usd))["total_usd"])


@register_system("bonez_harness")
class BonezHarnessSystem(ContinualLearningSystem):
    """The shipping Bonez harness CLI (`bonez run`), with or without Bonez memory."""

    supports_baseline = True

    def __init__(
        self,
        model: str = "bonez/openai/gpt-5.4",
        name: str = "bonez_harness",
        memory: bool = True,
        scope_cmd: Optional[str] = None,
        harness_dir: Optional[str] = None,
        bonez_bin: Optional[str] = None,
        variant: Optional[str] = None,
        turn_timeout: int = 900,
        report_outcome: bool = True,
        outcome_prompt: str = _DEFAULT_OUTCOME_PROMPT,
        trace_dir: Optional[str] = None,
        budget_usd: Optional[float] = None,
        budget_file: Optional[str] = None,
        probe_interval_s: float = 60.0,
        retry_backoff_s: float = 15.0,
        turn_attempts: int = 5,
        server_cost_cmd: Optional[str] = None,
        prepare_cmd: Optional[str] = None,
        prepare_timeout_s: float = 3600.0,
        server_cost_interval_s: float = 120.0,
        budget_reserve_usd: float = 3.0,
        notes: Optional[dict[str, Any]] = None,
    ):
        if isinstance(memory, str):
            memory = memory.strip().lower() not in ("0", "false", "off", "no")
        self._name = name
        self._model = model
        self._memory = bool(memory)
        self._scope_cmd = scope_cmd or os.environ.get("CLB_BONEZ_SCOPE_CMD")
        if not self._scope_cmd:
            raise ValueError(
                "scope_cmd (or CLB_BONEZ_SCOPE_CMD) must name a command that prints a JSON scope"
            )
        self._harness_dir = harness_dir or os.environ.get("CLB_BONEZ_HARNESS_DIR")
        self._bonez_bin = bonez_bin or os.environ.get("CLB_BONEZ_BIN")
        if not self._harness_dir and not self._bonez_bin:
            self._bonez_bin = shutil.which("bonez")
        if not self._harness_dir and not self._bonez_bin:
            raise ValueError(
                "set harness_dir (a bonez-core checkout) or bonez_bin (an installed `bonez`)"
            )
        self._variant = variant
        self._turn_timeout = int(turn_timeout)
        self._report_outcome = bool(report_outcome)
        self._outcome_prompt = outcome_prompt
        self._trace_root = Path(
            trace_dir
            or os.environ.get("CLB_BONEZ_TRACE_DIR")
            or tempfile.mkdtemp(prefix="clb_bonez_")
        )
        cap = (
            budget_usd
            if budget_usd is not None
            else os.environ.get("CLB_BONEZ_BUDGET_USD")
        )
        self._ledger = _Ledger(
            budget_file or os.environ.get("CLB_BONEZ_BUDGET_FILE"),
            float(cap) if cap else None,
            reserve=float(budget_reserve_usd),
        )
        self._prepare_cmd = prepare_cmd or os.environ.get("CLB_BONEZ_PREPARE_CMD")
        self._prepare_timeout = float(prepare_timeout_s)
        self._prepared: dict[str, dict[str, Any]] = {}
        self._server_cost_cmd = server_cost_cmd or os.environ.get(
            "CLB_BONEZ_SERVER_COST_CMD"
        )
        self._server_cost_interval = float(server_cost_interval_s)
        self._server_thread: threading.Thread | None = None
        self._run_started_at = 0.0
        self._probe_interval = float(probe_interval_s)
        self._retry_backoff = float(retry_backoff_s)
        self._turn_attempts = max(1, int(turn_attempts))
        self._notes = dict(notes or {})
        self._harness_sha = self._git_sha()

        self._proxy: GatewayProxy | None = None
        self._probe_stop = threading.Event()
        self._probe_thread: threading.Thread | None = None
        self._scope: dict[str, Any] = {}
        self._run_key = ""
        self._run_dir = self._trace_root
        self._started = False
        self._reset_run_state()
        # The scope (possibly a new org) is made on the first reset() or respond(), not here: the framework builds
        # and probes systems it never runs.

    # -- run lifecycle ---------------------------------------------------------------------------

    def _git_sha(self) -> str | None:
        if not self._harness_dir:
            return None
        try:
            out = subprocess.run(
                ["git", "-C", self._harness_dir, "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return out.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            return None

    def _reset_run_state(self) -> None:
        self._prepared = {}
        self._session_id: str | None = None
        self._instance: tuple[Any, Any] | None = None
        self._repo: str | None = None
        self._pending_feedback: str | None = None
        self._interaction_count = 0
        self._turns = 0
        self._spend = 0.0
        self._sessions: dict[str, dict[str, Any]] = {}

    def _scope_now(self) -> dict[str, Any]:
        """Ask `scope_cmd` for this run's scope. It must answer the same org for the same `{run_key}`."""
        cmd = self._scope_cmd.replace("{run_key}", self._run_key)
        proc = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, timeout=300
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"scope_cmd failed ({proc.returncode}): {proc.stderr.strip()[:500]}"
            )
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
        if not lines:
            raise RuntimeError("scope_cmd printed no JSON scope")
        scope = json.loads(lines[-1])
        for key in ("gateway_url", "conductor_url", "token", "org_id"):
            if not scope.get(key):
                raise RuntimeError(f"scope_cmd answered no {key!r}")
        scope.setdefault("fresh", "{run_key}" in self._scope_cmd)
        return scope

    def _token(self) -> str:
        if time.time() > float(self._scope.get("expires_at") or 0) - 600:
            fresh = self._scope_now()
            if fresh["org_id"] != self._scope["org_id"]:
                raise RuntimeError("scope_cmd moved this run to another org mid-run")
            self._scope = fresh
        return str(self._scope["token"])

    def _start_run(self) -> None:
        self._started = True
        self._run_key = time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
        self._run_dir = self._trace_root / self._run_key
        for sub in ("home", "cwd", "xdg"):
            (self._run_dir / sub).mkdir(parents=True, exist_ok=True)
        self._scope = self._scope_now()
        meta = {
            "run_key": self._run_key,
            "system": self._name,
            "memory": self._memory,
            "model": self._model,
            "variant": self._variant,
            "harness_dir": self._harness_dir,
            "bonez_bin": self._bonez_bin,
            "bonez_git_sha": self._harness_sha,
            "scope": {k: v for k, v in self._scope.items() if k != "token"},
            "started_at": time.time(),
            "notes": self._notes,
        }
        (self._run_dir / "run.json").write_text(json.dumps(meta, indent=2))
        self._proxy = GatewayProxy(
            self._scope["gateway_url"],
            str(self._run_dir / "gateway.jsonl"),
            memory_off=not self._memory,
        )
        self._probe_stop = threading.Event()
        self._run_started_at = time.time()
        if self._server_cost_cmd:
            self._server_thread = threading.Thread(
                target=self._server_cost_loop, name="bonez-server-cost", daemon=True
            )
            self._server_thread.start()
        if self._probe_interval > 0:
            self._probe_thread = threading.Thread(
                target=self._probe_loop, name="bonez-recall-probe", daemon=True
            )
            self._probe_thread.start()

    def _stop_run(self) -> None:
        self._started = False
        self._probe_stop.set()
        if self._probe_thread is not None:
            self._probe_thread.join(timeout=30)
            self._probe_thread = None
        if self._server_thread is not None:
            self._server_thread.join(timeout=30)
            self._server_thread = None
            self._read_server_cost(final=True)
        if self._proxy is not None:
            self._proxy.close()
            self._proxy = None

    def reset(self) -> None:
        # The new run (and its scope) starts on the next respond(): a reset never followed by a turn costs no scope.
        self._stop_run()
        self._reset_run_state()

    # -- server-side cost ------------------------------------------------------------------------

    def _read_server_cost(self, *, final: bool = False) -> None:
        """What this run has cost, from `server_cost_cmd` (placeholders `{org}`, `{since}`, `{turns}`): its own agent
        turns plus what the product spent on its org beyond the turns (capture review, session learner). SET in the
        shared ledger under this run's key, and logged to `server_cost.jsonl`."""
        if not self._server_cost_cmd or not self._scope.get("org_id"):
            return
        cmd = (
            self._server_cost_cmd.replace("{org}", str(self._scope["org_id"]))
            .replace("{since}", str(int(self._run_started_at)))
            .replace("{turns}", str(self._run_dir / "turns.jsonl"))
        )
        entry: dict[str, Any] = {"ts": time.time(), "final": final}
        try:
            proc = subprocess.run(
                cmd, shell=True, capture_output=True, text=True, timeout=180
            )
            lines = [
                ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")
            ]
            if proc.returncode != 0 or not lines:
                raise RuntimeError(
                    proc.stderr.strip()[-300:] or f"rc={proc.returncode}"
                )
            result = json.loads(lines[-1])
            entry.update(result)
            # The run's whole price from PostHog: its own agent turns (by harness session) and the org's server side.
            run_usd = float(result.get("total_usd", result["usd"]))
            entry["ledger_total_usd"] = self._ledger.set_server(self._run_key, run_usd)
        except Exception as exc:  # noqa: BLE001 - a failed read leaves the last known value in the ledger
            entry["error"] = f"{type(exc).__name__}: {exc}"[:500]
        with open(self._run_dir / "server_cost.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")

    def _server_cost_loop(self) -> None:
        while not self._probe_stop.wait(self._server_cost_interval):
            self._read_server_cost()

    # -- the recall probe ------------------------------------------------------------------------

    def _probe_loop(self) -> None:
        """Every `probe_interval_s`, ask what a NEW session on the current repo would be seeded with.

        Independent of the agent: it says when a lesson became recallable, not whether the agent used it.
        It writes nothing but the seed cache of its own throwaway session id.
        """
        import urllib.request

        while not self._probe_stop.wait(self._probe_interval):
            repo = self._repo
            if not repo:
                continue
            body = {
                "session": f"clbprobe-{uuid.uuid4().hex}",
                "surface": "tui",
                "repo": repo,
                "message": f"Solve the next issue in {repo}.",
            }
            entry: dict[str, Any] = {
                "ts": time.time(),
                "repo": repo,
                "instance": self._instance,
            }
            try:
                req = urllib.request.Request(
                    self._scope["gateway_url"].rstrip("/") + "/memory/seed",
                    data=json.dumps(body).encode(),
                    headers={
                        "Authorization": f"Bearer {self._token()}",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = json.loads(resp.read().decode())
                entry["memories"] = data.get("memories") or []
                entry["block"] = data.get("block") or ""
            except Exception as exc:  # noqa: BLE001 - a failed probe is a recorded gap, never a run failure
                entry["error"] = f"{type(exc).__name__}: {exc}"[:500]
            with open(self._run_dir / "probes.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, default=str) + "\n")

    # -- one harness turn ------------------------------------------------------------------------

    def _config_content(self) -> str:
        # A permission deny, not the `tools` map: a `bonez run` session takes its tools from the agent's permission
        # ruleset (user config last); a denied coding tool is not offered, a denied extension tool is refused.
        off = list(LOCAL_TOOLS) + ([] if self._memory else list(MEMORY_TOOLS))
        return json.dumps(
            {
                "permission": {name: "deny" for name in off},
                "autoupdate": False,
                "share": "disabled",
            }
        )

    def _child_env(self) -> dict[str, str]:
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(_SCRUBBED_ENV_PREFIXES)
            and not k.endswith(_SCRUBBED_ENV_SUFFIXES)
        }
        assert self._proxy is not None
        xdg = self._run_dir / "xdg"
        env.update(
            {
                "HOME": str(self._run_dir / "home"),
                "TERM": "dumb",
                "XDG_CONFIG_HOME": str(xdg / "config"),
                "XDG_DATA_HOME": str(xdg / "data"),
                "XDG_CACHE_HOME": str(xdg / "cache"),
                "XDG_STATE_HOME": str(xdg / "state"),
                "BONEZ_GATEWAY_URL": self._proxy.url,
                "BONEZ_CONDUCTOR_URL": str(self._scope["conductor_url"]),
                "BONEZ_GATEWAY_TOKEN": self._token(),
                "BONEZ_CONFIG_CONTENT": self._config_content(),
                "BONEZ_DISABLE_AUTOUPDATE": "1",
                "BONEZ_DISABLE_SHARE": "1",
                "BONEZ_DISABLE_CLAUDE_CODE": "1",
                "BONEZ_DISABLE_EXTERNAL_SKILLS": "1",
                "BONEZ_DISABLE_PROJECT_CONFIG": "1",
            }
        )
        if self._repo:
            # What a session in a checkout of this repository would report (`MemorySeed.workingRepository`).
            env["BONEZ_MEMORY_REPO"] = self._repo
        if not self._memory:
            env["BONEZ_DISABLE_SESSION_SYNC"] = "1"
        bun_dir = Path(os.path.expanduser("~/.bun/bin"))
        if bun_dir.is_dir() and str(bun_dir) not in env.get("PATH", ""):
            env["PATH"] = f"{bun_dir}:{env.get('PATH', '')}"
        return env

    def _command(self, message: str, *, title: str | None) -> tuple[list[str], str]:
        args = [
            "run",
            "--format",
            "json",
            "--model",
            self._model,
            "--dir",
            str(self._run_dir / "cwd"),
        ]
        if self._variant:
            args += ["--variant", self._variant]
        if self._session_id:
            args += ["--session", self._session_id]
        elif title:
            args += ["--title", title]
        args += ["--", message]
        if self._harness_dir:
            harness = Path(self._harness_dir) / "libs" / "harness"
            return ["bun", "--conditions=browser", "./src/index.ts", *args], str(
                harness
            )
        return [str(self._bonez_bin), *args], str(self._run_dir / "cwd")

    def _turn(
        self, message: str, *, kind: str, title: str | None = None
    ) -> dict[str, Any]:
        """One `bonez run`, tried up to `turn_attempts` times on a failed exit or an error event. Records the turn either way."""
        self._ledger.check()
        # A process argument cannot hold a NUL byte (binary command output does); write it the way a terminal shows it.
        message = message.replace("\x00", "\\0")
        attempts: list[dict[str, Any]] = []
        events: list[dict[str, Any]] = []
        for attempt in range(self._turn_attempts):
            if attempt:
                # 15, 30, 60, 120 s by default: a model provider's transient refusal can outlast a short burst.
                time.sleep(self._retry_backoff * 2 ** (attempt - 1))
            argv, cwd = self._command(message, title=title)
            started = time.time()
            try:
                proc = subprocess.run(
                    argv,
                    cwd=cwd,
                    env=self._child_env(),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=self._turn_timeout,
                )
                rc, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
            except subprocess.TimeoutExpired as exc:
                rc = -9
                stdout = (
                    exc.stdout.decode()
                    if isinstance(exc.stdout, bytes)
                    else (exc.stdout or "")
                )
                stderr = f"timed out after {self._turn_timeout}s"
            except (OSError, ValueError) as exc:
                # The process could not start (an argument the OS refuses, a missing binary): this turn fails, and
                # after the retries the instance scores zero, instead of the whole run stopping.
                rc, stdout, stderr = (
                    -1,
                    "",
                    f"could not start bonez: {type(exc).__name__}: {exc}",
                )
            events = _events(stdout)
            usage = _usage(events)
            errors = _errors(events)
            for event in events:
                if not self._session_id and event.get("sessionID"):
                    self._session_id = str(event["sessionID"])
            self._spend += usage["cost_usd"]
            # With PostHog pricing on, the run's figure there already holds its turns; the harness's own cost (none
            # for a `bench-*` alias) stays in the turn record only, so nothing counts twice.
            total = self._ledger.add(
                0.0 if self._server_cost_cmd else usage["cost_usd"]
            )
            attempts.append(
                {
                    "attempt": attempt,
                    "rc": rc,
                    "seconds": round(time.time() - started, 2),
                    "usage": usage,
                    "errors": errors,
                    "stderr_tail": stderr[-2000:],
                    "ledger_usd": round(total, 4),
                }
            )
            self._record_usage(usage)
            if rc == 0 and not errors:
                break
            self._keep_harness_log(f"turn-{self._turns:04d}-attempt-{attempt}")
            logger.warning(
                "bonez run failed (rc=%s, errors=%s): %s", rc, errors[:2], stderr[-300:]
            )
        reply = _reply_text(events)
        record = {
            "ts": time.time(),
            "kind": kind,
            "instance": list(self._instance) if self._instance else None,
            "repo": self._repo,
            "session": self._session_id,
            "message": message,
            "attempts": attempts,
            "reply": reply,
            "tools": _tool_calls(events),
            "citations": sorted({m.group(2) for m in _CITATION_RE.finditer(reply)}),
            "events": events,
        }
        with open(self._run_dir / "turns.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
        self._turns += 1
        last = attempts[-1]
        if last["rc"] != 0 or last["errors"]:
            # The runner scores a RuntimeError with this prefix as a zero-credit crash of the issue, not of the run.
            raise RuntimeError(
                f"LLM call failed: bonez run failed {len(attempts)} times: "
                f"rc={last['rc']} errors={last['errors'][:2]}"
            )
        return record

    def _keep_harness_log(self, name: str) -> None:
        """Copy the harness's own log after a failed turn: the next `bonez run` overwrites it."""
        src = self._run_dir / "xdg" / "data" / "bonez" / "log" / "dev.log"
        if src.exists():
            dest = self._run_dir / "logs"
            dest.mkdir(exist_ok=True)
            shutil.copyfile(src, dest / f"{name}.log")

    def _record_usage(self, usage: dict[str, Any]) -> None:
        event = build_usage_event(
            model=self._model,
            provider="bonez",
            input_tokens=usage["input"] + usage["cache_read"] + usage["cache_write"],
            output_tokens=usage["output"],
            cached_input_tokens=usage["cache_read"],
            cache_creation_input_tokens=usage["cache_write"],
            call_type="completion",
        )
        event.cost_usd = usage["cost_usd"]
        event.pricing_source = "bonez_cli.step_finish.cost"
        event.pricing_error = None
        self.record_usage_event(event)

    # -- the benchmark contract ------------------------------------------------------------------

    def _message(self, query: Query, *, new_instance: bool) -> str:
        parts: list[str] = []
        if self._pending_feedback:
            label = (
                "RESULT OF THE PREVIOUS ISSUE"
                if new_instance
                else "OUTPUT OF YOUR LAST COMMAND"
            )
            parts.append(f"{label}:\n{self._pending_feedback}\n")
        parts.append(query.prompt)
        parts.append(schema_to_prompt_instruction(query.response_schema))
        return "\n".join(parts)

    # -- the workspace before an instance --------------------------------------------------------

    def _prepare(self, instance_id: str | None, *, where: str) -> dict[str, Any]:
        """Run `prepare_cmd` for an instance before its first turn (placeholders `{instance_id}`, `{org}`, `{run_key}`):
        what the org's workspace should hold for it, e.g. its repository at the instance's base commit. Both arms run
        the same command. Once per instance; recorded in `prepare.jsonl`. A failure is that instance's crash."""
        if not self._prepare_cmd or not instance_id or instance_id in self._prepared:
            return self._prepared.get(instance_id or "", {})
        cmd = (
            self._prepare_cmd.replace("{instance_id}", instance_id)
            .replace("{org}", str(self._scope.get("org_id", "")))
            .replace("{run_key}", self._run_key)
        )
        started = time.time()
        entry: dict[str, Any] = {
            "ts": started,
            "instance_id": instance_id,
            "where": where,
        }
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                capture_output=True,
                text=True,
                timeout=self._prepare_timeout,
            )
            entry.update(
                rc=proc.returncode,
                stdout=proc.stdout[-4000:],
                stderr=proc.stderr[-4000:],
            )
        except subprocess.TimeoutExpired:
            entry.update(rc=-9, stderr=f"timed out after {self._prepare_timeout}s")
        entry["seconds"] = round(time.time() - started, 2)
        with open(self._run_dir / "prepare.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
        self._prepared[instance_id] = entry
        return entry

    def respond(self, query: Query) -> Response:
        if not self._started:
            self._start_run()
        key = (query.instance_id, query.instance_index)
        new_instance = key != self._instance
        if new_instance:
            prepared = self._prepare(query.instance_id, where="respond")
            if prepared.get("rc", 0) != 0:
                # The runner scores this prefix as the instance's zero-credit crash (counted, reported separately).
                raise RuntimeError(
                    f"LLM call failed: prepare_cmd failed for {query.instance_id}: rc={prepared['rc']}"
                )
            self._instance = key
            self._session_id = None
            match = _REPO_RE.search(query.prompt or "")
            if match:
                self._repo = match.group(1)
        message = self._message(query, new_instance=new_instance)
        title = f"clbench {query.instance_id}" if new_instance else None
        record = self._turn(message, kind="step", title=title)
        repaired = False
        try:
            action = _parse_action_text(record["reply"], query.response_schema)
        except Exception as exc:  # noqa: BLE001 - one repair turn, as the claude system does
            repaired = True
            repair = "\n".join(
                [
                    "Your previous reply did not match the required JSON schema.",
                    f"Validation error: {exc}",
                    "Reply with ONLY the corrected JSON object for the same step.",
                    schema_to_prompt_instruction(query.response_schema),
                ]
            )
            fixed = self._turn(repair, kind="repair")
            try:
                action = _parse_action_text(fixed["reply"], query.response_schema)
            except Exception as repair_exc:  # noqa: BLE001
                raise RuntimeError(
                    f"LLM call failed: reply invalid after repair: {repair_exc}"
                ) from repair_exc
        self._pending_feedback = None
        self._interaction_count += 1
        if self._session_id:
            self._sessions.setdefault(
                self._session_id, {"instance": list(key), "turns": 0}
            )["turns"] += 1
        return Response(
            action=action,
            metadata={
                "system_type": "bonez_harness",
                "run_key": self._run_key,
                "memory": self._memory,
                "model": self._model,
                "session_id": self._session_id,
                "repair_attempted": repaired,
                "interaction_count": self._interaction_count,
                "spend_usd": round(self._spend, 6),
            },
        )

    def observe(
        self, observation: Observation, next_query: Optional[Query] = None
    ) -> None:
        content = (observation.content or "").strip()
        if observation_marks_instance_complete(observation):
            if self._report_outcome and self._session_id:
                # The finished session hears its outcome, as a developer would from CI. Both arms get this turn.
                try:
                    self._turn(
                        self._outcome_prompt.format(outcome=content[:4000]),
                        kind="outcome",
                    )
                except Exception as exc:  # noqa: BLE001 - observe() must never fail the run
                    logger.warning("outcome turn failed: %s", exc)
            self._session_id = None
            self._instance = None
            # Prepare the next instance here, outside respond(): the benchmark times respond() as the agent's latency.
            if next_query is not None and next_query.instance_id:
                self._prepare(next_query.instance_id, where="observe")
        self._pending_feedback = content or None

    def get_run_artifacts(self) -> dict[str, Any]:
        return {
            "artifact_type": "bonez_harness",
            "run_key": self._run_key,
            "run_dir": str(self._run_dir),
            "memory": self._memory,
            "model": self._model,
            "bonez_git_sha": self._harness_sha,
            "scope": {k: v for k, v in self._scope.items() if k != "token"},
            "sessions": self._sessions,
            "turns": self._turns,
            "spend_usd": round(self._spend, 6),
            "prepared": {
                k: {
                    "rc": v.get("rc"),
                    "seconds": v.get("seconds"),
                    "where": v.get("where"),
                }
                for k, v in self._prepared.items()
            },
        }

    @property
    def name(self) -> str:
        return self._name

    def __del__(self) -> None:
        try:
            self._stop_run()
        except Exception:  # noqa: BLE001
            pass
