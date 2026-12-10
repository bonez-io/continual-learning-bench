import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from src.systems.bonez_harness import system as bh
from src.systems.bonez_harness.proxy import GatewayProxy


def _fake_gateway():
    seen: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(length)
            seen.append(self.path)
            body = json.dumps(
                {
                    "block": "<memory>use tox</memory>",
                    "graph_block": "<graph>org</graph>",
                    "memories": [{"id": "m:1", "handle": "~abc12345"}],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


def _post(url, payload):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, json.loads(resp.read())


def test_events_skip_plain_lines_and_read_both_reply_channels():
    stdout = "\n".join(
        [
            "[substrate] materialize ses_x: 4 repos",
            json.dumps(
                {"type": "text", "sessionID": "ses_x", "part": {"text": "thinking"}}
            ),
            json.dumps(
                {
                    "type": "tool_use",
                    "part": {
                        "tool": "send_message",
                        "state": {"input": {"text": '{"thought":"t","command":"ls"}'}},
                    },
                }
            ),
            json.dumps(
                {
                    "type": "step_finish",
                    "part": {
                        "cost": 0.5,
                        "tokens": {"input": 10, "output": 2, "cache": {"read": 3}},
                    },
                }
            ),
        ]
    )
    events = bh._events(stdout)
    assert len(events) == 3
    assert bh._reply_text(events).endswith('{"thought":"t","command":"ls"}')
    usage = bh._usage(events)
    assert usage["cost_usd"] == 0.5 and usage["cache_read"] == 3


def test_config_denies_local_tools_in_both_arms_and_memory_tools_only_when_off():
    on = object.__new__(bh.BonezHarnessSystem)
    on._memory = True
    off = object.__new__(bh.BonezHarnessSystem)
    off._memory = False
    on_rules = json.loads(on._config_content())["permission"]
    off_rules = json.loads(off._config_content())["permission"]
    for tool in ("bash", "read", "write", "edit", "find", "monitor_*", "Agent"):
        assert on_rules[tool] == "deny" and off_rules[tool] == "deny"
    assert "memory_save" not in on_rules
    assert off_rules["memory_save"] == "deny"


def test_proxy_memory_off_shows_no_memory_and_drops_captures(tmp_path):
    server, seen = _fake_gateway()
    log = tmp_path / "gateway.jsonl"
    proxy = GatewayProxy(
        f"http://127.0.0.1:{server.server_address[1]}", str(log), memory_off=True
    )
    try:
        status, seed = _post(proxy.url + "/memory/seed", {"session": "s"})
        assert status == 200 and seed["block"] == "" and seed["memories"] == []
        assert seed["graph_block"] == "<graph>org</graph>"
        status, touch = _post(proxy.url + "/memory/touch", {"session": "s"})
        assert touch["memories"] == []
        status, _ = _post(proxy.url + "/memory/capture", {"session": "s"})
        assert status == 202
        assert seen == ["/memory/seed"]
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        assert [r["path"] for r in rows] == [
            "/memory/seed",
            "/memory/touch",
            "/memory/capture",
        ]
    finally:
        proxy.close()
        server.shutdown()


def test_proxy_memory_on_forwards_unchanged(tmp_path):
    server, seen = _fake_gateway()
    proxy = GatewayProxy(
        f"http://127.0.0.1:{server.server_address[1]}",
        str(tmp_path / "g.jsonl"),
        memory_off=False,
    )
    try:
        _, seed = _post(proxy.url + "/memory/seed", {"session": "s"})
        assert seed["memories"] == [{"id": "m:1", "handle": "~abc12345"}]
        _post(proxy.url + "/memory/capture", {"session": "s"})
        assert seen == ["/memory/seed", "/memory/capture"]
    finally:
        proxy.close()
        server.shutdown()


def _fake_bonez(tmp_path, *, fail: bool):
    calls = tmp_path / "calls.txt"
    script = tmp_path / "bonez"
    if fail:
        body = 'echo \'{"type":"error","sessionID":"ses_f","error":"Something went wrong"}\'\nexit 1\n'
    else:
        reply = json.dumps(
            {
                "type": "text",
                "sessionID": "ses_ok",
                "part": {"text": '{"thought": "t", "command": "ls"}'},
            }
        )
        body = f"echo '{reply}'\n"
    script.write_text(f'#!/bin/sh\necho call >> "{calls}"\n{body}')
    script.chmod(0o755)
    scope = tmp_path / "scope.sh"
    scope.write_text(
        "#!/bin/sh\n"
        f'echo x >> "{tmp_path / "scopes.txt"}"\n'
        'echo \'{"gateway_url": "http://127.0.0.1:9", "conductor_url": "http://127.0.0.1:9", '
        '"token": "t", "org_id": "org_test", "expires_at": 9999999999}\'\n'
    )
    scope.chmod(0o755)
    return script, scope, calls


def _system(tmp_path, *, fail: bool):
    script, scope, calls = _fake_bonez(tmp_path, fail=fail)
    system = bh.BonezHarnessSystem(
        model="bonez/test",
        scope_cmd=str(scope),
        bonez_bin=str(script),
        trace_dir=str(tmp_path / "traces"),
        probe_interval_s=0,
        retry_backoff_s=0,
    )
    return system, calls


def _query(prompt="Repository: jd/tenacity\nFix it."):
    from src.interface import Query
    from src.tasks.codebase_adaptation.task import BashCommandResponse

    return Query(
        prompt=prompt,
        response_schema=BashCommandResponse,
        instance_id="i1",
        instance_index=0,
    )


def test_a_failed_turn_is_a_zero_credit_crash_not_a_run_failure(tmp_path):
    from src.runtime.runner import _is_recoverable_system_response_error

    system, calls = _system(tmp_path, fail=True)
    try:
        system.respond(_query())
    except RuntimeError as exc:
        assert _is_recoverable_system_response_error(exc)
    else:
        raise AssertionError("a failing bonez run must raise")
    finally:
        system._stop_run()
    assert len(calls.read_text().splitlines()) == 5


def test_reset_starts_no_scope_until_the_next_turn(tmp_path):
    system, _ = _system(tmp_path, fail=False)
    try:
        system.reset()
        system.reset()
        assert not (tmp_path / "scopes.txt").exists()
        action = system.respond(_query()).action
        assert action.command == "ls"
        assert len((tmp_path / "scopes.txt").read_text().splitlines()) == 1
    finally:
        system._stop_run()


def test_ledger_caps_agent_plus_server_spend_with_a_reserve(tmp_path):
    ledger = bh._Ledger(str(tmp_path / "ledger.json"), cap=10.0, reserve=2.0)
    ledger.add(3.0)
    ledger.set_server("run-a", 1.0)
    ledger.set_server("run-a", 2.5)  # a later read replaces the run's figure
    ledger.set_server("run-b", 1.0)
    assert ledger.total() == 6.5
    ledger.check()
    ledger.add(0.6)
    try:
        ledger.check()  # 7.1 spent + 2.0 reserve is under the 10.0 cap
    except bh.BudgetExceeded:
        raise AssertionError("under the cap")
    ledger.add(1.0)
    try:
        ledger.check()
    except bh.BudgetExceeded:
        pass
    else:
        raise AssertionError("8.1 spent + 2.0 reserve reaches the 10.0 cap")
    state = json.loads((tmp_path / "ledger.json").read_text())
    assert state["server_usd"] == {"run-a": 2.5, "run-b": 1.0}


def test_prepare_cmd_runs_once_per_instance_before_its_first_turn(tmp_path):
    from src.interface import Observation

    script, scope, calls = _fake_bonez(tmp_path, fail=False)
    log = tmp_path / "prepared.txt"
    system = bh.BonezHarnessSystem(
        model="bonez/test",
        scope_cmd=str(scope),
        bonez_bin=str(script),
        trace_dir=str(tmp_path / "traces"),
        probe_interval_s=0,
        retry_backoff_s=0,
        prepare_cmd=f'echo "{{instance_id}} {{org}}" >> {log}; echo prepared >> {calls}',
    )
    try:
        q1 = _query()
        system.respond(q1)
        system.respond(q1)
        q2 = _query()
        q2.instance_id, q2.instance_index = "i2", 1
        system.observe(Observation(content="done", instance_complete=True), q2)
        system.respond(q2)
        assert log.read_text().splitlines() == ["i1 org_test", "i2 org_test"]
        order = calls.read_text().splitlines()
        assert order[0] == "prepared" and order.count("prepared") == 2
        assert (
            order.index("prepared", 1) < len(order) - 1
        )  # i2 was prepared before its turn
    finally:
        system._stop_run()


def test_a_failed_prepare_is_the_instance_crash(tmp_path):
    from src.runtime.runner import _is_recoverable_system_response_error

    script, scope, _ = _fake_bonez(tmp_path, fail=False)
    system = bh.BonezHarnessSystem(
        model="bonez/test",
        scope_cmd=str(scope),
        bonez_bin=str(script),
        trace_dir=str(tmp_path / "traces"),
        probe_interval_s=0,
        prepare_cmd="exit 3",
    )
    try:
        system.respond(_query())
    except RuntimeError as exc:
        assert _is_recoverable_system_response_error(exc)
    else:
        raise AssertionError("a failed prepare must raise")
    finally:
        system._stop_run()


def test_a_nul_byte_in_command_output_does_not_stop_the_run(tmp_path):
    script, scope, calls = _fake_bonez(tmp_path, fail=False)
    system = bh.BonezHarnessSystem(
        model="bonez/test",
        scope_cmd=str(scope),
        bonez_bin=str(script),
        trace_dir=str(tmp_path / "traces"),
        probe_interval_s=0,
        retry_backoff_s=0,
    )
    try:
        action = system.respond(
            _query("Repository: jd/tenacity\nOutput: PK\x03\x04\x00\x00 binary")
        )
        assert action.action.command == "ls"
    finally:
        system._stop_run()


def test_a_process_that_cannot_start_is_the_instance_crash(tmp_path):
    from src.runtime.runner import _is_recoverable_system_response_error

    _, scope, _ = _fake_bonez(tmp_path, fail=False)
    system = bh.BonezHarnessSystem(
        model="bonez/test",
        scope_cmd=str(scope),
        bonez_bin=str(tmp_path / "no-such-bonez"),
        trace_dir=str(tmp_path / "traces"),
        probe_interval_s=0,
        retry_backoff_s=0,
    )
    try:
        system.respond(_query())
    except RuntimeError as exc:
        assert _is_recoverable_system_response_error(exc)
    else:
        raise AssertionError("must raise the instance crash")
    finally:
        system._stop_run()
