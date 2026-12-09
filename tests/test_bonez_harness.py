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
