from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from go2_console.platform_bridge import Go2PlatformBridge


class FakeConsole:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.estop = False
        self.mission = {"active": False, "status": "空闲"}
        self.nav = {"active": False, "status": "空闲"}
        self.started_missions: list[str] = []
        self.started_navs: list[dict] = []
        self.stopped = 0

    def start_mission(self, text: str) -> dict:
        if not text:
            return {"ok": False, "error": "任务内容为空"}
        self.started_missions.append(text)
        with self.lock:
            self.mission = {"active": True, "status": "前往饭堂"}
        return {"ok": True}

    def start_nav(self, body: dict) -> dict:
        self.started_navs.append(body)
        with self.lock:
            self.nav = {"active": True, "status": "规划中"}
        return {"ok": True}

    def stop_motion(self) -> None:
        self.stopped += 1
        with self.lock:
            self.mission["active"] = False
            self.mission["status"] = "已停止"
            self.nav["active"] = False
            self.nav["status"] = "已停止"


def _start_mock_platform(queue: list[dict], estop_state: dict):
    reports: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            assert self.headers.get("X-Classroom-Token") == "tok_test_go2_1234567890"
            if self.path == "/skillpack/api/classroom/bridge/poll":
                last_seq = int(body.get("lastEstopSeq") or 0)
                cur_seq = int(estop_state["seq"])
                triggered = cur_seq > last_seq
                next_job = None if (triggered or body.get("busy") or not queue) else queue.pop(0)
                resp = {
                    "success": True,
                    "session": {"id": "9", "estopSeq": cur_seq, "robotType": "go2", "status": "open"},
                    "estopTriggered": triggered,
                    "nextJob": next_job,
                }
            elif self.path.startswith("/skillpack/api/classroom/bridge/jobs/") and self.path.endswith("/report"):
                reports.append({"path": self.path, "body": body})
                resp = {"success": True}
            else:
                self.send_response(404)
                self.end_headers()
                return
            blob = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{port}", reports


def test_go2_bridge_mission_completion_and_estop():
    queue = [
        {
            "id": "101",
            "jobKind": "go2_mission",
            "title": "走廊巡检",
            "payload": {"missionText": "先去饭堂，等人，再去教室"},
        },
        {
            "id": "102",
            "jobKind": "go2_nav",
            "title": "去教室",
            "payload": {"place": "教室"},
        },
    ]
    estop_state = {"seq": 0}
    server, url, reports = _start_mock_platform(queue, estop_state)
    try:
        console = FakeConsole()
        bridge = Go2PlatformBridge(console, platform_url=url, token="tok_test_go2_1234567890")

        # 第一次轮询领取 mission
        bridge.poll_once()
        assert console.started_missions == ["先去饭堂，等人，再去教室"]
        assert len(reports) == 0

        # 模拟任务完成，下一次轮询自动回报完成并领取下一个 nav 任务
        with console.lock:
            console.mission = {"active": False, "status": "完成"}
        bridge.poll_once()
        assert len(reports) == 1
        assert reports[0]["body"]["status"] == "succeeded"
        assert console.started_navs == [{"place": "教室"}]

        # 平台触发急停：立刻停机并回报 cancelled
        estop_state["seq"] = 1
        resp = bridge.poll_once()
        assert resp is not None and resp["estopTriggered"] is True
        assert console.estop is True
        assert console.stopped == 1
        assert len(reports) == 2
        assert reports[1]["body"]["status"] == "cancelled"
    finally:
        server.shutdown()
        server.server_close()
