"""教学平台教室真机授权桥接（Go2 控制台单向轮询，真机不进公网）。

启动时传入 --platform-url 与 --platform-token（或环境变量 EDU_PLATFORM_URL /
EDU_CLASSROOM_TOKEN），后台线程每 1.5 秒向教学平台 /skillpack/api/classroom/bridge/poll
发起单向 HTTPS POST：
  - 上报 Go2 在线、急停与当前导航/任务状态；
  - 收到 estopTriggered 时立即打开本地急停并调用 console.stop_motion()；
  - 收到教师已批准的 go2_mission 或 go2_nav 任务后调用 console.start_mission / start_nav，
    并在任务结束（或到达等待点/出错/急停）时向平台回报结果。
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any
from urllib import error as urlerror
from urllib import request as urlrequest


class Go2PlatformBridge:
    def __init__(
        self,
        console: Any,
        *,
        platform_url: str,
        token: str,
        poll_interval: float = 1.5,
        timeout: float = 8.0,
        job_timeout: float = 180.0,
    ) -> None:
        self.console = console
        self.platform_url = platform_url.rstrip("/")
        self.token = token.strip()
        self.poll_interval = max(0.2, float(poll_interval))
        self.timeout = float(timeout)
        self.job_timeout = max(1.0, float(job_timeout))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._current_job_id: str | None = None
        self._current_job_kind: str | None = None
        self._job_started_at = 0.0
        self._last_estop_seq = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="go2-platform-bridge", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _post_json(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urlrequest.Request(
            f"{self.platform_url}{path}",
            data=data,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "X-Classroom-Token": self.token,
            },
        )
        with urlrequest.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _snapshot_state(self) -> tuple[bool, str, bool]:
        with self.console.lock:
            estop = bool(getattr(self.console, "estop", False))
            mission = dict(getattr(self.console, "mission", {}) or {})
            nav = dict(getattr(self.console, "nav", {}) or {})
        busy = bool(mission.get("active") or nav.get("active"))
        if estop:
            text = "急停中"
        elif mission.get("active"):
            text = f"任务执行中：{mission.get('status') or ''}"
        elif nav.get("active"):
            text = f"自主导航中：{nav.get('status') or ''}"
        else:
            text = "空闲待命"
        return busy, text, estop

    def _check_running_job(self) -> None:
        with self._lock:
            job_id = self._current_job_id
            job_kind = self._current_job_kind
            started_at = self._job_started_at
        if not job_id:
            return
        with self.console.lock:
            estop = bool(getattr(self.console, "estop", False))
            mission = dict(getattr(self.console, "mission", {}) or {})
            nav = dict(getattr(self.console, "nav", {}) or {})

        done_status: str | None = None
        message = ""
        if estop:
            done_status = "cancelled"
            message = "Go2 已触发急停，任务终止"
        elif job_kind == "go2_mission":
            if not mission.get("active"):
                st = str(mission.get("status") or "")
                done_status = "cancelled" if "停" in st else "succeeded"
                message = f"Go2 任务结束：{st or '完成'}"
        elif job_kind == "go2_nav":
            if not nav.get("active"):
                st = str(nav.get("status") or "")
                if "失败" in st or "阻塞" in st:
                    done_status = "failed"
                elif "停" in st:
                    done_status = "cancelled"
                else:
                    done_status = "succeeded"
                message = f"Go2 导航结束：{st or '已到达'}"

        if done_status is None and (time.monotonic() - started_at) > self.job_timeout:
            self.console.stop_motion()
            done_status = "failed"
            message = "Go2 任务执行超时，已自动停止"

        if done_status is not None:
            with self._lock:
                self._current_job_id = None
                self._current_job_kind = None
            self._report_safe(job_id, done_status, message)

    def _report_safe(self, job_id: str, status: str, message: str, detail: dict[str, Any] | None = None) -> None:
        try:
            self._post_json(
                f"/skillpack/api/classroom/bridge/jobs/{job_id}/report",
                {
                    "status": status,
                    "resultMessage": message[:480],
                    "resultDetail": detail or {},
                },
            )
        except Exception:
            pass

    def _start_job(self, job: dict[str, Any]) -> None:
        job_id = str(job["id"])
        job_kind = str(job.get("jobKind") or "")
        payload = job.get("payload") if isinstance(job.get("payload"), dict) else {}

        try:
            if job_kind == "go2_mission":
                text = str(payload.get("missionText") or "").strip()
                if not text and isinstance(payload.get("stops"), list) and payload["stops"]:
                    text = "，再去".join(str(s).strip() for s in payload["stops"] if str(s).strip())
                    if text:
                        text = "先去" + text
                res = self.console.start_mission(text)
            elif job_kind == "go2_nav":
                res = self.console.start_nav(payload)
            else:
                res = {"ok": False, "error": f"Go2 控制台不支持任务类型：{job_kind}"}
        except Exception as exc:
            res = {"ok": False, "error": str(exc) or type(exc).__name__}

        if not res.get("ok"):
            self._report_safe(job_id, "failed", str(res.get("error") or "Go2 启动任务失败"))
            return

        with self._lock:
            self._current_job_id = job_id
            self._current_job_kind = job_kind
            self._job_started_at = time.monotonic()

    def poll_once(self) -> dict[str, Any] | None:
        self._check_running_job()
        busy, robot_state, _ = self._snapshot_state()
        with self._lock:
            job_id = self._current_job_id
            last_estop = self._last_estop_seq
        effective_busy = busy or (job_id is not None)

        resp = self._post_json(
            "/skillpack/api/classroom/bridge/poll",
            {
                "connected": True,
                "busy": effective_busy,
                "robotState": robot_state,
                "currentJobId": job_id,
                "lastEstopSeq": last_estop,
                "clientVersion": "go2-console/2026-12",
            },
        )
        session_info = resp.get("session") or {}
        estop_seq = int(session_info.get("estopSeq") or 0)
        if resp.get("estopTriggered"):
            with self._lock:
                self._last_estop_seq = max(self._last_estop_seq, estop_seq)
                running_id = self._current_job_id
                self._current_job_id = None
                self._current_job_kind = None
            with self.console.lock:
                self.console.estop = True
            self.console.stop_motion()
            if running_id:
                self._report_safe(running_id, "cancelled", "教师在教学平台触发教室急停")
            return resp

        with self._lock:
            self._last_estop_seq = max(self._last_estop_seq, estop_seq)

        next_job = resp.get("nextJob")
        if isinstance(next_job, dict) and next_job.get("id"):
            self._start_job(next_job)
        return resp

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll_once()
            except (urlerror.URLError, TimeoutError, ValueError, OSError):
                pass
            except Exception:
                pass
            self._stop.wait(self.poll_interval)
