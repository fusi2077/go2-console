"""Local teacher console. Listens on 127.0.0.1 only."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .grid import (
    cell_blocked,
    follow,
    free_inside,
    inflate,
    load_ros_map,
    nearest_free,
    plan,
    point_in_polygon,
    save_ros_map,
    stamp_keepouts,
    to_png_bytes,
    world_to_cell,
    _wrap,
)
from .learn import (
    GLOBAL_PLANNERS,
    LOCAL_PLANNERS,
    OBSTACLE_SHAPES,
    clamp_tune,
    cost_png,
    local_command,
    path_ahead_blocked,
    path_blocked,
    plan_global,
    prepare_cost,
    stamp_grown,
    step_dynamic,
)
from .mission import parse_mission
from .platform_bridge import Go2PlatformBridge
from .ros_bridge import RosBridge
from .session import (
    clean_map_name,
    has_posegraph,
    session_public,
    write_slam_params,
)

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
DATA = ROOT / "data"
MAP_DIR = DATA / "map"
EXAMPLE = ROOT / "examples" / "office"
SESSION_FILE = DATA / "session.json"
SLAM_PARAMS = DATA / "slam_session.yaml"
SLAM_TEMPLATE = ROOT.parent / "src" / "go2_slam" / "config" / "mapper_params_online_async.yaml"

MAX_SPEED = 0.30
NAV_SPEED = 0.22
INFLATE_M = 0.22

MAP_LABELS = {
    "data/map": "当前工作图",
    "data/map_20261206_0617": "12月6日 06:17",
    "data/map_half_20261206": "12月6日半张",
    "data/map_snapshot_before_reconnect": "重连前",
    "data/map_backup_20261103": "11月3日备份",
    "examples/office": "办公室示例",
    "data/maze_20x20": "20×20迷宫",
    "data/maze_10x10_single": "10×10迷宫·单路",
    "data/maze_10x10_loops": "10×10迷宫·多路",
    "data/maze_5x5_single": "5×5迷宫·单路",
    "data/maze_5x5_loops": "5×5迷宫·多路",
}


def cable_up() -> bool:
    try:
        return Path("/sys/class/net/enp7s0/operstate").read_text(encoding="utf-8").strip() == "up"
    except OSError:
        return False


def map_label(map_id: str) -> str:
    return MAP_LABELS.get(map_id, map_id.rsplit("/", 1)[-1])


def resolve_saved_map(map_id: str, data: Path = DATA, example: Path = EXAMPLE) -> Path | None:
    """Turn a catalog id into a map directory. Rejects anything outside those two roots."""
    if map_id == "examples/office":
        path = example
    elif map_id.startswith("data/") and ".." not in map_id.split("/"):
        name = map_id[len("data/") :]
        if not name or "/" in name:
            return None
        path = data / name
    else:
        return None
    if not (path / "map.yaml").is_file() or not (path / "map.pgm").is_file():
        return None
    return path


def pgm_size(path: Path) -> tuple[int, int] | None:
    blob = path.read_bytes()[:128]
    if not blob.startswith(b"P5"):
        return None
    lines = blob.split(b"\n", 3)
    if len(lines) < 3:
        return None
    wh = lines[1].split()
    if len(wh) < 2:
        return None
    return int(wh[0]), int(wh[1])


def list_saved_maps(data: Path = DATA, example: Path = EXAMPLE) -> list[dict]:
    found: list[tuple[str, Path]] = []
    if (data / "map" / "map.yaml").is_file():
        found.append(("data/map", data / "map"))
    if data.is_dir():
        for path in sorted(data.iterdir()):
            if path.name == "map" or not path.is_dir():
                continue
            if (path / "map.yaml").is_file() and (path / "map.pgm").is_file():
                found.append((f"data/{path.name}", path))
    if (example / "map.yaml").is_file():
        found.append(("examples/office", example))
    items = []
    for map_id, path in found:
        size = pgm_size(path / "map.pgm")
        if size is None:
            continue
        items.append(
            {
                "id": map_id,
                "label": map_label(map_id),
                "width": size[0],
                "height": size[1],
                "posegraph": has_posegraph(path),
            }
        )
    return items


class Console:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.ros = RosBridge()
        self.estop = False
        self.teleop = False
        self.tele_twist = (0.0, 0.0, 0.0)
        self.tele_speed = 0.20
        self.places: list[dict] = []
        self.follow_live = True
        self.map_id = self._default_map_id()
        self.map_dir = resolve_saved_map(self.map_id) or EXAMPLE
        self.saved_grid = load_ros_map(self.map_dir)
        self.nav = {
            "active": False,
            "goal": None,
            "place": None,
            "path": [],
            "status": "空闲",
        }
        self.mission = {
            "active": False,
            "text": "",
            "steps": [],
            "index": 0,
            "status": "空闲",
            "log": [],
        }
        self._png = b""
        self._png_seq = 0
        self._token = None
        self.obstacles: list[dict] = []
        self.local_tune = clamp_tune({})
        self.preview_path: list = []
        self.obstacle_rev = 0
        self._cost_seq = 0
        self._cost_key = None
        self._cost_png = b""
        self.sim_pose: tuple[float, float, float] | None = None
        self.demo_pose: tuple[float, float, float] | None = None
        self._demo_stamp: float | None = None
        self._wall_key = None
        self._wall_grid = None
        self.sim_hold = False
        self._sim_stamp: float | None = None
        self._sim_seq = 0
        self.tracking = False
        self._walk_key = None
        self._walk_grid = None
        self.session: dict | None = None
        self._slam_proc: subprocess.Popen | None = None
        self._load_semantic()
        self._load_session_file()

    def start(self) -> None:
        DATA.mkdir(parents=True, exist_ok=True)
        self.ros.start()
        threading.Thread(target=self._loop, name="go2-console-loop", daemon=True).start()

    def _load_session_file(self) -> None:
        if not SESSION_FILE.is_file():
            return
        try:
            raw = json.loads(SESSION_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return
        if isinstance(raw, dict) and raw.get("mode") in ("mapping", "localization"):
            self.session = raw

    def _default_map_id(self) -> str:
        if (MAP_DIR / "map.yaml").is_file():
            return "data/map"
        return "examples/office"

    def _semantic_path(self) -> Path:
        """Places and the mission sentence live in one file beside that map."""
        return self.map_dir / "semantic.json"

    def _load_semantic(self) -> None:
        path = self._semantic_path()
        places: list = []
        text = ""
        if path.is_file():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                places = raw.get("places", [])
                text = str(raw.get("mission") or "")
            except json.JSONDecodeError:
                places = []
                text = ""
        self.places = places
        if not self.mission.get("active"):
            self.mission["text"] = text

    def _save_semantic(self) -> None:
        path = self._semantic_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {"places": self.places, "mission": self.mission.get("text") or ""},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def _grid(self):
        live, ros_pose = self.ros.snapshot()
        with self.lock:
            follow = self.follow_live
            saved = self.saved_grid
        showing_live = bool(follow and live is not None)
        grid = live if showing_live else saved
        # A published map is not a pose. Drag stays available until TF is actually tracking the dog.
        tracking = bool(showing_live and ros_pose is not None)
        pose = ros_pose if tracking else None
        if pose is None and grid is not None:
            pose = self._offline_pose(grid)
        with self.lock:
            self.tracking = tracking
        return grid, pose, showing_live

    def _offline_pose(self, grid):
        """Remembered sim pose when there is no live map→base_footprint."""
        with self.lock:
            sim = self.sim_pose
        if sim is not None:
            return sim
        pose = self._standin_pose(grid)
        if pose is None:
            return None
        with self.lock:
            if self.sim_pose is None:
                self.sim_pose = pose
            return self.sim_pose

    def _standin_pose(self, grid):
        """A map pose for preview when no robot is connected. Live TF replaces it."""
        with self.lock:
            places = list(self.places)
        for place in places:
            if place.get("kind") == "keepout" or not place.get("goal"):
                continue
            goal = place["goal"]
            return (float(goal[0]), float(goal[1]), 0.0)
        cx = grid.origin_x + grid.width * grid.resolution * 0.5
        cy = grid.origin_y + grid.height * grid.resolution * 0.5
        free = nearest_free(grid, cx, cy, 4.0)
        if free is None:
            return None
        return (free[0], free[1], 0.0)

    def _loop(self) -> None:
        while True:
            try:
                self._tick()
            except Exception as exc:  # noqa: BLE001
                with self.lock:
                    self.nav["status"] = f"控制循环出错：{exc}"
            time.sleep(0.1)

    def _tick(self) -> None:
        self._slide_obstacles()
        with self.lock:
            estop = self.estop
            teleop = self.teleop
            tele = self.tele_twist
            nav_on = self.nav["active"]
            mission_on = self.mission["active"]
            places = list(self.places)
        grid, pose, _showing = self._grid()
        with self.lock:
            live = self.tracking
        if estop or grid is None:
            self.ros.set_twist(0.0, 0.0, 0.0, False)
            return
        if teleop:
            vx, vy, wz = tele
            moving = abs(vx) + abs(vy) + abs(wz) > 1e-4
            self.ros.set_twist(vx, vy, wz, moving)
            return
        if not nav_on:
            self.ros.set_twist(0.0, 0.0, 0.0, False)
            return
        with self.lock:
            mode = self.nav.get("mode") or "basic"
            demo = bool(self.nav.get("active") and self.nav.get("demo"))
            demo_pose = self.demo_pose
            goal = self.nav["goal"]
            path = list(self.nav["path"])
        if mode == "learn" and demo:
            if demo_pose is None or goal is None:
                self.ros.stop()
                return
            self._tick_learn(grid, demo_pose, places, path, goal, False)
            return
        if pose is None:
            self.ros.set_twist(0.0, 0.0, 0.0, False)
            with self.lock:
                self.nav["status"] = "还没有 map→base_footprint，导航停着"
            return
        if goal is None:
            self.ros.stop()
            return
        if mode == "learn":
            self._tick_learn(grid, pose, places, path, goal, live)
            return
        if not path or int(time.time() * 10) % 10 == 0:
            path = self._plan_to(grid, pose, goal, places) or []
            with self.lock:
                self.nav["path"] = path
        if not path:
            self.ros.stop()
            with self.lock:
                self.nav["status"] = "规划失败：目标被挡住，或起点在障碍里"
                self.nav["active"] = False
                if mission_on:
                    self.mission["status"] = self.nav["status"]
                    self.mission["active"] = False
            return
        vx, wz, arrived = follow(pose, path, NAV_SPEED)
        if arrived:
            self.ros.stop()
            self._arrived()
            return
        if not live:
            self.ros.stop()
            with self.lock:
                self.nav["status"] = "正在前往目标 · 模拟，没给真机发速度"
            return
        self.ros.set_twist(vx, 0.0, wz, True)
        with self.lock:
            self.nav["status"] = "正在前往目标"

    def _arrived(self) -> None:
        with self.lock:
            place = self.nav.get("place")
            self.nav["active"] = False
            self.nav["status"] = "已到达" + (place or "目标点")
            if not self.mission["active"]:
                return
            step = self.mission["steps"][self.mission["index"]] if self.mission["index"] < len(self.mission["steps"]) else None
            self.mission["log"].append(self.nav["status"])
            if step and step["op"] == "goto":
                self.mission["index"] += 1
            self._advance_locked()

    def _advance_locked(self) -> None:
        steps = self.mission["steps"]
        while self.mission["index"] < len(steps):
            step = steps[self.mission["index"]]
            if step["op"] == "wait":
                self.mission["status"] = step.get("prompt") or "等待继续"
                self.nav["active"] = False
                return
            if step["op"] == "goto":
                goal = self._goal_for_place_locked(step["place"])
                if goal is None:
                    self.mission["status"] = f"找不到地点「{step['place']}」里的可走点"
                    self.mission["active"] = False
                    return
                self.nav.update(active=True, goal=goal, place=step["place"], path=[], status=f"前往{step['place']}")
                self.mission["status"] = f"前往{step['place']}"
                return
            self.mission["index"] += 1
        self.mission["status"] = "任务完成"
        self.mission["active"] = False
        self.mission["log"].append("任务完成")

    def _goal_for_place_locked(self, name: str):
        for place in self.places:
            if place.get("name") == name and place.get("kind") != "keepout":
                return place.get("goal")
        return None

    def _plan_to(self, grid, pose, goal, places):
        work = inflate(grid, INFLATE_M)
        keepouts = []
        for place in places:
            if place.get("kind") == "keepout":
                keepouts.append([(p[0], p[1]) for p in place.get("points", [])])
        stamp_keepouts(work, keepouts)
        return plan(work, (pose[0], pose[1]), (goal[0], goal[1]))

    def _slide_obstacles(self) -> None:
        grid, _, _ = self._grid()
        if grid is None:
            return
        with self.lock:
            if not any(item.get("dynamic") for item in self.obstacles):
                return
            if step_dynamic(self.obstacles, grid, 0.1):
                self.obstacle_rev += 1

    def _keepouts_of(self, places) -> list:
        keepouts = []
        for place in places:
            if place.get("kind") == "keepout":
                keepouts.append([(p[0], p[1]) for p in place.get("points", [])])
        return keepouts

    def _lesson_cost(self, grid, circles, places):
        keepouts = self._keepouts_of(places)
        key = (self._token_of(grid), len(keepouts), sum(len(poly) for poly in keepouts))
        with self.lock:
            cached = self._wall_grid if key == self._wall_key else None
        if cached is None:
            base = inflate(grid, INFLATE_M)
            stamp_keepouts(base, keepouts)
            with self.lock:
                self._wall_key = key
                self._wall_grid = base
            cached = base
        if not circles:
            return cached
        return stamp_grown(cached, circles, INFLATE_M)

    def _tick_demo(self, grid, pose, places, path) -> None:
        """Walk the icon along a fixed global path. Never publishes cmd_vel."""
        with self.lock:
            if self.nav.get("paused"):
                self.ros.stop()
                return
            local = self.nav.get("local") or "none"
            speed = NAV_SPEED
            scale = _demo_scale(self.nav.get("time_scale") or 4.0)
            circles = [dict(item) for item in self.obstacles]
            path = list(self.nav["path"]) if self.nav.get("path") else list(path)
        self.ros.stop()
        if len(path) < 2:
            with self.lock:
                self.nav["active"] = False
                self.nav["status"] = "没有可走的全局路径"
            return
        cost = self._lesson_cost(grid, circles, places)
        with self.lock:
            tune = dict(self.local_tune)
        cmd = local_command(local, pose, path, cost, speed, tune=tune)
        if local == "none" and path_ahead_blocked(cost, pose, path, 1.6):
            with self.lock:
                self.nav["paused"] = True
                self.nav["rollouts"] = cmd.get("rollouts") or []
                self.nav["chosen"] = cmd.get("chosen") or []
                self.nav["status"] = "前方大约 1.6 米有障碍。不带局部规划器就会停。改选 DWA、MPPI 或动态避障，狗会试着绕开。"
            return
        if cmd["arrived"]:
            with self.lock:
                self.nav["active"] = False
                self.nav["demo"] = False
                self.nav["rollouts"] = []
                self.nav["status"] = "演示走到了路径尽头"
            return
        self._nudge_demo(cmd["vx"], cmd["wz"], scale, cost)
        with self.lock:
            self.nav["rollouts"] = cmd["rollouts"]
            self.nav["chosen"] = cmd.get("chosen") or []
            title = {"none": "只跟全局路径", "dwa": "DWA", "mppi": "MPPI", "avoid": "动态避障"}.get(local, local)
            if cmd.get("clear", True):
                self.nav["status"] = (
                    f"演示中 · {title} · {speed:.2f} m/s · 时间×{_scale_label(scale)} · 没给真机发速度"
                )
            else:
                self.nav["status"] = f"{title} 的试探都会撞上，这一拍停住。把障碍拖到路边，或右键删掉。"

    def _nudge_demo(self, vx: float, wz: float, scale: float = 1.0, grid=None) -> None:
        now = time.time()
        with self.lock:
            if self.demo_pose is None:
                self._demo_stamp = now
                return
            x, y, yaw = self.demo_pose
            stamp = self._demo_stamp
            self._demo_stamp = now
        if stamp is None:
            return
        left = min(4.0, max(0.0, now - stamp) * scale)
        while left > 1e-6:
            step = min(0.1, left)
            nx = x + math.cos(yaw) * vx * step
            ny = y + math.sin(yaw) * vx * step
            if grid is not None and cell_blocked(grid, *world_to_cell(grid, nx, ny)):
                break
            x, y = nx, ny
            yaw = _wrap(yaw + wz * step)
            left -= step
        with self.lock:
            self.demo_pose = (x, y, yaw)

    def _tick_learn(self, grid, pose, places, path, goal, live: bool) -> None:
        with self.lock:
            if self.nav.get("demo"):
                demo = True
            else:
                demo = False
        if demo:
            self._tick_demo(grid, pose, places, path)
            return
        with self.lock:
            holding = self.sim_hold and not live
            if self.nav.get("paused") or holding:
                self.ros.stop()
                return
            kind = self.nav.get("global") or "astar"
            local = self.nav.get("local") or "none"
            force = bool(self.nav.get("force"))
            circles = [dict(item) for item in self.obstacles]
            rev = self.obstacle_rev
        cost = prepare_cost(grid, circles, self._keepouts_of(places), INFLATE_M)
        now = time.time()
        with self.lock:
            last = float(self.nav.get("checked") or 0)
            seen = self.nav.get("seen_rev", -1)
        due = force or not path or (now - last) >= 1.0 or rev != seen
        blocked = bool(path) and path_blocked(cost, path)
        if due and (force or not path or blocked):
            result = plan_global(kind, cost, (pose[0], pose[1]), (goal[0], goal[1]), record=False)
            new_path = result.get("path")
            with self.lock:
                self.nav["checked"] = now
                self.nav["seen_rev"] = rev
                self.nav["force"] = False
                if new_path:
                    if blocked:
                        self.nav["previous_path"] = path
                        self.nav["previous_until"] = now + 4
                        self.nav["status"] = "这条路被挡住了，全局规划已换一条"
                    self.nav["path"] = new_path
                    path = new_path
                else:
                    self.nav["path"] = []
                    self.nav["paused"] = True
                    self.nav["rollouts"] = []
                    if kind in ("rrt", "rrtstar"):
                        self.nav["status"] = "这次随机点没接到终点，已经停下。再点一次会换一批点。"
                    else:
                        self.nav["status"] = "所有路都堵死了，已经停下。去掉演示障碍，或等地图更新后，点「继续尝试找路」。"
            if not new_path:
                self.ros.stop()
                return
        elif due:
            with self.lock:
                self.nav["checked"] = now
                self.nav["seen_rev"] = rev
                self.nav["force"] = False
        with self.lock:
            if self.nav.get("previous_until") and now > float(self.nav["previous_until"]):
                self.nav["previous_path"] = []
            path = list(self.nav["path"])
            local = self.nav.get("local") or "none"
            kind = self.nav.get("global") or "astar"
        if not path:
            self.ros.stop()
            return
        with self.lock:
            tune = dict(self.local_tune)
        cmd = local_command(local, pose, path, cost, NAV_SPEED, tune=tune)
        if cmd["arrived"]:
            self.ros.stop()
            self._arrived()
            return
        moving = abs(cmd["vx"]) > 1e-3 or abs(cmd["wz"]) > 1e-3
        if live and moving:
            self.ros.set_twist(cmd["vx"], 0.0, cmd["wz"], True)
        else:
            self.ros.stop()
            if not live:
                self._nudge_sim(cmd["vx"], cmd["wz"], cost)
        with self.lock:
            self.nav["rollouts"] = cmd["rollouts"]
            self.nav["chosen"] = cmd.get("chosen") or []
            hold = self.nav.get("status", "").startswith("这条路被挡住了") and now <= float(self.nav.get("previous_until") or 0)
            if hold:
                return
            title = {"dijkstra": "Dijkstra", "astar": "A*", "rrt": "RRT", "rrtstar": "RRT*"}.get(kind, kind)
            local_title = {"none": "只跟全局路径", "dwa": "DWA", "mppi": "MPPI", "avoid": "动态避障"}.get(local, local)
            sim = "" if live else " · 模拟，没给真机发速度"
            self.nav["status"] = f"正在前往 · {title} · {local_title}{sim}"

    def _nudge_sim(self, vx: float, wz: float, grid=None) -> None:
        now = time.time()
        with self.lock:
            if self.sim_hold or self.sim_pose is None:
                self._sim_stamp = now
                return
            x, y, yaw = self.sim_pose
            stamp = self._sim_stamp
            self._sim_stamp = now
        if stamp is None:
            return
        left = min(0.25, now - stamp)
        if left <= 0:
            return
        while left > 1e-6:
            step = min(0.1, left)
            nx = x + math.cos(yaw) * vx * step
            ny = y + math.sin(yaw) * vx * step
            if grid is not None and cell_blocked(grid, *world_to_cell(grid, nx, ny)):
                break
            x, y = nx, ny
            yaw = _wrap(yaw + wz * step)
            left -= step
        with self.lock:
            if not self.sim_hold:
                self.sim_pose = (x, y, yaw)

    def set_sim_pose(self, x: float, y: float, hold: bool = False, seq: int | None = None) -> dict:
        """Move the offline dog. Ignored while map→base_footprint is actually tracking."""
        grid, _, _showing = self._grid()
        with self.lock:
            if self.tracking:
                return {"ok": False, "error": "真机定位还在，位置跟狗走，不能拖。"}
            if seq is not None and seq < self._sim_seq:
                pose = self.sim_pose
                return {
                    "ok": True,
                    "stale": True,
                    "x": None if pose is None else pose[0],
                    "y": None if pose is None else pose[1],
                }
            if seq is not None:
                self._sim_seq = seq
        if grid is None:
            return {"ok": False, "error": "还没有地图"}
        # Snap onto a cell the planner can leave. A click in gray or on a thin wall still lands in the corridor.
        free = nearest_free(self._walkable(grid), float(x), float(y), 8.0)
        if free is None:
            return {"ok": False, "error": "这里是墙或还没扫到，附近 8 米内没有能站的地方"}
        with self.lock:
            heading = self.sim_pose[2] if self.sim_pose is not None else 0.0
            self.sim_pose = (free[0], free[1], heading)
            if self.demo_pose is not None:
                self.demo_pose = (free[0], free[1], heading)
            self.sim_hold = bool(hold)
            self._sim_stamp = time.time()
            walking = self.nav.get("active") and self.nav.get("mode") == "learn"
            if walking and not hold:
                self.nav["force"] = True
                self.nav["path"] = []
                self.nav["paused"] = False
                self.nav["status"] = "已经挪到新位置，正在重新找路"
        return {"ok": True, "x": free[0], "y": free[1]}

    def _walkable(self, grid):
        key = (grid.width, grid.height, round(grid.resolution, 4), id(grid.data))
        with self.lock:
            if key == self._walk_key and self._walk_grid is not None:
                return self._walk_grid
        thick = inflate(grid, INFLATE_M)
        with self.lock:
            self._walk_key = key
            self._walk_grid = thick
        return thick

    def _token_of(self, grid) -> tuple:
        acc = 2166136261
        for value in grid.data:
            acc = ((acc ^ (value & 0xFF)) * 16777619) & 0xFFFFFFFF
        return (
            grid.width,
            grid.height,
            round(grid.origin_x, 2),
            round(grid.origin_y, 2),
            round(grid.resolution, 4),
            acc,
        )

    def _sync_map(self, grid) -> int:
        token = None if grid is None else self._token_of(grid)
        with self.lock:
            if token != self._token:
                self._token = token
                self._png_seq += 1
                self._png = b""
            return self._png_seq

    def state(self) -> dict:
        grid, pose, live = self._grid()
        with self.lock:
            tracking = self.tracking
        ros_map, _ros_pose = self.ros.snapshot()
        seq = self._sync_map(grid)
        maps = list_saved_maps()
        if ros_map is not None:
            maps.insert(
                0,
                {
                    "id": "live",
                    "label": "实时建图",
                    "width": ros_map.width,
                    "height": ros_map.height,
                },
            )
        with self.lock:
            cost_key = (self._token, self.obstacle_rev)
            if cost_key != self._cost_key:
                self._cost_key = cost_key
                self._cost_seq += 1
                self._cost_png = b""
            learn = {
                "obstacles": self.obstacles,
                "rev": self.obstacle_rev,
                "cost_seq": self._cost_seq,
                "control_hz": 10,
                "global_hz": 1,
            }
            if self.follow_live:
                detail = self.ros.detail if live else self.ros.detail + " · 没有真机，进阶学习里可以拖动狗"
                shown_id = "live" if live else self.map_id
            else:
                detail = f"正在看已保存的地图 · {map_label(self.map_id)}"
                shown_id = self.map_id
            return {
                "ros": self.ros.ok,
                "ros_detail": detail,
                "map_id": shown_id,
                "maps": maps,
                "estop": self.estop,
                "teleop": self.teleop,
                "tele_speed": self.tele_speed,
                "twist": list(self.tele_twist),
                "live_map": live,
                "cable": cable_up(),
                "session": session_public(self.session),
                "map": None
                if grid is None
                else {
                    "width": grid.width,
                    "height": grid.height,
                    "resolution": grid.resolution,
                    "origin_x": grid.origin_x,
                    "origin_y": grid.origin_y,
                    "seq": seq,
                },
                "pose": self._pose_public(pose, tracking),
                "places": self.places,
                "nav": self.nav,
                "mission": self.mission,
                "learn": learn,
            }

    def _pose_public(self, pose, tracking: bool) -> dict | None:
        shown = pose
        sim = not tracking
        if self.nav.get("active") and self.nav.get("demo") and self.demo_pose is not None:
            shown = self.demo_pose
            sim = True
        if shown is None:
            return None
        return {"x": shown[0], "y": shown[1], "yaw": shown[2], "sim": sim}

    def png(self) -> bytes:
        grid, _, _ = self._grid()
        if grid is None:
            return b""
        seq = self._sync_map(grid)
        with self.lock:
            cached = self._png
        if cached:
            return cached
        blob = to_png_bytes(grid)
        with self.lock:
            if self._png_seq == seq:
                self._png = blob
        return blob

    def cost_layer(self) -> bytes:
        grid, _, _ = self._grid()
        if grid is None:
            return b""
        self._sync_map(grid)
        with self.lock:
            key = (self._token, self.obstacle_rev)
            cached = self._cost_png if key == self._cost_key else b""
            circles = [dict(item) for item in self.obstacles]
            places = list(self.places)
        if cached:
            return cached
        thick = prepare_cost(grid, circles, self._keepouts_of(places), INFLATE_M)
        blob = cost_png(grid, thick, circles, INFLATE_M)
        with self.lock:
            if (self._token, self.obstacle_rev) == key:
                self._cost_key = key
                self._cost_png = blob
        return blob

    def set_teleop(self, on: bool) -> None:
        with self.lock:
            if on and (self.nav["active"] or self.mission["active"]):
                return
            self.teleop = on
            if not on:
                self.tele_twist = (0.0, 0.0, 0.0)
        if not on:
            self.ros.stop()

    def set_keys(self, keys: dict) -> None:
        with self.lock:
            if not self.teleop or self.estop:
                self.tele_twist = (0.0, 0.0, 0.0)
                return
            speed = self.tele_speed
            vx = (1 if keys.get("w") else 0) - (1 if keys.get("s") else 0)
            vy = (1 if keys.get("a") else 0) - (1 if keys.get("d") else 0)
            wz = (1 if keys.get("q") else 0) - (1 if keys.get("e") else 0)
            self.tele_twist = (vx * speed, vy * speed, wz * 0.6)

    def save_map(self) -> dict:
        with self.lock:
            follow = self.follow_live
            map_id = self.map_id
            session = dict(self.session) if self.session else None
        if session and session.get("mode") == "localization":
            return {"ok": False, "error": "这次是只定位，不会改这张图。"}
        target = MAP_DIR
        if session and session.get("mode") == "mapping" and session.get("dir"):
            target = Path(session["dir"])
        elif not follow and map_id != "data/map":
            return {"ok": False, "error": "正在看的是另一份已保存地图，不会盖掉当前工作图。"}
        grid, _, live = self._grid()
        if grid is None:
            return {"ok": False, "error": "还没有地图。先启动在线建图。"}
        save_ros_map(grid, target)
        with self.lock:
            self.saved_grid = grid.copy()
            if session and session.get("mode") == "mapping":
                self.map_dir = target
                self.map_id = session.get("map_id") or self.map_id
            elif not self.follow_live:
                self.map_id = "data/map"
                self.map_dir = MAP_DIR
        self._save_semantic()
        return {"ok": True, "live": live, "width": grid.width, "height": grid.height, "dir": str(target)}

    def begin_session(self, body: dict, apply_robot: bool) -> dict:
        """Record the map and mode for this robot connection. Does not publish cmd_vel."""
        is_new = bool(body.get("new"))
        mode = "mapping" if is_new else (body.get("mode") or "mapping")
        if mode not in ("mapping", "localization"):
            return {"ok": False, "error": "模式只能是建图或只定位。"}
        pose = None
        if is_new:
            name = clean_map_name(str(body.get("name") or ""))
            if name is None:
                return {"ok": False, "error": "新图名字用中文、字母或数字，不要带斜杠。"}
            folder = DATA / name
            if folder.exists():
                return {"ok": False, "error": "已经有这个名字了，换一个，或直接选那张图。"}
            folder.mkdir(parents=True)
            (folder / "note.json").write_text(
                json.dumps({"title": name, "mode": "mapping"}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            (folder / "semantic.json").write_text(
                json.dumps({"places": [], "mission": ""}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            map_id = f"data/{name}"
            label = name
            directory = folder
            map_file = None
        else:
            map_id = str(body.get("id") or "")
            directory = resolve_saved_map(map_id)
            if directory is None:
                return {"ok": False, "error": "没有这份地图"}
            if not has_posegraph(directory):
                return {"ok": False, "error": "这张图没有位姿图，不能拿来建图或只定位。迷宫图只适合不接狗时看。"}
            label = map_label(map_id)
            map_file = str(directory / "map")
            if mode == "localization" or body.get("x") is not None:
                try:
                    pose = (float(body["x"]), float(body["y"]), math.radians(float(body.get("yaw_deg") or 0)))
                except (KeyError, TypeError, ValueError):
                    pose = None
            if mode == "localization" and pose is None:
                return {"ok": False, "error": "只定位要在地图上点狗现在站的位置。"}
        if not SLAM_TEMPLATE.is_file():
            return {"ok": False, "error": "找不到建图参数模板。"}
        write_slam_params(SLAM_TEMPLATE, SLAM_PARAMS, mode, map_file, pose if not is_new else None)
        detail = self._apply_slam(mode) if apply_robot else "选择已记下。接上狗并重新打开建图程序后，会按这个模式启动。不会给狗发速度。"
        record = {
            "map_id": map_id,
            "label": label,
            "mode": mode,
            "new": is_new,
            "dir": str(directory),
            "detail": detail,
        }
        SESSION_FILE.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        self.stop_motion()
        with self.lock:
            self.session = record
            self.follow_live = True
            self.map_id = map_id
            self.map_dir = directory
            self.sim_pose = None
            self.sim_hold = False
            self._sim_stamp = None
            if is_new:
                self.saved_grid = None
            else:
                loaded = load_ros_map(directory)
                if loaded is not None:
                    self.saved_grid = loaded
            self._clear_view()
        self._load_semantic()
        return {"ok": True, "mode": mode, "map_id": map_id, "label": label, "detail": detail}

    def _apply_slam(self, mode: str) -> str:
        if not cable_up():
            return "狗还没接上。选择已记下，下次打开建图程序会用这个模式。"
        stopped = _stop_slam_nodes()
        launch = "localization_launch.py" if mode == "localization" else "online_async_launch.py"
        log_path = DATA / "slam_session.log"
        try:
            log = open(log_path, "ab")
        except OSError:
            return "选择已记下，但写不了建图日志。"
        try:
            proc = subprocess.Popen(
                [
                    "ros2",
                    "launch",
                    "slam_toolbox",
                    launch,
                    f"slam_params_file:={SLAM_PARAMS}",
                    "use_sim_time:=false",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            log.close()
            return f"选择已记下，但没能启动建图程序：{exc}"
        self._slam_proc = proc
        note = "已按这个模式重启建图程序，没有给狗发速度。"
        if stopped:
            note = "已停掉原来的建图节点。" + note
        return note

    def select_map(self, map_id: str) -> dict:
        """Show a saved map, or the live /map when map_id is \"live\". Does not move the robot."""
        if map_id == "live":
            ros_map, _pose = self.ros.snapshot()
            if ros_map is None:
                return {"ok": False, "error": "现在没有实时地图。狗没接上，或者建图程序没在跑。"}
            self.stop_motion()
            fallback_id = self._default_map_id()
            fallback = resolve_saved_map(fallback_id)
            saved = load_ros_map(fallback) if fallback is not None else None
            with self.lock:
                self.follow_live = True
                self.sim_pose = None
                self.sim_hold = False
                self._sim_stamp = None
                self.map_id = fallback_id
                if fallback is not None:
                    self.map_dir = fallback
                if saved is not None:
                    self.saved_grid = saved
                self._clear_view()
            self._load_semantic()
            return {"ok": True, "id": "live"}
        path = resolve_saved_map(str(map_id))
        if path is None:
            return {"ok": False, "error": "没有这份地图"}
        grid = load_ros_map(path)
        if grid is None:
            return {"ok": False, "error": "地图文件读不出来"}
        self.stop_motion()
        with self.lock:
            self.follow_live = False
            self.sim_pose = None
            self.sim_hold = False
            self._sim_stamp = None
            self.map_id = str(map_id)
            self.map_dir = path
            self.saved_grid = grid
            self.places = []
            self._clear_view()
        self._load_semantic()
        return {"ok": True, "id": self.map_id, "width": grid.width, "height": grid.height}

    def _clear_view(self) -> None:
        self.nav["active"] = False
        self.nav["path"] = []
        self.nav["goal"] = None
        self.nav["status"] = "空闲"
        self.mission["active"] = False
        self.mission["status"] = "空闲"
        self.preview_path = []
        self.obstacles = []
        self.obstacle_rev += 1

    def set_places(self, places: list, mission_text: str | None = None) -> dict:
        clean = []
        for item in places:
            name = str(item.get("name", "")).strip()
            points = item.get("points") or []
            if not name or len(points) < 3:
                continue
            kind = "keepout" if item.get("kind") == "keepout" else "place"
            poly = [(float(p[0]), float(p[1])) for p in points]
            goal = None
            if kind == "place":
                grid, _, _ = self._grid()
                if grid is not None:
                    hit = free_inside(grid, poly)
                    goal = list(hit) if hit else None
            clean.append({"name": name, "kind": kind, "points": poly, "goal": goal})
        with self.lock:
            self.places = clean
            if mission_text is not None:
                self.mission["text"] = mission_text
        self._save_semantic()
        return {"ok": True, "places": clean, "mission": self.mission.get("text") or ""}

    def preview_goal(self, body: dict) -> dict:
        grid, pose, _ = self._grid()
        if grid is None:
            return {"ok": False, "error": "还没有地图"}
        if pose is None:
            return {"ok": False, "error": "还没有定位，只能先看地图，不能规划"}
        goal = self._resolve_goal(body, grid)
        if goal is None:
            return {"ok": False, "error": "目标不在可走区域里"}
        with self.lock:
            places = list(self.places)
        path = self._plan_to(grid, pose, goal, places)
        if not path:
            return {"ok": False, "error": "没有找到路"}
        return {"ok": True, "goal": list(goal), "path": path}

    def start_nav(self, body: dict) -> dict:
        with self.lock:
            if self.estop:
                return {"ok": False, "error": "急停中"}
            if self.mission["active"]:
                return {"ok": False, "error": "任务还在执行"}
            if self.nav.get("active") and self.nav.get("mode") == "learn":
                return {"ok": False, "error": "进阶学习的导航还在走，先停止"}
            self.teleop = False
            self.tele_twist = (0.0, 0.0, 0.0)
        grid, pose, _ = self._grid()
        if grid is None or pose is None:
            return {"ok": False, "error": "需要地图和定位。建图程序要在跑。"}
        goal = self._resolve_goal(body, grid)
        if goal is None:
            return {"ok": False, "error": "目标不在可走区域里"}
        place = body.get("place")
        with self.lock:
            self.nav = {
                "active": True,
                "goal": list(goal),
                "place": place,
                "path": [],
                "status": "规划中",
                "mode": "basic",
            }
        return {"ok": True}

    def stop_motion(self) -> None:
        with self.lock:
            self.nav["active"] = False
            self.nav["paused"] = False
            self.nav["status"] = "已停止"
            self.nav["rollouts"] = []
            self.mission["active"] = False
            self.mission["status"] = "已停止"
            self.teleop = False
            self.tele_twist = (0.0, 0.0, 0.0)
        self.ros.stop()

    def start_mission(self, text: str) -> dict:
        with self.lock:
            if self.estop:
                return {"ok": False, "error": "急停中"}
            if self.nav.get("active") and self.nav.get("mode") == "learn":
                return {"ok": False, "error": "进阶学习的导航还在走，先停止"}
            names = [p["name"] for p in self.places if p.get("kind") != "keepout"]
        parsed = parse_mission(text, names)
        if not parsed.get("ok"):
            return parsed
        with self.lock:
            self.teleop = False
            self.mission = {
                "active": True,
                "text": text,
                "steps": parsed["steps"],
                "index": 0,
                "status": "开始",
                "log": ["开始：" + text],
            }
            self._advance_locked()
        self._save_semantic()
        return {"ok": True, "steps": parsed["steps"]}

    def mission_continue(self, note: str = "") -> dict:
        with self.lock:
            if not self.mission["active"]:
                return {"ok": False, "error": "没有正在等待的任务"}
            steps = self.mission["steps"]
            idx = self.mission["index"]
            if idx >= len(steps) or steps[idx]["op"] != "wait":
                return {"ok": False, "error": "当前不是等待步骤"}
            if note:
                self.mission["log"].append("交互：" + note[:80])
            self.mission["index"] += 1
            self._advance_locked()
        return {"ok": True}

    def _stop_nav_only(self) -> None:
        """Stop a walk so a preview cannot pull the dog back. Leaves the remembered pose."""
        with self.lock:
            if not self.nav.get("active"):
                return
            self.nav["active"] = False
            self.nav["demo"] = False
            self.nav["paused"] = False
            self.nav["rollouts"] = []
            self.nav["chosen"] = []
        self.ros.stop()

    def learn_trace(self, body: dict) -> dict:
        kind = body.get("planner") if body.get("planner") in GLOBAL_PLANNERS else "astar"
        grid, pose, _ = self._grid()
        self._stop_nav_only()
        if grid is None:
            return {"ok": False, "error": "还没有地图", "frames": []}
        if pose is None:
            return {"ok": False, "error": "还没有定位，只能先看地图", "frames": []}
        goal = self._resolve_goal(body, grid)
        if goal is None:
            return {"ok": False, "error": "目标不在可走区域里", "frames": []}
        with self.lock:
            places = list(self.places)
            circles = [dict(item) for item in self.obstacles]
        cost = prepare_cost(grid, circles, self._keepouts_of(places), INFLATE_M)
        result = plan_global(kind, cost, (pose[0], pose[1]), goal, record=bool(body.get("animate", True)))
        path = result.get("path") or []
        payload = {
            "ok": bool(path),
            "planner": kind,
            "goal": list(goal),
            "path": path,
            "frames": result.get("frames") or [],
            "expanded": result.get("expanded") or 0,
            "nodes": result.get("nodes") or 0,
        }
        if not path:
            payload["error"] = "没有找到路。下面如果有动画，就是它搜过的地方。"
        with self.lock:
            self.preview_path = path
        return payload

    def learn_start(self, body: dict) -> dict:
        kind = body.get("planner") if body.get("planner") in GLOBAL_PLANNERS else "astar"
        local = body.get("local") if body.get("local") in LOCAL_PLANNERS else "none"
        with self.lock:
            if self.estop:
                return {"ok": False, "error": "急停中"}
            if self.mission["active"]:
                return {"ok": False, "error": "任务还在执行，先停止任务"}
            if self.nav.get("active") and self.nav.get("mode") != "learn":
                return {"ok": False, "error": "自主导航还在走，先停止"}
            places = list(self.places)
            circles = [dict(item) for item in self.obstacles]
            rev = self.obstacle_rev
        grid, pose, _ = self._grid()
        if grid is None or pose is None:
            return {"ok": False, "error": "需要地图和定位。建图程序要在跑。"}
        goal = self._resolve_goal(body, grid)
        if goal is None:
            return {"ok": False, "error": "目标不在可走区域里"}
        cost = prepare_cost(grid, circles, self._keepouts_of(places), INFLATE_M)
        result = plan_global(kind, cost, (pose[0], pose[1]), (goal[0], goal[1]), record=False)
        path = result.get("path") or []
        blocked = not path
        with self.lock:
            self.teleop = False
            self.tele_twist = (0.0, 0.0, 0.0)
            self.nav = {
                "active": True,
                "paused": blocked,
                "mode": "learn",
                "goal": list(goal),
                "place": body.get("place"),
                "path": path,
                "global": kind,
                "local": local,
                "rollouts": [],
                "previous_path": [],
                "force": False,
                "checked": time.time(),
                "seen_rev": rev,
                "status": (
                    "这次随机点没接到终点，已经停下。再点一次会换一批点。"
                    if blocked and kind in ("rrt", "rrtstar")
                    else "所有路都堵死了，已经停下。去掉演示障碍，或等地图更新后，点「继续尝试找路」。"
                    if blocked
                    else "规划完成，准备走"
                ),
            }
        if blocked:
            self.ros.stop()
        return {"ok": True, "blocked": blocked, "path": path}

    def learn_retry(self) -> dict:
        with self.lock:
            if self.nav.get("mode") != "learn" or not self.nav.get("active"):
                return {"ok": False, "error": "先在进阶学习里点「开始前往」"}
            self.nav["paused"] = False
            if self.nav.get("demo"):
                self.nav["force"] = False
                self.nav["status"] = "继续沿这条全局路径演示"
            else:
                self.nav["force"] = True
                self.nav["status"] = "正在用最新代价地图重新找路"
        return {"ok": True}

    def learn_demo(self, body: dict) -> dict:
        """Follow the preview path on the page. Does not publish cmd_vel."""
        op = body.get("op") or "start"
        if op in ("scale", "speed"):
            try:
                scale = float(body.get("scale") if body.get("scale") is not None else body.get("speed"))
            except (TypeError, ValueError):
                return {"ok": False, "error": "时间倍数不是数字"}
            scale = _demo_scale(scale)
            with self.lock:
                self.nav["time_scale"] = scale
                self.nav["speed"] = NAV_SPEED
            return {"ok": True, "scale": scale, "speed": NAV_SPEED}
        if op == "local":
            local = body.get("local") if body.get("local") in LOCAL_PLANNERS else "none"
            tune = clamp_tune(body) if "horizon" in body else None
            with self.lock:
                if tune is not None:
                    self.local_tune = tune
                if self.nav.get("demo"):
                    self.nav["local"] = local
                    if self.nav.get("paused"):
                        self.nav["paused"] = False
                        self.nav["status"] = "换了局部规划器，继续沿原来的全局路径"
            return {"ok": True, "local": local}
        if op == "tune":
            tune = clamp_tune(body)
            with self.lock:
                self.local_tune = tune
            return {"ok": True, "tune": tune}
        with self.lock:
            path = [tuple(point) for point in (self.preview_path or [])]
        if len(path) < 2:
            return {"ok": False, "error": "先播放决策动画，或只留下路径。"}
        try:
            scale = float(body.get("scale") or 4)
        except (TypeError, ValueError):
            scale = 4.0
        scale = _demo_scale(scale)
        local = body.get("local") if body.get("local") in LOCAL_PLANNERS else "none"
        kind = body.get("planner") if body.get("planner") in GLOBAL_PLANNERS else "astar"
        yaw = math.atan2(path[1][1] - path[0][1], path[1][0] - path[0][0])
        self.ros.stop()
        with self.lock:
            self.demo_pose = (float(path[0][0]), float(path[0][1]), yaw)
            self._demo_stamp = time.time()
            self.teleop = False
            self.tele_twist = (0.0, 0.0, 0.0)
            self.nav = {
                "active": True,
                "paused": False,
                "mode": "learn",
                "demo": True,
                "goal": [path[-1][0], path[-1][1]],
                "place": None,
                "path": [[point[0], point[1]] for point in path],
                "global": kind,
                "local": local,
                "speed": NAV_SPEED,
                "time_scale": scale,
                "rollouts": [],
                "previous_path": [],
                "force": False,
                "checked": time.time(),
                "seen_rev": self.obstacle_rev,
                "status": "演示行走，没给真机发速度",
            }
        return {"ok": True, "speed": NAV_SPEED, "scale": scale, "local": local}

    def _shaped(self, body: dict, x: float, y: float, path: list) -> dict:
        name = str(body.get("shape") or "person")
        if name not in OBSTACLE_SHAPES:
            name = "person"
        spec = OBSTACLE_SHAPES[name]
        yaw = 0.0
        if path and len(path) >= 2:
            best = 0
            best_d = 1e18
            for index, point in enumerate(path[:-1]):
                dist = (float(point[0]) - x) ** 2 + (float(point[1]) - y) ** 2
                if dist < best_d:
                    best_d = dist
                    best = index
            a, b = path[best], path[best + 1]
            yaw = math.atan2(float(b[1]) - float(a[1]), float(b[0]) - float(a[0])) + math.pi / 2
        return {
            "x": x,
            "y": y,
            "w": spec["w"],
            "h": spec["h"],
            "yaw": yaw,
            "shape": name,
            "dynamic": False,
        }

    def _resume_after_obstacle(self, note: str) -> None:
        if self.nav.get("demo") and self.nav.get("paused"):
            self.nav["paused"] = False
            self.nav["status"] = note + "演示继续，还是没给真机发速度。"
        elif self.nav.get("mode") == "learn" and self.nav.get("paused"):
            self.nav["status"] = note + "狗还停着。点「继续尝试找路」。"

    def learn_obstacle(self, body: dict) -> dict:
        op = body.get("op") or "point"
        if op == "clear":
            with self.lock:
                self.obstacles = []
                self.obstacle_rev += 1
                self._resume_after_obstacle("演示障碍已清掉。")
            return {"ok": True}
        if op == "delete":
            index = int(body.get("index", -1))
            with self.lock:
                if 0 <= index < len(self.obstacles):
                    self.obstacles.pop(index)
                    self.obstacle_rev += 1
                    self._resume_after_obstacle("这个障碍已删掉。")
            return {"ok": True}
        grid, pose, _ = self._grid()
        if grid is None:
            return {"ok": False, "error": "还没有地图"}
        if op == "move":
            try:
                index = int(body.get("index", -1))
                x = float(body["x"])
                y = float(body["y"])
            except (KeyError, TypeError, ValueError):
                return {"ok": False, "error": "拖动需要序号和位置"}
            hold = bool(body.get("hold"))
            if not hold and cell_blocked(grid, *world_to_cell(grid, x, y)):
                free = nearest_free(grid, x, y, 0.8)
                if free is not None:
                    x, y = free
            with self.lock:
                if not 0 <= index < len(self.obstacles):
                    return {"ok": False, "error": "没有这个障碍"}
                self.obstacles[index]["x"] = x
                self.obstacles[index]["y"] = y
                if not hold:
                    self.obstacle_rev += 1
            return {"ok": True}
        if op == "path":
            with self.lock:
                if self.nav.get("active") and self.nav.get("path"):
                    path = list(self.nav["path"])
                else:
                    path = list(self.preview_path or [])
            if not path:
                return {"ok": False, "error": "先播放动画或规划出一条路，再堵在路上"}
            mid = _ahead(path, pose, 1.3)
            circle = self._shaped(body, float(mid[0]), float(mid[1]), path)
        elif op == "side":
            if pose is None:
                return {"ok": False, "error": "还没有定位，放不了侧向障碍"}
            yaw = pose[2]
            circle = {
                "x": pose[0] + math.cos(yaw + 1.15) * 0.62,
                "y": pose[1] + math.sin(yaw + 1.15) * 0.62,
                "r": 0.16,
                "dynamic": True,
                "vx": -math.sin(yaw) * 0.16,
                "vy": math.cos(yaw) * 0.16,
            }
            free = nearest_free(grid, circle["x"], circle["y"], 0.8)
            if free is None:
                return {"ok": False, "error": "旁边没有空地放障碍"}
            circle["x"], circle["y"] = free
        else:
            try:
                x = float(body["x"])
                y = float(body["y"])
            except (KeyError, TypeError, ValueError):
                return {"ok": False, "error": "需要在地图上点一个位置"}
            with self.lock:
                guide = list(self.nav["path"]) if self.nav.get("path") else list(self.preview_path or [])
            circle = self._shaped(body, x, y, guide)
            free = nearest_free(grid, circle["x"], circle["y"], 0.8)
            if free is None:
                return {"ok": False, "error": "这里附近不能放障碍"}
            circle["x"], circle["y"] = free
        with self.lock:
            if len(self.obstacles) >= 12:
                return {"ok": False, "error": "演示障碍最多 12 个，先清掉几个"}
            self.obstacles.append(circle)
            self.obstacle_rev += 1
        return {"ok": True}

    def _resolve_goal(self, body: dict, grid):
        if body.get("place"):
            with self.lock:
                for place in self.places:
                    if place.get("name") == body["place"] and place.get("kind") != "keepout":
                        poly = [(p[0], p[1]) for p in place["points"]]
                        if place.get("goal"):
                            return tuple(place["goal"])
                        return free_inside(grid, poly)
            return None
        x, y = float(body["x"]), float(body["y"])
        return nearest_free(grid, x, y, 0.8)


CONSOLE = Console()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def _send(self, code: int, body: bytes, content: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload: dict) -> None:
        self._send(code, json.dumps(payload, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _read(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        return json.loads(self.rfile.read(n).decode())

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/app.css":
            self._send(200, (STATIC / "app.css").read_bytes(), "text/css; charset=utf-8")
            return
        if path == "/app.js":
            self._send(200, (STATIC / "app.js").read_bytes(), "text/javascript; charset=utf-8")
            return
        if path == "/api/state":
            self._json(200, CONSOLE.state())
            return
        if path == "/map.png":
            blob = CONSOLE.png()
            if not blob:
                self._send(404, b"", "image/png")
                return
            self._send(200, blob, "image/png")
            return
        if path == "/cost.png":
            blob = CONSOLE.cost_layer()
            if not blob:
                self._send(404, b"", "image/png")
                return
            self._send(200, blob, "image/png")
            return
        if path == "/cloud.bin":
            blob = CONSOLE.ros.cloud_blob()
            self._send(200, blob, "application/octet-stream")
            return
        self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            body = self._read()
        except json.JSONDecodeError:
            self._json(400, {"ok": False, "error": "请求不是 JSON"})
            return
        if path == "/api/estop":
            CONSOLE.estop = bool(body.get("on", True))
            if CONSOLE.estop:
                CONSOLE.stop_motion()
            self._json(200, {"ok": True, "estop": CONSOLE.estop})
            return
        if path == "/api/teleop":
            CONSOLE.set_teleop(bool(body.get("on")))
            if "speed" in body:
                CONSOLE.tele_speed = max(0.05, min(MAX_SPEED, float(body["speed"])))
            self._json(200, {"ok": True})
            return
        if path == "/api/keys":
            CONSOLE.set_keys(body.get("keys") or {})
            self._json(200, {"ok": True})
            return
        if path == "/api/map/save":
            self._json(200, CONSOLE.save_map())
            return
        if path == "/api/session":
            self._json(200, CONSOLE.begin_session(body, cable_up()))
            return
        if path == "/api/map/select":
            self._json(200, CONSOLE.select_map(str(body.get("id") or "")))
            return
        if path == "/api/places":
            mission = body.get("mission") if "mission" in body else None
            self._json(200, CONSOLE.set_places(body.get("places") or [], mission))
            return
        if path == "/api/plan":
            self._json(200, CONSOLE.preview_goal(body))
            return
        if path == "/api/nav/start":
            self._json(200, CONSOLE.start_nav(body))
            return
        if path == "/api/nav/stop":
            CONSOLE.stop_motion()
            self._json(200, {"ok": True})
            return
        if path == "/api/mission/start":
            self._json(200, CONSOLE.start_mission(str(body.get("text") or "")))
            return
        if path == "/api/mission/continue":
            self._json(200, CONSOLE.mission_continue(str(body.get("note") or "")))
            return
        if path == "/api/learn/pose":
            try:
                x = float(body.get("x"))
                y = float(body.get("y"))
            except (TypeError, ValueError):
                self._json(200, {"ok": False, "error": "需要 x 和 y"})
                return
            seq = body.get("seq")
            try:
                seq_n = None if seq is None else int(seq)
            except (TypeError, ValueError):
                seq_n = None
            self._json(200, CONSOLE.set_sim_pose(x, y, bool(body.get("hold")), seq_n))
            return
        if path == "/api/learn/trace":
            self._json(200, CONSOLE.learn_trace(body))
            return
        if path == "/api/learn/start":
            self._json(200, CONSOLE.learn_start(body))
            return
        if path == "/api/learn/demo":
            self._json(200, CONSOLE.learn_demo(body))
            return
        if path == "/api/learn/retry":
            self._json(200, CONSOLE.learn_retry())
            return
        if path == "/api/learn/obstacle":
            self._json(200, CONSOLE.learn_obstacle(body))
            return
        self._json(404, {"ok": False, "error": "没有这个接口"})


def _stop_slam_nodes() -> int:
    """Stop slam_toolbox nodes only. Leave the robot driver running."""
    stopped = 0
    try:
        listing = subprocess.check_output(["ps", "-eo", "pid,cmd"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return 0
    for line in listing.splitlines():
        if "async_slam_toolbox_node" not in line and "localization_slam_toolbox_node" not in line:
            continue
        pid_text = line.strip().split(maxsplit=1)[0]
        if not pid_text.isdigit():
            continue
        try:
            os.kill(int(pid_text), signal.SIGTERM)
            stopped += 1
        except OSError:
            continue
    return stopped


def _demo_scale(value) -> float:
    try:
        scale = float(value)
    except (TypeError, ValueError):
        scale = 4.0
    return max(0.25, min(32.0, scale))


def _scale_label(scale: float) -> str:
    return f"{scale:.2g}"


def _ahead(path, pose, metres: float) -> tuple[float, float]:
    """A point this many metres ahead of the dog along the path."""
    if pose is None or len(path) < 2:
        return _along(path, 0.35)
    x, y = float(pose[0]), float(pose[1])
    best_i = 0
    best_d = 1e18
    best_t = 0.0
    for i in range(len(path) - 1):
        ax, ay = float(path[i][0]), float(path[i][1])
        bx, by = float(path[i + 1][0]), float(path[i + 1][1])
        dx, dy = bx - ax, by - ay
        seg2 = dx * dx + dy * dy
        t = 0.0 if seg2 < 1e-8 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / seg2))
        dist = (x - (ax + t * dx)) ** 2 + (y - (ay + t * dy)) ** 2
        if dist < best_d:
            best_d = dist
            best_i = i
            best_t = t
    ax, ay = float(path[best_i][0]), float(path[best_i][1])
    bx, by = float(path[best_i + 1][0]), float(path[best_i + 1][1])
    cx = ax + best_t * (bx - ax)
    cy = ay + best_t * (by - ay)
    remain = metres
    i = best_i
    while i < len(path) - 1 and remain > 0:
        nx, ny = float(path[i + 1][0]), float(path[i + 1][1])
        seg = math.hypot(nx - cx, ny - cy)
        if seg >= remain and seg > 1e-6:
            t = remain / seg
            return cx + t * (nx - cx), cy + t * (ny - cy)
        remain -= seg
        cx, cy = nx, ny
        i += 1
    end = path[-1]
    return float(end[0]), float(end[1])


def _along(path, fraction: float) -> tuple[float, float]:
    if len(path) == 1:
        return float(path[0][0]), float(path[0][1])
    spans = []
    total = 0.0
    for left, right in zip(path, path[1:]):
        dist = math.hypot(float(right[0]) - float(left[0]), float(right[1]) - float(left[1]))
        spans.append((left, right, dist))
        total += dist
    want = total * fraction
    walked = 0.0
    for left, right, dist in spans:
        if dist > 1e-6 and walked + dist >= want:
            t = (want - walked) / dist
            return (
                float(left[0]) + t * (float(right[0]) - float(left[0])),
                float(left[1]) + t * (float(right[1]) - float(left[1])),
            )
        walked += dist
    end = path[-1]
    return float(end[0]), float(end[1])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Go2 建图与导航本地控制台")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument(
        "--platform-url",
        default=os.environ.get("EDU_PLATFORM_URL", ""),
        help="可选：教学平台地址（如 https://ai-edu-platform.codemao.cn），开启教室真机授权单向轮询",
    )
    parser.add_argument(
        "--platform-token",
        default=os.environ.get("EDU_CLASSROOM_TOKEN", ""),
        help="可选：教学平台 Go2 教室通道的一次性令牌",
    )
    args = parser.parse_args(argv)
    CONSOLE.start()
    bridge = None
    if args.platform_url.strip() and args.platform_token.strip():
        bridge = Go2PlatformBridge(
            CONSOLE,
            platform_url=args.platform_url.strip(),
            token=args.platform_token.strip(),
        )
        bridge.start()
        print(f"已连接教学平台教室授权队列：{args.platform_url.strip()}", flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", int(args.port)), Handler)
    print(f"Go2 控制台 http://127.0.0.1:{int(args.port)}", flush=True)
    try:
        server.serve_forever()
    finally:
        if bridge is not None:
            bridge.stop()
