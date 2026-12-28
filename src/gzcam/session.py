"""Persistent Gazebo session management and camera control."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from gzcam.backends import (
    capture_screenshot,
    find_gz_window,
    restore_workspace,
    switch_workspace,
)
from gzcam.config import GzcamConfig, get_shot_dir, get_state_file, resolve_target
from gzcam.geometry import Pose6, look_at_quat

HEADLESS_SENSOR_MODEL = "__gzcam_sensor__"
HEADLESS_IMAGE_TOPIC = "/gzcam/image"

_HEADLESS_CAMERA_XML = f"""
<model name="{HEADLESS_SENSOR_MODEL}">
  <static>true</static>
  <pose>3 -3 2 0 0.4 2.35</pose>
  <link name="cam_link">
    <sensor name="gzcam_camera" type="camera">
      <always_on>1</always_on>
      <update_rate>10</update_rate>
      <visualize>false</visualize>
      <topic>{HEADLESS_IMAGE_TOPIC}</topic>
      <camera>
        <horizontal_fov>1.047</horizontal_fov>
        <image>
          <width>960</width>
          <height>640</height>
          <format>R8G8B8</format>
        </image>
        <clip><near>0.05</near><far>200</far></clip>
      </camera>
    </sensor>
  </link>
</model>
"""


def load_state(state_file: Path | None = None) -> dict[str, Any]:
    path = state_file or get_state_file()
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {}


def save_state(state: dict[str, Any], state_file: Path | None = None) -> None:
    path = state_file or get_state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def build_gz_cmd(launcher: list[str] | None, *gz_args: str) -> list[str]:
    """Build a `gz ...` command prefixed with an optional launcher wrapper."""
    return [*(launcher or []), "gz", *gz_args]


def is_pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def has_gui_camera_service(
    launcher: list[str] | None,
    partition: str | None,
    cwd: str | None = None,
) -> bool:
    """Return True if Gazebo's `/gui/move_to/pose` service is advertised."""
    cmd = build_gz_cmd(launcher, "service", "-l")
    env = os.environ.copy()
    if partition:
        env["GZ_PARTITION"] = partition
    try:
        out = subprocess.check_output(
            cmd,
            env=env,
            cwd=cwd or None,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        )
        return "/gui/move_to/pose" in out
    except (subprocess.SubprocessError, OSError):
        return False


def get_world_name(sdf_path: str | Path | None) -> str:
    """Return the <world name="..."> attribute from an SDF file, or 'default'."""
    if not sdf_path or not Path(sdf_path).is_file():
        return "default"
    try:
        root = ET.parse(sdf_path).getroot()
        world = root.find("world")
        if world is not None and world.attrib.get("name"):
            return world.attrib["name"]
    except (ET.ParseError, OSError):
        pass
    return "default"


def inject_headless_camera(
    sdf_path: str | Path,
    out_path: str | Path,
    *,
    width: int = 960,
    height: int = 640,
    fov: float = 1.047,
    render_engine: str = "ogre2",
) -> Path:
    """Write a copy of `sdf_path` with a sensors plugin and headless camera sensor injected."""
    tree = ET.parse(sdf_path)
    root = tree.getroot()
    world = root.find("world")
    if world is None:
        raise ValueError(f"gzcam: SDF {sdf_path} has no <world> element")

    has_sensors = any(
        "sensors" in (p.attrib.get("filename", "") + " " + p.attrib.get("name", "")).lower()
        for p in world.findall("plugin")
    )
    if not has_sensors:
        plugin_el = ET.Element(
            "plugin",
            {"filename": "gz-sim-sensors-system", "name": "gz::sim::systems::Sensors"},
        )
        ET.SubElement(plugin_el, "render_engine").text = str(render_engine)
        world.append(plugin_el)

    existing = [m.attrib.get("name") for m in world.findall("model")]
    if HEADLESS_SENSOR_MODEL not in existing:
        cam_el = ET.fromstring(_HEADLESS_CAMERA_XML)
        fov_el = cam_el.find(".//horizontal_fov")
        w_el = cam_el.find(".//image/width")
        h_el = cam_el.find(".//image/height")
        if fov_el is not None:
            fov_el.text = f"{float(fov):g}"
        if w_el is not None:
            w_el.text = str(int(width))
        if h_el is not None:
            h_el.text = str(int(height))
        world.append(cam_el)

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tree.write(dest, encoding="unicode", xml_declaration=True)
    return dest


def _euler_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    import math

    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def get_live_entity_pose6(
    state: dict[str, Any],
    entity_name: str,
    *,
    launcher_override: list[str] | None = None,
) -> Pose6 | None:
    """Query live 6-DOF pose (x, y, z, roll, pitch, yaw) via `gz model -m <name> -p`."""
    launcher = launcher_override if launcher_override is not None else state.get("launcher") or []
    cmd = build_gz_cmd(launcher, "model", "-m", entity_name, "-p")
    env = os.environ.copy()
    if state.get("partition"):
        env["GZ_PARTITION"] = str(state["partition"])
    try:
        out = subprocess.check_output(
            cmd,
            env=env,
            cwd=state.get("cwd") or None,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        )
    except (subprocess.SubprocessError, OSError):
        return None

    vec_re = re.compile(
        r"\[\s*([-+]?(?:\d*\.?\d+(?:[eE][-+]?\d+)?|nan|inf))\s+"
        r"([-+]?(?:\d*\.?\d+(?:[eE][-+]?\d+)?|nan|inf))\s+"
        r"([-+]?(?:\d*\.?\d+(?:[eE][-+]?\d+)?|nan|inf))\s*\]",
        re.IGNORECASE,
    )
    matches = vec_re.findall(out)
    if not matches:
        return None
    x, y, z = (float(v) for v in matches[0])
    if len(matches) >= 2:
        r, p, yaw = (float(v) for v in matches[1])
    else:
        r, p, yaw = 0.0, 0.0, 0.0
    return (x, y, z, r, p, yaw)


def get_live_entity_pose(
    state: dict[str, Any],
    entity_name: str,
    *,
    launcher_override: list[str] | None = None,
) -> tuple[float, float, float] | None:
    """Query the live world position (x, y, z) of a model via `gz model -m <name> -p`."""
    pose6 = get_live_entity_pose6(state, entity_name, launcher_override=launcher_override)
    if pose6 is None:
        return None
    return (pose6[0], pose6[1], pose6[2])


def set_entity_pose(
    state: dict[str, Any],
    entity_name: str,
    pose: Pose6,
    *,
    launcher_override: list[str] | None = None,
) -> bool:
    """Teleport a model to `pose` via `/world/<name>/set_pose`."""
    world_name = state.get("world_name") or get_world_name(state.get("sdf"))
    qx, qy, qz, qw = _euler_to_quat(pose[3], pose[4], pose[5])
    req = (
        f'name: "{entity_name}", '
        f"position: {{x: {pose[0]:.4f}, y: {pose[1]:.4f}, z: {pose[2]:.4f}}}, "
        f"orientation: {{x: {qx:.5f}, y: {qy:.5f}, z: {qz:.5f}, w: {qw:.5f}}}"
    )
    launcher = launcher_override if launcher_override is not None else state.get("launcher") or []
    cmd = build_gz_cmd(
        launcher,
        "service",
        "-s",
        f"/world/{world_name}/set_pose",
        "--reqtype",
        "gz.msgs.Pose",
        "--reptype",
        "gz.msgs.Boolean",
        "--timeout",
        "3000",
        "--req",
        req,
    )
    env = os.environ.copy()
    if state.get("partition"):
        env["GZ_PARTITION"] = str(state["partition"])
    proc = subprocess.run(
        cmd,
        env=env,
        cwd=state.get("cwd") or None,
        capture_output=True,
        text=True,
        check=False,
        timeout=8.0,
    )
    return proc.returncode == 0 and "true" in (proc.stdout or "").lower()


def control_world(
    state: dict[str, Any],
    *,
    pause: bool | None = None,
    step: int | None = None,
    launcher_override: list[str] | None = None,
) -> bool:
    """Send a WorldControl service request (pause, play, or multi_step)."""
    world_name = state.get("world_name") or get_world_name(state.get("sdf"))
    parts: list[str] = []
    if pause is not None:
        parts.append(f"pause: {'true' if pause else 'false'}")
    if step is not None:
        parts.append(f"multi_step: {int(step)}")
    if not parts:
        return False

    launcher = launcher_override if launcher_override is not None else state.get("launcher") or []
    cmd = build_gz_cmd(
        launcher,
        "service",
        "-s",
        f"/world/{world_name}/control",
        "--reqtype",
        "gz.msgs.WorldControl",
        "--reptype",
        "gz.msgs.Boolean",
        "--timeout",
        "3000",
        "--req",
        ", ".join(parts),
    )
    env = os.environ.copy()
    if state.get("partition"):
        env["GZ_PARTITION"] = str(state["partition"])
    proc = subprocess.run(
        cmd,
        env=env,
        cwd=state.get("cwd") or None,
        capture_output=True,
        text=True,
        check=False,
        timeout=8.0,
    )
    return proc.returncode == 0 and "true" in (proc.stdout or "").lower()


def has_headless_camera_topic(
    launcher: list[str] | None,
    partition: str | None,
    cwd: str | None = None,
) -> bool:
    """Return True if the headless camera topic `/gzcam/image` is advertised."""
    cmd = build_gz_cmd(launcher, "topic", "-l")
    env = os.environ.copy()
    if partition:
        env["GZ_PARTITION"] = partition
    try:
        out = subprocess.check_output(
            cmd,
            env=env,
            cwd=cwd or None,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        )
        return HEADLESS_IMAGE_TOPIC in out
    except (subprocess.SubprocessError, OSError):
        return False


_C_ESCAPES = {
    "a": 7,
    "b": 8,
    "f": 12,
    "n": 10,
    "r": 13,
    "t": 9,
    "v": 11,
    "\\": 92,
    '"': 34,
    "'": 39,
}


def _decode_pb_bytes(text: str) -> bytes | None:
    """Linearly decode one or more adjacent protobuf text-format byte-string literals."""
    m = re.search(r'(?<!\w)data:\s*(?=["\'])', text)
    if not m:
        return None
    i = m.end()
    n = len(text)
    out = bytearray()
    saw_literal = False

    while i < n:
        while i < n and text[i] in " \t\r\n":
            i += 1
        if i >= n or text[i] not in ('"', "'"):
            break
        quote = text[i]
        i += 1
        saw_literal = True
        while i < n and text[i] != quote:
            ch = text[i]
            if ch != "\\":
                out.append(ord(ch) & 0xFF)
                i += 1
                continue
            i += 1
            if i >= n:
                break
            esc = text[i]
            if esc in "01234567":
                oct_digits = esc
                i += 1
                while len(oct_digits) < 3 and i < n and text[i] in "01234567":
                    oct_digits += text[i]
                    i += 1
                out.append(int(oct_digits, 8) & 0xFF)
            elif esc in ("x", "X"):
                i += 1
                hex_digits = ""
                while len(hex_digits) < 2 and i < n and text[i] in "0123456789abcdefABCDEF":
                    hex_digits += text[i]
                    i += 1
                if hex_digits:
                    out.append(int(hex_digits, 16) & 0xFF)
            elif esc in _C_ESCAPES:
                out.append(_C_ESCAPES[esc])
                i += 1
            else:
                out.append(ord(esc) & 0xFF)
                i += 1
        if i < n and text[i] == quote:
            i += 1
    return bytes(out) if saw_literal else None


def capture_headless_frame(
    state: dict[str, Any],
    out_path: str | Path,
    *,
    topic: str = HEADLESS_IMAGE_TOPIC,
    launcher_override: list[str] | None = None,
) -> str:
    """Grab one frame from a Gazebo image topic and save as PNG."""
    launcher = launcher_override if launcher_override is not None else state.get("launcher") or []
    cmd = build_gz_cmd(launcher, "topic", "-e", "-n", "1", "-t", topic)
    env = os.environ.copy()
    if state.get("partition"):
        env["GZ_PARTITION"] = str(state["partition"])

    proc = subprocess.run(
        cmd,
        env=env,
        cwd=state.get("cwd") or None,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"gzcam: failed to read image frame from {topic}.")

    text = proc.stdout.decode("latin1")
    wm = re.search(r"\bwidth:\s*(\d+)", text)
    hm = re.search(r"\bheight:\s*(\d+)", text)
    raw_bytes = _decode_pb_bytes(text)
    if not (wm and hm and raw_bytes is not None):
        raise RuntimeError("gzcam: could not parse gz.msgs.Image frame from topic.")

    w, h = int(wm.group(1)), int(hm.group(1))
    if w <= 0 or h <= 0:
        raise RuntimeError(f"gzcam: invalid image dimensions {w}x{h}.")

    fmt_m = re.search(r"\bpixel_format_type:\s*(\w+)", text)
    fmt = fmt_m.group(1).upper() if fmt_m else "RGB_INT8"

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "RGBA_INT8":
        expected = w * h * 4
        if len(raw_bytes) < expected:
            raise RuntimeError(f"gzcam: image payload too short ({len(raw_bytes)} < {expected}).")
        arr = np.frombuffer(raw_bytes[:expected], dtype=np.uint8).reshape((h, w, 4))
        Image.fromarray(arr, mode="RGBA").save(dest)
    elif fmt == "L_INT8":
        expected = w * h
        if len(raw_bytes) < expected:
            raise RuntimeError(f"gzcam: image payload too short ({len(raw_bytes)} < {expected}).")
        arr = np.frombuffer(raw_bytes[:expected], dtype=np.uint8).reshape((h, w))
        Image.fromarray(arr, mode="L").save(dest)
    elif fmt == "R_FLOAT32":
        expected = w * h * 4
        if len(raw_bytes) < expected:
            raise RuntimeError(f"gzcam: depth payload too short ({len(raw_bytes)} < {expected}).")
        depth = np.frombuffer(raw_bytes[:expected], dtype="<f4").reshape((h, w))
        finite = np.isfinite(depth)
        norm = np.zeros_like(depth, dtype=np.uint8)
        if np.any(finite):
            dmin = float(depth[finite].min())
            dmax = float(depth[finite].max())
            if dmax > dmin:
                norm[finite] = np.clip(
                    (depth[finite] - dmin) / (dmax - dmin) * 255.0, 0, 255
                ).astype(np.uint8)
        Image.fromarray(norm, mode="L").save(dest)
    else:
        expected = w * h * 3
        if len(raw_bytes) < expected:
            raise RuntimeError(f"gzcam: image payload too short ({len(raw_bytes)} < {expected}).")
        arr = np.frombuffer(raw_bytes[:expected], dtype=np.uint8).reshape((h, w, 3))
        Image.fromarray(arr, mode="RGB").save(dest)
    return str(dest)


def open_session(
    target: str,
    cfg: GzcamConfig,
    *,
    ws: int | None = None,
    launcher_override: list[str] | None = None,
    backend_override: str | None = None,
    cwd_override: str | None = None,
    timeout: float = 35.0,
    headless: bool = False,
    width: int = 960,
    height: int = 640,
    fov: float = 1.047,
    render_engine: str = "ogre2",
) -> dict[str, Any]:
    """Start a persistent Gazebo session for an SDF file or configured profile."""
    close_session(quiet=True)

    sdf, prof = resolve_target(target, cfg)
    if not os.path.isfile(sdf):
        raise FileNotFoundError(f"gzcam: world SDF not found: {sdf}")

    launcher = launcher_override if launcher_override is not None else (
        prof.launcher if (prof and prof.launcher) else cfg.launcher
    )
    cwd = cwd_override or (prof.cwd if prof and prof.cwd else str(Path(sdf).parent))
    backend = "headless" if headless else (backend_override or cfg.backend)
    world_name = get_world_name(sdf)

    part = f"gzcam_{os.getpid()}_{int(time.time())}"
    env = os.environ.copy()
    env["GZ_PARTITION"] = part
    if prof and prof.env:
        env.update(prof.env)

    prev_ws = None if headless else switch_workspace(ws)
    shot_dir = get_shot_dir()
    shot_dir.mkdir(parents=True, exist_ok=True)

    launch_sdf = sdf
    if headless:
        sdf_parent = str(Path(sdf).parent)
        existing_rp = env.get("GZ_SIM_RESOURCE_PATH", "")
        env["GZ_SIM_RESOURCE_PATH"] = (
            f"{sdf_parent}{os.pathsep}{existing_rp}" if existing_rp else sdf_parent
        )
        launch_sdf = str(
            inject_headless_camera(
                sdf,
                shot_dir / f"headless_{Path(sdf).name}",
                width=width,
                height=height,
                fov=fov,
                render_engine=render_engine,
            )
        )

    if prof and prof.cmd and not headless:
        launch_cmd = [*launcher, *prof.cmd]
    elif headless:
        launch_cmd = build_gz_cmd(launcher, "sim", "-s", "-r", launch_sdf)
    else:
        launch_cmd = build_gz_cmd(launcher, "sim", "-r", launch_sdf)

    log_path = shot_dir / "session.log"

    with log_path.open("w", encoding="utf-8") as logf:
        proc = subprocess.Popen(
            launch_cmd,
            env=env,
            cwd=cwd,
            stdout=logf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    win: str | None = None
    win_seen_at: float | None = None
    ready = False
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            restore_workspace(prev_ws)
            raise RuntimeError(
                f"gzcam: Gazebo exited early (code {proc.returncode}). See {log_path}"
            )
        if headless:
            if has_headless_camera_topic(launcher, part, cwd=cwd):
                time.sleep(0.5)
                ready = True
                break
        else:
            if has_gui_camera_service(launcher, part, cwd=cwd):
                win = find_gz_window(ws) or find_gz_window()
                time.sleep(1.5)
                ready = True
                break
            win = find_gz_window(ws) or find_gz_window()
            if win:
                if win_seen_at is None:
                    win_seen_at = time.monotonic()
                elif time.monotonic() - win_seen_at >= 3.5:
                    ready = True
                    break
        time.sleep(0.25)

    if not ready:
        close_session_pid(proc.pid)
        restore_workspace(prev_ws)
        raise TimeoutError(
            f"gzcam: timed out after {timeout:.0f}s waiting for Gazebo. See {log_path}"
        )

    state: dict[str, Any] = {
        "target": target,
        "sdf": sdf,
        "launch_sdf": launch_sdf,
        "world_name": world_name,
        "headless": headless,
        "ws": str(ws) if (ws is not None and not headless) else None,
        "prev_ws": prev_ws,
        "partition": part,
        "launcher": launcher,
        "backend": backend,
        "cwd": cwd,
        "pid": proc.pid,
        "win": win,
        "log": str(log_path),
    }
    save_state(state)
    return state


def close_session_pid(pid: int | None) -> None:
    """Terminate a Gazebo process group cleanly."""
    if not pid or not is_pid_alive(pid):
        return
    try:
        os.killpg(pid, signal.SIGTERM)
    except OSError:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            return
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if not is_pid_alive(pid):
            return
        time.sleep(0.2)
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        pass


def close_session(*, quiet: bool = False) -> bool:
    """Close the active gzcam session and restore previous Hyprland workspace if any."""
    st = load_state()
    pid = st.get("pid")
    closed = False
    if pid and is_pid_alive(pid):
        close_session_pid(int(pid))
        closed = True

    # If launched via a container wrapper (Docker/Distrobox), the inner `gz sim`
    # may live in a separate PID namespace and survive host killpg.
    if st.get("launcher") and (st.get("headless") or find_gz_window(st.get("ws"))):
        target_pat = st.get("launch_sdf") or st.get("sdf")
        if target_pat:
            pattern = f"gz sim.*{re.escape(str(target_pat))}"
        elif st.get("partition"):
            pattern = f"gz sim.*{re.escape(str(st['partition']))}"
        else:
            pattern = "gz sim"
        try:
            subprocess.run(
                [*st["launcher"], "pkill", "-f", pattern],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=5.0,
            )
        except (subprocess.SubprocessError, OSError):
            pass
        time.sleep(0.8)
        closed = True

    if st.get("prev_ws"):
        restore_workspace(str(st["prev_ws"]))
    if st:
        st["pid"] = None
        st["win"] = None
        save_state(st)
    return closed


def get_status() -> dict[str, Any]:
    """Return current session status dictionary."""
    st = load_state()
    pid = st.get("pid")
    win = find_gz_window(st.get("ws")) or find_gz_window()
    st["alive"] = bool(is_pid_alive(pid) or win)
    st["win"] = win
    return st


def move_camera(
    state: dict[str, Any],
    cam: tuple[float, float, float],
    tgt: tuple[float, float, float],
    *,
    settle_time: float = 0.75,
    launcher_override: list[str] | None = None,
) -> None:
    """Move the Gazebo GUI camera (or headless sensor camera) to `cam` looking at `tgt`."""
    q = look_at_quat(cam, tgt)
    launcher = launcher_override if launcher_override is not None else state.get("launcher") or []
    if state.get("headless"):
        world_name = state.get("world_name") or get_world_name(state.get("sdf"))
        req = (
            f'name: "{HEADLESS_SENSOR_MODEL}", '
            f"position: {{x: {cam[0]:.3f}, y: {cam[1]:.3f}, z: {cam[2]:.3f}}}, "
            f"orientation: {{x: {q[0]:.5f}, y: {q[1]:.5f}, z: {q[2]:.5f}, w: {q[3]:.5f}}}"
        )
        cmd = build_gz_cmd(
            launcher,
            "service",
            "-s",
            f"/world/{world_name}/set_pose",
            "--reqtype",
            "gz.msgs.Pose",
            "--reptype",
            "gz.msgs.Boolean",
            "--timeout",
            "3000",
            "--req",
            req,
        )
    else:
        req = (
            f"pose: {{position: {{x: {cam[0]:.3f}, y: {cam[1]:.3f}, z: {cam[2]:.3f}}}, "
            f"orientation: {{x: {q[0]:.5f}, y: {q[1]:.5f}, z: {q[2]:.5f}, w: {q[3]:.5f}}}}}"
        )
        cmd = build_gz_cmd(
            launcher,
            "service",
            "-s",
            "/gui/move_to/pose",
            "--reqtype",
            "gz.msgs.GUICamera",
            "--reptype",
            "gz.msgs.Boolean",
            "--timeout",
            "3000",
            "--req",
            req,
        )
    env = os.environ.copy()
    if state.get("partition"):
        env["GZ_PARTITION"] = str(state["partition"])

    proc = subprocess.run(
        cmd,
        env=env,
        cwd=state.get("cwd") or None,
        capture_output=True,
        text=True,
        check=False,
        timeout=8.0,
    )
    if proc.returncode != 0 or "false" in (proc.stdout or "").lower():
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"gzcam: failed to move camera ({proc.returncode}): {detail}")
    state["last_cam"] = list(cam)
    state["last_tgt"] = list(tgt)
    save_state(state)
    if settle_time > 0:
        time.sleep(settle_time)


def capture(
    state: dict[str, Any],
    out_path: str | None = None,
    *,
    backend_override: str | None = None,
    launcher_override: list[str] | None = None,
    crop_sidebar: bool = True,
) -> str:
    """Capture a screenshot of the current Gazebo view and return its path."""
    shot_dir = get_shot_dir()
    shot_dir.mkdir(parents=True, exist_ok=True)
    dest = out_path or str(shot_dir / f"shot_{int(time.time() * 1000)}.png")
    launcher = launcher_override if launcher_override is not None else state.get("launcher") or []

    if state.get("headless"):
        path = capture_headless_frame(state, dest, launcher_override=launcher)
        state["last_backend"] = "headless"
        save_state(state)
        return path

    backend = backend_override or state.get("backend") or "auto"
    path, used_backend, win = capture_screenshot(
        dest,
        backend=backend,
        launcher=launcher,
        partition=state.get("partition"),
        ws=state.get("ws"),
        crop_sidebar=crop_sidebar,
        cwd=state.get("cwd"),
    )
    state["last_backend"] = used_backend
    if win:
        state["win"] = win
    save_state(state)
    return path
