"""Persistent Gazebo session management and camera control."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

from gzcam.backends import (
    capture_screenshot,
    find_gz_window,
    restore_workspace,
    switch_workspace,
)
from gzcam.config import GzcamConfig, get_shot_dir, get_state_file, resolve_target
from gzcam.geometry import look_at_quat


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


def open_session(
    target: str,
    cfg: GzcamConfig,
    *,
    ws: int | None = None,
    launcher_override: list[str] | None = None,
    backend_override: str | None = None,
    cwd_override: str | None = None,
    timeout: float = 35.0,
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
    backend = backend_override or cfg.backend

    part = f"gzcam_{os.getpid()}_{int(time.time())}"
    env = os.environ.copy()
    env["GZ_PARTITION"] = part
    if prof and prof.env:
        env.update(prof.env)

    prev_ws = switch_workspace(ws)

    if prof and prof.cmd:
        launch_cmd = [*launcher, *prof.cmd]
    else:
        launch_cmd = build_gz_cmd(launcher, "sim", "-r", sdf)

    shot_dir = get_shot_dir()
    shot_dir.mkdir(parents=True, exist_ok=True)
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
    ready = False
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"gzcam: Gazebo exited early (code {proc.returncode}). See {log_path}"
            )
        win = find_gz_window(ws) or find_gz_window()
        if win:
            # Window is up; wait briefly for GUI services to register
            time.sleep(3.5)
            ready = True
            break
        if has_gui_camera_service(launcher, part, cwd=cwd):
            time.sleep(1.5)
            ready = True
            break
        time.sleep(1.0)

    if not ready:
        close_session_pid(proc.pid)
        raise TimeoutError(
            f"gzcam: timed out after {timeout:.0f}s waiting for Gazebo. See {log_path}"
        )

    state: dict[str, Any] = {
        "target": target,
        "sdf": sdf,
        "ws": str(ws) if ws is not None else None,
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
    if st.get("launcher") and find_gz_window(st.get("ws")):
        sdf_name = Path(st["sdf"]).name if st.get("sdf") else "gz sim"
        subprocess.run(
            [*st["launcher"], "pkill", "-f", sdf_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=5.0,
        )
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
    """Move the Gazebo GUI camera to `cam` looking at `tgt`."""
    q = look_at_quat(cam, tgt)
    req = (
        f"pose: {{position: {{x: {cam[0]:.3f}, y: {cam[1]:.3f}, z: {cam[2]:.3f}}}, "
        f"orientation: {{x: {q[0]:.5f}, y: {q[1]:.5f}, z: {q[2]:.5f}, w: {q[3]:.5f}}}}}"
    )
    launcher = launcher_override if launcher_override is not None else state.get("launcher") or []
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

    subprocess.run(
        cmd,
        env=env,
        cwd=state.get("cwd") or None,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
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
    backend = backend_override or state.get("backend") or "auto"
    launcher = launcher_override if launcher_override is not None else state.get("launcher") or []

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
